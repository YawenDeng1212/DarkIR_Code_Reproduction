"""
DarkIR: Robust Low-Light Image Restoration (CVPR 2025, NTIRE 2025 Best Method)
Clean Reproduction

架构核心:
1. EBlock (Encoder): 空间注意力 + 频域MLP (FFT改振幅, 只调光照不改结构)
2. DBlock (Decoder): 多尺度膨胀深度卷积 + 门控FFN
3. SimpleGate: 通道劈半相乘, 替代激活函数
4. FreMLP: FFT → 修改振幅分量 → IFFT, 频域光照调节

U-Net 结构:
  Encoder: [EBlock×1] → Down → [EBlock×2] → Down → [EBlock×3] → Down
  Middle:  EBlock×2 → side_out → DBlock×2
  Decoder: Up → [DBlock×3] → Up → [DBlock×1] → Up → [DBlock×1]
  Skip: 简单加法连接
  Output: residual (out + input)

配置:
  DarkIR-m: width=32, 3.31M params, ~7 GMACs
  DarkIR-l: width=64, 12.96M params, ~27 GMACs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ==============================================================================
# 基础组件
# ==============================================================================

class LayerNorm2d(nn.Module):
    """通道维度的 LayerNorm (用于 2D 特征图)"""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        mu = x.mean(1, keepdim=True)
        sigma = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / torch.sqrt(sigma + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    """通道劈半相乘: [B,2C,H,W] → 劈成两个 [B,C,H,W] → 逐元素相乘 → [B,C,H,W]
    替代传统 ReLU/GELU, 论文证明对图像恢复更有效"""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SCA(nn.Module):
    """Simplified Channel Attention: GAP → 1x1Conv
    比标准 SE 更轻量"""
    def __init__(self, c):
        super().__init__()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1, 1, 0, bias=True),
        )

    def forward(self, x):
        return self.sca(x)


# ==============================================================================
# FreMLP: 频域光照调节 (论文核心创新)
# ==============================================================================

class FreMLP(nn.Module):
    """
    频域前馈网络 (Frequency MLP)

    关键洞察:
    - 图像的振幅分量与光照/亮度强相关
    - 相位分量包含结构/纹理信息
    - 因此只修改振幅 (amplitude), 保留相位 (phase)

    流程:
    FFT → 提取振幅 → 1x1Conv×2 → 注入回原相位 → IFFT

    这样做的好处:
    - 全局感受野 (频域操作是全局的)
    - 解耦光照和结构 (只改振幅)
    - 计算高效
    """
    def __init__(self, nc, expand=2):
        super().__init__()
        self.process = nn.Sequential(
            nn.Conv2d(nc, expand * nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(expand * nc, nc, 1, 1, 0),
        )

    def forward(self, x):
        _, _, H, W = x.shape
        # GPU FFT — 你的 CUDA 环境支持
        x_freq = torch.fft.rfft2(x, norm='backward')
        mag = torch.abs(x_freq)
        pha = torch.angle(x_freq)
        mag = self.process(mag)
        real = mag * torch.cos(pha)
        imag = mag * torch.sin(pha)
        x_out = torch.fft.irfft2(torch.complex(real, imag), s=(H, W), norm='backward')
        return x_out


# ==============================================================================
# 膨胀卷积分支
# ==============================================================================

class DilatedBranch(nn.Module):
    """单分支膨胀深度卷积, 用不同 dilation 捕获不同尺度"""
    def __init__(self, c, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=dilation, stride=1,
                               groups=c, bias=True, dilation=dilation)

    def forward(self, x):
        return self.conv(x)


# ==============================================================================
# EBlock: 编码器块 (空间注意力 + 频域光照调节)
# ==============================================================================

class EBlock(nn.Module):
    """
    编码器块 (Encoder Block)

    Step 1 — 空间注意力 (Spatial Attention):
      LayerNorm → ExtraDW → Conv1x1(expand 2x) → 多分支膨胀DWConv → SimpleGate
      → SCA → Conv1x1(squeeze) → +inp*β

    Step 2 — 频域光照调节 (Frequency MLP):
      LayerNorm → FreMLP (FFT→改振幅→IFFT) → 逐元素乘 → +x*γ

    为什么编码器用 FFT?
    - 亮度问题在频域更容易处理 (振幅分量)
    - 编码器中做频域处理, 解码器做空间处理
    """
    def __init__(self, c, DW_Expand=2, dilations=None, extra_depth_wise=False):
        super().__init__()
        if dilations is None:
            dilations = [1]
        self.dw_channel = DW_Expand * c

        # --- Step 1: 空间注意力 ---
        self.extra_conv = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=True) if extra_depth_wise else nn.Identity()
        self.conv1 = nn.Conv2d(c, self.dw_channel, 1, 1, 0, bias=True)
        self.branches = nn.ModuleList(
            [DilatedBranch(self.dw_channel, d) for d in dilations]
        )
        self.sg1 = SimpleGate()
        self.sca = SCA(self.dw_channel // 2)
        self.conv3 = nn.Conv2d(self.dw_channel // 2, c, 1, 1, 0, bias=True)

        # --- Step 2: 频域 MLP ---
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.freq = FreMLP(c, expand=2)

        # 可学习残差权重 (从 0 开始, 逐步学习)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        # --- Step 1 ---
        y = inp
        x = self.norm1(inp)
        x = self.conv1(self.extra_conv(x))
        z = sum(branch(x) for branch in self.branches)  # 多分支聚合
        z = self.sg1(z)
        x = self.sca(z) * z                               # 通道注意力加权
        x = self.conv3(x)
        y = inp + self.beta * x                           # 残差

        # --- Step 2: 频域光照调节 ---
        x_step2 = self.norm2(y)
        x_freq = self.freq(x_step2)                       # FFT → 改振幅 → IFFT
        x = y * x_freq                                    # 频域特征调制
        x = y + x * self.gamma                            # 残差

        return x


# ==============================================================================
# DBlock: 解码器块 (多尺度空间注意力 + 门控FFN)
# ==============================================================================

class DBlock(nn.Module):
    """
    解码器块 (Decoder Block)

    Step 1 — 多尺度膨胀空间注意力:
      与 EBlock 类似, 但用多分支膨胀卷积 (d=[1,4,9]) 捕获近/中/远距离依赖

    Step 2 — 门控 FFN:
      LayerNorm → Conv1x1(expand 2x) → SimpleGate → Conv1x1(squeeze) → +x*γ

    为什么解码器不用 FFT?
    - 解码器负责空间细节恢复 (去模糊)
    - 膨胀卷积的多尺度 dilations [1,4,9] 覆盖不同模糊核大小
    """
    def __init__(self, c, DW_Expand=2, FFN_Expand=2, dilations=None, extra_depth_wise=False):
        super().__init__()
        if dilations is None:
            dilations = [1]
        self.dw_channel = DW_Expand * c

        # --- Step 1: 多尺度膨胀空间注意力 ---
        # DBlock 的 extra_conv 在通道扩展之后, 所以输入是 dw_channel
        self.conv1 = nn.Conv2d(c, self.dw_channel, 1, 1, 0, bias=True)
        self.extra_conv = nn.Conv2d(self.dw_channel, self.dw_channel, 3, 1, 1,
                                     groups=c, bias=True) if extra_depth_wise else nn.Identity()
        self.branches = nn.ModuleList(
            [DilatedBranch(self.dw_channel, d) for d in dilations]
        )
        self.sg1 = SimpleGate()
        self.sca = SCA(self.dw_channel // 2)
        self.conv3 = nn.Conv2d(self.dw_channel // 2, c, 1, 1, 0, bias=True)

        # --- Step 2: 门控 FFN ---
        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, 1, 0, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, 1, 0, bias=True)
        self.sg2 = SimpleGate()

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        # --- Step 1 ---
        y = inp
        x = self.norm1(inp)
        x = self.extra_conv(self.conv1(x))
        z = sum(branch(x) for branch in self.branches)  # 多尺度聚合
        z = self.sg1(z)
        x = self.sca(z) * z
        x = self.conv3(x)
        y = inp + self.beta * x

        # --- Step 2: 门控 FFN ---
        x = self.conv4(self.norm2(y))
        x = self.sg2(x)
        x = self.conv5(x)
        x = y + x * self.gamma

        return x


# ==============================================================================
# Sequential 包装器
# ==============================================================================

class Sequential(nn.Sequential):
    """标准 Sequential, 用于构建 block 序列"""
    pass


# ==============================================================================
# DarkIR 完整模型
# ==============================================================================

class DarkIR(nn.Module):
    """
    DarkIR: Robust Low-Light Image Restoration

    U-Net 架构:
      Input → IntroConv → EBlock×1 → Down → EBlock×2 → Down → EBlock×3 → Down
      → Middle(EBlock×2 → DBlock×2)
      → Up → DBlock×3 → Up → DBlock×1 → Up → DBlock×1
      → EndingConv → out + input (残差)

    参数:
      img_channel=3, width=32 (DarkIR-m: 3.31M) / 64 (DarkIR-l: 12.96M)
      enc_blk_nums=[1,2,3], dec_blk_nums=[3,1,1]
      dilations=[1,4,9]  (解码器捕获多尺度)
    """
    def __init__(
        self,
        img_channel=3,
        width=32,                      # DarkIR-m=32, DarkIR-l=64
        middle_blk_num_enc=2,
        middle_blk_num_dec=2,
        enc_blk_nums=None,
        dec_blk_nums=None,
        dilations=None,
        extra_depth_wise=True,
    ):
        super().__init__()
        if enc_blk_nums is None:
            enc_blk_nums = [1, 2, 3]
        if dec_blk_nums is None:
            dec_blk_nums = [3, 1, 1]
        if dilations is None:
            dilations = [1, 4, 9]

        # 输入/输出投影
        self.intro = nn.Conv2d(img_channel, width, 3, 1, 1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, 1, 1, bias=True)

        # ---- 编码器 ----
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(
                Sequential(*[EBlock(chan, extra_depth_wise=extra_depth_wise)
                             for _ in range(num)])
            )
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan *= 2

        # ---- 中间层 ----
        self.middle_enc = Sequential(*[
            EBlock(chan, extra_depth_wise=extra_depth_wise)
            for _ in range(middle_blk_num_enc)
        ])
        self.side_out = nn.Conv2d(chan, img_channel, 3, 1, 1)  # 辅助监督
        self.middle_dec = Sequential(*[
            DBlock(chan, dilations=dilations, extra_depth_wise=extra_depth_wise)
            for _ in range(middle_blk_num_dec)
        ])

        # ---- 解码器 ----
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(
                nn.Conv2d(chan, chan * 2, 1, bias=False),
                nn.PixelShuffle(2),
            ))
            chan //= 2
            self.decoders.append(
                Sequential(*[DBlock(chan, dilations=dilations,
                                    extra_depth_wise=extra_depth_wise)
                             for _ in range(num)])
            )

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, x, side_loss=False):
        _, _, H, W = x.shape
        x = self._check_image_size(x)

        feat = self.intro(x)

        # Encoder
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            feat = encoder(feat)
            skips.append(feat)
            feat = down(feat)

        # Middle
        feat_light = self.middle_enc(feat)
        out_side = self.side_out(feat_light) if side_loss else None
        feat = self.middle_dec(feat_light)
        feat = feat + feat_light

        # Decoder
        for decoder, up, skip in zip(self.decoders, self.ups, skips[::-1]):
            feat = up(feat)
            feat = feat + skip
            feat = decoder(feat)

        out = self.ending(feat)
        out = out + x
        out = out[:, :, :H, :W]

        if side_loss:
            return out_side, out
        return out

    def _check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), value=0)


# ==============================================================================
# 模型构建
# ==============================================================================

def build_darkir(model='m'):
    """构建 DarkIR
    Args:
        model: 'm' (3.31M) or 'l' (12.96M)
    """
    width = 32 if model == 'm' else 64
    return DarkIR(width=width)
