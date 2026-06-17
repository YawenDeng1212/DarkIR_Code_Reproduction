"""
DarkIR 训练脚本
Loss = L1 + Frequency Loss + Edge Loss (可选 side loss)
"""

import os, sys, argparse, time, math
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_darkir


# ==============================================================================
# 数据增强
# ==============================================================================

class PairedDataset(Dataset):
    """配对图像数据集 (暗光/模糊 → 正常光)"""
    def __init__(self, lq_dir, gt_dir, training=True, patch_size=256):
        self.lq_dir = lq_dir
        self.gt_dir = gt_dir
        self.training = training
        self.patch_size = patch_size
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
        self.names = sorted([f for f in os.listdir(lq_dir) if os.path.splitext(f)[1].lower() in exts])

    def __len__(self): return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        lq = Image.open(os.path.join(self.lq_dir, name)).convert('RGB')
        gt = Image.open(os.path.join(self.gt_dir, name)).convert('RGB')

        if self.training:
            lq, gt = self._augment(lq, gt)

        lq = torch.from_numpy(np.array(lq).astype(np.float32) / 255.).permute(2, 0, 1)
        gt = torch.from_numpy(np.array(gt).astype(np.float32) / 255.).permute(2, 0, 1)
        return {'lq': lq, 'gt': gt}

    def _augment(self, lq, gt):
        # 随机裁剪
        if self.patch_size:
            w, h = lq.size
            if w >= self.patch_size and h >= self.patch_size:
                x = random.randint(0, w - self.patch_size)
                y = random.randint(0, h - self.patch_size)
                lq = lq.crop((x, y, x + self.patch_size, y + self.patch_size))
                gt = gt.crop((x, y, x + self.patch_size, y + self.patch_size))
        # 翻转
        if random.random() < 0.5:
            lq = lq.transpose(Image.FLIP_LEFT_RIGHT)
            gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            lq = lq.transpose(Image.FLIP_TOP_BOTTOM)
            gt = gt.transpose(Image.FLIP_TOP_BOTTOM)
        return lq, gt


# ==============================================================================
# 损失函数
# ==============================================================================

class FrequencyLoss(nn.Module):
    """频域振幅损失"""
    def __init__(self, loss_weight=0.01):
        super().__init__()
        self.loss_weight = loss_weight
        self.criterion = nn.L1Loss()

    def forward(self, pred, target):
        pred_amp = torch.abs(torch.fft.rfft2(pred, norm='backward'))
        target_amp = torch.abs(torch.fft.rfft2(target, norm='backward'))
        return self.loss_weight * self.criterion(pred_amp, target_amp)


class EdgeLoss(nn.Module):
    """边缘损失: Laplacian 边缘图对比, 鼓励清晰边缘"""
    def __init__(self, loss_weight=0.05):
        super().__init__()
        self.loss_weight = loss_weight
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.register_buffer('kernel', torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1))

    def forward(self, pred, target):
        pred_edge = self._laplacian(pred)
        target_edge = self._laplacian(target)
        return self.loss_weight * F.l1_loss(pred_edge, target_edge)

    def _laplacian(self, img):
        n = img.shape[1]
        blurred = F.conv2d(F.pad(img, (2, 2, 2, 2), mode='replicate'),
                          self.kernel.to(img.device), groups=n)
        return img - blurred


class VGGPerceptualLoss(nn.Module):
    """VGG19 感知损失: 鼓励输出和 GT 有相似的高层语义特征"""
    def __init__(self, loss_weight=0.01):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters(): p.requires_grad = False
        self.slice1 = vgg[:2]; self.slice2 = vgg[2:7]; self.slice3 = vgg[7:12]; self.slice4 = vgg[12:21]
        self.slices = [self.slice1, self.slice2, self.slice3, self.slice4]
        self.weights = [1.0/32, 1.0/16, 1.0/8, 1.0/4]
        self.loss_weight = loss_weight

    def forward(self, x, y):
        loss = 0
        for i, sl in enumerate(self.slices):
            x, y = sl(x), sl(y)
            loss += self.weights[i] * F.l1_loss(x, y.detach())
        return self.loss_weight * loss
    """边缘损失: Laplacian 边缘图对比, 鼓励清晰边缘"""
    def __init__(self, loss_weight=0.05):
        super().__init__()
        self.loss_weight = loss_weight
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.register_buffer('kernel', torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1))

    def forward(self, pred, target):
        pred_edge = self._laplacian(pred)
        target_edge = self._laplacian(target)
        return self.loss_weight * F.l1_loss(pred_edge, target_edge)

    def _laplacian(self, img):
        n = img.shape[1]
        blurred = F.conv2d(F.pad(img, (2, 2, 2, 2), mode='replicate'),
                          self.kernel.to(img.device), groups=n)
        return img - blurred


# ==============================================================================
# 训练流程
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--lq_dir', required=True); p.add_argument('--gt_dir', required=True)
    p.add_argument('--val_lq_dir', default=''); p.add_argument('--val_gt_dir', default='')
    p.add_argument('--model_size', default='m', choices=['m', 'l'])
    p.add_argument('--epochs', type=int, default=150); p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--patch_size', type=int, default=256); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--device', default='cuda'); p.add_argument('--output_dir', default='./output')
    p.add_argument('--save_every', type=int, default=20)
    p.add_argument('--resume', default='', help='Path to checkpoint to resume from')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    # 数据
    train_ds = PairedDataset(args.lq_dir, args.gt_dir, training=True, patch_size=args.patch_size)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = None
    if args.val_lq_dir:
        val_ds = PairedDataset(args.val_lq_dir, args.val_gt_dir, training=False, patch_size=None)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    # 模型
    model = build_darkir(args.model_size).to(device)
    print(f"DarkIR-{args.model_size}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params")

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    start_epoch = 1; best_psnr = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr = ckpt.get('psnr', 0)
        print(f'Resumed from epoch {ckpt["epoch"]}, best PSNR: {best_psnr:.2f}')

    # 损失: Charbonnier + LPIPS(VGG感知) + Edge + Frequency + Side
    # 论文配置: λp*L1 + λpe*LPIPS + λed*Edge + L_lol
    charbonnier = lambda p,t: torch.sqrt((p-t)**2+1e-6).mean()
    edge_fn = EdgeLoss(0.05)
    lpips_fn = VGGPerceptualLoss(0.01).to(device)
    freq_fn = FrequencyLoss(0.01)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            lq, gt = batch['lq'].to(device), batch['gt'].to(device)
            optimizer.zero_grad()
            side, pred = model(lq, side_loss=True)
            loss = charbonnier(pred, gt) \
                 + lpips_fn(pred, gt) \
                 + edge_fn(pred, gt) \
                 + freq_fn(pred, gt) \
                 + 0.1 * charbonnier(side, F.interpolate(gt, scale_factor=1/8, mode='bilinear'))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        scheduler.step()
        train_loss = total_loss / len(train_loader)
        info = f'Epoch {epoch}/{args.epochs} | Loss: {train_loss:.4f}'

        # 验证
        if val_loader:
            model.eval()
            psnr_sum = 0
            with torch.no_grad():
                for batch in val_loader:
                    lq, gt = batch['lq'].to(device), batch['gt'].to(device)
                    pred = torch.clamp(model(lq), 0, 1)
                    mse = F.mse_loss(pred, gt).item()
                    psnr_sum += 20 * math.log10(1.0) - 10 * math.log10(mse + 1e-8)
            val_psnr = psnr_sum / len(val_loader)
            info += f' | PSNR: {val_psnr:.2f}'
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(), 'psnr': best_psnr},
                           os.path.join(args.output_dir, 'best.pth'))

        print(info)
        if epoch % args.save_every == 0:
            ckpt = {'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'psnr': best_psnr}
            torch.save(ckpt, os.path.join(args.output_dir, f'epoch_{epoch}.pth'))
            torch.save(ckpt, os.path.join(args.output_dir, 'last.pth'))  # 断点恢复用

    print(f'Done. Best PSNR: {best_psnr:.2f}')


if __name__ == '__main__':
    main()
