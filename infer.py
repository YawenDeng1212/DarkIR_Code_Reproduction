"""DarkIR 推理脚本 — 暗光/模糊图像增强"""
import os, sys, argparse, glob, math
import torch, numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_darkir


def parse_args():
    p = argparse.ArgumentParser(description='DarkIR Low-Light Image Restoration')
    p.add_argument('--checkpoint', required=True); p.add_argument('--input', required=True)
    p.add_argument('--output', default='./enhanced'); p.add_argument('--gt_dir', default='')
    p.add_argument('--device', default='cuda'); p.add_argument('--model_size', default='m')
    return p.parse_args()


def load_image(path):
    img = Image.open(path).convert('RGB')
    t = torch.from_numpy(np.array(img).astype(np.float32) / 255.).permute(2, 0, 1)
    return t, img


@torch.no_grad()
def enhance(model, img, device):
    model.eval()
    x = img.unsqueeze(0).to(device)
    pred = model(x)
    return torch.clamp(pred[0], 0, 1).cpu()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output, exist_ok=True)

    model = build_darkir(args.model_size).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
    model.eval()
    print(f"DarkIR-{args.model_size} loaded. PSNR at save: {ckpt.get('psnr', 'N/A')}")

    paths = [args.input] if os.path.isfile(args.input) else sorted(
        glob.glob(os.path.join(args.input, '*')))
    paths = [p for p in paths if p.lower().endswith(('.png','.jpg','.jpeg','.bmp'))]

    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        lq_tensor, lq_img = load_image(path)
        pred_tensor = enhance(model, lq_tensor, device)

        # 保存增强图
        pred_np = (pred_tensor.permute(1,2,0).numpy()*255).astype(np.uint8)
        Image.fromarray(pred_np).save(os.path.join(args.output, f'{name}_enhanced.png'))

        # PSNR & 对比图
        gt_img = None
        psnr_val = None
        if args.gt_dir:
            gt_path = os.path.join(args.gt_dir, os.path.basename(path))
            if os.path.exists(gt_path):
                gt_tensor, gt_img = load_image(gt_path)
                mse = torch.nn.functional.mse_loss(pred_tensor, gt_tensor).item()
                psnr_val = 20*math.log10(1.0)-10*math.log10(mse+1e-8)
                print(f'  {name} | PSNR={psnr_val:.2f}')

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(lq_img); axes[0].set_title('Input', fontsize=12); axes[0].axis('off')
        axes[1].imshow(pred_tensor.permute(1,2,0).numpy()); axes[1].set_title('DarkIR Enhanced', fontsize=12); axes[1].axis('off')
        if gt_img:
            axes[2].imshow(gt_img); axes[2].set_title(f'GT (PSNR={psnr_val:.1f})', fontsize=12)
        else:
            axes[2].text(0.5,0.5,'No GT', ha='center', transform=axes[2].transAxes, fontsize=14)
        axes[2].axis('off')
        plt.tight_layout(); plt.savefig(os.path.join(args.output, f'{name}_comparison.jpg'), dpi=150)
        plt.close()

    print(f'Done → {args.output}')


if __name__ == '__main__':
    main()
