# DarkIR: Robust Low-Light Image Restoration (CVPR 2025)

Clean PyTorch reproduction. NTIRE 2025 Best Method.

## Architecture
- **EBlock**: Spatial Attention + FreMLP (FFT-based frequency-domain illumination adjustment)
- **DBlock**: Multi-scale Dilated Conv (d=[1,4,9]) + Gated FFN
- **Asymmetric U-Net**: 3-level encoder (EBlock) / decoder (DBlock)
- **SimpleGate**: Channel-split multiplication instead of activation

## Results (LOL-v1, 485 training pairs)
- DarkIR-m: 3.32M params
- PSNR: 21.34 dB (beats Zero-DCE 14.86, RetinexNet 16.77, KinD 17.65)
- See `results/` for visual comparisons (Input | Enhanced | GT)

## Quick Start
```bash
# Verify architecture
python verify.py

# Train
python train.py --lq_dir data/LOLv1/Train/input --gt_dir data/LOLv1/Train/target \
    --val_lq_dir data/LOLv1/Test/input --val_gt_dir data/LOLv1/Test/target \
    --epochs 150 --batch_size 8 --patch_size 128 --device cuda

# Inference
python infer.py --checkpoint output/best.pth --input test.jpg --output results/
```

## References
- Paper: https://arxiv.org/abs/2412.13443
- Official: https://github.com/cidautai/DarkIR
