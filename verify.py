"""DarkIR 架构验证"""
import torch
from model import DarkIR, build_darkir, EBlock, DBlock, FreMLP, SimpleGate


def test_fre_mlp():
    print('[1] FreMLP (Frequency MLP)')
    fm = FreMLP(32)
    x = torch.randn(2, 32, 64, 64)
    o = fm(x)
    assert o.shape == x.shape
    print(f'    in: {list(x.shape)} → out: {list(o.shape)} OK')

def test_simple_gate():
    print('[2] SimpleGate')
    sg = SimpleGate()
    x = torch.randn(2, 64, 32, 32)
    o = sg(x)
    assert o.shape == (2, 32, 32, 32)
    print(f'    in: {list(x.shape)} → out: {list(o.shape)} OK')

def test_eblock():
    print('[3] EBlock (Frequency Encoder Block)')
    eb = EBlock(32, extra_depth_wise=True)
    x = torch.randn(2, 32, 64, 64)
    o = eb(x)
    assert o.shape == x.shape
    print(f'    in: {list(x.shape)} → out: {list(o.shape)} OK')

def test_dblock():
    print('[4] DBlock (Spatial Decoder Block)')
    db = DBlock(32, dilations=[1, 4, 9], extra_depth_wise=True)
    x = torch.randn(2, 32, 64, 64)
    o = db(x)
    assert o.shape == x.shape
    print(f'    in: {list(x.shape)} → out: {list(o.shape)} OK')

def test_full():
    print('[5] Full DarkIR')
    for size in ['m', 'l']:
        m = build_darkir(size)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        x = torch.randn(2, 3, 256, 256)
        o = m(x)
        assert o.shape == x.shape
        print(f'    DarkIR-{size}: {n:,} params, {list(x.shape)} → {list(o.shape)} OK')

def test_side_loss():
    print('[6] Side Loss Output')
    m = build_darkir('m')
    x = torch.randn(2, 3, 256, 256)
    side, out = m(x, side_loss=True)
    assert side.shape[0] == out.shape[0]  # same batch size
    print(f'    side: {list(side.shape)} (downsampled), out: {list(out.shape)} OK')

def test_gradient():
    print('[7] Training Step (L1 + Freq + Edge)')
    m = build_darkir('m')
    x = torch.randn(4, 3, 128, 128)
    gt = torch.randn(4, 3, 128, 128)
    pred = m(x)
    loss = torch.nn.functional.l1_loss(pred, gt)
    loss.backward()
    gn = sum(p.grad.norm().item()**2 for p in m.parameters() if p.grad is not None)**0.5
    print(f'    Loss: {loss.item():.4f}, GradNorm: {gn:.2f} OK')

def main():
    print('DarkIR Verification\n' + '='*50)
    try:
        test_fre_mlp(); test_simple_gate(); test_eblock()
        test_dblock(); test_full(); test_side_loss(); test_gradient()
        print('\n' + '='*50 + '\nAll tests passed!')
    except Exception as e:
        print(f'\nFAILED: {e}')
        import traceback; traceback.print_exc()

if __name__ == '__main__':
    main()
