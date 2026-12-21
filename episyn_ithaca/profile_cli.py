"""CLI parameter listing and RTX GPU latency/VRAM profiler."""
import argparse, time, torch
from .ithaca_backbone import IthacaConfig, IthacaPyTorch, IthacaWideHeadPT
from .modeling_episyn import EpiSynConfig, EpiSynIthaca

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list_params', action='store_true')
    ap.add_argument('--profile', action='store_true')
    args = ap.parse_args()
    cfg = IthacaConfig()
    models = {'IthacaPyTorch': IthacaPyTorch(cfg), 'IthacaWideHeadPT': IthacaWideHeadPT(cfg, wide_mlp_dim=3840), 'EpiSynIthaca': EpiSynIthaca(cfg, EpiSynConfig())}
    for name, m in models.items():
        tot = sum(p.numel() for p in m.parameters())
        print(f'{name}: {tot:,} params')
        if args.profile and torch.cuda.is_available():
            m.cuda().eval()
            c = torch.randint(1, 30, (8, 768), device='cuda')
            w = torch.randint(1, 1000, (8, 768), device='cuda')
            pm = torch.ones((8, 768), device='cuda')
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                for _ in range(3): m(c, w, pm)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(10): m(c, w, pm)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000 / 80
            print(f'  latency={dt:.3f} ms/item, peak_vram={torch.cuda.max_memory_allocated()/1e6:.1f} MB')
if __name__ == '__main__': main()
