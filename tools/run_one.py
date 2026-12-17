"""Train one run from the command line. Example:
    python tools/run_one.py --out runs/main --frac 0.3 --wd 1.0 --steps 15000 --checkpoint-every 250
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grokking_lab.train import RunConfig, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--op", default="add")
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="transformer", choices=["transformer", "mlp"])
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--stop-after-grok", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    cfg = RunConfig(p=a.p, op=a.op, frac_train=a.frac, weight_decay=a.wd, lr=a.lr, steps=a.steps, seed=a.seed,
                    model=a.model, log_every=a.log_every, stop_after_grok=a.stop_after_grok,
                    checkpoint_every=a.checkpoint_every, device=a.device)
    r = train(cfg, Path(a.out), verbose=True)
    print(f"done: memorize_step={r['memorize_step']} grok_step={r['grok_step']} "
          f"test_acc={r['final']['test_acc']:.4f} seconds={r['seconds']}")


if __name__ == "__main__":
    main()
