"""Run the ablation grid (weight decay x training fraction x seed), several runs in parallel.

Runs that already have a result.json are skipped, so the grid can be stopped and resumed.
    python tools/run_grid.py --out runs/grid --workers 4                 # the grid in the README (CPU)
    python tools/run_grid.py --out runs/grid_gpu --preset laptop --device cuda --workers 2
"""
import argparse
import itertools
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PRESETS = {
    # what was run for the README
    "cpu": dict(p=[97], wd=[0.0, 0.3, 1.0], frac=[0.3, 0.5], seed=[0, 1], steps=12000, op=["add"]),
    # larger version for a GPU laptop: more seeds, more fractions, longer cap, three operations
    "laptop": dict(p=[97, 113], wd=[0.0, 0.03, 0.1, 0.3, 1.0, 3.0], frac=[0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
                   seed=[0, 1, 2, 3, 4], steps=50000, op=["add", "sub"]),
}


def name_of(p, op, wd, frac, seed):
    return f"{op}_p{p}_wd{wd:g}_frac{frac:g}_seed{seed}"


def work(job):
    out = Path(job.pop("out"))
    reclaim = job.pop("reclaim")
    # claim the run so that two grid processes started side by side never do the same run
    out.mkdir(parents=True, exist_ok=True)
    try:
        with open(out / "claimed", "x"):
            pass
    except FileExistsError:
        if not reclaim:
            return out.name, "skipped (claimed by another process)", float("nan"), 0
    import torch
    torch.set_num_threads(job.pop("threads"))
    from grokking_lab.train import RunConfig, train
    r = train(RunConfig(**job), out)
    return out.name, r["grok_step"], r["final"]["test_acc"], r["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/grid")
    ap.add_argument("--preset", default="cpu", choices=sorted(PRESETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stop-after-grok", type=int, default=300)
    ap.add_argument("--reclaim", action="store_true", help="redo runs left unfinished by a stopped grid")
    a = ap.parse_args()
    P = PRESETS[a.preset]
    jobs = []
    for p, op, wd, frac, seed in itertools.product(P["p"], P["op"], P["wd"], P["frac"], P["seed"]):
        out = Path(a.out) / name_of(p, op, wd, frac, seed)
        if (out / "result.json").exists():
            continue
        jobs.append(dict(out=str(out), threads=a.threads, reclaim=a.reclaim, p=p, op=op, weight_decay=wd, frac_train=frac,
                         seed=seed, steps=P["steps"], log_every=100, stop_after_grok=a.stop_after_grok,
                         device=a.device))
    # slowest jobs first (no weight decay rarely stops early), so the pool finishes evenly
    jobs.sort(key=lambda j: (j["weight_decay"] > 0, -j["frac_train"]))
    print(f"{len(jobs)} runs to do", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for name, grok, acc, sec in pool.imap_unordered(work, jobs):
            print(f"[{time.time() - t0:7.0f}s] {name}: grok_step={grok} test_acc={acc} ({sec}s)", flush=True)


if __name__ == "__main__":
    main()
