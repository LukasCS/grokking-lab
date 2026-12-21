"""One-command check. Took 10-15 seconds on the 4-core build machine, no downloads:
    python check.py
1. unit tests  2. a short training smoke test  3. re-measures the shipped trained model and compares with
results/summary.json  4. checks the README results block matches summary.json  5. checks the page and figures exist.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def main():
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"], cwd=ROOT,
                       capture_output=True, text=True)
    check("unit tests", r.returncode == 0, r.stderr.strip().splitlines()[-1] if r.stderr else "")

    from grokking_lab.train import RunConfig, train
    s = train(RunConfig(p=23, frac_train=0.5, steps=1500, log_every=100))
    check("smoke training (p=23, 1,500 steps) fits the training pairs", s["final"]["train_acc"] >= 0.99,
          f"train acc {s['final']['train_acc']:.3f}")

    S = json.loads((ROOT / "results" / "summary.json").read_text())
    from grokking_lab.analysis import mechanism_report
    from grokking_lab.data import make_split
    from grokking_lab.model import ModelConfig, OneLayerTransformer
    from grokking_lab.train import evaluate
    cfg = S["main"]["config"]
    m = OneLayerTransformer(ModelConfig(p=cfg["p"], d_model=cfg["d_model"]))
    m.load_state_dict(torch.load(ROOT / "results" / "model_main.pt", map_location="cpu"))
    m.eval()
    split = make_split(cfg["p"], cfg["frac_train"], cfg["seed"], cfg["op"])
    _, acc, _ = evaluate(m, split.x_test, split.y_test)
    check("shipped model: held-out accuracy matches summary.json", abs(acc - S["main"]["final_test_acc"]) < 1e-6,
          f"{acc:.4f}")
    mech = mechanism_report(m, split)
    want = S["mechanism"]
    check("shipped model: same key frequencies", mech["key_frequencies"] == want["key_frequencies"], str(mech["key_frequencies"]))
    for k in ["test_keep_only_keys", "test_remove_keys"]:
        check(f"shipped model: {k} accuracy matches", abs(mech[k]["acc"] - want[k]["acc"]) < 1e-6, f"{mech[k]['acc']:.4f}")
    check("shipped model: logit formula R^2 matches", abs(mech["logit_formula_r2_keys"] - want["logit_formula_r2_keys"]) < 1e-6,
          f"{mech['logit_formula_r2_keys']:.4f}")

    from make_report import results_block
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- results:start -->\n")[1].split("\n<!-- results:end -->")[0]
    check("README results block matches results/summary.json", block == results_block(S))
    figs = sorted((ROOT / "docs" / "figures").glob("*.png"))
    check("write-up page and 7 figures exist", (ROOT / "docs" / "index.html").exists() and len(figs) == 7, f"{len(figs)} figures")

    print(f"\n{sum(results)} of {len(results)} checks passed in {time.time() - t0:.0f} s")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
