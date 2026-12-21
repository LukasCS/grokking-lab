"""Collect every measured number into results/summary.json, draw the figures, and write the results
block of README.md and the write-up page docs/index.html. Nothing here is typed in by hand: every number
in those files comes from runs/ and results/.

    python tools/make_report.py                 # uses the result.json copies in results/runs
    python tools/make_report.py --runs runs     # uses fresh runs
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2.0, "legend.frameon": False, "figure.dpi": 110,
    "savefig.bbox": "tight", "text.color": INK,
})


def first_step(steps, values, pred):
    for s, v in zip(steps, values):
        if v == v and pred(v):
            return s
    return None


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.plot([x], [y], "o", color=color, ms=4)


def fig_main(h, grok, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    s = h["step"]
    for ax, key, title, log in [(axes[0], "acc", "Accuracy", False), (axes[1], "loss", "Cross-entropy loss (log scale)", True)]:
        ax.plot(s, h[f"train_{key}"], color=BLUE, label="train pairs")
        ax.plot(s, h[f"test_{key}"], color=ORANGE, label="held-out pairs")
        if log:
            ax.set_yscale("log")
        if grok is not None:
            ax.axvline(grok, color=INK2, lw=1, ls="--")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("training step")
        if log:  # in the accuracy panel both lines end at 100%, so the legend names them instead
            label_end(ax, s[-1], h[f"train_{key}"][-1], "train", BLUE)
            label_end(ax, s[-1], h[f"test_{key}"][-1], "held-out", ORANGE)
    axes[0].legend(loc="center right")
    fig.savefig(path)
    plt.close(fig)


def fig_baseline(h_tf, h_mlp, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(h_tf["step"], h_tf["test_acc"], color=BLUE, label="1-layer transformer")
    ax.plot(h_mlp["step"], h_mlp["test_acc"], color=ORANGE, label="2-layer MLP on one-hot inputs")
    ax.axhline(1 / 97, color=INK2, lw=1, ls=":")
    ax.annotate("chance (1/97)", (h_tf["step"][-1], 1 / 97), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_title("Held-out accuracy, same data split and optimizer", loc="left", fontsize=10)
    ax.set_xlabel("training step")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center right")
    fig.savefig(path)
    plt.close(fig)


def fig_grid(cells, wds, fracs, cap, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    import numpy as np
    M = np.full((len(wds), len(fracs)), np.nan)
    for (wd, fr), c in cells.items():
        if c["median_grok_step"] is not None:
            M[wds.index(wd), fracs.index(fr)] = c["median_grok_step"]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cmap.set_bad("#f3f3f3")
    im = ax.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=cap)
    for i, wd in enumerate(wds):
        for j, fr in enumerate(fracs):
            c = cells.get((wd, fr))
            if c is None:
                continue
            v = c["median_grok_step"]
            txt = (f"{v:,.0f}" if v is not None else "none") + f"\n{c['n_grokked']}/{c['n_seeds']} seeds"
            dark = v is not None and v > cap * 0.55
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="white" if dark else INK)
    ax.set_xticks(range(len(fracs)), [f"{f:.0%}" for f in fracs])
    ax.set_yticks(range(len(wds)), [f"{w:g}" for w in wds])
    ax.set_xlabel("share of all pairs used for training")
    ax.set_ylabel("weight decay")
    ax.grid(False)
    ax.set_title(f"Median step at which held-out accuracy first reaches 99% (cap {cap:,} steps)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, label="steps")
    fig.savefig(path)
    plt.close(fig)


def fig_fourier(mech, path):
    e = mech["energy_per_frequency"]
    keys = set(mech["key_frequencies"])
    tot = sum(e)
    fig, ax = plt.subplots(figsize=(9, 3.0))
    ks = list(range(1, len(e) + 1))
    ax.bar(ks, [v / tot for v in e], color=[BLUE if k in keys else "#c9c9c9" for k in ks], width=0.8)
    for k in sorted(keys):
        ax.annotate(f"k={k}", (k, e[k - 1] / tot), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlabel("frequency k (pattern cos/sin(2πka/97) over the input number a)")
    ax.set_ylabel("share of embedding energy")
    ax.set_title("Trained embedding: energy per Fourier frequency (blue = key frequencies)", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_progress(rows, grok, path):
    s = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(s, [r["test_loss"] for r in rows], color=ORANGE, label="held-out loss, full model")
    ax.plot(s, [r["keep_only_keys_test_loss"] for r in rows], color=BLUE, label="held-out loss, embedding keeps only key frequencies")
    ax.plot(s, [r["remove_keys_train_loss"] for r in rows], color=AQUA, label="train loss, key frequencies removed")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_title("Loss under embedding ablations (log scale)", loc="left", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    ax.plot(s, [r["key_energy_fraction"] for r in rows], color=BLUE, label="share of embedding energy in key frequencies")
    ax.plot(s, [r["test_acc"] for r in rows], color=ORANGE, label="held-out accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("training step")
    ax.set_title("Key-frequency share and held-out accuracy", loc="left", fontsize=10)
    ax.legend(loc="center right", fontsize=8)
    for a in axes:
        if grok is not None:
            a.axvline(grok, color=INK2, lw=1, ls="--")
    fig.savefig(path)
    plt.close(fig)


def fig_mirror(rows, path):
    s = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(s, [r["test_acc_mirror_in"] for r in rows], color=BLUE, label="held-out pair whose mirror (b, a) was trained on")
    ax.plot(s, [r["test_acc_mirror_out"] for r in rows], color=ORANGE, label="held-out pair whose mirror was also held out")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("training step")
    ax.set_title("Held-out accuracy, split by whether the swapped pair was seen", loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_offsets(mech, rows, path):
    ea = mech["error_analysis_mid_checkpoint"]
    row = next(r for r in rows if r["step"] == ea["step"])
    c = row["offset_counts"]
    fig, ax = plt.subplots(figsize=(9, 3.0))
    ax.bar(range(len(c)), c, color=BLUE, width=0.8)
    ax.set_xlabel("(predicted answer - true answer) mod 97, wrong answers only")
    ax.set_ylabel("wrong answers")
    ax.set_title(f"Where wrong answers land, step {ea['step']:,} (held-out accuracy {ea['test_acc']:.0%})", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs", help="folder with main/, mlp_wd1/, op_sub/ and grid/ (result.json files)")
    a = ap.parse_args()
    runs = Path(a.runs)
    res_dir, fig_dir = ROOT / "results", ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    main_r = json.loads((runs / "main" / "result.json").read_text())
    mlp_r = json.loads((runs / "mlp_wd1" / "result.json").read_text())
    mech = json.loads((res_dir / "mechanism.json").read_text())
    rows = json.loads((res_dir / "progress.json").read_text())
    other_ops = {}
    for op in ["sub"]:
        f = runs / f"op_{op}" / "result.json"
        if f.exists():
            other_ops[op] = json.loads(f.read_text())

    grid = []
    for f in sorted((runs / "grid").glob("*/result.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        grid.append({"weight_decay": c["weight_decay"], "frac_train": c["frac_train"], "seed": c["seed"],
                     "memorize_step": r["memorize_step"], "grok_step": r["grok_step"],
                     "final_test_acc": r["final"]["test_acc"], "final_train_acc": r["final"]["train_acc"],
                     "steps_run": r["final"]["step"], "cap": c["steps"]})
    wds = sorted({g["weight_decay"] for g in grid})
    fracs = sorted({g["frac_train"] for g in grid})
    cap = max((g["cap"] for g in grid), default=0)
    cells = {}
    for wd in wds:
        for fr in fracs:
            gs = [g for g in grid if g["weight_decay"] == wd and g["frac_train"] == fr]
            if not gs:
                continue
            gk = [g["grok_step"] for g in gs if g["grok_step"] is not None]
            cells[(wd, fr)] = {"n_seeds": len(gs), "n_grokked": len(gk),
                               "median_grok_step": statistics.median(gk) if len(gk) == len(gs) else None,
                               "grok_steps": [g["grok_step"] for g in gs],
                               "mean_final_test_acc": statistics.mean(g["final_test_acc"] for g in gs)}

    h = main_r["history"]
    prog = {
        "first_step_test_acc_50": first_step([r["step"] for r in rows], [r["test_acc"] for r in rows], lambda v: v >= 0.5),
        "first_step_test_acc_99": first_step([r["step"] for r in rows], [r["test_acc"] for r in rows], lambda v: v >= 0.99),
        "first_step_key_energy_50": first_step([r["step"] for r in rows], [r["key_energy_fraction"] for r in rows], lambda v: v >= 0.5),
        "first_step_keep_only_keys_acc_50": first_step([r["step"] for r in rows], [r["keep_only_keys_test_acc"] for r in rows], lambda v: v >= 0.5),
        "checkpoint_every": rows[1]["step"] - rows[0]["step"] if len(rows) > 1 else None,
    }
    mid = mech["error_analysis_mid_checkpoint"]
    mid_row = next(r for r in rows if r["step"] == mid["step"])
    summary = {
        "main": {k: main_r[k] for k in ["memorize_step", "grok_step", "n_train", "n_test", "n_mirror_in_test", "seconds", "torch"]}
        | {"final_train_acc": main_r["final"]["train_acc"], "final_test_acc": main_r["final"]["test_acc"],
           "steps_run": main_r["final"]["step"], "config": main_r["config"]},
        "mlp_baseline": {"memorize_step": mlp_r["memorize_step"], "grok_step": mlp_r["grok_step"],
                         "final_test_acc": mlp_r["final"]["test_acc"], "steps_run": mlp_r["final"]["step"],
                         "max_test_acc": max(mlp_r["history"]["test_acc"])},
        "other_ops": {op: {"grok_step": r["grok_step"], "final_test_acc": r["final"]["test_acc"], "steps_run": r["final"]["step"],
                           "memorize_step": r["memorize_step"]} for op, r in other_ops.items()},
        "grid": grid,
        "grid_cells": [{"weight_decay": wd, "frac_train": fr} | c for (wd, fr), c in cells.items()],
        "mechanism": {k: v for k, v in mech.items() if k not in ("energy_per_frequency", "main_run")},
        "progress": prog,
        "progress_rows": [{k: v for k, v in r.items() if k != "offset_counts"} for r in rows if r["step"] in (0, 1000, 3000, 5000, 7000, 8000, 9000, 20000)],
        "mirror_at_mid": {"step": mid["step"], "test_acc": mid_row["test_acc"],
                          "mirror_in": mid_row["test_acc_mirror_in"], "mirror_out": mid_row["test_acc_mirror_out"]},
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(res_dir / "grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0].keys()))
        w.writeheader()
        w.writerows(grid)
    # a thinned copy of the main run's curves, so the figures can be redrawn without runs/
    keep = list(range(0, len(h["step"]), 4)) + [len(h["step"]) - 1]
    (res_dir / "main_history.json").write_text(json.dumps({k: [v[i] for i in keep] for k, v in h.items()}))

    fig_main(h, main_r["grok_step"], fig_dir / "1-main-run.png")
    fig_baseline(h, mlp_r["history"], fig_dir / "2-baseline.png")
    fig_grid(cells, wds, fracs, cap, fig_dir / "3-ablation-grid.png")
    fig_fourier(mech, fig_dir / "4-fourier.png")
    fig_progress(rows, main_r["grok_step"], fig_dir / "5-progress.png")
    fig_mirror(rows, fig_dir / "6-mirror.png")
    fig_offsets(mech, rows, fig_dir / "7-error-offsets.png")

    block = results_block(summary)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"<!-- results:start -->.*<!-- results:end -->", "<!-- results:start -->\n" + block + "\n<!-- results:end -->", readme, flags=re.S)
    (ROOT / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    from tools_html import write_page  # noqa: E402  (tools/tools_html.py)
    write_page(summary, block, ROOT / "docs" / "index.html")
    print("wrote results/summary.json, results/grid.csv, docs/figures/*.png, README results block, docs/index.html")


def results_block(S):
    m, mech, b, pr = S["main"], S["mechanism"], S["mlp_baseline"], S["progress"]
    rk = mech["test_keep_only_random_same_count"]
    rr = mech["test_remove_random_same_count"]
    lines = [
        "| Measurement | Result |",
        "|---|---|",
        f"| Main run: step where train accuracy first reached 99% | {m['memorize_step']:,} |",
        f"| Main run: step where held-out accuracy first reached 99% | {m['grok_step']:,} |" if m["grok_step"] else "| Main run: held-out accuracy reached 99% | no |",
        f"| Main run: final held-out accuracy ({m['n_test']:,} pairs never trained on) | {pct(m['final_test_acc'])} |",
        f"| MLP baseline: step where held-out accuracy first reached 99% | {b['grok_step']:,} |" if b["grok_step"] else f"| MLP baseline: held-out accuracy reached 99% in {b['steps_run']:,} steps? | no |",
        f"| MLP baseline: best held-out accuracy in {b['steps_run']:,} steps | {pct(b['max_test_acc'])} |",
        f"| Key frequencies found in the embedding | {', '.join(str(k) for k in mech['key_frequencies'])} ({len(mech['key_frequencies'])} of 48) |",
        f"| Share of embedding energy in those frequencies | {pct(mech['energy_fraction_in_keys'])} |",
        f"| Held-out accuracy, embedding keeps only the key frequencies | {pct(mech['test_keep_only_keys']['acc'])} |",
        f"| Held-out accuracy, embedding keeps {len(mech['random_sets'][0]) if mech['random_sets'] else 0} random other frequencies instead (mean of 5) | {pct(statistics.mean(r['acc'] for r in rk)) if rk else 'n/a'} |",
        f"| Held-out accuracy, key frequencies removed from the embedding | {pct(mech['test_remove_keys']['acc'])} |",
        f"| Held-out accuracy, same number of random frequencies removed (mean of 5) | {pct(statistics.mean(r['acc'] for r in rr)) if rr else 'n/a'} |",
        f"| Logit variance explained by sum of cos(2πk(a+b-c)/97) over key k | {pct(mech['logit_formula_r2_keys'])} |",
        f"| Same formula with random frequencies (mean of 5) | {pct(statistics.mean(mech['logit_formula_r2_random_same_count'])) if mech['logit_formula_r2_random_same_count'] else 'n/a'} |",
        f"| MLP neurons (of {mech['neurons_total'] - mech['neurons_dead']} active) whose activation is over 80% one frequency | {mech['neurons_purity_over_0.8']} |",
    ]
    for op, r in S["other_ops"].items():
        lines.append(f"| Same setup on (a - b) mod 97: step where held-out accuracy reached 99% | {r['grok_step']:,} |" if r["grok_step"]
                     else f"| Same setup on (a - b) mod 97, {r['steps_run']:,} steps: held-out accuracy reached 99%? | no (final {pct(r['final_test_acc'])}) |")
    ea = mech["error_analysis_mid_checkpoint"]
    lines.append(f"| Step {ea['step']:,} (held-out accuracy {pct(ea['test_acc'])}): wrong answers landing on the 4 most common offsets | "
                 f"{sum(o['count'] for o in ea['top_offsets'][:4]):,} of {ea['n_wrong']:,} (offsets {', '.join(str(o['offset']) for o in ea['top_offsets'][:4])}) |")
    lines.append(f"| Same checkpoint: mean of cos(2πkd/97) over error offsets d and key k (0 = unrelated to the key frequencies, 1 = always confusable) | {ea['offset_signature']:.2f} |")
    lines += ["", "Progress before the jump (main run checkpoints; key frequencies are the final model's):", "",
              "| step | held-out acc | share of embedding energy in key freqs | held-out loss, full / keys only | train loss with keys removed | held-out acc, swapped pair trained / not |",
              "|---|---|---|---|---|---|"]
    for r in S["progress_rows"]:
        lines.append(f"| {r['step']:,} | {pct(r['test_acc'])} | {pct(r['key_energy_fraction'])} | {r['test_loss']:.2f} / {r['keep_only_keys_test_loss']:.2f} | "
                     f"{r['remove_keys_train_loss']:.2f} | {pct(r['test_acc_mirror_in'])} / {pct(r['test_acc_mirror_out'])} |")
    lines.append("")
    g = S["grid_cells"]
    lines += ["", "Ablation grid (median step to 99% held-out accuracy; \"none\" = not every seed got there within the cap):", "",
              "| weight decay \\ train share | " + " | ".join(f"{f:.0%}" for f in sorted({c['frac_train'] for c in g})) + " |",
              "|---|" + "---|" * len({c['frac_train'] for c in g})]
    for wd in sorted({c["weight_decay"] for c in g}):
        cells = []
        for fr in sorted({c["frac_train"] for c in g}):
            c = next((c for c in g if c["weight_decay"] == wd and c["frac_train"] == fr), None)
            if c is None:
                cells.append("not run")
            elif c["median_grok_step"] is not None:
                cells.append(f"{c['median_grok_step']:,.0f} ({c['n_grokked']}/{c['n_seeds']})")
            else:
                cells.append(f"none ({c['n_grokked']}/{c['n_seeds']}; mean held-out acc {pct(c['mean_final_test_acc'])})")
        lines.append(f"| {wd:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
