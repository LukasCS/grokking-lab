"""Mechanism and error analysis of the main run, from its saved model and checkpoints.

    python tools/analyze_main.py --run runs/main --out results
Writes results/mechanism.json and results/progress.json.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grokking_lab.analysis import (error_offsets, eval_with_embedding, mechanism_report,  # noqa: E402
                                   offset_signature, project_embedding)
from grokking_lab.data import make_split  # noqa: E402
from grokking_lab.fourier import frequency_energy, participation_ratio  # noqa: E402
from grokking_lab.model import ModelConfig, OneLayerTransformer  # noqa: E402
from grokking_lab.train import evaluate  # noqa: E402


def load(path, p, d_model):
    m = OneLayerTransformer(ModelConfig(p=p, d_model=d_model))
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((run / "result.json").read_text())
    cfg = res["config"]
    p = cfg["p"]
    split = make_split(p, cfg["frac_train"], cfg["seed"], cfg["op"])
    final = load(run / "model.pt", p, cfg["d_model"])
    mech = mechanism_report(final, split)
    keys = mech["key_frequencies"]
    print("key frequencies", keys, "test acc keep-only", mech["test_keep_only_keys"], "remove", mech["test_remove_keys"])

    # progress over training, measured on every checkpoint with the FINAL model's key frequencies
    mirror = split.train_mask[split.x_test[:, 1], split.x_test[:, 0]]
    rows = []
    for ck in sorted((run / "checkpoints").glob("step*.pt")):
        step = int(ck.stem[4:])
        m = load(ck, p, cfg["d_model"])
        trl, tra, _ = evaluate(m, split.x_train, split.y_train)
        tel, tea, corr = evaluate(m, split.x_test, split.y_test)
        keep_te = eval_with_embedding(m, project_embedding(m, p, keys, keep=True), split.x_test, split.y_test)
        rem_tr = eval_with_embedding(m, project_embedding(m, p, keys, keep=False), split.x_train, split.y_train)
        e = frequency_energy(m.W_E[:p])
        err = error_offsets(m, split)
        rows.append({
            "step": step, "train_loss": trl, "train_acc": tra, "test_loss": tel, "test_acc": tea,
            "keep_only_keys_test_loss": keep_te["loss"], "keep_only_keys_test_acc": keep_te["acc"],
            "remove_keys_train_loss": rem_tr["loss"], "remove_keys_train_acc": rem_tr["acc"],
            "key_energy_fraction": float(e[[k - 1 for k in keys]].sum() / e.sum()),
            "emb_participation_ratio": participation_ratio(e),
            "test_acc_mirror_in": float(corr[mirror].float().mean()),
            "test_acc_mirror_out": float(corr[~mirror].float().mean()),
            "n_wrong": err["n_wrong"],
            "error_offset_signature": offset_signature(err["offset_counts"], p, keys),
            "offset_counts": err["offset_counts"],
        })
    # the checkpoint where test accuracy is closest to 50%: what do its wrong answers look like?
    mid = min(rows, key=lambda r: abs(r["test_acc"] - 0.5))
    counts = mid["offset_counts"]
    top = sorted(range(p), key=lambda d: -counts[d])[:6]
    mech["error_analysis_mid_checkpoint"] = {
        "step": mid["step"], "test_acc": mid["test_acc"], "n_wrong": mid["n_wrong"],
        "top_offsets": [{"offset": d, "count": counts[d]} for d in top],
        "offset_signature": mid["error_offset_signature"],
        "offset_signature_if_offsets_uniform": offset_signature([1] * p, p, keys),
    }
    mech["main_run"] = {k: res[k] for k in ["memorize_step", "grok_step", "n_train", "n_test", "n_mirror_in_test", "seconds"]}
    mech["main_run"]["config"] = cfg
    (out / "mechanism.json").write_text(json.dumps(mech, indent=1))
    (out / "progress.json").write_text(json.dumps(rows))
    print(json.dumps(mech["error_analysis_mid_checkpoint"], indent=1))


if __name__ == "__main__":
    main()
