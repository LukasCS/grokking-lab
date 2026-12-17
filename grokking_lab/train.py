"""Full-batch training with AdamW, logging train and test metrics and a Fourier progress measure."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Split, make_split
from .fourier import frequency_energy, participation_ratio
from .model import ModelConfig, OneHotMLP, OneLayerTransformer, param_norm


@dataclass
class RunConfig:
    p: int = 97
    op: str = "add"
    frac_train: float = 0.3
    weight_decay: float = 1.0
    lr: float = 1e-3
    steps: int = 15000
    seed: int = 0
    model: str = "transformer"  # or "mlp"
    d_model: int = 128
    log_every: int = 50
    stop_after_grok: int = 0  # if > 0, stop this many steps after test accuracy first reaches 99%
    checkpoint_every: int = 0  # if > 0, save the model state every N steps (for progress-measure analysis)
    device: str = "cpu"
    tags: dict = field(default_factory=dict)


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # float64 log-softmax keeps the loss accurate once it is tiny (float32 rounding causes loss spikes)
    return F.cross_entropy(logits.double(), y)


def build_model(cfg: RunConfig) -> torch.nn.Module:
    torch.manual_seed(cfg.seed)
    if cfg.model == "transformer":
        return OneLayerTransformer(ModelConfig(p=cfg.p, d_model=cfg.d_model))
    if cfg.model == "mlp":
        return OneHotMLP(cfg.p)
    raise ValueError(cfg.model)


@torch.no_grad()
def evaluate(model, x, y) -> tuple[float, float, torch.Tensor]:
    logits = model(x)
    correct = logits.argmax(-1) == y
    return float(loss_fn(logits, y)), float(correct.float().mean()), correct


def train(cfg: RunConfig, out_dir: Path | None = None, verbose: bool = False) -> dict:
    split: Split = make_split(cfg.p, cfg.frac_train, cfg.seed, cfg.op)
    dev = torch.device(cfg.device)
    xtr, ytr = split.x_train.to(dev), split.y_train.to(dev)
    xte, yte = split.x_test.to(dev), split.y_test.to(dev)
    # error analysis: is the mirror pair (b, a) of each test pair in the training set?
    mirror_in_train = split.train_mask[split.x_test[:, 1], split.x_test[:, 0]].to(dev)

    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))

    hist = {k: [] for k in ["step", "train_loss", "train_acc", "test_loss", "test_acc", "param_norm",
                            "emb_pr", "test_acc_mirror_in", "test_acc_mirror_out"]}
    grok_step = memorize_step = None
    t0 = time.time()
    ckpt_dir = None
    if out_dir is not None and cfg.checkpoint_every:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.steps + 1):
        if step % cfg.log_every == 0 or step == cfg.steps:
            model.eval()
            trl, tra, _ = evaluate(model, xtr, ytr)
            tel, tea, corr = evaluate(model, xte, yte)
            emb = model.W_E[: cfg.p] if cfg.model == "transformer" else model.emb_a
            hist["step"].append(step)
            hist["train_loss"].append(trl)
            hist["train_acc"].append(tra)
            hist["test_loss"].append(tel)
            hist["test_acc"].append(tea)
            hist["param_norm"].append(param_norm(model))
            hist["emb_pr"].append(participation_ratio(frequency_energy(emb)))
            hist["test_acc_mirror_in"].append(float(corr[mirror_in_train].float().mean()) if mirror_in_train.any() else float("nan"))
            hist["test_acc_mirror_out"].append(float(corr[~mirror_in_train].float().mean()) if (~mirror_in_train).any() else float("nan"))
            if memorize_step is None and tra >= 0.99:
                memorize_step = step
            if grok_step is None and tea >= 0.99:
                grok_step = step
            if verbose and step % (cfg.log_every * 20) == 0:
                print(f"step {step:6d} train {tra:.3f} test {tea:.3f} test_loss {tel:.3f} norm {hist['param_norm'][-1]:.1f} pr {hist['emb_pr'][-1]:.1f}")
            model.train()
        if ckpt_dir is not None and step % cfg.checkpoint_every == 0:
            torch.save(model.state_dict(), ckpt_dir / f"step{step:06d}.pt")
        if cfg.stop_after_grok and grok_step is not None and step >= grok_step + cfg.stop_after_grok:
            break
        if step == cfg.steps:
            break
        loss = loss_fn(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    result = {
        "config": asdict(cfg),
        "memorize_step": memorize_step,
        "grok_step": grok_step,
        "final": {k: hist[k][-1] for k in hist},
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "n_mirror_in_test": int(mirror_in_train.sum()),
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
        "history": hist,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(result))
        torch.save(model.state_dict(), out_dir / "model.pt")
    return result
