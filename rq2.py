"""
RQ2: how sensitive is performance to spectrogram parameters (number of mel bins, hop length) and to
regularization (dropout, batch norm)?
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fma_dataset import load_feature_config

ROOT = Path(__file__).resolve().parent

MODEL = "models/model_regularized_time_pool.py:GenreCNN"
REF_N_MELS, REF_HOP = 128, 512
REF_FEATURES = Path("features/fma_small")
REF_FREQ_MASK, REF_TIME_MASK = 24, 20  
REF_SPATIAL_DROPOUT = 0.1
REF_DROPOUT = 0.5
SEEDS = [1, 2, 3]


@dataclass(frozen=True)
class Config:
    name: str
    group: str                  # "ref", "spec" or "reg"
    n_mels: int = REF_N_MELS
    hop_length: int = REF_HOP
    dropout: float = REF_DROPOUT
    batchnorm: bool = True

    @property
    def features_dir(self) -> Path:
        if (self.n_mels, self.hop_length) == (REF_N_MELS, REF_HOP):
            return REF_FEATURES
        return Path(f"features/fma_small_m{self.n_mels}_h{self.hop_length}")

    @property
    def model_kwargs(self) -> dict:
        return {"spatial_dropout": REF_SPATIAL_DROPOUT,
                "freq_mask": round(REF_FREQ_MASK * self.n_mels / REF_N_MELS),
                "time_mask": round(REF_TIME_MASK * REF_HOP / self.hop_length)}

    def run_name(self, seed: int) -> str:
        return f"rq2_{self.name}_s{seed}"

CONFIGS = [
    Config("ref", "ref"),
    Config("mels32", "spec", n_mels=32),
    Config("mels64", "spec", n_mels=64),
    Config("mels256", "spec", n_mels=256),
    Config("hop256", "spec", hop_length=256),
    Config("hop1024", "spec", hop_length=1024),
    Config("drop0", "reg", dropout=0.0),
    Config("drop0.25", "reg", dropout=0.25),
    Config("drop0.75", "reg", dropout=0.75),
    Config("nobn", "reg", batchnorm=False),
    Config("nobn_drop0", "reg", dropout=0.0, batchnorm=False),
]

SUMMARY_METRICS = ["test_track_macro_f1", "test_seg_macro_f1", "test_track_acc", "val_track_macro_f1",
                   "gap_track_macro_f1", "best_epoch", "epochs_run", "sec_per_epoch"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "train", "evaluate", "analyze", "all"])
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--audio-dir", type=Path, default=Path("data/fma_small"))
    p.add_argument("--metadata-dir", type=Path, default=Path("data/fma_metadata"))
    p.add_argument("--jobs", type=int, default=-1, help="parallel feature-extraction workers")
    return p.parse_args()


def features_ready(features_dir: Path) -> bool:
    return (features_dir / "manifest.csv").is_file() and (features_dir / "mel_stats.npz").is_file()

def check_features(cfg: Config) -> None:
    if not features_ready(cfg.features_dir):
        raise SystemExit(f"{cfg.name}: features not found in {cfg.features_dir}")
    fc = load_feature_config(cfg.features_dir)
    if (fc["n_mels"], fc["hop_length"]) != (cfg.n_mels, cfg.hop_length):
        raise SystemExit(f"{cfg.name}: {cfg.features_dir} holds {fc['n_mels']} mels and hop {fc['hop_length']}, "
                         f"expected {cfg.n_mels} and {cfg.hop_length}")

def cmd_extract(args: argparse.Namespace) -> None:
    for n_mels, hop in sorted({(c.n_mels, c.hop_length) for c in CONFIGS}):
        out = Config("_", "_", n_mels=n_mels, hop_length=hop).features_dir
        if out == REF_FEATURES:
            if not features_ready(out):
                raise SystemExit(f"Reference features missing in {out}; build them with `python logmel_conversion.py`")
            continue
        if features_ready(out) and (out / "feature_config.json").is_file():
            continue
        cmd = [sys.executable, "logmel_conversion.py", "--audio-dir", str(args.audio_dir),
               "--metadata-dir", str(args.metadata_dir), "--subset", "small", "--out-dir", str(out),
               "--n-mels", str(n_mels), "--hop-length", str(hop), "--jobs", str(args.jobs)]
        subprocess.run(cmd, check=True)

def train_command(cfg: Config, seed: int, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "train.py", "--run-name", cfg.run_name(seed), "--seed", str(seed),
           "--runs-dir", str(args.runs_dir), "--features-dir", str(cfg.features_dir), "--model", MODEL,
           "--model-kwargs", json.dumps(cfg.model_kwargs), "--dropout", f"{cfg.dropout:g}",
           "--num-workers", str(args.num_workers)]
    if not cfg.batchnorm:
        cmd.append("--no-batchnorm")
    return cmd


def cmd_train(args: argparse.Namespace) -> None:
    todo = [(cfg, seed) for seed in SEEDS for cfg in CONFIGS
            if not (args.runs_dir / cfg.run_name(seed) / "summary.json").is_file()]
    for cfg in dict.fromkeys(c for c, _ in todo):
        check_features(cfg)
    for cfg, seed in todo:
        subprocess.run(train_command(cfg, seed, args), check=True)

def test_metrics_current(run_dir: Path) -> bool:
    """True if test_metrics.json exists and was written after the checkpoint it scores."""
    test, ckpt = run_dir / "test_metrics.json", run_dir / "best.pt"
    return test.is_file() and test.stat().st_mtime >= ckpt.stat().st_mtime

def cmd_evaluate(args: argparse.Namespace) -> None:
    from evaluate import evaluate_run
    from train import pick_device

    device = pick_device()
    for cfg in CONFIGS:
        loaders = {}
        for seed in SEEDS:
            name = cfg.run_name(seed)
            if test_metrics_current(args.runs_dir / name):
                continue
            evaluate_run(name, args.runs_dir / name, "test", device, loaders, cfg.features_dir,
                         num_workers=args.num_workers, group=cfg.name)


def load_records(args: argparse.Namespace) -> pd.DataFrame:
    records = []
    for cfg in CONFIGS:
        for seed in SEEDS:
            run_dir = args.runs_dir / cfg.run_name(seed)
            summary = json.loads((run_dir / "summary.json").read_text())
            hist = pd.read_csv(run_dir / "history.csv")
            at_best = hist.loc[hist["epoch"] == summary["best_epoch"]].iloc[0]
            best_val = summary["best_val_metrics"]
            rec = {"config": cfg.name, "group": cfg.group, "seed": seed, "n_mels": cfg.n_mels,
                   "hop_length": cfg.hop_length, "dropout": cfg.dropout, "batchnorm": cfg.batchnorm,
                   "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                   "sec_per_epoch": float(hist["seconds"].median()),
                   **{f"val_{k}": v for k, v in best_val.items()},
                   "train_track_macro_f1": at_best["train_track_macro_f1"],
                   "gap_track_macro_f1": at_best["train_track_macro_f1"] - at_best["val_track_macro_f1"],
                   "gap_loss": at_best["val_loss"] - at_best["train_loss"]}
            if not test_metrics_current(run_dir):
                raise SystemExit(f"{run_dir.name}: test metrics missing or older than best.pt; "
                                 f"run `python rq2.py evaluate` first")
            test = json.loads((run_dir / "test_metrics.json").read_text())["metrics"]
            rec.update({f"test_{k}": v for k, v in test.items()})
            records.append(rec)
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df["config"] == "ref"].set_index("seed")
    rows = []
    for cfg in CONFIGS:
        sub = df[df["config"] == cfg.name]
        row = {"config": cfg.name, "group": cfg.group, "n_mels": cfg.n_mels, "hop_length": cfg.hop_length,
               "dropout": cfg.dropout, "batchnorm": cfg.batchnorm, "n_seeds": len(sub),
               "freq_mask": cfg.model_kwargs["freq_mask"], "time_mask": cfg.model_kwargs["time_mask"]}
        for m in SUMMARY_METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = sub[m].mean(), sub[m].std(ddof=1)
        for m in ("test_track_macro_f1", "test_seg_macro_f1"):
            diff = sub.set_index("seed")[m] - ref[m]
            row[f"delta_{m}_mean"], row[f"delta_{m}_std"] = diff.mean(), diff.std(ddof=1)
            row[f"delta_{m}_n"] = len(diff)
        rows.append(row)
    return pd.DataFrame(rows)


def cmd_analyze(args: argparse.Namespace) -> None:
    out = args.runs_dir / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    df = load_records(args)
    df.to_csv(out / "runs.csv", index=False)
    summarize(df).to_csv(out / "summary.csv", index=False)


def main() -> None:
    os.chdir(ROOT) 
    args = parse_args()
    steps = {"extract": cmd_extract, "train": cmd_train, "evaluate": cmd_evaluate, "analyze": cmd_analyze}
    for name in (list(steps) if args.command == "all" else [args.command]):
        steps[name](args)


if __name__ == "__main__":
    main()
