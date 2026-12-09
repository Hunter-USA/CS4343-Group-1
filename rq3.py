"""
RQ3: how does the input length of a clip affect accuracy and F1, and does averaging several short
segments of a track beat classifying one long segment?

The grid holds everything except the input length fixed: same model, same regularisation, same seeds,
and -- because segment length changes how many segments a track yields (30 at 1 s, 1 at 30 s) -- the
same number of optimizer steps (see rq3_train.py).

    python rq3.py plan        # run matrix, segment counts, cost estimate; no GPU work
    python rq3.py train       # lengths x seeds, step-budgeted (calls rq3_train.py)
    python rq3.py evaluate    # {split}_metrics.json + track_preds.npz per run
    python rq3.py aggregate   # inference-time aggregation ablation (calls rq3_aggregate.py)
    python rq3.py analyze     # runs/rq3/{runs,summary,significance}.csv + figures + report.md
    python rq3.py all

Shrink the grid while iterating:

    python rq3.py train --lengths 1 3 --seeds 1 --total-steps 2000 --eval-every 500

The aggregate step needs a checkpoint, not a retrain: it re-scores the 3 s runs with 1/3/5/10 s windows
and with the whole 30 s track, which is the "averaging short segments vs one long segment" half of RQ3.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fma_dataset import HOP_LENGTH, SR

ROOT = Path(__file__).resolve().parent

MODEL = "models/model_regularized_time_pool.py:GenreCNN"
MODEL_KWARGS = {"spatial_dropout": 0.1, "freq_mask": 24, "time_mask": 20}
DROPOUT = 0.5
BATCH_SIZE = 32

LENGTHS = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0]
SEEDS = [1, 2, 3]
REFERENCE = 3.0
TOTAL_STEPS = 40000
EVAL_EVERY = 2000
# throughput observed on the 3 s reference runs (8.26M frames per 22.75 s epoch) -- used by `plan` only
FRAMES_PER_SEC = 3.6e5


@dataclass(frozen=True)
class Config:
    segment_seconds: float

    @property
    def segment_frames(self) -> int:
        return int(SR * self.segment_seconds) // HOP_LENGTH

    def run_name(self, seed: int) -> str:
        return f"rq3_L{self.segment_seconds:g}s_s{seed}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "train", "evaluate", "aggregate", "analyze", "all"])
    p.add_argument("--lengths", type=float, nargs="+", default=LENGTHS, help="segment lengths in seconds (RQ3 variable)")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--total-steps", type=int, default=TOTAL_STEPS, help="optimizer steps per run")
    p.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    p.add_argument("--budget", choices=["steps", "passes"], default="steps",
                   help="'steps' = same update count for every length (default); 'passes' = same number of "
                        "passes over each run's own dataset, which is what epoch-based train.py does")
    p.add_argument("--passes", type=float, default=30.0, help="--budget passes: passes over each track")
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--frames-per-sec", type=float, default=FRAMES_PER_SEC, help="throughput for the plan estimate")
    p.add_argument("--aggregate-runs", nargs="+", default=None,
                   help="runs for `aggregate` (default: the --split-length runs, i.e. rq3_L3s_s*)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--gpu", type=int, default=None,
                   help="physical GPU index to use (sets CUDA_VISIBLE_DEVICES for this process and its children)")
    return p.parse_args()


def configs(args: argparse.Namespace) -> list[Config]:
    return [Config(float(L)) for L in args.lengths]


def manifest_info(features_dir: Path) -> tuple[int, int]:
    """(training tracks, frames per track) of the feature set."""
    manifest = pd.read_csv(Path(features_dir) / "manifest.csv", index_col=0)
    train = manifest[manifest["ok"] & (manifest["split"] == "training") & manifest["genre_top"].notna()]
    n_frames = int(np.load(train["feature_path"].iloc[0], mmap_mode="r").shape[1])
    return len(train), n_frames


def steps_for(cfg: Config, args: argparse.Namespace, n_frames: int, n_tracks: int) -> int:
    if args.budget == "steps":
        return args.total_steps
    segments_per_track = n_frames // cfg.segment_frames
    return int(round(args.passes * segments_per_track * n_tracks))


def cmd_plan(args: argparse.Namespace) -> None:
    n_tracks, n_frames = manifest_info(args.features_dir)
    rows = []
    for cfg in configs(args):
        frames = cfg.segment_frames
        segments = n_frames // frames
        steps = steps_for(cfg, args, n_frames, n_tracks)
        train_frames = steps * args.batch_size * frames
        rows.append({"length_s": cfg.segment_seconds, "frames": frames, "segments_per_track": segments,
                     "train_segments": segments * n_tracks, "matching_a_pass": segments * n_tracks,
                     "steps": steps, "passes": round(steps / max(segments * n_tracks, 1), 2),
                     "frames_dropped": n_frames - segments * frames,
                     "Mframes": round(train_frames / 1e6, 1),
                     "est_minutes_per_run": round(train_frames / args.frames_per_sec / 60, 1),
                     "est_hours_grid": round(train_frames / args.frames_per_sec * len(args.seeds) / 3600, 1)})

    table = pd.DataFrame(rows)
    print(f"features: {n_tracks} training tracks, {n_frames} frames each ({n_frames * HOP_LENGTH / SR:.1f} s)")
    print(f"budget: {args.budget} ({args.total_steps:,} steps)" if args.budget == "steps"
          else f"budget: passes ({args.passes:g} passes)")
    print()
    print(table.to_string(index=False))
    print()
    print(f"total for the grid: {table['est_hours_grid'].sum():.1f} GPU-hours "
          f"({table['est_hours_grid'].sum() / 2:.1f} h on 2 GPUs)")
    wasteful = table[(table["frames_dropped"] > 0.05 * n_frames)]
    if not wasteful.empty:
        print("\nThese lengths drop more than 5% of every track (use a divisor-friendly length instead):")
        for _, r in wasteful.iterrows():
            print(f"  {r.length_s:g}s keeps {r.segments_per_track} segment(s) = "
                  f"{int(r.segments_per_track * r.frames)}/{n_frames} frames")


def train_command(cfg: Config, seed: int, steps: int, args: argparse.Namespace) -> list[str]:
    return [sys.executable, "rq3_train.py", "--run-name", cfg.run_name(seed), "--seed", str(seed),
            "--segment-seconds", f"{cfg.segment_seconds:g}", "--total-steps", str(steps),
            "--eval-every", str(args.eval_every), "--features-dir", str(args.features_dir),
            "--runs-dir", str(args.runs_dir), "--model", MODEL, "--model-kwargs", json.dumps(MODEL_KWARGS),
            "--dropout", f"{DROPOUT:g}", "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers)]


def cmd_train(args: argparse.Namespace) -> None:
    n_tracks, n_frames = manifest_info(args.features_dir)
    for cfg in configs(args):
        steps = steps_for(cfg, args, n_frames, n_tracks)
        for seed in args.seeds:
            run_dir = args.runs_dir / cfg.run_name(seed)
            if (run_dir / "summary.json").is_file():
                print(f"skip {run_dir.name} (already trained)")
                continue
            cmd = train_command(cfg, seed, steps, args)
            print(f"\n=== {cfg.run_name(seed)}: {cfg.segment_seconds:g}s, {steps:,} steps", flush=True)
            subprocess.run(cmd, check=True)


def group_tracks(probs: np.ndarray, labels: np.ndarray, tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average segment probabilities per track (the same aggregation as train.track_level, keeping track ids)."""
    uniq, inverse = np.unique(tracks, return_inverse=True)
    summed = np.zeros((len(uniq), probs.shape[1]), dtype=np.float64)
    np.add.at(summed, inverse, probs)
    counts = np.bincount(inverse).astype(np.float64)
    track_probs = (summed / counts[:, None]).astype(np.float32)
    track_labels = np.zeros(len(uniq), dtype=np.int64)
    track_labels[inverse] = labels
    return uniq.astype(np.int64), track_labels, track_probs


def cmd_evaluate(args: argparse.Namespace) -> None:
    from evaluate import load_run, predict
    from fma_dataset import make_dataloader
    from sklearn.metrics import classification_report
    from train import compute_metrics, pick_device

    device = pick_device()
    loaders: dict[int, tuple] = {}
    rows = []
    for cfg in configs(args):
        for seed in args.seeds:
            run_dir = args.runs_dir / cfg.run_name(seed)
            if not (run_dir / "summary.json").is_file():
                print(f"skip {run_dir.name} (not trained)")
                continue
            model, config, ckpt, _ = load_run(run_dir)
            frames = config["segment_frames"]
            if frames not in loaders:
                _, val_loader, test_loader, genres = make_dataloader(
                    args.features_dir, batch_size=64, num_workers=args.num_workers, segment_frames=frames)
                loaders[frames] = (test_loader if args.split == "test" else val_loader, genres)
            loader, genres = loaders[frames]

            loss, probs, labels, tracks = predict(model.to(device), loader, device)
            metrics = {k: float(v) for k, v in compute_metrics(loss, probs, labels, tracks).items()}
            track_ids, track_labels, track_probs = group_tracks(probs, labels, tracks)
            report = classification_report(track_labels, track_probs.argmax(1), labels=list(range(len(genres))),
                                           target_names=genres, output_dict=True, zero_division=0)
            per_genre = {g: {k: int(v) if k == "support" else float(v) for k, v in report[g].items()} for g in genres}

            result = {"run_name": cfg.run_name(seed), "group": f"L{cfg.segment_seconds:g}s", "model": config.get("model"),
                      "seed": seed, "best_epoch": ckpt.get("epoch"), "best_step": ckpt.get("step"),
                      "split": args.split, "segment_seconds": cfg.segment_seconds, "segment_frames": frames,
                      "features_dir": str(args.features_dir), "metrics": metrics, "per_genre": per_genre}
            (run_dir / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2))
            np.savez(run_dir / "track_preds.npz", tracks=track_ids, labels=track_labels,
                     probs=track_probs, genres=np.array(genres))

            rows.append({"group": f"L{cfg.segment_seconds:g}s", "run": cfg.run_name(seed), "seed": seed,
                         "best_epoch": ckpt.get("epoch"), "best_step": ckpt.get("step"),
                         **{f"{args.split}_{k}": v for k, v in metrics.items()}})
            print(f"{cfg.run_name(seed)}: acc {metrics['track_acc']:.4f} macro-F1 {metrics['track_macro_f1']:.4f}")

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(args.runs_dir / f"rq3_{args.split}_results.csv", index=False)
        print(f"\nSaved {len(rows)} runs to {args.runs_dir / f'rq3_{args.split}_results.csv'}")

def cmd_aggregate(args: argparse.Namespace) -> None:
    if args.aggregate_runs:
        runs = args.aggregate_runs
    else:
        runs = [c.run_name(s) for c in configs(args) if c.segment_seconds == REFERENCE for s in args.seeds
                if (args.runs_dir / c.run_name(s) / "summary.json").is_file()]
    if not runs:
        raise SystemExit(f"no {REFERENCE:g}s runs to aggregate; train them first or pass --aggregate-runs")
    cmd = [sys.executable, "rq3_aggregate.py", "--runs", *runs, "--runs-dir", str(args.runs_dir),
           "--features-dir", str(args.features_dir), "--split", args.split,
           "--out-dir", str(args.runs_dir / "rq3" / "aggregate"),
           "--ref-window", f"{REFERENCE:g}", "--n-boot", str(args.n_boot)]
    print("=== rq3_aggregate.py " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def _aligned(dirs: list[Path]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Track-level predictions of several runs, aligned on the same track ids."""
    loaded = []
    for run_dir in dirs:
        z = np.load(run_dir / "track_preds.npz")
        loaded.append((z["tracks"], z["labels"], z["probs"]))
    order = [int(t) for t in loaded[0][0]]
    label_of = {int(t): int(l) for t, l in zip(loaded[0][0], loaded[0][1])}
    labels = np.array([label_of[t] for t in order], dtype=np.int64)
    probs = []
    for tracks, _, p in loaded:
        pos = {int(t): i for i, t in enumerate(tracks)}
        probs.append(np.stack([p[pos[t]] for t in order]))
    return labels, probs

def load_records(args: argparse.Namespace) -> pd.DataFrame:
    records = []
    for cfg in configs(args):
        for seed in args.seeds:
            run_dir = args.runs_dir / cfg.run_name(seed)
            if not (run_dir / "summary.json").is_file():
                continue
            summary = json.loads((run_dir / "summary.json").read_text())
            config = json.loads((run_dir / "config.json").read_text())
            hist = pd.read_csv(run_dir / "history.csv")
            rec = {"run": cfg.run_name(seed), "length": cfg.segment_seconds, "seed": seed,
                   "segment_frames": cfg.segment_frames, "segments_per_track": config.get("segments_per_track"),
                   "eval_every": config.get("eval_every"), "total_steps": config.get("total_steps"),
                   "best_eval": summary.get("best_epoch"), "best_step": summary.get("best_step"),
                   "steps_run": summary.get("steps_run"),
                   "sec_per_eval": float(hist["seconds"].median()),
                   "sec_per_1k_steps": 1000 * float(hist["seconds"].median()) / max(config.get("eval_every", 1), 1),
                   "frames": config.get("total_frames"), "audio_seconds": config.get("audio_seconds"),
                   **{f"val_{k}": v for k, v in summary["best_val_metrics"].items()}}
            split_file = run_dir / f"{args.split}_metrics.json"
            if split_file.is_file():
                metrics = json.loads(split_file.read_text())["metrics"]
                rec.update({f"{args.split}_{k}": v for k, v in metrics.items()})
            records.append(rec)
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for cfg in configs(args):
        sub = df[df["length"] == cfg.segment_seconds]
        if sub.empty:
            continue
        row = {"length_s": cfg.segment_seconds, "segment_frames": cfg.segment_frames, "n_seeds": len(sub),
               "segments_per_track": sub["segments_per_track"].iloc[0],
               "total_steps": sub["total_steps"].iloc[0]}
        for metric in ("val_seg_macro_f1", "val_track_macro_f1", f"{args.split}_track_acc",
                       f"{args.split}_track_macro_f1", f"{args.split}_seg_macro_f1",
                       "best_step", "sec_per_eval", "audio_seconds"):
            if metric in sub:
                row[f"{metric}_mean"] = sub[metric].mean()
                row[f"{metric}_std"] = sub[metric].std(ddof=1) if len(sub) > 1 else 0.0
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("length_s")
    ref = out[out["length_s"] == REFERENCE]
    if not ref.empty:
        for metric in (f"{args.split}_track_acc", f"{args.split}_track_macro_f1"):
            out[f"delta_{metric}"] = out[f"{metric}_mean"] - float(ref[f"{metric}_mean"].iloc[0])
    return out


def significance(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Paired tests of each length against the reference length, matched on seed."""
    from rq3_aggregate import mcnemar_exact, paired_bootstrap

    rows = []
    for cfg in configs(args):
        if cfg.segment_seconds == REFERENCE:
            continue
        for seed in args.seeds:
            a = args.runs_dir / cfg.run_name(seed)
            b = args.runs_dir / Config(REFERENCE).run_name(seed)
            if not (a / "track_preds.npz").is_file() or not (b / "track_preds.npz").is_file():
                continue
            labels, probs = _aligned([a, b])
            pred, ref = probs[0].argmax(1), probs[1].argmax(1)
            row = {"length_s": cfg.segment_seconds, "seed": seed, "n_tracks": len(labels),
                   "ref_length_s": REFERENCE,
                   "delta_acc": float(np.mean(pred == labels) - np.mean(ref == labels)),
                   "mcnemar_p": mcnemar_exact(pred == labels, ref == labels)}
            for metric in ("accuracy", "macro_f1"):
                d, lo, hi = paired_bootstrap(labels, pred, ref, metric, args.n_boot)
                row[f"delta_{metric}"], row[f"delta_{metric}_lo"], row[f"delta_{metric}_hi"] = d, lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def plot_length_curve(summary: pd.DataFrame, df: pd.DataFrame, args: argparse.Namespace, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, label in zip(axes, (f"{args.split}_track_acc", f"{args.split}_track_macro_f1"),
                                 ("track accuracy", "track macro-F1")):
        mean, std = summary[f"{metric}_mean"], summary[f"{metric}_std"]
        ax.plot(summary["length_s"], mean, marker="o", color="#2370cd")
        ax.fill_between(summary["length_s"], mean - std, mean + std, color="#cce3fd", alpha=0.8)
        for _, r in df.iterrows():
            ax.scatter(r["length"], r[metric], s=14, color="#6aabf1", alpha=0.7)
        ax.axhline(1 / 8, ls="--", lw=1, color="#999", label="chance (1/8)")
        ax.set_xscale("log")
        ax.set_xticks(summary["length_s"], [f"{x:g}s" for x in summary["length_s"]])
        ax.set_xlabel("segment length")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"RQ3 length sweep ({args.split}; mean +- sd over {len(args.seeds)} seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_genre(df: pd.DataFrame, args: argparse.Namespace, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for cfg in configs(args):
        for seed in args.seeds:
            path = args.runs_dir / cfg.run_name(seed) / f"{args.split}_metrics.json"
            if not path.is_file():
                continue
            per_genre = json.loads(path.read_text())["per_genre"]
            for genre, scores in per_genre.items():
                rows.append({"length": cfg.segment_seconds, "genre": genre, "f1": scores["f1-score"]})
    if not rows:
        return
    table = pd.DataFrame(rows).pivot_table(index="genre", columns="length", values="f1", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(1.3 * len(table.columns) + 3, 0.5 * len(table.index) + 2))
    im = ax.imshow(table.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "#1f1f1f")
    ax.set_xticks(range(len(table.columns)), [f"{c:g}s" for c in table.columns])
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel("segment length")
    ax.set_title(f"Per-genre F1 on the {args.split} split")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


INT_COLS = {"length_s", "ref_length_s", "n", "n_seeds", "n_tracks", "n_windows", "n_subsets",
            "n_significant", "best_step", "best_eval", "k", "segment_frames", "segments_per_track"}


def md_table(df: pd.DataFrame, cols: list[str] | None = None, floatfmt: str = ".4f") -> str:
    """Markdown table without the tabulate dependency that pandas.to_markdown needs."""
    if cols:
        df = df[cols]
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    lines = [header, rule]
    for _, row in df.iterrows():
        cells = []
        for name, v in zip(df.columns, row):
            if isinstance(v, (float, np.floating)):
                if name in INT_COLS:
                    cells.append(str(int(round(v))))
                elif "seconds" in str(name) or str(name).endswith("_s"):
                    cells.append(f"{v:g}")
                else:
                    cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_analyze(args: argparse.Namespace) -> None:
    out_dir = args.runs_dir / "rq3"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_records(args)
    if df.empty:
        raise SystemExit("no completed rq3 runs; run `python rq3.py train` first")
    df.to_csv(out_dir / "runs.csv", index=False)
    summary = summarize(df, args)
    summary.to_csv(out_dir / "summary.csv", index=False)
    sig = significance(df, args)
    if not sig.empty:
        sig.to_csv(out_dir / "significance.csv", index=False)

    if f"{args.split}_track_acc_mean" in summary:
        plot_length_curve(summary, df, args, out_dir / "length_curve.png")
        plot_per_genre(df, args, out_dir / "per_genre_f1.png")
    else:
        print(f"skip figures: no {args.split}_metrics.json yet (run `python rq3.py evaluate`)")

    with open(out_dir / "report.md", "w") as f:
        f.write(f"# RQ3 report\n\n")
        f.write(f"- features: `{args.features_dir}`\n- split: `{args.split}`\n")
        f.write(f"- budget: {args.total_steps:,} optimizer steps per run, evaluated every {args.eval_every:,} steps\n")
        f.write(f"- seeds: {args.seeds}\n- model: `{MODEL}` {MODEL_KWARGS}\n\n## Per length\n\n")
        cols = ["length_s", "segments_per_track", "n_seeds", f"{args.split}_track_acc_mean",
                f"{args.split}_track_acc_std", f"{args.split}_track_macro_f1_mean",
                f"{args.split}_track_macro_f1_std", "val_track_macro_f1_mean", "best_step_mean", "sec_per_eval_mean"]
        f.write(md_table(summary, [c for c in cols if c in summary]) + "\n")
        if not sig.empty:
            f.write("\n## Paired tests vs the reference length (same test tracks, matched seed)\n\n")
            agg = sig.groupby("length_s").agg(
                n=("seed", "size"), delta_acc=("delta_acc", "mean"), delta_macro_f1=("delta_macro_f1", "mean"),
                delta_macro_f1_lo=("delta_macro_f1_lo", "min"), delta_macro_f1_hi=("delta_macro_f1_hi", "max"),
                mcnemar_p_min=("mcnemar_p", "min"), n_significant=("mcnemar_p", lambda s: int((s < 0.05).sum())))
            f.write(md_table(agg.reset_index()) + "\n")
            f.write("\n`n_significant` counts seeds where McNemar p < 0.05 against the "
                    f"{REFERENCE:g}s reference.\n")
        f.write("\n## Figures\n\n- `length_curve.png`\n- `per_genre_f1.png`\n- `aggregate/aggregation.csv`, "
                "`aggregate/kcurve.csv` (inference-time ablation, from `python rq3.py aggregate`)\n")

    print(f"Saved {out_dir}/runs.csv, summary.csv, significance.csv, length_curve.png, per_genre_f1.png, report.md")
    print()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    os.chdir(ROOT)
    args = parse_args()
    if args.gpu is not None:
        # set before any CUDA call (torch initialises lazily), and inherited by rq3_train.py / rq3_aggregate.py
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"using physical GPU {args.gpu} (CUDA_VISIBLE_DEVICES={args.gpu})")
    steps = {"plan": cmd_plan, "train": cmd_train, "evaluate": cmd_evaluate,
             "aggregate": cmd_aggregate, "analyze": cmd_analyze}
    for name in (["plan", "train", "evaluate", "aggregate", "analyze"] if args.command == "all" else [args.command]):
        steps[name](args)


if __name__ == "__main__":
    main()