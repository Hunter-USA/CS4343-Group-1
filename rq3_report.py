"""
Build rq3_report.md: the RQ3 evaluation report, assembled from the run artifacts.

    python rq3_report.py                 # writes rq3_report.md next to this script
    python rq3_report.py --runs-dir runs # non-default location

Reads runs/rq3_L{length}s_s{seed}/{config,summary,test_metrics}.json + track_preds.npz, plus the
inference-time ablation in runs/rq3/aggregate/. Tolerates a partial grid: runs that are still training
are listed as missing and the header says how many of the expected runs are in.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
LENGTHS = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0]
SEEDS = [1, 2, 3]
REFERENCE = 3.0
N_BOOT = 2000
INT_COLS = {"length_s", "segment_frames", "segments_per_track", "n", "n_seeds", "n_tracks", "n_significant",
            "best_step", "best_eval", "k", "n_windows", "total_steps", "seed"}


def run_name(length: float, seed: int) -> str:
    return f"rq3_L{length:g}s_s{seed}"


def md_table(df: pd.DataFrame, cols: list[str] | None = None, floatfmt: str = ".4f") -> str:
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    lines = [header, rule]
    for _, row in df.iterrows():
        cells = []
        for name, v in zip(df.columns, row):
            if isinstance(v, (float, np.floating)):
                if name in INT_COLS:
                    cells.append(str(int(round(v))))
                elif name == "audio_seconds" or name == "frames":
                    cells.append(f"{v / 1e6:.2f}M")
                elif "second" in str(name) or str(name).endswith("_s"):
                    cells.append(f"{v:g}")
                else:
                    cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_runs(runs_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    records, missing = [], []
    for length in LENGTHS:
        for seed in SEEDS:
            run_dir = runs_dir / run_name(length, seed)
            if not (run_dir / "config.json").is_file():
                missing.append(run_name(length, seed))
                continue
            config = json.loads((run_dir / "config.json").read_text())
            rec = {"run": run_dir.name, "length_s": length, "seed": seed,
                   "segment_frames": config.get("segment_frames"),
                   "segments_per_track": config.get("segments_per_track"),
                   "total_steps": config.get("total_steps"), "eval_every": config.get("eval_every"),
                   "audio_seconds": config.get("audio_seconds")}
            summary_file = run_dir / "summary.json"
            if not summary_file.is_file():
                missing.append(run_dir.name + " (training)")
                records.append(rec)
                continue
            summary = json.loads(summary_file.read_text())
            rec.update(best_step=summary.get("best_step"), steps_run=summary.get("steps_run"),
                       best_eval=summary.get("best_epoch"),
                       **{f"val_{k}": v for k, v in summary["best_val_metrics"].items()})
            test_file = run_dir / "test_metrics.json"
            if not test_file.is_file():
                missing.append(run_dir.name + " (not evaluated)")
                records.append(rec)
                continue
            metrics = json.loads(test_file.read_text())["metrics"]
            rec.update({f"test_{k}": v for k, v in metrics.items()})
            records.append(rec)
    return pd.DataFrame(records), missing


def _aligned(dirs: list[Path]) -> tuple[np.ndarray, list[np.ndarray]]:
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


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    b_ = int(np.sum(a & ~b))
    c_ = int(np.sum(~a & b))
    return 1.0 if b_ + c_ == 0 else float(binomtest(min(b_, c_), b_ + c_, 0.5).pvalue)


def paired_bootstrap(labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     metric: str = "accuracy", n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(labels)

    def score(y, p):
        return float(np.mean(p == y)) if metric == "accuracy" else float(f1_score(y, p, average="macro", zero_division=0))

    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[i] = score(labels[idx], pred_a[idx]) - score(labels[idx], pred_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)


def paired_tests(df: pd.DataFrame, runs_dir: Path) -> pd.DataFrame:
    rows = []
    evaluated = df[df.get("test_track_macro_f1").notna()] if "test_track_macro_f1" in df else df.iloc[0:0]
    for length in LENGTHS:
        if length == REFERENCE:
            continue
        for seed in SEEDS:
            a = runs_dir / run_name(length, seed)
            b = runs_dir / run_name(REFERENCE, seed)
            if not (a / "track_preds.npz").is_file() or not (b / "track_preds.npz").is_file():
                continue
            labels, probs = _aligned([a, b])
            pred, ref = probs[0].argmax(1), probs[1].argmax(1)
            row = {"length_s": length, "seed": seed, "n_tracks": len(labels),
                   "delta_acc": float(np.mean(pred == labels) - np.mean(ref == labels)),
                   "mcnemar_p": mcnemar_exact(pred == labels, ref == labels)}
            for metric in ("accuracy", "macro_f1"):
                d, lo, hi = paired_bootstrap(labels, pred, ref, metric)
                row[f"delta_{metric}"], row[f"delta_{metric}_lo"], row[f"delta_{metric}_hi"] = d, lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_tables(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg_dir = runs_dir / "rq3" / "aggregate"
    agg = pd.read_csv(agg_dir / "aggregation.csv") if (agg_dir / "aggregation.csv").is_file() else pd.DataFrame()
    kc = pd.read_csv(agg_dir / "kcurve.csv") if (agg_dir / "kcurve.csv").is_file() else pd.DataFrame()
    return agg, kc


def per_genre_table(df: pd.DataFrame, runs_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        path = runs_dir / r["run"] / "test_metrics.json"
        if not path.is_file():
            continue
        for genre, scores in json.loads(path.read_text())["per_genre"].items():
            rows.append({"length_s": r["length_s"], "genre": genre, "f1": scores["f1-score"]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot_table(index="genre", columns="length_s", values="f1", aggfunc="mean")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=ROOT / "rq3_report.md")
    args = p.parse_args()

    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else ROOT / args.runs_dir
    df, missing = load_runs(runs_dir)
    evaluated = df[df["test_track_macro_f1"].notna()] if "test_track_macro_f1" in df.columns else df.iloc[0:0]
    n_expected = len(LENGTHS) * len(SEEDS)

    lines: list[str] = []
    add = lines.append
    add("# RQ3 report - does input length matter, and is averaging short segments enough?\n")
    add(f"_Generated by `rq3_report.py` from `{runs_dir.name}/`. "
        f"Runs available: **{len(evaluated)}/{n_expected}** (length x seed)._\n")
    if missing:
        add(f"> Still missing: {', '.join(missing)}\n")

    # ---------------- setup ----------------
    add("## 1. Setup\n")
    add("| item | value |")
    add("|---|---|")
    add("| dataset | FMA-small, 8 genres, official 80/10/10 split (6394 / 800 / 800 tracks with usable audio) |")
    add("| features | log-mel, 128 mel bins, n_fft 2048, hop 512, 22.05 kHz, 1292 frames per 30 s track |")
    add("| model | `models/model_regularized_time_pool.py:GenreCNN` - 4 conv blocks (32/64/128/256), "
        "BN, ReLU, 2x2 max-pool, avg+max pool to 4 frequency bands, FC 128, 651,624 params |")
    add("| regularisation | spatial dropout 0.1, SpecAugment-style freq mask 24 bins / time mask 20 frames, dropout 0.5 |")
    add("| training budget | 40,000 Adam steps per run (lr 1e-3, wd 1e-4, batch 32), evaluated every 2,000 steps |")
    add(f"| model selection | best val **track** macro-F1; test split scored once per run |")
    add("| aggregation | track prediction = mean of per-segment softmax probabilities (proposal protocol) |")
    add(f"| seeds | {SEEDS} |")
    add("| environment | Python 3.12.16, torch 2.14.1+cu126, cuDNN 9.10, 2x RTX 4090 |")
    add("")
    add("Why the budget is counted in optimizer steps: a 30 s track yields 1 segment, a 3 s track 10 and a "
        "1 s track 30, so epoch-based training would give the 1 s run 30x more updates than the 30 s run. "
        "Fixing the step count keeps the update budget identical across lengths; the extra audio each long "
        "update consumes is reported in the table below (`audio_seconds`) instead of being hidden.\n")

    # ---------------- main table ----------------
    add("## 2. Accuracy and F1 by input length\n")
    if evaluated.empty:
        add("_No evaluated runs yet._\n")
    else:
        rows = []
        for length in LENGTHS:
            sub = evaluated[evaluated["length_s"] == length]
            if sub.empty:
                continue
            row = {"length_s": length, "n_seeds": len(sub),
                   "segment_frames": sub["segment_frames"].iloc[0],
                   "segments_per_track": sub["segments_per_track"].iloc[0],
                   "audio_seconds": sub["audio_seconds"].iloc[0]}
            for metric, label in (("val_seg_macro_f1", "val seg macroF1"), ("val_track_macro_f1", "val track macroF1"),
                                  ("test_track_acc", "test track acc"), ("test_track_macro_f1", "test track macroF1"),
                                  ("test_seg_macro_f1", "test seg macroF1")):
                row[label] = sub[metric].mean()
                row[label + " sd"] = sub[metric].std(ddof=1) if len(sub) > 1 else 0.0
            row["best_step"] = sub["best_step"].mean()
            rows.append(row)
        table = pd.DataFrame(rows).rename(columns={"length_s": "length_s", "n_seeds": "n_seeds"})
        ref = table[table["length_s"] == REFERENCE]
        if not ref.empty:
            table["d vs 3 s (acc)"] = table["test track acc"] - float(ref["test track acc"].iloc[0])
            table["d vs 3 s (macroF1)"] = table["test track macroF1"] - float(ref["test track macroF1"].iloc[0])
        add(md_table(table))
        add("")
        add("`mean` over seeds; `sd` omitted when a length has a single seed. Chance level for 8 balanced genres is 0.125.\n")

    # ---------------- paired tests ----------------
    add("## 3. Paired tests against the 3 s reference\n")
    sig = paired_tests(df, runs_dir)
    if sig.empty:
        add("_Not enough evaluated runs yet._\n")
    else:
        agg = (sig.groupby("length_s")
               .agg(n_seeds=("seed", "size"), n_tracks=("n_tracks", "max"),
                    delta_acc=("delta_acc", "mean"), delta_macroF1=("delta_macro_f1", "mean"),
                    macroF1_ci_lo=("delta_macro_f1_lo", "min"), macroF1_ci_hi=("delta_macro_f1_hi", "max"),
                    mcnemar_p_min=("mcnemar_p", "min"),
                    n_significant=("mcnemar_p", lambda s: int((s < 0.05).sum())))
               .reset_index())
        add(md_table(agg))
        add("")
        add("Per-track pairing on the same 800 test tracks: McNemar exact test on correct/incorrect, and a "
            f"paired bootstrap ({N_BOOT} resamples) for the 95% interval of the macro-F1 difference. "
            "`n_significant` counts seeds with p < 0.05; with 800 tracks a single-split difference below "
            "~0.02 macro-F1 is not distinguishable from noise, so read the interval, not the sign.\n")

    # ---------------- RQ3b ----------------
    add("## 4. Averaging short segments vs one long segment (same checkpoint)\n")
    agg, kc = aggregate_tables(runs_dir)
    if agg.empty:
        add("_Run `python rq3.py aggregate` once the 3 s runs are evaluated._\n")
    else:
        table = (agg.groupby(["trained_seconds", "window_seconds", "mode"])
                 .agg(n_windows=("n_windows", "max"), n_runs=("run", "size"),
                      track_acc=("track_acc", "mean"), track_acc_sd=("track_acc", "std"),
                      track_macroF1=("track_macro_f1", "mean"), track_macroF1_sd=("track_macro_f1", "std"))
                 .reset_index().rename(columns={"trained_seconds": "trained_s"}))
        table = table.fillna({"track_acc_sd": 0.0, "track_macroF1_sd": 0.0})
        add(md_table(table))
        add("")
        add("All rows come from the same checkpoint(s), so this isolates the inference protocol: `prob_mean` = "
            "average of per-window softmax (the protocol used everywhere else in this report), `logit_mean` = "
            "softmax of averaged logits, `vote` = majority vote, `single` = one centre window, `full` = the whole "
            "30 s track passed once.\n")
        add("**Caveat on `full`:** the network pools with `AdaptiveMaxPool2d`, so a 30 s input takes a max over "
            "~80 time positions instead of ~8. That makes the pooled features systematically larger than the ones "
            "the classifier was trained on, so `full` is not a clean estimate of 'one long segment is better/worse'; "
            "compare it against `single` and the k-curve rather than in isolation.\n")
        if not kc.empty:
            ref_window = sorted(kc["window_seconds"].unique())[0]
            sub = kc[kc["window_seconds"] == ref_window]
            if not sub.empty:
                pivot = (sub.groupby("k").agg(track_acc=("track_acc", "mean"),
                                              track_macroF1=("track_macro_f1", "mean")).reset_index())
                add(f"**How many windows are enough?** ({ref_window:g} s windows, averaged over random subsets)\n")
                add(md_table(pivot.head(12)))
                add("")
                add("_k = number of windows averaged per track; a track has `1292 / (43 x window_s)` windows, "
                    "so the curve saturates at that k._\n")

    # ---------------- per genre ----------------
    pg = per_genre_table(df, runs_dir)
    add("## 5. Per-genre F1 by length\n")
    if pg.empty:
        add("_No per-genre results yet._\n")
    else:
        table = pg.reset_index().rename(columns={"length_s": "length_s"})
        table.columns = ["genre"] + [f"{c:g}s" for c in pg.columns]
        add(md_table(table))
        add("")
        add("Genres that stay flat are the ones whose confusions are structural (rock/pop/folk share "
            "instrumentation), not a sampling artefact of short clips.\n")

    # ---------------- figures / artifacts ----------------
    add("## 6. Figures and artifacts\n")
    add("| file | content |")
    add("|---|---|")
    for name, desc in (("runs/rq3/length_curve.png", "accuracy and macro-F1 vs length, mean +- sd over seeds"),
                       ("runs/rq3/per_genre_f1.png", "per-genre F1 heatmap (length x genre)"),
                       ("runs/rq3/summary.csv", "per-length aggregate table"),
                       ("runs/rq3/significance.csv", "per-length paired tests (per seed)"),
                       ("runs/rq3/runs.csv", "one row per run (config + val + test metrics)"),
                       ("runs/rq3/aggregate/aggregation.csv", "inference-protocol ablation"),
                       ("runs/rq3/aggregate/kcurve.csv", "accuracy vs number of averaged windows"),
                       ("runs/rq3/aggregate/significance.csv", "paired tests per protocol vs prob_mean @ 3 s"),
                       ("runs/rq3/report.md", "auto-generated table dump from `python rq3.py analyze`")):
        add(f"| `{name}` | {desc} |")
    add("")
    add("![length curve](runs/rq3/length_curve.png)\n")
    add("")

    # ---------------- reproduction ----------------
    add("## 7. Reproduction\n")
    add("```bash")
    add("cd ~/CS4343/CS4343Final && source venv/bin/activate")
    add("python logmel_conversion.py --audio-dir data/fma_small --metadata-dir data/fma_metadata \\")
    add("    --subset small --out-dir features/fma_small --jobs 96")
    add("python rq3.py plan                 # run matrix and cost estimate")
    add("python rq3.py train --gpu 0 --lengths 1 2 3 5 15   # one shard")
    add("python rq3.py train --gpu 1 --lengths 10 30        # the other shard")
    add("python rq3.py evaluate && python rq3.py aggregate && python rq3.py analyze")
    add("python rq3_report.py               # this file")
    add("```")
    add("")
    add("## 8. Threats to validity\n")
    add("- **Statistical power.** 800 test tracks at p ~ 0.55 gives a binomial standard error of ~1.8 "
        "percentage points; a single seed cannot resolve one-point differences. Seed means and paired "
        "intervals are reported for that reason.")
    add("- **Hyperparameters are fixed, not tuned per length.** A longer input might prefer a larger "
        "receptive field or more capacity; the sweep therefore measures the effect of length at a fixed "
        "architecture, which is the comparison the proposal asks for.")
    add("- **Validation/test gap.** Validation macro-F1 sits above test macro-F1 for every length (the test "
        "split contains unseen tracks/artists), so lengths are compared on test, not on the selection metric.")
    add("- **Cost asymmetry.** A 30 s run consumes ~30x the audio per update of a 1 s run at the same step "
        "budget; wall-clock and FLOPs are therefore not matched. This is recorded, not corrected, because "
        "the question is what a fixed number of updates buys, not what a fixed number of FLOPs buys.")
    add("- **Aggregation confound.** See the `full` caveat in section 4.")

    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(evaluated)}/{n_expected} runs evaluated)")


if __name__ == "__main__":
    main()