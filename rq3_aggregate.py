"""
RQ3b: for a fixed checkpoint, does averaging several short windows beat one long input?

This is the inference-time half of RQ3. The network pools over time with AdaptiveAvg/MaxPool2d, so a
checkpoint trained on 3 s segments can be applied to a window of any length -- including the whole
30 s track. That makes the comparison possible without retraining:

    prob_mean   average of the per-window softmax probabilities (what track_level does today)
    logit_mean  softmax of the average logits (averaging evidence instead of probabilities)
    vote        majority vote over the per-window argmax
    single      the centre window alone (one short segment, no averaging)
    full        the whole track as a single input, one forward pass

`full` is not free of confounds: AdaptiveMaxPool2d takes the max over n_time positions, which grows
from 8 positions at 3 s to 80 at 30 s, so the pooled features are systematically larger than the ones
the classifier was trained on. The `single` and k-curve rows give the crop-luck-free counterpart.

    python rq3_aggregate.py                                  # 3 s seeds, windows 1/3/5/10 + whole track
    python rq3_aggregate.py --runs rq3_L3s_s1 --window-seconds 3 --modes prob_mean single
    python rq3_aggregate.py --runs rq3_L30s_s1 --window-seconds 3   # cross-length inference (RQ3 H3)

Writes runs/rq3/aggregate/: aggregation.csv, significance.csv, kcurve.csv, per_genre.csv,
track_preds_<run>.npz (track ids, labels and one probability matrix per protocol, for paired tests).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, f1_score

from evaluate import load_run
from fma_dataset import HOP_LENGTH, SR
from train import pick_device

MODES = ["prob_mean", "logit_mean", "vote", "single"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=None, help="run directories under --runs-dir (default: every rq3_L3s_s*)")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--features-dir", type=Path, default=Path("features/fma_small"))
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--window-seconds", type=float, nargs="+", default=[1.0, 3.0, 5.0, 10.0],
                   help="window lengths to sweep at inference time (the checkpoint is not retrained)")
    p.add_argument("--stride-seconds", type=float, default=None, help="window stride (default: the window length)")
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--full-track", dest="full_track", action="store_true", default=True,
                   help="also score the whole track as one input")
    p.add_argument("--no-full-track", dest="full_track", action="store_false")
    p.add_argument("--k-curve", dest="k_curve", action="store_true", default=True,
                   help="how accuracy grows with the number of averaged windows (k = 1, 2, 3, ...)")
    p.add_argument("--no-k-curve", dest="k_curve", action="store_false")
    p.add_argument("--n-subsets", type=int, default=20, help="random window subsets per k")
    p.add_argument("--ref-window", type=float, default=3.0, help="reference protocol for the paired tests")
    p.add_argument("--ref-mode", default="prob_mean", choices=MODES)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-boot", type=int, default=2000, help="paired bootstrap resamples")
    p.add_argument("--out-dir", type=Path, default=Path("runs/rq3/aggregate"))
    p.add_argument("--track-limit", type=int, default=None, help="score only the first N tracks (debugging)")
    p.add_argument("--no-cache", dest="cache", action="store_false", help="re-read spectrograms instead of caching them")
    return p.parse_args()


def frames_for(seconds: float) -> int:
    """Window length in spectrogram frames, floor(SR * seconds / hop) like train.py."""
    return int(SR * seconds) // HOP_LENGTH


class TrackSpecs:
    """One split as whole-track log-mel spectrograms, normalised per mel bin like FMADataset."""

    def __init__(self, features_dir: Path, split: str, cache: bool = True) -> None:
        features_dir = Path(features_dir)
        manifest = pd.read_csv(features_dir / "manifest.csv", index_col=0)
        stats = np.load(features_dir / "mel_stats.npz")
        self.mean = stats["mean"].astype(np.float32)[:, None]
        self.std = stats["std"].astype(np.float32)[:, None]

        train = manifest.loc[manifest["ok"] & (manifest["split"] == "training"), "genre_top"].dropna()
        self.genres = sorted(train.unique())
        genre_to_index = {g: i for i, g in enumerate(self.genres)}

        df = manifest[manifest["ok"] & (manifest["split"] == split)]
        df = df[df["genre_top"].notna()]
        df = df[df["genre_top"].isin(genre_to_index)]
        self.paths = df["feature_path"].tolist()
        self.labels = np.array([genre_to_index[g] for g in df["genre_top"]], dtype=np.int64)
        self.tracks = df.index.to_numpy()
        self.n_frames = int(np.load(self.paths[0], mmap_mode="r").shape[1])
        self._cache: dict[int, np.ndarray] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.paths)

    def spectrogram(self, i: int) -> np.ndarray:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        x = np.load(self.paths[i], mmap_mode="r")
        x = (np.array(x, dtype=np.float32) - self.mean) / self.std
        if self._cache is not None:
            self._cache[i] = x
        return x


def window_starts(n_frames: int, window_frames: int, stride_frames: int) -> list[int]:
    """Start frames of the non-overlapping (stride >= window) windows; the tail shorter than a window is dropped."""
    window_frames = min(window_frames, n_frames)
    stride = max(1, min(stride_frames, window_frames))
    starts = list(range(0, n_frames - window_frames + 1, stride))
    return starts or [0]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@torch.no_grad()
def infer_windows(model, specs: TrackSpecs, window_frames: int, stride_frames: int,
                  batch_size: int, device: torch.device, limit: int | None = None) -> list[np.ndarray]:
    """Per-track window logits, each (n_windows, n_classes)."""
    model.eval()
    n_tracks = len(specs) if limit is None else min(limit, len(specs))
    per_track = []
    for i in range(n_tracks):
        spec = specs.spectrogram(i)
        starts = window_starts(spec.shape[1], window_frames, stride_frames)
        outs = []
        for j in range(0, len(starts), batch_size):
            chunk = starts[j:j + batch_size]
            batch = np.stack([spec[:, s:s + window_frames] for s in chunk])
            x = torch.from_numpy(batch).unsqueeze(1).to(device, non_blocking=True)
            outs.append(model(x).float().cpu())
        per_track.append(torch.cat(outs).numpy())
    return per_track


def aggregate(logits: np.ndarray, mode: str) -> np.ndarray:
    """Combine (n_windows, n_classes) logits into one probability vector per track."""
    probs = softmax(logits)
    if mode == "prob_mean":
        return probs.mean(axis=0)
    if mode == "logit_mean":
        return softmax(logits.mean(axis=0))
    if mode == "vote":
        counts = np.bincount(logits.argmax(axis=1), minlength=logits.shape[1]).astype(np.float64)
        # ties are broken by the mean probability so the result is deterministic
        return counts / counts.sum() + 1e-9 * probs.mean(axis=0)
    if mode == "single":
        return probs[len(probs) // 2]
    raise ValueError(f"unknown aggregation mode {mode}")


def track_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    return {"track_acc": float(accuracy_score(labels, pred)),
            "track_macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
            "track_micro_f1": float(f1_score(labels, pred, average="micro", zero_division=0))}


def _score(labels: np.ndarray, pred: np.ndarray, metric: str) -> float:
    if metric == "accuracy":
        return float(np.mean(pred == labels))
    return float(f1_score(labels, pred, average="macro", zero_division=0))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Exact McNemar test on two per-track correctness vectors."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def paired_bootstrap(labels: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                     metric: str = "accuracy", n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean delta (a - b) over tracks with a 95% percentile interval, resampling tracks."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[i] = _score(labels[idx], pred_a[idx], metric) - _score(labels[idx], pred_b[idx], metric)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)


def k_curve(labels: np.ndarray, per_track_logits: list[np.ndarray], ks: list[int],
            n_subsets: int, seed: int = 0) -> list[dict]:
    """Accuracy/macro-F1 when averaging a random subset of k windows per track."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        accs, f1s = [], []
        for _ in range(n_subsets):
            probs = np.empty((len(labels), per_track_logits[0].shape[1]), dtype=np.float64)
            for i, logits in enumerate(per_track_logits):
                n_w = logits.shape[0]
                idx = np.arange(n_w) if k >= n_w else rng.choice(n_w, k, replace=False)
                probs[i] = softmax(logits[idx].mean(axis=0))
            m = track_metrics(labels, probs)
            accs.append(m["track_acc"])
            f1s.append(m["track_macro_f1"])
        rows.append({"k": k, "n_subsets": n_subsets,
                     "track_acc": float(np.mean(accs)), "track_acc_std": float(np.std(accs)),
                     "track_macro_f1": float(np.mean(f1s)), "track_macro_f1_std": float(np.std(f1s))})
    return rows


def default_runs(runs_dir: Path) -> list[str]:
    """The 3 s RQ3 runs if they exist, otherwise any rq3_* run with a summary.json."""
    runs = sorted(p.name for p in Path(runs_dir).glob("rq3_L3s_s*") if (p / "summary.json").is_file())
    if runs:
        return runs
    return sorted(p.name for p in Path(runs_dir).glob("rq3_*") if (p / "summary.json").is_file())


def main() -> None:
    args = parse_args()
    device = pick_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = args.runs or default_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"no rq3 runs found under {args.runs_dir}; train them first (python rq3.py train)")

    specs = TrackSpecs(args.features_dir, args.split, cache=args.cache)
    limit = args.track_limit
    labels = specs.labels if limit is None else specs.labels[:limit]
    print(f"{args.split}: {len(labels)} tracks, {specs.n_frames} frames/track, {len(specs.genres)} genres")

    agg_rows, sig_rows, kc_rows, genre_rows, meta = [], [], [], [], {}
    for run in runs:
        model, config, _, _ = load_run(args.runs_dir / run)
        model = model.to(device)
        print(f"\n{run}: trained on {config.get('segment_seconds')}s "
              f"({config.get('segment_frames')} frames), best eval {config.get('eval_every')} step budget")

        probs_by_key: dict[tuple[float, str], np.ndarray] = {}
        for window_seconds in args.window_seconds:
            window_frames = frames_for(window_seconds)
            stride_frames = frames_for(args.stride_seconds) if args.stride_seconds else window_frames
            logits = infer_windows(model, specs, window_frames, stride_frames, args.batch_size, device, limit)
            n_windows = logits[0].shape[0]
            for mode in args.modes:
                probs = np.stack([aggregate(lg, mode) for lg in logits])
                probs_by_key[(window_seconds, mode)] = probs
                metrics = track_metrics(labels, probs)
                agg_rows.append({"run": run, "trained_seconds": config.get("segment_seconds"),
                                 "window_seconds": window_seconds, "stride_seconds": round(stride_frames * HOP_LENGTH / SR, 2),
                                 "mode": mode, "n_windows": n_windows, "n_tracks": len(labels), **metrics})
                print(f"  window {window_seconds:>5.1f}s ({n_windows:>2} per track) {mode:<10} "
                      f"acc {metrics['track_acc']:.4f} f1 {metrics['track_macro_f1']:.4f}")
            if args.k_curve:
                for row in k_curve(labels, logits, list(range(1, n_windows + 1)), args.n_subsets):
                    kc_rows.append({"run": run, "window_seconds": window_seconds, **row})

        if args.full_track:
            logits = infer_windows(model, specs, specs.n_frames, specs.n_frames, args.batch_size, device, limit)
            probs = np.stack([aggregate(lg, "prob_mean") for lg in logits])
            probs_by_key[(round(specs.n_frames * HOP_LENGTH / SR, 1), "full")] = probs
            metrics = track_metrics(labels, probs)
            agg_rows.append({"run": run, "trained_seconds": config.get("segment_seconds"),
                             "window_seconds": round(specs.n_frames * HOP_LENGTH / SR, 1),
                             "stride_seconds": round(specs.n_frames * HOP_LENGTH / SR, 1),
                             "mode": "full", "n_windows": 1, "n_tracks": len(labels), **metrics})
            print(f"  whole track ({specs.n_frames} frames) full       acc {metrics['track_acc']:.4f} "
                  f"f1 {metrics['track_macro_f1']:.4f}")

        # paired tests against the reference protocol (same checkpoint, same tracks)
        ref = probs_by_key.get((args.ref_window, args.ref_mode))
        if ref is not None:
            ref_pred = ref.argmax(axis=1)
            ref_correct = ref_pred == labels
            for (window_seconds, mode), probs in probs_by_key.items():
                if (window_seconds, mode) == (args.ref_window, args.ref_mode):
                    continue
                pred = probs.argmax(axis=1)
                row = {"run": run, "window_seconds": window_seconds, "mode": mode,
                       "ref_window": args.ref_window, "ref_mode": args.ref_mode,
                       "delta_acc": float(np.mean(pred == labels) - np.mean(ref_correct)),
                       "mcnemar_p": mcnemar_exact(pred == labels, ref_correct)}
                for metric in ("accuracy", "macro_f1"):
                    d, lo, hi = paired_bootstrap(labels, pred, ref_pred, metric, args.n_boot)
                    row[f"delta_{metric}"], row[f"delta_{metric}_lo"], row[f"delta_{metric}_hi"] = d, lo, hi
                sig_rows.append(row)
            report = classification_report(labels, ref_pred, labels=list(range(len(specs.genres))),
                                           target_names=specs.genres, output_dict=True, zero_division=0)
            for g in specs.genres:
                genre_rows.append({"run": run, "genre": g, "f1": float(report[g]["f1-score"]),
                                   "recall": float(report[g]["recall"]), "precision": float(report[g]["precision"])})

        np.savez(args.out_dir / f"track_preds_{run}.npz", tracks=specs.tracks[:len(labels)], labels=labels,
                 genres=np.array(specs.genres),
                 **{f"{mode}_{str(w).replace('.', 'p')}": p for (w, mode), p in probs_by_key.items()})
        meta[run] = {"segment_seconds": config.get("segment_seconds"), "segment_frames": config.get("segment_frames"),
                     "split": args.split, "n_tracks": len(labels), "n_frames": specs.n_frames}

    agg = pd.DataFrame(agg_rows)
    agg.to_csv(args.out_dir / "aggregation.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(args.out_dir / "significance.csv", index=False)
    if kc_rows:
        pd.DataFrame(kc_rows).to_csv(args.out_dir / "kcurve.csv", index=False)
    if genre_rows:
        pd.DataFrame(genre_rows).to_csv(args.out_dir / "per_genre.csv", index=False)
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nSaved {len(agg)} protocol rows, {len(sig_rows)} paired tests, {len(kc_rows)} k-curve rows to {args.out_dir}")
    if not agg.empty:
        best = agg.sort_values("track_macro_f1", ascending=False).head(5)
        print("\nBest protocols by track macro-F1:")
        print(best[["run", "window_seconds", "mode", "n_windows", "track_acc", "track_macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()