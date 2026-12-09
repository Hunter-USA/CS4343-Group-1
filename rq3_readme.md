How to evaluate RQ3
RQ3 has two halves: (a) how input length affects accuracy/F1, (b) whether averaging short segments beats one long segment.
1. Sweep the length (a). Train the same model at L ∈ {1, 2, 3, 5, 10, 15, 30} s, 3 seeds each, with one variable changed. Score on the held-out test split, tracking track-level accuracy and macro-F1 (segment-level metrics aren't comparable across L — the sample count and difficulty both change).
2. Match the training budget. Segment length changes how many segments a track yields (30 at 1 s vs 1 at 30 s), which changes optimizer steps per epoch by 30×. So train by fixed optimizer steps (40k), not epochs — otherwise "length" is confounded with "training budget". Record frames/audio-seconds per run so the extra cost of long segments stays visible.
3. Answer (b) at inference time. The CNN pools globally over time, so one checkpoint accepts any window length. On the same test tracks compare: averaged per-window probabilities (current protocol), logit averaging, majority vote, a single centre window, and the whole 30 s track as one input. Add a k = 1…N curve to see how many segments are actually needed.
4. Test significance. Same 800 tracks → paired McNemar plus paired bootstrap (95% CI). With ~800 tracks, |Δmacro-F1| < ~0.015 is noise, so report seed mean ± sd and CIs, not single numbers.
```
python rq3.py plan        # matrix + cost estimate
python rq3.py all         # train → evaluate → aggregate → analyze
```
Outputs land in runs/rq3/: summary.csv, significance.csv, length_curve.png, per_genre_f1.png, report.md, plus aggregate/aggregation.csv and kcurve.csv.
One caveat to state in the write-up: the whole-track input makes AdaptiveMaxPool2d max over 80 time positions instead of 8, so its features are scaled differently — read that row alongside single and the k-curve, not on its own.

