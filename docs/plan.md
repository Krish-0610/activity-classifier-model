# EMG-ActivityNet Plan

## Summary

Build **EMG-ActivityNet**, a P002-focused EMG activity-recognition prototype that classifies nine exercises from filtered four-channel EMG signals. It will simulate near-real-time predictions from CSV data using 1-second windows updated every 0.5 seconds, and produce a final recording-level prediction.

## Implementation Changes

- Use only the 27 wide filtered CSV files as the model input. Parse metadata comments for activity labels and use `datetime_local` to derive timing.
- Build a preprocessing pipeline that aligns the four channels, removes incomplete edge samples, derives sampling rate from timestamps, and creates labelled rolling windows.
- Prevent leakage with leave-one-trial-out evaluation: for each fold, hold out the same trial number across all nine activities before windowing/model fitting.
- Implement two comparable classifiers:
  - Feature baseline: per-channel time and frequency features (RMS, mean absolute value, variance, waveform length, zero crossings, peak-to-peak range, spectral power/frequency summaries) with a Random Forest classifier.
  - Deep-learning experiment: compact 1D CNN using the four normalized raw filtered-signal channels from each window.
- Fit scaling/normalization on training-fold data only. Save the winning model, preprocessing configuration, class mapping, and decision threshold together.
- Select the primary model by mean leave-one-trial-out macro-F1; also report accuracy, per-class precision/recall/F1, confusion matrices, and per-fold results.
- Provide a CSV replay predictor that emits rolling activity, confidence, and `low_confidence/unknown` when confidence is below a threshold calibrated from validation predictions. Clarify that this is confidence-based rejection—not recognition of genuinely unseen activities.
- Aggregate rolling probabilities over a full CSV to produce a trial-level activity prediction.

## Interfaces

- Training command/script: build windows, evaluate both approaches, save metrics and the selected model artifact.
- Replay command/script: accept a filtered CSV and saved artifact; output timestamped rolling predictions plus the final aggregated label.
- Results notebook/report: compare feature-model and CNN metrics, show confusion matrices, and visualize replay predictions against time.

## Test Plan

- Verify CSV parsing, labels, channel alignment, sampling-rate derivation, and window counts.
- Confirm no recording/trial appears in both train and test data in any fold.
- Verify feature dimensions and CNN input shapes are consistent for all nine classes.
- Test model artifact save/load equivalence and replay output schema.
- Test confidence rejection using high- and low-confidence synthetic probability cases.
- Acceptance: complete three-fold evaluation, predictions for every held-out activity, and a successful replay of an unseen held-out CSV.

## Assumptions

- Classes are the nine activities already present in the dataset.
- The prototype is intended only for participant P002; more sessions and participants are required for general-person performance claims.
- Filtered wide-format files are the source of truth; raw and long-format files remain useful for signal-quality checks and visualization.
- Window configuration is fixed initially at 1 second with a 0.5-second hop.
