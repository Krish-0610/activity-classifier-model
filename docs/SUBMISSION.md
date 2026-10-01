# EMG-ActivityNet v1 submission guide

## Objective and contribution

Classify nine lower-body activities from four filtered EMG channels using a small participant-specific dataset. Compare an original engineered-feature Random Forest and compact CNN against enhanced ML, enhanced DL, and their calibrated ensemble.

The v1 contribution is a 156-feature representation, a dual-branch temporal/feature network, nested trial validation with inner-only selection/calibration, and an end-to-end PyQt6 application.

## Dataset and experimental protocol

- Participant: P002; nine activities × three trials = 27 training recordings.
- Input: four filtered channels, approximately 1,000 samples/second.
- Window: one second; hop: 0.5 seconds; 1,275 labelled windows.
- Outer evaluation: hold out a complete trial number across all activities.
- Inner evaluation: each remaining trial supplies validation in turn. Choose tree configuration, temporal stopping epochs, temperatures, and ensemble weight exclusively here.
- Final deployment: retrain on all recordings using inner-derived deployment settings.

Timestamp reversals and incomplete rows exist in the source data. Preserve acquisition row order, align complete channels, and use a uniform clock from the median positive timestamp interval. Document removed rows and timing diagnostics rather than treating packet arrival timestamps as a perfect acquisition clock.

## Observed v1 results

The full CPU submission run completed in approximately 32 minutes on the development machine. Primary metrics are unsmoothed window predictions from the three outer folds.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Original Random Forest | 77.25% | 0.7595 |
| Original compact CNN | 55.76% | 0.4896 |
| Enhanced ExtraTrees | 82.82% | 0.8168 |
| Temporal-feature network | 80.47% | 0.7917 |
| Calibrated hybrid ensemble | **84.00%** | **0.8279** |

The selected ensemble exceeds the 0.80 macro-F1 target and improves over the original Random Forest by approximately 0.0684 absolute macro-F1. Complete numerical evidence, fold assignments, inner settings, learning curves, and recording-level results are in `artifacts_v1/metrics.json` and `artifacts_v1/report/`.

The original Random Forest also achieves 100% recording-level accuracy under probability aggregation. The demonstrated improvement is in the harder window-level classification task; do not present recording accuracy as an improvement over that baseline.

## Viva/demo sequence

1. Launch `python -m emg_activitynet.gui`.
2. In Recordings, show only the 27 usable files. Raw/long companions and invalid files remain in the exported validation report, not the table. Open a filtered recording and enable the raw comparison.
3. In Training, show the submission settings, CPU execution, three-seed strategy, progress, cancellation, and resume. Use Quick preview only for a short demonstration; retain the full saved submission scores for the performance comparison.
4. In Results, select each candidate and show folds, class metrics, confusion, calibration, learning curves, and feature importance. State that the selected ensemble reached 0.8279 macro-F1.
5. In Predict activity, load `artifacts_v1/emg_activitynet_model.joblib` and a new filtered CSV. Labels are optional; without timestamps, enter the acquisition rate. Select Predict activity to show the recording result and confidence immediately. Then demonstrate optional replay, speed, class probabilities, confidence rejection, and timeline. Scroll to the lower charts on smaller displays.
6. Export the results/replay and explain that an existing recording replay demonstrates application behavior; the out-of-fold metrics establish held-out performance.

## Files to submit

Include `emg_activitynet/`, `launch_gui.py`, `requirements.txt`, `requirements-lock.txt`, [README](../README.md), `docs/`, `notebooks/`, tests, the permitted dataset, and the generated `artifacts_v1` directory. Paths and commands in this guide are relative to the repository root. Data and generated artifacts are intentionally ignored by Git; include them explicitly when assembling the submission folder.

The artifact format version is 2 because it extends the earlier serialization contract. The project/product version is 1.0.0.

## Limits and next experiment

These results support within-person, across-trial recognition only. Three trials and correlated overlapping windows do not establish statistical significance or cross-participant performance. Selection of the model family uses outer CV scores; confirm the result on a newly collected session before claiming deployment generalization. Unknown rejection is confidence-based and has not been validated with genuinely unseen activity classes.
