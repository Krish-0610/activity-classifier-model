"""CLI and backward-compatible training entry points for v1 experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..data.recordings import (
    combine_windows,
    load_dataset,
    make_windows,
    resample_recording,
)
from .experiment import (
    MODEL_NAMES,
    ExperimentConfig,
    rejection_threshold,
    run_experiment,
)


def prepare_windows(data_dir, window_seconds=1.0, hop_seconds=0.5):
    recordings = load_dataset(data_dir)
    normalized = [resample_recording(r, 1000.0) for r in recordings]
    return (
        recordings,
        combine_windows(
            [make_windows(r, window_seconds, hop_seconds) for r in normalized]
        ),
        1000.0,
    )


calibrate_threshold = rejection_threshold


def config_from_arguments(args):
    values = asdict(ExperimentConfig())
    if getattr(args, "config", None):
        values.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    if getattr(args, "profile", None) == "quick":
        values.update(
            profile="quick", epochs=8, baseline_epochs=2, rf_trees=100, extra_trees=100
        )
        if not getattr(args, "output_dir", None) and not getattr(args, "config", None):
            values["output_dir"] = "artifacts_v1/preview"
    for key, value in vars(args).items():
        if key in values and value is not None:
            values[key] = value
    if getattr(args, "seed", None) is not None:
        values["seeds"] = [args.seed, args.seed + 1, args.seed + 2]
    return ExperimentConfig.from_dict(values)


def train(args, progress_callback=None, cancel_token=None):
    config = args if isinstance(args, ExperimentConfig) else config_from_arguments(args)
    return run_experiment(config, progress_callback, cancel_token).report


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train v1 EMG models using nested trial-held-out evaluation."
    )
    parser.add_argument(
        "--config", help="ExperimentConfig JSON; explicit flags override the file"
    )
    for key in ("data-dir", "output-dir"):
        parser.add_argument(f"--{key}")
    for key in ("window-seconds", "hop-seconds", "target-sample-rate-hz"):
        parser.add_argument(f"--{key}", type=float)
    for key in (
        "rf-trees",
        "extra-trees",
        "epochs",
        "baseline-epochs",
        "batch-size",
        "seed",
        "cpu-threads",
        "patience",
    ):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    parser.add_argument("--profile", choices=("submission", "quick"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--json-progress", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()

    def progress(event):
        if args.json_progress:
            print(json.dumps({"type": "progress", **event}), flush=True)
        elif "epoch" not in event or event["epoch"] % 10 == 0:
            print(event["message"], flush=True)

    try:
        report = train(args, progress)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    selected = report["selected_model"]
    if args.json_progress:
        print(
            json.dumps(
                {
                    "type": "completed",
                    "selected_model": selected,
                    "macro_f1": report["models"][selected]["overall"]["macro_f1"],
                    "acceptance": report["acceptance"],
                    "artifact": report["artifact"],
                }
            ),
            flush=True,
        )
        return
    print(
        f"Selected model: {selected}\nMacro F1: {report['models'][selected]['overall']['macro_f1']:.3f}\nSaved artifact: {report['artifact']}"
    )
    if not report["acceptance"]["passed"]:
        print(
            "Acceptance gate did not pass; review metrics.json before making submission claims."
        )


if __name__ == "__main__":
    main()
