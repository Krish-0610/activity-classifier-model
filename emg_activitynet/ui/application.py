"""Prediction-only desktop workspace for already-filtered four-channel EMG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..inference.replay import predict_recording
from ..models.artifacts import load_artifact
from ..paths import PROJECT_ROOT as ROOT
from ..training.experiment import CancelToken, ExperimentCancelled
from .charts import PlotCanvas
from .theme import STYLE, configure_application_font, configure_application_theme

__all__ = [
    "STYLE",
    "MainWindow",
    "PlotCanvas",
    "Worker",
    "configure_application_font",
    "configure_application_theme",
    "main",
]


def label(text, name=None, wrap=True):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def card():
    widget = QFrame()
    widget.setProperty("role", "card")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(20, 20, 20, 20)
    layout.setSpacing(12)
    return widget, layout


def button(text, callback, variant="secondary"):
    widget = QPushButton(text)
    widget.setProperty("variant", variant)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.clicked.connect(callback)
    return widget


def activity_name(value):
    return str(value).replace("_", " ").title()


class Worker(QObject):
    finished = pyqtSignal(object)
    progress = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    done = pyqtSignal()

    def __init__(self, function, token):
        super().__init__()
        self.function, self.token = function, token

    def run(self):
        try:
            result = self.function(self.progress.emit, self.token)
            self.token.check()
            self.finished.emit(result)
        except ExperimentCancelled:
            self.cancelled.emit()
        except Exception as error:  # noqa: BLE001 - report worker failures in the UI
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            self.done.emit()


class MainWindow(QMainWindow):
    def __init__(self, auto_load=True):
        """Keep the old constructor signature; never scan datasets on startup."""
        super().__init__()
        configure_application_theme(QApplication.instance())
        self.setWindowTitle("EMG-ActivityNet • Prediction studio")
        self.resize(1440, 980)
        self.setMinimumSize(920, 640)
        self.data_dir = ROOT / "data"
        self.output_dir = ROOT / "artifacts_v1"
        self.model_path = self.output_dir / "emg_activitynet_model.joblib"
        self.csv_path = None
        self.jobs = {}
        self.close_when_idle = False
        self.replay_frame = self.replay_summary = self.replay_recording = None
        self.replay_classes = []
        self.replay_index = 0
        self.replay_timer = QTimer(self)
        self.replay_timer.timeout.connect(self._advance_replay)
        self._build_workspace()
        self._invalidate_prediction()
        self.setAcceptDrops(True)

    def _build_workspace(self):
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.setCentralWidget(self.scroll)
        content = QWidget()
        content.setMinimumWidth(880)
        outer = QVBoxLayout(content)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(20)
        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.addWidget(label("EMG-ActivityNet", "brand"))
        heading.addWidget(
            label("Load a recording. Understand the signal. Predict movement.", "muted")
        )
        header.addLayout(heading, 1)
        header.addWidget(label("PREDICTION STUDIO", "badge", False))
        outer.addLayout(header)
        body = QHBoxLayout()
        body.setSpacing(20)
        inputs, left = card()
        inputs.setFixedWidth(300)
        left.addWidget(label("01 / INPUT", "eyebrow"))
        left.addWidget(label("Your recording", "heading"))
        left.addWidget(
            label(
                "Choose a fresh, already-filtered CSV. Activity labels are not needed.",
                "muted",
            )
        )
        self.input_csv = QLineEdit()
        self.input_csv.setPlaceholderText("Paste a CSV path or drop a file")
        self.input_csv.setAccessibleName("Filtered EMG CSV path")
        self.input_csv.textChanged.connect(self._input_changed)
        self.input_csv.returnPressed.connect(self._prepare_replay_if_ready)
        left.addWidget(self.input_csv)
        self.csv_button = button("Browse recording…", self._choose_csv)
        left.addWidget(self.csv_button)
        left.addWidget(label("Required channels · millivolts", "eyebrow"))
        left.addWidget(
            label(
                "muscle1_filtered_mV\nmuscle2_filtered_mV\nmuscle3_filtered_mV\nmuscle4_filtered_mV",
                "muted",
            )
        )
        left.addWidget(label("Sampling rate if no timestamps", "eyebrow"))
        self.input_rate = QSpinBox()
        self.input_rate.setRange(1, 20000)
        self.input_rate.setValue(1000)
        self.input_rate.setSuffix(" Hz")
        self.input_rate.setToolTip(
            "Use the actual acquisition rate. datetime_local takes precedence when present."
        )
        self.input_rate.valueChanged.connect(self._invalidate_prediction)
        left.addWidget(self.input_rate)
        left.addWidget(label("Saved model", "eyebrow"))
        self.model_display = QLineEdit(str(self.model_path.name))
        self.model_display.setReadOnly(True)
        self.model_display.setToolTip(str(self.model_path))
        left.addWidget(self.model_display)
        self.model_button = button("Choose model…", self._choose_model)
        left.addWidget(self.model_button)
        left.addWidget(
            label(
                "Filtered EMG only for now. Raw-data filtering will be added later.",
                "notice",
            )
        )
        self.predict_button = button(
            "Predict activity", self._prepare_replay_if_ready, "teal"
        )
        self.predict_button.setMinimumHeight(46)
        left.addWidget(self.predict_button)
        self.cancel_button = button("Cancel prediction", self._cancel_prediction)
        left.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        left.addWidget(self.progress)
        self.input_status = label("Choose a recording to begin.", "muted")
        self.input_status.setTextFormat(Qt.TextFormat.PlainText)
        left.addWidget(self.input_status)
        left.addStretch()
        left.addWidget(
            label(
                "Only load trusted model files. Joblib models can execute code when opened.",
                "muted",
            )
        )
        body.addWidget(inputs, 0, Qt.AlignmentFlag.AlignTop)
        right = QVBoxLayout()
        right.setSpacing(18)
        self.result_card, result = card()
        self.result_card.setObjectName("resultCard")
        result.addWidget(label("02 / RESULT", "eyebrow"))
        result_row = QHBoxLayout()
        details = QVBoxLayout()
        self.prediction_label = label("Ready when you are", "prediction")
        self.prediction_details = label(
            "Your recording's activity will appear here.", "muted"
        )
        self.prediction_details.setTextFormat(Qt.TextFormat.PlainText)
        details.addWidget(self.prediction_label)
        details.addWidget(self.prediction_details)
        result_row.addLayout(details, 1)
        confidence = QVBoxLayout()
        self.confidence_label = label("—", "score", False)
        confidence.addWidget(self.confidence_label)
        confidence.addWidget(label("Model confidence", "muted", False))
        result_row.addLayout(confidence)
        result.addLayout(result_row)
        result.addWidget(
            label(
                "Recording result averages window probabilities. For changing activities, inspect the timeline. Confidence is not accuracy on a new session.",
                "muted",
            )
        )
        right.addWidget(self.result_card)
        stats = QHBoxLayout()
        self.stat_labels = {}
        for key, title in (
            ("duration", "SIGNAL DURATION"),
            ("rate", "MODEL INPUT RATE"),
            ("windows", "PREDICTION WINDOWS"),
        ):
            tile, layout = card()
            layout.setContentsMargins(16, 12, 16, 12)
            layout.addWidget(label(title, "eyebrow"))
            self.stat_labels[key] = label("—", "stat")
            layout.addWidget(self.stat_labels[key])
            stats.addWidget(tile)
        right.addLayout(stats)
        analysis, layout = card()
        layout.addWidget(label("03 / EXPLORE", "eyebrow"))
        layout.addWidget(label("Inside the prediction", "heading"))
        self.analysis_tabs = QTabWidget()
        self.signal_canvas = PlotCanvas(4)
        self.signal_canvas.setMinimumHeight(380)
        self.spectrum_canvas = PlotCanvas()
        self.timeline_canvas = PlotCanvas(2)
        self.timeline_canvas.setMinimumHeight(380)
        self.prediction_table = QTableWidget(0, 5)
        self.prediction_table.setHorizontalHeaderLabels(
            [
                "End (s)",
                "Window decision",
                "Confidence",
                "Smoothed estimate",
                "Accepted",
            ]
        )
        self.prediction_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.prediction_table.horizontalHeader().setStretchLastSection(True)
        self.prediction_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.prediction_table.setAlternatingRowColors(True)
        self.prediction_table.setMinimumHeight(380)
        self.prediction_table.verticalHeader().hide()
        for name, widget in (
            ("Signals", self.signal_canvas),
            ("Spectrum", self.spectrum_canvas),
            ("Activity timeline", self.timeline_canvas),
            ("Window results", self.prediction_table),
        ):
            # Isolate Matplotlib's native paint surface from the styled tab pane.
            # Direct canvas tabs can recurse in Windows Qt's stylesheet painting.
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.addWidget(widget)
            self.analysis_tabs.addTab(page, name)
        self.analysis_tabs.currentChanged.connect(self._update_export_state)
        self.probability_canvas = PlotCanvas()
        self.probability_canvas.setMinimumHeight(380)
        self.analysis_tabs.setFixedHeight(430)
        self.plot_layout = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.plot_layout.setSpacing(14)
        self.plot_layout.addWidget(self.analysis_tabs, 3)
        self.plot_layout.addWidget(self.probability_canvas, 2)
        layout.addLayout(self.plot_layout)
        layout.addWidget(
            label(
                "M1–M4: filtered channels, with independent amplitude scales. Signals and spectrum use the model-rate recording; dense traces preserve local extrema for display only.",
                "muted",
            )
        )
        playback = QHBoxLayout()
        self.play_button = button("Play recording", self._toggle_replay)
        self.reset_button = button("Show full recording", self._reset_replay)
        self.speed = QComboBox()
        self.speed.addItems(["0.5×", "1×", "2×", "Maximum"])
        self.speed.setCurrentIndex(1)
        self.speed.setAccessibleName("Recording playback speed")
        self.speed.currentIndexChanged.connect(self._update_playback_speed)
        playback.addWidget(self.play_button)
        playback.addWidget(self.reset_button)
        playback.addWidget(self.speed)
        playback.addStretch()
        self.playback_label = label(
            "Optional recorded playback · not a live sensor", "muted"
        )
        playback.addWidget(self.playback_label)
        layout.addLayout(playback)
        exports = QHBoxLayout()
        self.export_button = button("Export predictions…", self._export_predictions)
        self.chart_button = button("Save chart…", self._save_chart)
        exports.addWidget(self.export_button)
        exports.addWidget(self.chart_button)
        exports.addStretch()
        layout.addLayout(exports)
        right.addWidget(analysis)
        body.addLayout(right, 1)
        outer.addLayout(body)
        self.scroll.setWidget(content)

    def _input_changed(self, text):
        value = text.strip().strip('"')
        self.csv_path = Path(value) if value else None
        self._invalidate_prediction()

    def _choose_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose filtered EMG recording",
            str(self.data_dir),
            "CSV recordings (*.csv)",
        )
        if path:
            self.input_csv.setText(path)

    def _choose_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose trusted saved model",
            str(self.output_dir),
            "Model files (*.joblib)",
        )
        if path:
            self.model_path = Path(path)
            self.model_display.setText(self.model_path.name)
            self.model_display.setToolTip(str(self.model_path))
            self._invalidate_prediction()

    def _invalidate_prediction(self, *_):
        self.replay_timer.stop()
        self.replay_frame = self.replay_summary = self.replay_recording = None
        self.replay_classes = []
        self.replay_index = 0
        self.prediction_label.setText("Ready when you are")
        self.confidence_label.setText("—")
        self.prediction_details.setText("Your recording's activity will appear here.")
        self._set_result_state("ready")
        self.input_status.setText(
            "Ready to predict." if self.csv_path else "Choose a recording to begin."
        )
        self.progress.setValue(0)
        for value in self.stat_labels.values():
            value.setText("—")
        self.prediction_table.setRowCount(0)
        for canvas, text in (
            (self.signal_canvas, "Load a filtered recording to see its four channels."),
            (self.spectrum_canvas, "Signal frequency content will appear here."),
            (
                self.timeline_canvas,
                "Activity and confidence over time will appear here.",
            ),
            (self.probability_canvas, "Class probabilities appear after prediction."),
        ):
            canvas.show_placeholder(text)
        self.play_button.setText("Play recording")
        self.playback_label.setText("Optional recorded playback · not a live sensor")
        self._set_prediction_inputs_enabled(not self.jobs)
        self._update_export_state()

    def _set_result_state(self, state):
        self.result_card.setProperty("state", state)
        self.result_card.style().unpolish(self.result_card)
        self.result_card.style().polish(self.result_card)
        for widget in self.result_card.findChildren(QLabel):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _set_prediction_inputs_enabled(self, enabled):
        for widget in (
            self.input_csv,
            self.input_rate,
            self.csv_button,
            self.model_button,
        ):
            widget.setEnabled(enabled)
        self.predict_button.setEnabled(enabled and self.csv_path is not None)
        self.cancel_button.setEnabled(not enabled)

    def _prepare_replay_if_ready(self):
        if self.jobs:
            return
        self._invalidate_prediction()
        if not self.csv_path or not self.csv_path.is_file():
            self._operation_failed("Choose an existing filtered CSV recording.")
            return
        if not self.model_path.is_file():
            self._operation_failed(
                "Saved model not found. Choose a trusted .joblib model."
            )
            return
        csv_path, model_path, rate = (
            self.csv_path,
            self.model_path,
            self.input_rate.value(),
        )
        self.prediction_label.setText("Reading your signal…")
        self.prediction_details.setText(
            "Preparing windows and running the saved model."
        )

        def predict(progress, token):
            token.check()
            columns = pd.read_csv(csv_path, comment="#", nrows=0).columns
            if all(f"muscle{i}_raw_mV" in columns for i in range(1, 5)) and not all(
                f"muscle{i}_filtered_mV" in columns for i in range(1, 5)
            ):
                raise ValueError(
                    "Raw EMG is not supported yet. Choose a filtered recording; filtering will be added later."
                )
            artifact = load_artifact(model_path)
            token.check()
            return predict_recording(
                csv_path, artifact, progress, token, sample_rate_hz=rate
            )

        self._start_job("prediction", predict, self._replay_ready)

    def _start_job(self, name, function, callback):
        if self.jobs:
            return False
        token = CancelToken()
        thread = QThread(self)
        worker = Worker(function, token)
        worker.moveToThread(thread)
        self.jobs[name] = (thread, worker, token)
        thread.started.connect(worker.run)
        worker.finished.connect(callback)
        worker.progress.connect(self._progress)
        worker.failed.connect(self._operation_failed)
        worker.cancelled.connect(self._operation_cancelled)
        worker.done.connect(thread.quit)
        worker.done.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._job_finished(name))
        thread.finished.connect(thread.deleteLater)
        self._set_prediction_inputs_enabled(False)
        self.input_status.setText("Prediction in progress…")
        thread.start()
        return True

    def _job_finished(self, name):
        self.jobs.pop(name, None)
        self._set_prediction_inputs_enabled(True)
        self._update_export_state()
        if self.close_when_idle:
            self.close()

    def _progress(self, event):
        self.progress.setValue(int(event.get("percent", 0)))
        self.input_status.setText("Analyzing prediction windows…")

    def _operation_failed(self, message):
        self.prediction_label.setText("Check your input")
        self.confidence_label.setText("—")
        self.prediction_details.setText(message)
        self.input_status.setText(message)
        self.progress.setValue(0)
        self._set_result_state("failed")

    def _cancel_prediction(self):
        for _, _, token in self.jobs.values():
            token.cancel()
        self.input_status.setText("Cancelling after the current prediction batch…")
        self.cancel_button.setEnabled(False)

    def _operation_cancelled(self):
        self._invalidate_prediction()
        self.input_status.setText("Prediction cancelled. Your input is unchanged.")

    def _replay_ready(self, result):
        self.replay_frame, self.replay_summary, self.replay_recording = (
            result.frame,
            result.summary,
            result.recording,
        )
        self.replay_classes = [
            column.removeprefix("probability_")
            for column in result.frame.columns
            if column.startswith("probability_")
        ]
        self.replay_index = len(result.frame)
        summary = result.summary
        accepted = summary["trial_accepted"]
        self.prediction_label.setText(
            activity_name(summary["trial_prediction"])
            if accepted
            else "Low confidence · review"
        )
        self.confidence_label.setText(f"{summary['trial_confidence']:.1%}")
        prefix = (
            "Accepted"
            if accepted
            else f"Top estimate: {activity_name(summary['trial_prediction'])} · not accepted"
        )
        self.prediction_details.setText(
            f"{prefix} · threshold {summary['confidence_threshold']:.1%}\n{Path(summary['input_csv']).name}"
        )
        self._set_result_state("accepted" if accepted else "uncertain")
        self.stat_labels["duration"].setText(
            f"{len(result.recording.samples) / result.recording.sample_rate_hz:.1f} s"
        )
        self.stat_labels["rate"].setText(f"{result.recording.sample_rate_hz:,.0f} Hz")
        self.stat_labels["windows"].setText(f"{len(result.frame):,}")
        self.progress.setValue(100)
        self.input_status.setText(
            "Prediction complete. Explore the recording below. Timing follows aligned acquisition row order."
        )
        self.spectrum_canvas.plot_spectrum(result.recording)
        self._populate_table()
        self._show_full_recording()
        self._update_export_state()

    def _populate_table(self):
        self.prediction_table.setRowCount(len(self.replay_frame))
        for row, entry in enumerate(self.replay_frame.itertuples()):
            values = (
                f"{entry.window_end_s:.2f}",
                activity_name(entry.predicted_activity),
                f"{entry.confidence:.1%}",
                activity_name(entry.smoothed_activity),
                "Yes" if entry.accepted else "No",
            )
            for column, value in enumerate(values):
                self.prediction_table.setItem(row, column, QTableWidgetItem(value))

    def _show_full_recording(self):
        self.signal_canvas.plot_signals(self.replay_recording)
        self.timeline_canvas.plot_timeline(
            self.replay_frame,
            self.replay_classes,
            self.replay_summary["confidence_threshold"],
        )
        values = (
            self.replay_frame[[f"probability_{name}" for name in self.replay_classes]]
            .mean()
            .to_numpy()
        )
        self.probability_canvas.plot_probabilities(self.replay_classes, values)
        for row in range(len(self.replay_frame)):
            self.prediction_table.setRowHidden(row, False)

    def _update_export_state(self, *_):
        ready = self.replay_frame is not None and not self.jobs
        for widget in (
            self.play_button,
            self.reset_button,
            self.speed,
            self.export_button,
        ):
            widget.setEnabled(ready)
        self.chart_button.setEnabled(ready and self.analysis_tabs.currentIndex() != 3)

    def _toggle_replay(self):
        if self.replay_frame is None:
            return
        if self.replay_timer.isActive():
            self.replay_timer.stop()
            self.play_button.setText("Resume recording")
            return
        if self.replay_index >= len(self.replay_frame):
            self.replay_index = 0
            for row in range(len(self.replay_frame)):
                self.prediction_table.setRowHidden(row, True)
            self.timeline_canvas.show_placeholder(
                "Playback begins with the first prediction window."
            )
            self.probability_canvas.show_placeholder(
                "Window probabilities appear during playback."
            )
        self.play_button.setText("Pause recording")
        self._update_playback_speed()
        self.replay_timer.start()

    def _update_playback_speed(self, *_):
        hop = 0.5
        if self.replay_frame is not None and len(self.replay_frame) > 1:
            hop = float(
                self.replay_frame.window_end_s.iloc[1]
                - self.replay_frame.window_end_s.iloc[0]
            )
        multiplier = [0.5, 1, 2, 0][self.speed.currentIndex()]
        self.replay_timer.setInterval(
            max(1, round(1000 * hop / multiplier)) if multiplier else 1
        )

    def _advance_replay(self):
        if self.replay_frame is None or self.replay_index >= len(self.replay_frame):
            self.replay_timer.stop()
            return
        self.replay_index += 1
        entry = self.replay_frame.iloc[self.replay_index - 1]
        visible = self.replay_frame.iloc[: self.replay_index]
        self.signal_canvas.plot_signals(
            self.replay_recording, float(entry.window_end_s)
        )
        self.timeline_canvas.plot_timeline(
            visible, self.replay_classes, self.replay_summary["confidence_threshold"]
        )
        self.probability_canvas.plot_probabilities(
            self.replay_classes,
            entry[[f"probability_{name}" for name in self.replay_classes]].to_numpy(
                dtype=float
            ),
            "Current window probabilities",
        )
        self.prediction_table.setRowHidden(self.replay_index - 1, False)
        self.playback_label.setText(
            f"Recorded playback · {entry.window_end_s:.1f} s · {self.replay_index}/{len(self.replay_frame)} windows"
        )
        if self.replay_index == len(self.replay_frame):
            self.replay_timer.stop()
            self.play_button.setText("Play again")

    def _reset_replay(self):
        self.replay_timer.stop()
        if self.replay_frame is not None:
            self.replay_index = len(self.replay_frame)
            self._show_full_recording()
        self.play_button.setText("Play recording")
        self.playback_label.setText("Optional recorded playback · not a live sensor")

    def _export_predictions(self):
        if self.replay_frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export predictions and summary",
            str(self.output_dir / "predictions.csv"),
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            target = Path(path).with_suffix(".csv")
            target.parent.mkdir(parents=True, exist_ok=True)
            self.replay_frame.to_csv(target, index=False)
            target.with_suffix(".json").write_text(
                json.dumps(self.replay_summary, indent=2), encoding="utf-8"
            )
            self.input_status.setText(
                f"Exported {target.name} and {target.with_suffix('.json').name}."
            )
        except OSError as error:
            self.input_status.setText(f"Export failed: {error}")

    def _save_chart(self):
        canvases = [
            self.signal_canvas,
            self.spectrum_canvas,
            self.timeline_canvas,
            None,
        ]
        canvas = canvases[self.analysis_tabs.currentIndex()]
        if self.replay_frame is None or not isinstance(canvas, PlotCanvas):
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save visible chart",
            str(self.output_dir / "prediction_chart.png"),
            "PNG (*.png)",
        )
        if path:
            try:
                target = Path(path).with_suffix(".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                canvas.figure.savefig(target, dpi=160, facecolor="white")
                self.input_status.setText(f"Saved {target.name}.")
            except OSError as error:
                self.input_status.setText(f"Chart export failed: {error}")

    def dragEnterEvent(self, event):
        if (
            not self.jobs
            and event.mimeData().hasUrls()
            and len(event.mimeData().urls()) == 1
        ):
            url = event.mimeData().urls()[0]
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".csv":
                event.acceptProposedAction()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "plot_layout"):
            direction = (
                QBoxLayout.Direction.LeftToRight
                if self.width() >= 1250
                else QBoxLayout.Direction.TopToBottom
            )
            self.plot_layout.setDirection(direction)

    def dropEvent(self, event):
        if not self.jobs:
            self.input_csv.setText(event.mimeData().urls()[0].toLocalFile())
            event.acceptProposedAction()

    def closeEvent(self, event):
        self.replay_timer.stop()
        if self.jobs:
            self.close_when_idle = True
            self._cancel_prediction()
            self.input_status.setText(
                "Finishing the current prediction batch before closing…"
            )
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("EMG-ActivityNet")
    configure_application_font(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
