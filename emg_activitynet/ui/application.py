"""Tkinter prediction workspace with local user accounts and history."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..inference.replay import predict_recording, reject_raw_input
from ..models.artifacts import load_artifact
from ..paths import PROJECT_ROOT as ROOT
from ..common import CancelToken, ExperimentCancelled
from .accounts import UserStore
from .plotting import PlotMethods

SPEEDS = (("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("Maximum", 0.0))
IDLE_PLAYBACK = "Optional recorded playback · not a live sensor"
RESULT_COLORS = {"ready": "#38429f", "accepted": "#087977", "uncertain": "#976112", "failed": "#976112"}


def activity_name(value):
    return str(value).replace("_", " ").title()


class TkPlotCanvas(PlotMethods, FigureCanvasTkAgg):
    def __init__(self, master, rows=1):
        figure = Figure(figsize=(8, 4), layout="constrained", facecolor="white")
        super().__init__(figure, master=master)
        self.reset_axes(rows)


class LoginDialog(tk.Toplevel):
    """Modal sign-in; result is (user_id, username) or None when dismissed."""

    def __init__(self, master, store):
        super().__init__(master)
        self.store, self.result = store, None
        self.title("Sign in · EMG-ActivityNet")
        self.resizable(False, False)
        frame = ttk.Frame(self, padding=20)
        frame.pack()
        ttk.Label(frame, text="Sign in to see your prediction history", font=("Helvetica", 13, "bold")).grid(row=0, column=0, columnspan=2, pady=(0, 12))
        ttk.Label(frame, text="Username").grid(row=1, column=0, sticky="w")
        self.username = ttk.Entry(frame, width=28)
        self.username.grid(row=1, column=1, pady=2)
        ttk.Label(frame, text="Password").grid(row=2, column=0, sticky="w")
        self.password = ttk.Entry(frame, width=28, show="•")
        self.password.grid(row=2, column=1, pady=2)
        self.message = ttk.Label(frame, text="", foreground="#976112", wraplength=260)
        self.message.grid(row=3, column=0, columnspan=2, pady=(6, 0))
        buttons = ttk.Frame(frame)
        buttons.grid(row=4, column=0, columnspan=2, pady=(12, 0))
        ttk.Button(buttons, text="Log in", command=self._login).pack(side="left")
        ttk.Button(buttons, text="Create account", command=self._create_account).pack(side="left", padx=6)
        self.password.bind("<Return>", lambda _e: self._login())
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        # The parent is withdrawn until sign-in succeeds, so macOS maps a
        # transient child at 1x1. Size and centre the dialog explicitly instead.
        self.update_idletasks()
        width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        x = (self.winfo_screenwidth() - width) // 2
        y = (self.winfo_screenheight() - height) // 3
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.deiconify()
        self.lift()
        self.focus_force()
        self.username.focus_set()
        self.after(100, self._grab)

    def _grab(self):
        try:
            if self.winfo_viewable():
                self.grab_set()
            else:
                self.after(100, self._grab)
        except tk.TclError:
            pass

    def _finish(self, user_id):
        self.result = (user_id, self.username.get().strip())
        self.destroy()

    def _login(self):
        user_id = self.store.authenticate(self.username.get(), self.password.get())
        if user_id is None:
            self.message.configure(text="Unknown username or wrong password.")
        else:
            self._finish(user_id)

    def _create_account(self):
        try:
            self._finish(self.store.register(self.username.get(), self.password.get()))
        except ValueError as error:
            self.message.configure(text=str(error))


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EMG-ActivityNet • Prediction studio")
        self.geometry("1380x920")
        self.minsize(960, 640)
        self.data_dir = ROOT / "data"
        self.output_dir = ROOT / "artifacts_v1"
        self.model_path = self.output_dir / "emg_activitynet_model.joblib"
        self.job = None  # (thread, token)
        self.events = queue.Queue()
        self.close_when_idle = False
        self.result = None
        self.replay_classes = []
        self.replay_index = 0
        self.replay_after = None
        self.table_rows = []
        self.store = self.user_id = None
        self._build()
        self._invalidate()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)

    # ---- layout -----------------------------------------------------------
    def _build(self):
        style = ttk.Style(self)
        style.configure("Brand.TLabel", font=("Helvetica", 24, "bold"))
        style.configure("Heading.TLabel", font=("Helvetica", 14, "bold"))
        style.configure("Muted.TLabel", foreground="#65728a")
        style.configure("Prediction.TLabel", font=("Helvetica", 24, "bold"))
        style.configure("Score.TLabel", font=("Helvetica", 30, "bold"))
        style.configure("Stat.TLabel", font=("Helvetica", 16, "bold"))

        left = ttk.Frame(self, padding=16)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=16)
        right.pack(side="left", fill="both", expand=True)

        ttk.Label(left, text="EMG-ActivityNet", style="Brand.TLabel").pack(anchor="w")
        ttk.Label(left, text="Your recording", style="Heading.TLabel").pack(anchor="w", pady=(16, 2))
        ttk.Label(left, text="Choose a fresh, already-filtered CSV.\nActivity labels are not needed.", style="Muted.TLabel").pack(anchor="w")
        self.csv_var = tk.StringVar()
        self.csv_var.trace_add("write", lambda *_: self._invalidate())
        self.csv_entry = ttk.Entry(left, textvariable=self.csv_var, width=38)
        self.csv_entry.pack(fill="x", pady=(6, 4))
        self.csv_entry.bind("<Return>", lambda _e: self._start_prediction())
        self.csv_button = ttk.Button(left, text="Browse recording…", command=self._choose_csv)
        self.csv_button.pack(fill="x")
        ttk.Label(left, text="Required channels · millivolts", style="Muted.TLabel").pack(anchor="w", pady=(12, 0))
        ttk.Label(left, text="\n".join(f"muscle{i}_filtered_mV" for i in range(1, 5)), style="Muted.TLabel").pack(anchor="w")
        ttk.Label(left, text="Sampling rate if no timestamps (Hz)").pack(anchor="w", pady=(12, 2))
        self.rate_var = tk.IntVar(value=1000)
        self.rate_var.trace_add("write", lambda *_: self._invalidate())
        self.rate_spin = ttk.Spinbox(left, from_=1, to=20000, textvariable=self.rate_var, width=10)
        self.rate_spin.pack(anchor="w")
        ttk.Label(left, text="Saved model").pack(anchor="w", pady=(12, 2))
        self.model_label = ttk.Label(left, text=self.model_path.name, style="Muted.TLabel")
        self.model_label.pack(anchor="w")
        self.model_button = ttk.Button(left, text="Choose model…", command=self._choose_model)
        self.model_button.pack(fill="x", pady=(4, 0))
        self.predict_button = ttk.Button(left, text="Predict activity", command=self._start_prediction)
        self.predict_button.pack(fill="x", pady=(18, 4), ipady=6)
        self.cancel_button = ttk.Button(left, text="Cancel prediction", command=self._cancel_prediction)
        self.cancel_button.pack(fill="x")
        self.progress = ttk.Progressbar(left, maximum=100)
        self.progress.pack(fill="x", pady=(10, 4))
        self.status = tk.StringVar()
        ttk.Label(left, textvariable=self.status, wraplength=270, style="Muted.TLabel").pack(anchor="w")
        ttk.Label(left, text="Only load trusted model files.\nJoblib models can execute code when opened.", style="Muted.TLabel").pack(side="bottom", anchor="w")

        result = ttk.LabelFrame(right, text="Result", padding=12)
        result.pack(fill="x")
        self.prediction_label = ttk.Label(result, text="", style="Prediction.TLabel")
        self.prediction_label.grid(row=0, column=0, sticky="w")
        self.confidence_label = ttk.Label(result, text="—", style="Score.TLabel")
        self.confidence_label.grid(row=0, column=1, rowspan=2, sticky="e", padx=(24, 0))
        self.details_label = ttk.Label(result, text="", style="Muted.TLabel")
        self.details_label.grid(row=1, column=0, sticky="w")
        ttk.Label(result, text="Model confidence", style="Muted.TLabel").grid(row=2, column=1, sticky="e")
        result.columnconfigure(0, weight=1)

        stats = ttk.Frame(right)
        stats.pack(fill="x", pady=8)
        self.stat_labels = {}
        for column, (key, title) in enumerate((("duration", "SIGNAL DURATION"), ("rate", "MODEL INPUT RATE"), ("windows", "PREDICTION WINDOWS"))):
            tile = ttk.LabelFrame(stats, text=title, padding=8)
            tile.grid(row=0, column=column, sticky="ew", padx=(0, 8))
            stats.columnconfigure(column, weight=1)
            self.stat_labels[key] = ttk.Label(tile, text="—", style="Stat.TLabel")
            self.stat_labels[key].pack(anchor="w")

        explore = ttk.LabelFrame(right, text="Inside the prediction", padding=8)
        explore.pack(fill="both", expand=True)
        plots = ttk.Frame(explore)
        plots.pack(fill="both", expand=True)
        plots.columnconfigure(0, weight=3)
        plots.columnconfigure(1, weight=2)
        plots.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(plots)
        self.tabs.grid(row=0, column=0, sticky="nsew")
        self.tabs.bind("<<NotebookTabChanged>>", lambda _e: self._update_export_state())
        self.signal_canvas = TkPlotCanvas(self.tabs, 4)
        self.spectrum_canvas = TkPlotCanvas(self.tabs)
        self.timeline_canvas = TkPlotCanvas(self.tabs, 2)
        for name, canvas in (("Signals", self.signal_canvas), ("Spectrum", self.spectrum_canvas), ("Activity timeline", self.timeline_canvas)):
            self.tabs.add(canvas.get_tk_widget(), text=name)
        columns = ("End (s)", "Window decision", "Confidence", "Smoothed estimate", "Accepted")
        table_frame = ttk.Frame(self.tabs)
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings")
        for column in columns:
            self.table.heading(column, text=column)
            self.table.column(column, width=120, anchor="w")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tabs.add(table_frame, text="Window results")
        history_columns = ("When", "Recording", "Model", "Activity", "Confidence", "Accepted")
        history_frame = ttk.Frame(self.tabs)
        self.history = ttk.Treeview(history_frame, columns=history_columns, show="headings")
        for column in history_columns:
            self.history.heading(column, text=column)
            self.history.column(column, width=130, anchor="w")
        history_scroll = ttk.Scrollbar(history_frame, orient="vertical", command=self.history.yview)
        self.history.configure(yscrollcommand=history_scroll.set)
        self.history.pack(side="left", fill="both", expand=True)
        history_scroll.pack(side="right", fill="y")
        self.history.bind("<Double-1>", self._reload_from_history)
        self.tabs.add(history_frame, text="My history")
        self.probability_canvas = TkPlotCanvas(plots)
        self.probability_canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        playback = ttk.Frame(explore)
        playback.pack(fill="x", pady=(8, 0))
        self.play_button = ttk.Button(playback, text="Play recording", command=self._toggle_replay)
        self.play_button.pack(side="left")
        self.reset_button = ttk.Button(playback, text="Show full recording", command=self._reset_replay)
        self.reset_button.pack(side="left", padx=4)
        self.speed = ttk.Combobox(playback, values=[name for name, _ in SPEEDS], state="readonly", width=10)
        self.speed.current(1)
        self.speed.pack(side="left")
        self.playback_label = ttk.Label(playback, text=IDLE_PLAYBACK, style="Muted.TLabel")
        self.playback_label.pack(side="right")
        exports = ttk.Frame(explore)
        exports.pack(fill="x", pady=(6, 0))
        self.export_button = ttk.Button(exports, text="Export predictions…", command=self._export_predictions)
        self.export_button.pack(side="left")
        self.chart_button = ttk.Button(exports, text="Save chart…", command=self._save_chart)
        self.chart_button.pack(side="left", padx=4)

    # ---- user -------------------------------------------------------------
    def set_user(self, user_id, username, store):
        """Attach a signed-in user; predictions are recorded and history shown."""
        self.user_id, self.store = user_id, store
        self.title(f"EMG-ActivityNet • Prediction studio · {username}")
        self._refresh_history()

    def _refresh_history(self):
        self.history.delete(*self.history.get_children())
        if self.store is None:
            return
        self.history_rows = self.store.history(self.user_id)
        for row in self.history_rows:
            self.history.insert("", "end", values=(
                row["recorded_at"].replace("T", " "), Path(row["recording"]).name, Path(row["model"]).name,
                activity_name(row["activity"]), f"{row['confidence']:.1%}", "Yes" if row["accepted"] else "No",
            ))

    def _reload_from_history(self, _event=None):
        selected = self.history.selection()
        if not selected or self.job:
            return
        row = self.history_rows[self.history.index(selected[0])]
        self.model_path = Path(row["model"])
        self.model_label.configure(text=self.model_path.name)
        self.csv_var.set(row["recording"])
        self.status.set("Loaded from history. Press Predict activity to run it again.")

    # ---- state ------------------------------------------------------------
    def csv_path(self):
        value = self.csv_var.get().strip().strip('"')
        return Path(value) if value else None

    def _invalidate(self, *_):
        self._stop_replay_timer()
        self.result = None
        self.replay_classes = []
        self.replay_index = 0
        self._set_result("Ready when you are", "—", "Your recording's activity will appear here.", "ready")
        self.status.set("Ready to predict." if self.csv_path() else "Choose a recording to begin.")
        self.progress["value"] = 0
        for label in self.stat_labels.values():
            label.configure(text="—")
        self.table.delete(*self.table.get_children())
        for canvas, text in (
            (self.signal_canvas, "Load a filtered recording to see its four channels."),
            (self.spectrum_canvas, "Signal frequency content will appear here."),
            (self.timeline_canvas, "Activity and confidence over time will appear here."),
            (self.probability_canvas, "Class probabilities appear after prediction."),
        ):
            canvas.show_placeholder(text)
        self.play_button.configure(text="Play recording")
        self.playback_label.configure(text=IDLE_PLAYBACK)
        self._set_inputs_enabled(self.job is None)
        self._update_export_state()

    def _set_result(self, prediction, confidence, details, state):
        self.prediction_label.configure(text=prediction, foreground=RESULT_COLORS[state])
        self.confidence_label.configure(text=confidence, foreground=RESULT_COLORS[state])
        self.details_label.configure(text=details)

    def _set_inputs_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        for widget in (self.csv_entry, self.csv_button, self.model_button, self.rate_spin):
            widget.configure(state=state)
        self.predict_button.configure(state="normal" if enabled and self.csv_path() else "disabled")
        self.cancel_button.configure(state="disabled" if enabled else "normal")

    def _update_export_state(self):
        ready = self.result is not None and self.job is None
        state = "normal" if ready else "disabled"
        for widget in (self.play_button, self.reset_button, self.export_button):
            widget.configure(state=state)
        self.speed.configure(state="readonly" if ready else "disabled")
        self.chart_button.configure(state="normal" if ready and self.tabs.index("current") < 3 else "disabled")

    # ---- input --------------------------------------------------------------
    def _choose_csv(self):
        path = filedialog.askopenfilename(title="Choose filtered EMG recording", initialdir=self.data_dir, filetypes=[("CSV recordings", "*.csv")])
        if path:
            self.csv_var.set(path)

    def _choose_model(self):
        path = filedialog.askopenfilename(title="Choose trusted saved model", initialdir=self.output_dir, filetypes=[("Model files", "*.joblib")])
        if path:
            self.model_path = Path(path)
            self.model_label.configure(text=self.model_path.name)
            self._invalidate()

    # ---- background job ---------------------------------------------------
    def _start_prediction(self):
        if self.job:
            return
        self._invalidate()
        csv_path, model_path = self.csv_path(), self.model_path
        if not csv_path or not csv_path.is_file():
            self._on_failed("Choose an existing filtered CSV recording.")
            return
        if not model_path.is_file():
            self._on_failed("Saved model not found. Choose a trusted .joblib model.")
            return
        try:
            rate = self.rate_var.get()
        except tk.TclError:
            self._on_failed("Enter a whole-number sampling rate in Hz.")
            return
        token = CancelToken()
        events = self.events

        def work():
            try:
                token.check()
                reject_raw_input(csv_path)
                artifact = load_artifact(model_path)
                token.check()
                result = predict_recording(csv_path, artifact, lambda e: events.put(("progress", e)), token, sample_rate_hz=rate)
                token.check()
                events.put(("finished", result))
            except ExperimentCancelled:
                events.put(("cancelled", None))
            except Exception as error:  # noqa: BLE001 - report worker failures in the UI
                events.put(("failed", f"{type(error).__name__}: {error}"))
            finally:
                events.put(("done", None))

        thread = threading.Thread(target=work, daemon=True)
        self.job = (thread, token)
        self._set_result("Reading your signal…", "—", "Preparing windows and running the saved model.", "ready")
        self.status.set("Prediction in progress…")
        self._set_inputs_enabled(False)
        thread.start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                getattr(self, f"_on_{kind}")(payload)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _on_progress(self, event):
        self.progress["value"] = int(event.get("percent", 0))
        self.status.set("Analyzing prediction windows…")

    def _on_failed(self, message):
        self._set_result("Check your input", "—", message, "failed")
        self.status.set(message)
        self.progress["value"] = 0

    def _on_cancelled(self, _):
        self._invalidate()
        self.status.set("Prediction cancelled. Your input is unchanged.")

    def _on_done(self, _):
        self.job = None
        self._set_inputs_enabled(True)
        self._update_export_state()
        if self.close_when_idle:
            self.destroy()

    def _cancel_prediction(self):
        if self.job:
            self.job[1].cancel()
        self.status.set("Cancelling after the current prediction batch…")
        self.cancel_button.configure(state="disabled")

    def _on_close(self):
        self._stop_replay_timer()
        if self.job:
            self.close_when_idle = True
            self._cancel_prediction()
            self.status.set("Finishing the current prediction batch before closing…")
        else:
            self.destroy()

    # ---- results ------------------------------------------------------------
    def _on_finished(self, result):
        self.result = result
        summary = result.summary
        self.replay_classes = [c.removeprefix("probability_") for c in result.frame.columns if c.startswith("probability_")]
        self.replay_index = len(result.frame)
        accepted = summary["trial_accepted"]
        top = activity_name(summary["trial_prediction"])
        prefix = "Accepted" if accepted else f"Top estimate: {top} · not accepted"
        self._set_result(
            top if accepted else "Low confidence · review",
            f"{summary['trial_confidence']:.1%}",
            f"{prefix} · threshold {summary['confidence_threshold']:.1%}\n{Path(summary['input_csv']).name}",
            "accepted" if accepted else "uncertain",
        )
        recording = result.recording
        self.stat_labels["duration"].configure(text=f"{len(recording.samples) / recording.sample_rate_hz:.1f} s")
        self.stat_labels["rate"].configure(text=f"{recording.sample_rate_hz:,.0f} Hz")
        self.stat_labels["windows"].configure(text=f"{len(result.frame):,}")
        self.progress["value"] = 100
        self.status.set("Prediction complete. Explore the recording below. Timing follows aligned acquisition row order.")
        self.spectrum_canvas.plot_spectrum(recording)
        self.table_rows = [
            self.table.insert("", "end", values=(f"{entry.window_end_s:.2f}", activity_name(entry.predicted_activity), f"{entry.confidence:.1%}", activity_name(entry.smoothed_activity), "Yes" if entry.accepted else "No"))
            for entry in result.frame.itertuples()
        ]
        self._show_full_recording()
        if self.store is not None:
            self.store.add_prediction(self.user_id, summary, self.model_path)
            self._refresh_history()

    def _show_full_recording(self):
        frame = self.result.frame
        self.signal_canvas.plot_signals(self.result.recording)
        self.timeline_canvas.plot_timeline(frame, self.replay_classes, self.result.summary["confidence_threshold"])
        values = frame[[f"probability_{name}" for name in self.replay_classes]].mean().to_numpy()
        self.probability_canvas.plot_probabilities(self.replay_classes, values)
        for row in self.table_rows:
            self.table.reattach(row, "", "end")
        self._update_export_state()

    # ---- playback -----------------------------------------------------------
    def _stop_replay_timer(self):
        if self.replay_after is not None:
            self.after_cancel(self.replay_after)
            self.replay_after = None

    def _interval_ms(self):
        frame = self.result.frame
        hop = float(frame.window_end_s.iloc[1] - frame.window_end_s.iloc[0]) if len(frame) > 1 else 0.5
        multiplier = SPEEDS[self.speed.current()][1]
        return max(1, round(1000 * hop / multiplier)) if multiplier else 1

    def _toggle_replay(self):
        if self.result is None:
            return
        if self.replay_after is not None:
            self._stop_replay_timer()
            self.play_button.configure(text="Resume recording")
            return
        if self.replay_index >= len(self.result.frame):
            self.replay_index = 0
            for row in self.table.get_children():
                self.table.detach(row)
            self.timeline_canvas.show_placeholder("Playback begins with the first prediction window.")
            self.probability_canvas.show_placeholder("Window probabilities appear during playback.")
        self.play_button.configure(text="Pause recording")
        self.replay_after = self.after(self._interval_ms(), self._advance_replay)

    def _advance_replay(self):
        self.replay_after = None
        frame = self.result.frame
        if self.replay_index >= len(frame):
            return
        self.replay_index += 1
        entry = frame.iloc[self.replay_index - 1]
        self.signal_canvas.plot_signals(self.result.recording, float(entry.window_end_s))
        self.timeline_canvas.plot_timeline(frame.iloc[: self.replay_index], self.replay_classes, self.result.summary["confidence_threshold"])
        self.probability_canvas.plot_probabilities(self.replay_classes, entry[[f"probability_{n}" for n in self.replay_classes]].to_numpy(dtype=float), "Current window probabilities")
        self.table.reattach(self.table_rows[self.replay_index - 1], "", "end")
        self.playback_label.configure(text=f"Recorded playback · {entry.window_end_s:.1f} s · {self.replay_index}/{len(frame)} windows")
        if self.replay_index == len(frame):
            self.play_button.configure(text="Play again")
        else:
            self.replay_after = self.after(self._interval_ms(), self._advance_replay)

    def _reset_replay(self):
        self._stop_replay_timer()
        if self.result is not None:
            self.replay_index = len(self.result.frame)
            self._show_full_recording()
        self.play_button.configure(text="Play recording")
        self.playback_label.configure(text=IDLE_PLAYBACK)

    # ---- export -------------------------------------------------------------
    def _export_predictions(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(title="Export predictions and summary", initialdir=self.output_dir, initialfile="predictions.csv", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            target = Path(path).with_suffix(".csv")
            target.parent.mkdir(parents=True, exist_ok=True)
            self.result.frame.to_csv(target, index=False)
            target.with_suffix(".json").write_text(json.dumps(self.result.summary, indent=2), encoding="utf-8")
            self.status.set(f"Exported {target.name} and {target.with_suffix('.json').name}.")
        except OSError as error:
            self.status.set(f"Export failed: {error}")

    def _save_chart(self):
        canvases = (self.signal_canvas, self.spectrum_canvas, self.timeline_canvas, None, None)
        canvas = canvases[self.tabs.index("current")]
        if self.result is None or canvas is None:
            return
        path = filedialog.asksaveasfilename(title="Save visible chart", initialdir=self.output_dir, initialfile="prediction_chart.png", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            try:
                target = Path(path).with_suffix(".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                canvas.figure.savefig(target, dpi=160, facecolor="white")
                self.status.set(f"Saved {target.name}.")
            except OSError as error:
                self.status.set(f"Chart export failed: {error}")


def main():
    window = MainWindow()
    window.withdraw()
    store = UserStore(ROOT / "users.sqlite3")
    dialog = LoginDialog(window, store)
    window.wait_window(dialog)
    if dialog.result is None:
        window.destroy()
        return
    window.set_user(*dialog.result, store)
    window.deiconify()
    window.mainloop()


if __name__ == "__main__":
    main()
