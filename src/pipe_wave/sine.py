"""Standalone speaker signal generator: ``uv run python -m pipe_wave.sine``."""

import math
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44_100
MAX_AMPLITUDE = 1.0


def normalized_amplitudes(tones: list[tuple[float, float]]) -> list[float]:
    """Return each tone's effective output amplitude under the mixer limit."""
    scale = 1 / max(1.0, sum(amplitude for _, amplitude in tones))
    return [amplitude * scale for _, amplitude in tones]


def cycle_frequency(start, end, step, duration_samples, positions, smooth, up_down):
    """Return cycle frequencies at one or more sample positions."""
    if smooth:
        fraction = (positions % duration_samples) / duration_samples
        if up_down:
            fraction = 1 - np.abs(2 * fraction - 1)
        return start + (end - start) * fraction
    count = math.floor((end - start) / step + 1e-12) + 1
    period = 2 * (count - 1) if up_down and count > 1 else count
    index = (positions // duration_samples) % period
    if up_down and count > 1:
        index = np.minimum(index, period - index)
    return start + step * index


@dataclass(frozen=True)
class Profile:
    """One pass through unordered pairs on the dashboard's microhertz grid."""

    start: float
    end: float
    step: float
    amplitude: float
    seconds: float

    def __post_init__(self) -> None:
        if not 0 <= self.start <= self.end <= 2000:
            raise ValueError("Start must be between 0 Hz and the end frequency (up to 2000 Hz).")
        if not 0.000001 <= self.step <= 2000 or not 0 <= self.amplitude <= 1:
            raise ValueError("Use a positive step and amplitude between 0 and 1.")
        if not 1 / SAMPLE_RATE <= self.seconds <= 3600:
            raise ValueError("Each pair must last at least one sample and at most one hour.")

    @property
    def dwell(self) -> int:
        return round(self.seconds * SAMPLE_RATE)

    @property
    def count(self) -> int:
        first = round(self.start * 1e6)
        span = round(self.end * 1e6) - first
        n = 1 + span // round(self.step * 1e6) + int(first > 0)
        return n * (n + 1) // 2

    def frequency(self, index: int) -> float:
        if index == 0:
            return 0.0
        first = round(self.start * 1e6)
        return (first + (index - int(first > 0)) * round(self.step * 1e6)) / 1e6

    def pair(self, index: int) -> tuple[float, float]:
        # Group by higher frequency, without allocating the full pair matrix.
        high = (math.isqrt(8 * index + 1) - 1) // 2
        low = index - high * (high + 1) // 2
        return self.frequency(low), self.frequency(high)

    def tones(self, index: int) -> list[tuple[float, float]]:
        return [(frequency, self.amplitude) for frequency in self.pair(index)]


class SpeakerSignal:
    """Generate bounded multitone audio with stepped or smooth cycling."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tones = [(100.0, 0.02)]
        self.phases = [0.0]
        self.enabled = False
        self.sweep = None
        self.profile: Profile | None = None
        self.profile_samples = 0

    def start_profile(self, profile: Profile) -> None:
        with self.lock:
            self.sweep = None
            self.profile = profile
            self.profile_samples = 0
            self.enabled = True

    def set_tones(self, tones: list[tuple[float, float]]) -> None:
        if any(not all(math.isfinite(v) for v in t) or not 0 <= t[0] <= 2000 or not 0 <= t[1] <= 1 for t in tones):
            raise ValueError("Frequency must be 0–2000 Hz, amplitude 0–1, and all values finite.")
        with self.lock:
            self.tones = list(tones)
            self.phases = (self.phases + [0.0] * len(tones))[:len(tones)]

    def remove_tone(self, index: int) -> None:
        """Remove a mixer channel while preserving the other oscillators."""
        with self.lock:
            self.tones.pop(index)
            self.phases.pop(index)
            if self.sweep is not None:
                selected, start, end, step, dwell, elapsed, smooth, up_down = self.sweep
                if index == selected:
                    self.sweep = None
                elif index < selected:
                    self.sweep = (selected - 1, start, end, step, dwell, elapsed, smooth, up_down)

    def start_sweep(self, index: int, start: float, end: float, step: float, duration: float, *, smooth: bool = False, up_down: bool = False) -> None:
        if not all(math.isfinite(v) for v in (start, end, step, duration)) or not 0 <= start <= end <= 2000 or step <= 0 or duration < 1 / SAMPLE_RATE:
            raise ValueError("Use 0–2000 Hz, end ≥ start, positive step and duration of at least one sample.")
        with self.lock:
            if not 0 <= index < len(self.tones):
                raise ValueError("Select a tone to sweep.")
            self.profile = None
            self.sweep = (index, start, end, step, round(duration * SAMPLE_RATE), 0, smooth, up_down)
            self.enabled = True

    def render(self, frames: int) -> np.ndarray:
        with self.lock:
            signal = np.zeros(frames)
            if not self.enabled:
                return signal
            if self.profile is not None:
                profile = self.profile
                dwell = profile.dwell
                total = profile.count * dwell
                offset = 0
                while offset < frames and self.profile_samples < total:
                    pair, position = divmod(self.profile_samples, dwell)
                    size = min(frames - offset, dwell - position)
                    times = (position + np.arange(size)) / SAMPLE_RATE
                    signal[offset:offset + size] = combined_waveform(profile.tones(pair), times)
                    offset += size
                    self.profile_samples += size
                self.enabled = self.profile_samples < total
                return signal
            amplitudes = normalized_amplitudes(self.tones)
            for i, (frequency, _amplitude) in enumerate(self.tones):
                if self.sweep is not None and i == self.sweep[0]:
                    selected, start, end, step, dwell, elapsed, smooth, up_down = self.sweep
                    positions = elapsed + np.arange(frames)
                    frequencies = cycle_frequency(start, end, step, dwell, positions, smooth, up_down)
                    increments = 2 * np.pi * frequencies / SAMPLE_RATE
                    phases = self.phases[i] + np.concatenate(([0.0], np.cumsum(increments[:-1])))
                    signal += amplitudes[i] * np.sin(phases)
                    self.phases[i] = (phases[-1] + increments[-1]) % (2 * np.pi)
                    self.sweep = (selected, start, end, step, dwell, elapsed + frames, smooth, up_down)
                else:
                    increment = 2 * np.pi * frequency / SAMPLE_RATE
                    signal += amplitudes[i] * np.sin(self.phases[i] + increment * np.arange(frames))
                    self.phases[i] = (self.phases[i] + increment * frames) % (2 * np.pi)
            return signal

    def callback(self, outdata, frames, time, status) -> None:
        if status:
            print(status)
        outdata[:] = self.render(frames)[:, None]


def combined_waveform(tones: list[tuple[float, float]], time_seconds: np.ndarray) -> np.ndarray:
    """Preview the zero-phase combined signal at times measured in seconds."""
    if not tones:
        return np.zeros_like(time_seconds, dtype=float)
    result = np.zeros_like(time_seconds, dtype=float)
    for (frequency, _amplitude), amplitude in zip(tones, normalized_amplitudes(tones)):
        result += amplitude * np.sin(2 * np.pi * frequency * time_seconds)
    return result


def main() -> None:
    import sys
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PySide6.QtCore import QSignalBlocker, Qt, QTimer
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
        QLabel, QMessageBox, QPushButton, QScrollArea, QSlider, QTabWidget, QVBoxLayout, QWidget,
    )

    application = QApplication.instance() or QApplication(sys.argv)
    source = SpeakerSignal()

    class Dashboard(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Speaker signal generator")
            self.resize(800, 800)
            self.rows = []
            layout = QVBoxLayout(self)
            layout.addWidget(QLabel("Start with the physical amplifier volume low."))

            waveform_figure = Figure(figsize=(7, 2.4), layout="constrained")
            self.waveform_canvas = FigureCanvasQTAgg(waveform_figure)
            waveform_ax = waveform_figure.subplots()
            waveform_ax.set_title("Combined tone waveform (static preview)")
            self.waveform_ax = waveform_ax
            waveform_ax.set_xlabel("Time (ms)")
            waveform_ax.set_ylabel("Amplitude")
            waveform_ax.set_ylim(-1.05, 1.05)
            waveform_ax.grid(True, alpha=0.3)
            self.waveform_line, = waveform_ax.plot([], [])
            layout.addWidget(self.waveform_canvas)
            window_layout = QHBoxLayout()
            window_layout.addWidget(QLabel("Time window (ms)"))
            self.time_window = self.spin(20.0, 0.01, 1000.0, 2)
            self.time_window.setSingleStep(1.0)
            window_layout.addWidget(self.time_window)
            window_layout.addStretch()
            layout.addLayout(window_layout)
            self.time_window.valueChanged.connect(self.update_waveform)

            header = QHBoxLayout()
            for title in ("Frequency (Hz)", "Mix level (0–1)", "Output level", ""):
                header.addWidget(QLabel(title), 1 if title else 0)
            layout.addLayout(header)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            self.row_container = QWidget()
            self.row_layout = QVBoxLayout(self.row_container)
            self.row_layout.addStretch()
            scroll.setWidget(self.row_container)
            layout.addWidget(scroll)

            add_button = QPushButton("Add tone")
            add_button.clicked.connect(lambda: self.add_tone((100.0, 0.02)))
            layout.addWidget(add_button)

            modes = QTabWidget()
            layout.addWidget(modes)
            sweep_group = QWidget()
            modes.addTab(sweep_group, "Frequency cycle")
            sweep_form = QFormLayout(sweep_group)
            self.sweep_tone = QComboBox()
            sweep_form.addRow("Tone to cycle", self.sweep_tone)
            self.smooth_sweep = QCheckBox("Smooth frequency glide")
            sweep_form.addRow(self.smooth_sweep)
            self.sweep_direction = QComboBox()
            self.sweep_direction.addItem("Return to start", False)
            self.sweep_direction.addItem("Go up and down", True)
            sweep_form.addRow("Cycle direction", self.sweep_direction)
            self.sweep_fields = []
            for label, value, minimum, maximum, decimals in (
                ("Start (Hz)", 50, 0, 2000, 6),
                ("End (Hz)", 500, 0, 2000, 6),
                ("Step (Hz)", 5, 0.000001, 2000, 6),
                ("Seconds per step", 1, 0.001, 3600, 3),
            ):
                field = self.spin(value, minimum, maximum, decimals)
                self.sweep_fields.append(field)
                sweep_form.addRow(label, field)
            def update_sweep_mode(smooth):
                self.sweep_fields[2].setEnabled(not smooth)
                sweep_form.labelForField(self.sweep_fields[3]).setText(
                    "Seconds per cycle" if smooth else "Seconds per step"
                )

            self.smooth_sweep.toggled.connect(update_sweep_mode)
            sweep_form.addRow(QLabel("Repeats until stopped; other tones continue playing."))
            sweep_button = QPushButton("Start sweep")
            sweep_button.clicked.connect(self.start_sweep)
            sweep_form.addRow(sweep_button)

            profile_tab = QWidget()
            modes.addTab(profile_tab, "Pair profiling")
            form = QFormLayout(profile_tab)
            form.addRow(QLabel("Includes 0 Hz (silent) and equal pairs. Plays each pair once."))
            self.profile_fields = []
            for label, value, minimum, maximum, decimals in (
                ("Start (Hz)", 0, 0, 2000, 6),
                ("End (Hz)", 500, 0, 2000, 6),
                ("Step (Hz)", 5, 0.000001, 2000, 6),
                ("Amplitude per tone", 0.02, 0, 1, 4),
                ("Seconds per pair", 2, 0.001, 3600, 3),
            ):
                field = self.spin(value, minimum, maximum, decimals)
                field.valueChanged.connect(self.profile_estimate)
                self.profile_fields.append(field)
                form.addRow(label, field)
            self.estimate = QLabel()
            form.addRow(self.estimate)
            self.profile_button = QPushButton("Start profile")
            self.profile_button.clicked.connect(self.start_profile)
            form.addRow(self.profile_button)
            self.profile_estimate()
            self.preview_pair = None

            controls = QHBoxLayout()
            for text, handler in (
                ("Play tones", self.play),
                ("Stop output", self.stop),
            ):
                button = QPushButton(text)
                button.clicked.connect(handler)
                controls.addWidget(button)
            layout.addLayout(controls)
            self.status = QLabel("Output off")
            layout.addWidget(self.status)
            self.add_tone((100.0, 0.02))

            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_status)
            self.timer.start(100)

        @staticmethod
        def spin(value, minimum, maximum, decimals):
            field = QDoubleSpinBox()
            field.setDecimals(decimals)
            field.setRange(minimum, maximum)
            field.setValue(value)
            field.setKeyboardTracking(False)
            return field

        def add_tone(self, tone):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            fields = [
                self.spin(tone[0], 0, 2000, 6),
                self.spin(tone[1], 0, 1, 4),
            ]
            frequency_slider = QSlider(Qt.Orientation.Horizontal)
            frequency_slider.setRange(0, 20000)
            frequency_slider.setValue(round(tone[0] * 10))
            row_layout.addWidget(frequency_slider, 2)
            row_layout.addWidget(fields[0])
            frequency_slider.valueChanged.connect(
                lambda value: fields[0].setValue(value / 10)
            )
            def update_frequency_slider(value):
                with QSignalBlocker(frequency_slider):
                    frequency_slider.setValue(round(value * 10))

            fields[0].valueChanged.connect(update_frequency_slider)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 10000)
            slider.setValue(round(tone[1] * 10000))
            row_layout.addWidget(slider, 2)
            row_layout.addWidget(fields[1])
            slider.valueChanged.connect(lambda value: fields[1].setValue(value / 10000))
            fields[1].valueChanged.connect(lambda value: slider.setValue(round(value * 10000)))
            output_level = QLabel()
            output_level.setMinimumWidth(100)
            row_layout.addWidget(output_level)
            remove = QPushButton("X")
            remove.setFixedWidth(36)
            row_layout.addWidget(remove)
            self.row_layout.insertWidget(self.row_layout.count() - 1, row)
            self.rows.append((row, fields, output_level, frequency_slider))
            self.sweep_tone.addItem(f"Tone {len(self.rows)}", row)
            remove.clicked.connect(lambda: self.remove_tone(row))
            for field in fields:
                field.valueChanged.connect(self.sync_tones)
            self.sync_tones()

        def remove_tone(self, row):
            index = next(i for i, item in enumerate(self.rows) if item[0] is row)
            source.remove_tone(index)
            self.sweep_tone.removeItem(index)
            for i in range(self.sweep_tone.count()):
                self.sweep_tone.setItemText(i, f"Tone {i + 1}")
            self.rows = [item for item in self.rows if item[0] is not row]
            self.row_layout.removeWidget(row)
            row.deleteLater()
            self.sync_tones()

        def sync_tones(self, *_args):
            tones = [tuple(field.value() for field in fields) for _, fields, _, _ in self.rows]
            source.set_tones(tones)
            for (_, _, label, _), amplitude in zip(self.rows, normalized_amplitudes(tones)):
                label.setText(f"{amplitude:.4f}")
            self.update_waveform()

        def update_waveform(self, *_args):
            window_ms = self.time_window.value()
            sample_count = max(1000, math.ceil(window_ms * SAMPLE_RATE / 1000) + 1)
            time_ms = np.linspace(0, window_ms, sample_count)
            with source.lock:
                tones = list(source.tones)
                if source.profile is not None and source.enabled:
                    tones = source.profile.tones(source.profile_samples // source.profile.dwell)
            self.waveform_line.set_data(time_ms, combined_waveform(tones, time_ms / 1000))
            self.waveform_ax.set_xlim(0, window_ms)
            self.waveform_canvas.draw_idle()

        def profile_settings(self) -> Profile:
            return Profile(*(field.value() for field in self.profile_fields))

        def profile_estimate(self) -> None:
            try:
                profile = self.profile_settings()
            except ValueError as exc:
                self.estimate.setText(str(exc))
                self.profile_button.setEnabled(False)
                return
            seconds = profile.count * profile.dwell / SAMPLE_RATE
            level = min(profile.amplitude, 0.5)
            self.estimate.setText(
                f"{profile.count:,} pairs  ·  {seconds:,.3f} s total  ·  {level:g} output per tone"
            )
            self.profile_button.setEnabled(True)

        def start_profile(self) -> None:
            source.start_profile(self.profile_settings())
            self.preview_pair = None
            self.update_status()

        def play(self):
            with source.lock:
                source.profile = None
                source.sweep = None
                source.enabled = True
            self.update_waveform()
            self.status.setText("Playing tones" if self.rows else "No tones to play")

        def start_sweep(self):
            try:
                source.start_sweep(
                    self.sweep_tone.currentIndex(),
                    *(field.value() for field in self.sweep_fields),
                    smooth=self.smooth_sweep.isChecked(),
                    up_down=self.sweep_direction.currentData(),
                )
                self.status.setText("Sweep running")
                self.update_waveform()
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid sweep", str(exc))

        def stop(self):
            with source.lock:
                source.enabled = False
                source.sweep = None
                source.profile = None
            self.status.setText("Output off")
            self.update_waveform()

        def update_status(self):
            with source.lock:
                sweep = source.sweep
                enabled = source.enabled
                profile = source.profile
                samples = source.profile_samples
            if profile is not None:
                if not enabled:
                    self.status.setText(f"Profile complete — {profile.count:,} pairs — output off")
                    if self.preview_pair is not None:
                        self.preview_pair = None
                        self.update_waveform()
                    return
                index = samples // profile.dwell
                if index != self.preview_pair:
                    self.preview_pair = index
                    self.update_waveform()
                low, high = profile.pair(index)
                remaining = (profile.count * profile.dwell - samples) / SAMPLE_RATE
                self.status.setText(
                    f"Pair {index + 1:,} of {profile.count:,}  ·  {low:.10g} + {high:.10g} Hz"
                    f"  ·  {remaining:,.1f} s remaining"
                )
                return
            if sweep is not None and enabled:
                selected, start, end, step, dwell, elapsed, smooth, up_down = sweep
                frequency = cycle_frequency(start, end, step, dwell, elapsed, smooth, up_down)
                if selected < len(self.rows):
                    _, fields, _, slider = self.rows[selected]
                    if fields[0].value() != round(frequency, fields[0].decimals()):
                        with QSignalBlocker(fields[0]), QSignalBlocker(slider):
                            fields[0].setValue(frequency)
                            slider.setValue(round(frequency * 10))
                        self.sync_tones()
                self.status.setText(f"Tone {selected + 1} cycling: {frequency:g} Hz")

        def closeEvent(self, event):
            self.stop()
            super().closeEvent(event)

    window = Dashboard()
    try:
        with sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, dtype="float32", callback=source.callback, blocksize=1024):
            window.show()
            application.exec()
    except sd.PortAudioError as exc:
        QMessageBox.critical(window, "Audio output error", str(exc))
    finally:
        window.stop()


if __name__ == "__main__":
    main()
