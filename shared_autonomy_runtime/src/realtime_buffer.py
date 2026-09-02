from dataclasses import dataclass
from threading import Lock

import numpy as np


@dataclass(frozen=True)
class RealtimeSnapshot:
    timestamp: float
    elapsed_time: float
    force: np.ndarray
    delta_force: np.ndarray
    tcp_position: np.ndarray
    force_history: np.ndarray
    dforce_history: np.ndarray
    tcp_history: np.ndarray
    sample_count: int
    state: str


class RealtimeBuffer:
    """Thread-safe 100 Hz observer buffer for Module 1/2 inference."""

    def __init__(self, history_steps=50, sample_rate_hz=100.0):
        self.history_steps = int(history_steps)
        self.sample_rate_hz = float(sample_rate_hz)
        self._lock = Lock()
        self._timestamps = []
        self._elapsed = []
        self._forces = []
        self._dforces = []
        self._tcp_positions = []
        self._last_force = None
        self._start_time = None
        self._sample_count_total = 0

    def append(self, timestamp, tcp_position, force, elapsed_time=None):
        timestamp = float(timestamp)
        tcp_position = np.asarray(tcp_position, dtype=np.float32).reshape(3)
        force = np.asarray(force, dtype=np.float32).reshape(3)

        with self._lock:
            if self._start_time is None:
                self._start_time = timestamp
            if elapsed_time is None:
                elapsed_time = timestamp - self._start_time
            dforce = np.zeros(3, dtype=np.float32)
            if self._last_force is not None:
                dforce = force - self._last_force
            self._last_force = force.copy()

            self._timestamps.append(timestamp)
            self._elapsed.append(float(elapsed_time))
            self._forces.append(force)
            self._dforces.append(dforce)
            self._tcp_positions.append(tcp_position)
            self._sample_count_total += 1

            max_len = self.history_steps * 4 + 1
            if len(self._forces) > max_len:
                self._timestamps = self._timestamps[-max_len:]
                self._elapsed = self._elapsed[-max_len:]
                self._forces = self._forces[-max_len:]
                self._dforces = self._dforces[-max_len:]
                self._tcp_positions = self._tcp_positions[-max_len:]

    def snapshot(self):
        with self._lock:
            if len(self._forces) == 0:
                return None
            sample_count = self._sample_count_total
            state = "HUMAN_GUIDED" if sample_count >= self.history_steps else "WARMUP"
            force_history = np.asarray(self._forces[-self.history_steps:], dtype=np.float32)
            dforce_history = np.asarray(self._dforces[-self.history_steps:], dtype=np.float32)
            tcp_history = np.asarray(self._tcp_positions[-self.history_steps:], dtype=np.float32)
            return RealtimeSnapshot(
                timestamp=self._timestamps[-1],
                elapsed_time=self._elapsed[-1],
                force=self._forces[-1].copy(),
                delta_force=self._dforces[-1].copy(),
                tcp_position=self._tcp_positions[-1].copy(),
                force_history=force_history,
                dforce_history=dforce_history,
                tcp_history=tcp_history,
                sample_count=sample_count,
                state=state,
            )

    def reset_history(self):
        with self._lock:
            self._timestamps = []
            self._elapsed = []
            self._forces = []
            self._dforces = []
            self._tcp_positions = []
            self._last_force = None
            self._start_time = None
            self._sample_count_total = 0

    def tcp_history(self, steps):
        with self._lock:
            return np.asarray(self._tcp_positions[-int(steps):], dtype=np.float32)

    def recent_force_window(self, duration_s):
        count = max(1, int(round(float(duration_s) * self.sample_rate_hz)))
        with self._lock:
            return np.asarray(self._forces[-count:], dtype=np.float32)
