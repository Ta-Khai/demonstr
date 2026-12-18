from dataclasses import dataclass
from collections import deque
import numpy as np


@dataclass
class Window:
    id: int
    segment: int
    start_sample: int
    end_sample: int
    t0_us: int
    t1_us: int
    raw: np.ndarray
    clipped: bool
    nominal_xyz: np.ndarray | None = None
    corrected_xyz: np.ndarray | None = None
    sequences: np.ndarray | None = None
    range_flags: np.ndarray | None = None
    timestamps_us: np.ndarray | None = None


class Windows:
    def __init__(self, n, stride, axis, range_g):
        self.n, self.stride, self.axis, self.range = n, stride, axis, range_g
        self.rows = []
        self.segment = 1
        self.total = self.seg_total = self.covered = self.id = 0
        self.tails = deque(maxlen=1000)
        self.tail_total = 0

    def boundary(self):
        tail = self.seg_total - self.covered
        closed = None
        if self.seg_total:
            closed = {"segment": self.segment, "uncovered_tail_samples": tail}
            self.tails.append(closed)
            self.tail_total += tail
        self.rows.clear()
        self.segment += 1
        self.seg_total = self.covered = 0
        return closed

    def add(self, t, xyz, clipped=None, *, nominal=None, corrected=None, seq=None, range_flags=None):
        self.total += 1
        self.seg_total += 1
        self.rows.append((t, xyz, clipped, nominal, corrected, seq, range_flags))
        if len(self.rows) < self.n:
            return None
        self.id += 1
        raw = np.array([r[1][self.axis] for r in self.rows], np.float32)
        clipped = any(bool(r[2]) for r in self.rows) or (self.range is not None and bool(np.any(np.abs(raw) >= self.range * 0.99)))
        w = Window(self.id, self.segment, self.total-self.n+1, self.total,
                   self.rows[0][0], self.rows[-1][0], raw, clipped)
        if nominal is not None:
            w.nominal_xyz = np.asarray([r[3] for r in self.rows], dtype=np.float64)
            w.corrected_xyz = np.asarray([r[4] for r in self.rows], dtype=np.float64)
            w.sequences = np.asarray([r[5] for r in self.rows], dtype=np.uint32)
            w.range_flags = np.asarray([r[6] for r in self.rows], dtype=bool)
            w.timestamps_us = np.asarray([r[0] for r in self.rows], dtype=np.int64)
        self.covered = self.seg_total
        del self.rows[:self.stride]
        return w
