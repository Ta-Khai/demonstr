"""Conservative live confirmation gate for the frozen rig XYZ policy."""
from collections import deque
import numpy as np

GUARD = 1023
STATUS_COUNTERS = ("overrun_observations", "queue_drops", "fifo_risk_observations")


class RigGate:
    def __init__(self, max_pending=128):
        self.pending = deque()
        self.max_pending = max_pending
        self.last_status_position = -1
        self.previous_status = None
        self.previous_status_position = 0
        self.risk_until = -1
        self.xy_warning_until = -1

    def offer(self, window, enqueued_at):
        reasons = []
        if window.start_sample <= self.risk_until:
            reasons.append("QC guard before window")
        if window.clipped or window.range_flags[:, 2].any():
            reasons.append("Z near range")
        if np.ptp(window.raw) == 0:
            reasons.append("Constant signed Z")
        warning = bool(window.range_flags[:, :2].any() or window.start_sample <= self.xy_warning_until)
        self.pending.append({"window": window, "enqueued_at": enqueued_at,
                             "reasons": reasons, "xy_warning": warning})
        if len(self.pending) > self.max_pending:
            oldest = self.pending.popleft()
            oldest["reasons"].append("QC status confirmation queue limit reached")
            return oldest
        return None

    def fault(self, position, reason):
        self.risk_until = max(self.risk_until, position + GUARD)
        for item in self.pending:
            window = item["window"]
            if window.start_sample-GUARD <= position <= window.end_sample+GUARD:
                item["reasons"].append(reason)

    def xy_warning(self, position):
        self.xy_warning_until = max(self.xy_warning_until, position + GUARD)
        for item in self.pending:
            window = item["window"]
            if window.start_sample-GUARD <= position <= window.end_sample+GUARD:
                item["xy_warning"] = True

    def status(self, position, report):
        if self.previous_status is not None:
            changed = [key for key in STATUS_COUNTERS
                       if report.get(key) != self.previous_status.get(key)]
            if changed:
                lo, hi = self.previous_status_position, position
                self.risk_until = max(self.risk_until, hi + GUARD)
                for item in self.pending:
                    window = item["window"]
                    if window.start_sample-GUARD <= hi and window.end_sample+GUARD >= lo:
                        item["reasons"].append("Device status interval: " + ",".join(changed))
        self.previous_status, self.previous_status_position = report, position
        self.last_status_position = position

    def ready(self, current_position):
        ready = []
        while self.pending:
            item = self.pending[0]
            end = item["window"].end_sample
            if current_position < end + GUARD or self.last_status_position < end + GUARD:
                break
            ready.append(self.pending.popleft())
        return ready

    def finish(self):
        pending = list(self.pending)
        self.pending.clear()
        for item in pending:
            item["reasons"].append("QC lookahead or following status unavailable at Stop/EOF")
        return pending
