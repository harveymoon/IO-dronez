"""Clock and fixed-rate loop for Windows.

Every timestamp in the project is `now_ns()`: QueryPerformanceCounter through perf_counter_ns,
monotonic and sub-microsecond. Python 3.11+ on Windows sleeps with a high-resolution waitable
timer, so `time.sleep` is good to about 1 ms; the Ticker sleeps until shortly before each
deadline, then spins the rest, which holds a 100 Hz loop to well under 0.1 ms of jitter.
"""

from __future__ import annotations

import ctypes
import os
import time

now_ns = time.perf_counter_ns


def set_timer_resolution_1ms() -> None:
    """Ask Windows for a 1 ms system tick (helps sleeps in threads we don't control)."""
    if os.name == "nt":
        ctypes.windll.winmm.timeBeginPeriod(1)


def set_console_title(title: str) -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleTitleW(title)


class Ticker:
    """Fires at a fixed rate on an absolute schedule (no drift). If a tick is missed by more than
    a whole period, the schedule jumps forward and the miss is counted in `overruns`."""

    def __init__(self, rate_hz: float, spin_ns: int = 1_500_000) -> None:
        self.period_ns = int(round(1e9 / rate_hz))
        self.spin_ns = spin_ns
        self.next_ns = now_ns() + self.period_ns
        self.overruns = 0

    def wait(self) -> int:
        """Block until the next tick; returns the tick's scheduled time in ns."""
        target = self.next_ns
        remaining = target - now_ns()
        if remaining > self.spin_ns:
            time.sleep((remaining - self.spin_ns) / 1e9)
        while now_ns() < target:
            time.sleep(0)  # yields the GIL, so a spinning sender doesn't starve the video thread
        self.next_ns += self.period_ns
        late = now_ns() - self.next_ns
        if late > 0:
            skipped = late // self.period_ns + 1
            self.overruns += skipped
            self.next_ns += skipped * self.period_ns
        return target
