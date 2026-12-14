import json

import numpy as np

from air65 import latency
from air65.log import FlightLog
from air65.timing import Ticker, now_ns
from air65.video import Frame


def synth_recording(delay_ms=72.0, n=40, frame_ms=16.683):
    """A fake 60 fps feed that shows each switch delay_ms late, with sensor noise."""
    rng = np.random.default_rng(1)
    rec = latency.Recording((0, 0, 8, 8))
    t, state, events = 0.0, 0, []
    for i in range(n):
        t += rng.uniform(300, 800)
        state = 1 - state
        events.append((t, state))
    rec.events = [(int(te * 1e6), s) for te, s in events]
    ft = rng.uniform(0, frame_ms)
    while ft < t + 1000:
        shown = 0
        for te, s in events:
            if te + delay_ms <= ft:
                shown = s
        img = np.full((8, 8, 3), 200 if shown else 40, np.uint8)
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        rec.add_frame(int(ft * 1e6), img)
        ft += frame_ms
    return rec


def test_latency_analysis_recovers_delay():
    res = latency.analyse(synth_recording(72.0))
    assert res["ok"], res
    assert res["misses"] == 0
    # frames arrive every 16.7 ms, so the measured delay is the true one plus 0..16.7 ms
    assert 72.0 <= res["min_ms"] and res["max_ms"] <= 72.0 + 16.8
    assert 76 < res["median_ms"] < 85


def test_latency_analysis_flags_no_contrast():
    rec = synth_recording()
    rec.frames = [(t, np.full_like(c, 100.0)) for t, c in rec.frames]
    assert not latency.analyse(rec)["ok"]


def test_ticker_holds_100hz():
    tk = Ticker(100.0)
    ts = [tk.wait() for _ in range(101)]
    actual = []
    for _ in range(100):
        tk.wait()
        actual.append(now_ns())
    iv = np.diff(actual) / 1e6
    assert abs(np.median(iv) - 10.0) < 0.1
    assert np.percentile(iv, 99) < 11.0, np.percentile(iv, 99)
    assert tk.overruns == 0


def test_flight_log_writes_streams_and_video(tmp_path):
    class FakeSource:
        def on_frame(self, fn):
            self.fn = fn
    log = FlightLog(tmp_path, "unit", {"x": 1})
    src = FakeSource()
    log.record_video(src)
    on_sent, on_telem = log.link_hooks()
    for i in range(30):
        src.fn(Frame(i + 1, now_ns(), np.full((120, 160, 3), i * 8, np.uint8)))
        on_sent(now_ns(), now_ns(), [1500.0, 1500.0, 1000.0, 1500.0, 1000.0], False)
    log.close(note="done")
    d = log.dir
    assert (d / "video.avi").stat().st_size > 0
    assert len((d / "frames.csv").read_text().splitlines()) == 31
    assert len((d / "sticks.csv").read_text().splitlines()) == 31
    meta = json.loads((d / "meta.json").read_text())
    assert meta["summary"]["video_frames_written"] == 30 and meta["x"] == 1
