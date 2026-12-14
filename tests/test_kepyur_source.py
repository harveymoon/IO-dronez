"""KepyurSource against a stand-in for kp_live that writes the fork's --frame-header format."""

import sys
import textwrap

import numpy as np

from air65.video import KepyurSource

FAKE = textwrap.dedent("""
    import struct, sys, time
    out = sys.stdout.buffer
    H = struct.Struct("<4sIIQqII")
    for seq in range(30):
        w, h = (720, 484) if seq < 20 else (360, 242)   # size changes mid-stream
        px = bytes([seq, 100, 200, 0]) * (w * h)         # rgb0: R=seq, G=100, B=200
        out.write(H.pack(b"KPF1", w, h, seq, time.perf_counter_ns(), 1 if seq >= 5 else 0, 0) + px)
        out.flush()
        time.sleep(0.005)
    time.sleep(30)  # like kp_live: keeps running until stopped
""")


def test_header_frames_sizes_and_stop(tmp_path):
    script = tmp_path / "fake_kp_live.py"
    script.write_text(FAKE)
    frames = []
    src = KepyurSource("", 0, cmd=[sys.executable, str(script)])
    src.on_frame(frames.append)
    with src:
        for _ in range(200):
            if len(frames) >= 30:
                break
            src.wait_next(frames[-1].seq if frames else -1, timeout=0.1)
    assert src.error is None, src.error
    assert len(frames) == 30
    assert frames[0].image.shape == (484, 720, 3) and frames[-1].image.shape == (242, 360, 3)
    assert tuple(frames[7].image[0, 0]) == (200, 100, 7)   # BGR
    assert src.locked and src.last_seq == 29
    assert 0 <= src.pipe_ns < 50_000_000
    assert all(b.t_ns >= a.t_ns for a, b in zip(frames, frames[1:]))
    assert src.proc.poll() is not None  # stopped
