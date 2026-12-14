"""ElrsLink over pyserial's in-memory loop:// port: what is sent comes straight back to the reader."""

import time

import numpy as np

from air65 import crsf
from air65.link import ARM_CHANNEL, ElrsLink


def run_link(seconds, **kw):
    sent, back = [], []
    link = ElrsLink("loop://", on_sent=lambda tick, done, ch, armed: sent.append((done, ch, armed)),
                    on_telemetry=lambda t, ft, pl, dec: back.append((ft, pl)), **kw)
    return link, sent, back


def test_rate_and_loopback_frames():
    link, sent, back = run_link(1.0)
    with link:
        link.set_sticks(0.5, -0.5, 0.25, 0.0)
        time.sleep(1.0)
    n = len(sent)
    assert 95 <= n <= 135, n  # 1 s at 100 Hz plus the 0.3 s disarm tail
    iv = np.diff([d for d, _, _ in sent]) / 1e6
    assert abs(np.median(iv) - 10.0) < 0.3
    assert np.percentile(iv, 99) < 13.0, np.percentile(iv, 99)
    # frames that came back decode to the sticks we set (AETR order, arm channel low)
    rc = [pl for ft, pl in back if ft == crsf.TYPE_RC_CHANNELS]
    assert rc
    us = [round(crsf.crsf_to_us(v)) for v in crsf.unpack_channels(rc[len(rc) // 2])]
    assert abs(us[0] - 1750) <= 2 and abs(us[1] - 1250) <= 2 and abs(us[2] - 1000) <= 2 and abs(us[3] - 1625) <= 2
    assert us[ARM_CHANNEL] < 1100


def test_arm_needs_low_throttle_and_stale_disarms():
    link, sent, _ = run_link(1.0, stale_ms=100)
    with link:
        link.set_sticks(0, 0, 0, 0.5)
        assert not link.arm()
        link.set_sticks(0, 0, 0, 0.0)
        assert link.arm()
        time.sleep(0.05)
        assert link.armed
        time.sleep(0.2)  # no set_sticks for > 100 ms
        assert not link.armed
    assert link.status.stale_disarms == 1
    armed_flags = [a for _, _, a in sent]
    assert any(armed_flags) and not armed_flags[-1]


def test_close_sends_disarmed_frames():
    link, sent, _ = run_link(1.0)
    link.start()
    link.set_sticks(0, 0, 0, 0)
    link.arm()
    time.sleep(0.05)
    link.close()
    tail = [a for _, _, a in sent[-20:]]
    assert not any(tail)
