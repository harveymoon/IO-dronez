"""ELRS link: sticks out at a fixed 100 Hz on their own thread, telemetry back on another.

Sticks are set as normalised values (roll/pitch/yaw in [-1, 1], throttle in [0, 1]); the sender
always transmits the latest ones, so a slow video or policy step never stalls the radio.

Safety rules kept here, not in the callers:
- The link starts disarmed and only arms when `arm()` is called with throttle at the bottom.
- If armed and nobody calls `set_sticks` for `stale_ms`, it disarms (latched until `arm()` again).
- `close()` sends disarmed frames for a moment before letting go of the port.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import serial

from . import crsf
from .timing import Ticker, now_ns

# Betaflight's default channel map is AETR: roll, pitch, throttle, yaw. Drone-Tornado's script sent
# roll, pitch, yaw, throttle (AERT); pass channel_order="AERT" if a drone is set up that way.
ARM_CHANNEL = 4  # AUX1 (0-based channel 4)
ARM_ON_US, ARM_OFF_US = 2000, 1000


@dataclass
class Sticks:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    throttle: float = 0.0

    def us(self) -> dict[str, float]:
        clip = lambda v, lo, hi: max(lo, min(hi, v))
        return {
            "A": 1500 + 500 * clip(self.roll, -1, 1),
            "E": 1500 + 500 * clip(self.pitch, -1, 1),
            "R": 1500 + 500 * clip(self.yaw, -1, 1),
            "T": 1000 + 1000 * clip(self.throttle, 0, 1),
        }


@dataclass
class LinkStatus:
    sent: int = 0
    overruns: int = 0
    write_max_us: float = 0.0
    bad_crc: int = 0
    telemetry_frames: int = 0
    battery: crsf.Battery | None = None
    link: crsf.LinkStats | None = None
    stale_disarms: int = 0
    events: list[str] = field(default_factory=list)


class ElrsLink:
    def __init__(self, port: str, baud: int = 921600, rate_hz: float = 100.0,
                 channel_order: str = "AETR", stale_ms: float = 250.0,
                 on_sent=None, on_telemetry=None) -> None:
        if sorted(channel_order) != sorted("AETR"):
            raise ValueError("channel_order must be a permutation of AETR")
        self.port, self.baud, self.rate_hz = port, baud, rate_hz
        self.channel_order = channel_order
        self.stale_ns = int(stale_ms * 1e6)
        self.on_sent = on_sent            # (tick_ns, done_ns, channels_us list, armed) from sender thread
        self.on_telemetry = on_telemetry  # (t_ns, frame_type, payload, decoded) from reader thread
        self.status = LinkStatus()
        self._lock = threading.Lock()
        self._sticks = Sticks()
        self._armed = False
        self._last_set_ns = now_ns()
        self._stop = threading.Event()
        self._ser: serial.Serial | None = None
        self._threads: list[threading.Thread] = []

    # ---- control -----------------------------------------------------------------------------

    def set_sticks(self, roll: float, pitch: float, yaw: float, throttle: float) -> None:
        with self._lock:
            self._sticks = Sticks(roll, pitch, yaw, throttle)
            self._last_set_ns = now_ns()

    def arm(self) -> bool:
        with self._lock:
            if self._sticks.throttle > 0.02:
                self._event("arm refused: throttle not at bottom")
                return False
            self._armed = True
            self._last_set_ns = now_ns()
        self._event("armed")
        return True

    def disarm(self, why: str = "disarm") -> None:
        with self._lock:
            was = self._armed
            self._armed = False
        if was:
            self._event(why)

    @property
    def armed(self) -> bool:
        return self._armed

    # ---- lifecycle ---------------------------------------------------------------------------

    def start(self) -> "ElrsLink":
        # serial_for_url takes COM names and test URLs such as loop://
        self._ser = serial.serial_for_url(self.port, self.baud, timeout=0.05, write_timeout=0.05)
        self._threads = [
            threading.Thread(target=self._send_loop, name="elrs-send", daemon=True),
            threading.Thread(target=self._read_loop, name="elrs-read", daemon=True),
        ]
        for t in self._threads:
            t.start()
        return self

    def close(self, disarm_s: float = 0.3) -> None:
        self.disarm("disarm on close")
        self.set_sticks(0, 0, 0, 0)
        if self._ser is not None and not self._stop.is_set():
            self._stop.wait(disarm_s)  # sender keeps running: the drone sees disarmed frames
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        if self._ser is not None:
            self._ser.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---- threads -----------------------------------------------------------------------------

    def _event(self, text: str) -> None:
        self.status.events.append(f"{now_ns()} {text}")

    def channels_us(self, sticks: Sticks, armed: bool) -> list[float]:
        us = sticks.us()
        chans = [us[c] for c in self.channel_order] + [1000.0] * 12
        chans[ARM_CHANNEL] = ARM_ON_US if armed else ARM_OFF_US
        return chans

    def _send_loop(self) -> None:
        ticker = Ticker(self.rate_hz)
        st = self.status
        while not self._stop.is_set():
            tick_ns = ticker.wait()
            with self._lock:
                if self._armed and tick_ns - self._last_set_ns > self.stale_ns:
                    self._armed = False
                    st.stale_disarms += 1
                    stale = True
                else:
                    stale = False
                sticks, armed = self._sticks, self._armed
            if stale:
                self._event("disarm: sticks stale")
            chans = self.channels_us(sticks, armed)
            frame = crsf.rc_frame(chans)
            try:
                self._ser.write(frame)
            except serial.SerialTimeoutException:
                self._event("write timeout")
                continue
            done_ns = now_ns()
            st.sent += 1
            st.overruns = ticker.overruns
            st.write_max_us = max(st.write_max_us, (done_ns - tick_ns) / 1e3)
            if self.on_sent:
                self.on_sent(tick_ns, done_ns, chans, armed)

    def _read_loop(self) -> None:
        parser = crsf.FrameParser()
        st = self.status
        while not self._stop.is_set():
            try:
                data = self._ser.read(self._ser.in_waiting or 1)
            except serial.SerialException:
                if not self._stop.is_set():
                    self._event("serial read error")
                break
            if not data:
                continue
            t = now_ns()
            for ftype, payload in parser.feed(data):
                st.telemetry_frames += 1
                dec = crsf.decode(ftype, payload)
                if isinstance(dec, crsf.Battery):
                    st.battery = dec
                elif isinstance(dec, crsf.LinkStats):
                    st.link = dec
                if self.on_telemetry:
                    self.on_telemetry(t, ftype, payload, dec)
            st.bad_crc = parser.bad_crc
