"""CRSF framing: RC channel packets out, telemetry frames back.

Packing, CRC and the microsecond scaling follow Drone-Tornado/sendCLRS_Packet.py, which is
known to work with the studio's ELRS TX module.
"""

from __future__ import annotations

from dataclasses import dataclass

ADDR_FLIGHT_CONTROLLER = 0xC8  # what sendCLRS_Packet.py sends with, and the module accepts
TYPE_BATTERY = 0x08
TYPE_LINK_STATS = 0x14
TYPE_RC_CHANNELS = 0x16

CRC_POLY = 0xD5
US_MIN, US_MAX = 988, 2012
CRSF_MIN, CRSF_MAX = 172, 1811
N_CHANNELS = 16


def _crc_table() -> bytes:
    table = bytearray(256)
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc << 1) ^ CRC_POLY) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table[i] = crc
    return bytes(table)


_CRC = _crc_table()


def crc8(data: bytes | bytearray | memoryview) -> int:
    crc = 0
    for b in data:
        crc = _CRC[crc ^ b]
    return crc


def us_to_crsf(us: float) -> int:
    us = max(US_MIN, min(US_MAX, us))
    return int((us - US_MIN) * (CRSF_MAX - CRSF_MIN) / (US_MAX - US_MIN) + CRSF_MIN)


def crsf_to_us(v: int) -> float:
    return (v - CRSF_MIN) * (US_MAX - US_MIN) / (CRSF_MAX - CRSF_MIN) + US_MIN


def pack_channels(channels: list[int]) -> bytes:
    """16 x 11-bit CRSF values, little-endian bit order, into 22 bytes."""
    if len(channels) != N_CHANNELS:
        raise ValueError(f"need {N_CHANNELS} channels, got {len(channels)}")
    bits = 0
    for i, ch in enumerate(channels):
        bits |= (int(ch) & 0x7FF) << (11 * i)
    return bits.to_bytes(22, "little")


def unpack_channels(payload: bytes) -> list[int]:
    bits = int.from_bytes(payload[:22], "little")
    return [(bits >> (11 * i)) & 0x7FF for i in range(N_CHANNELS)]


def build_frame(frame_type: int, payload: bytes, addr: int = ADDR_FLIGHT_CONTROLLER) -> bytes:
    body = bytes([frame_type]) + payload
    return bytes([addr, len(body) + 1]) + body + bytes([crc8(body)])


def rc_frame(channels_us: list[float], addr: int = ADDR_FLIGHT_CONTROLLER) -> bytes:
    """channels_us: up to 16 values in microseconds; missing channels are filled with 1000."""
    chans = list(channels_us) + [1000] * (N_CHANNELS - len(channels_us))
    return build_frame(TYPE_RC_CHANNELS, pack_channels([us_to_crsf(v) for v in chans]), addr)


# ---- telemetry --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Battery:
    volts: float
    amps: float
    mah: int
    percent: int


@dataclass(frozen=True)
class LinkStats:
    up_rssi1_dbm: int
    up_rssi2_dbm: int
    up_lq: int
    up_snr: int
    antenna: int
    rf_mode: int
    tx_power: int
    down_rssi_dbm: int
    down_lq: int
    down_snr: int


def _s8(b: int) -> int:
    return b - 256 if b > 127 else b


def decode(frame_type: int, payload: bytes):
    """Known telemetry payloads to dataclasses; anything else is returned as None."""
    if frame_type == TYPE_BATTERY and len(payload) >= 8:
        return Battery(
            volts=int.from_bytes(payload[0:2], "big") / 10.0,
            amps=int.from_bytes(payload[2:4], "big") / 10.0,
            mah=int.from_bytes(payload[4:7], "big"),
            percent=payload[7],
        )
    if frame_type == TYPE_LINK_STATS and len(payload) >= 10:
        p = payload
        return LinkStats(-p[0], -p[1], p[2], _s8(p[3]), p[4], p[5], p[6], -p[7], p[8], _s8(p[9]))
    return None


# first byte of a frame: flight controller, radio transmitter, CRSF transmitter, CRSF receiver
SYNC_BYTES = frozenset({0xC8, 0xEA, 0xEE, 0xEC})


class FrameParser:
    """Feed it raw serial bytes; it yields (type, payload) for every frame with a valid CRC."""

    MAX_LEN = 64

    def __init__(self) -> None:
        self.buf = bytearray()
        self.bad_crc = 0

    def feed(self, data: bytes):
        self.buf += data
        out = []
        buf = self.buf
        i = 0
        while len(buf) - i >= 4:
            length = buf[i + 1]
            if buf[i] not in SYNC_BYTES or length < 2 or length > self.MAX_LEN - 2:
                i += 1
                continue
            end = i + 2 + length
            if end > len(buf):
                break
            body = bytes(buf[i + 2:end - 1])
            if crc8(body) == buf[end - 1]:
                out.append((body[0], body[1:]))
                i = end
            else:
                self.bad_crc += 1
                i += 1
        del buf[:i]
        return out
