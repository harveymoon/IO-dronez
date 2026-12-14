"""USB joystick through Windows' winmm (no extra packages). A RadioMaster TX15 plugged in over
USB as a joystick shows up here, so a pilot can fly *through* the PC link: the log then has the
exact sticks the drone received, which is what the simulator fitting needs.

winmm gives six axes (X, Y, Z, R, U, V), each 0..65535, plus 32 buttons. Which radio channel lands
on which axis depends on the radio's USB joystick setup: run `air65 joystick` and move each stick.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

AXES = ("X", "Y", "Z", "R", "U", "V")
JOY_RETURNALL = 0xFF


class JOYINFOEX(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("dwXpos", wintypes.DWORD), ("dwYpos", wintypes.DWORD), ("dwZpos", wintypes.DWORD),
                ("dwRpos", wintypes.DWORD), ("dwUpos", wintypes.DWORD), ("dwVpos", wintypes.DWORD),
                ("dwButtons", wintypes.DWORD), ("dwButtonNumber", wintypes.DWORD),
                ("dwPOV", wintypes.DWORD), ("dwReserved1", wintypes.DWORD), ("dwReserved2", wintypes.DWORD)]


@dataclass
class JoyState:
    axes: tuple[float, ...]  # six axes scaled to -1..1
    buttons: int


class Joystick:
    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._winmm = ctypes.windll.winmm
        self._info = JOYINFOEX()
        self._info.dwSize = ctypes.sizeof(JOYINFOEX)
        self._info.dwFlags = JOY_RETURNALL

    @staticmethod
    def connected() -> list[int]:
        found = []
        winmm = ctypes.windll.winmm
        info = JOYINFOEX()
        info.dwSize, info.dwFlags = ctypes.sizeof(JOYINFOEX), JOY_RETURNALL
        for i in range(16):
            if winmm.joyGetPosEx(i, ctypes.byref(info)) == 0:
                found.append(i)
        return found

    def read(self) -> JoyState | None:
        if self._winmm.joyGetPosEx(self.index, ctypes.byref(self._info)) != 0:
            return None
        i = self._info
        raw = (i.dwXpos, i.dwYpos, i.dwZpos, i.dwRpos, i.dwUpos, i.dwVpos)
        return JoyState(tuple((v - 32767.5) / 32767.5 for v in raw), i.dwButtons)


@dataclass
class StickMap:
    """Axis index (0..5) and sign for each stick; arm is an axis above +0.5 (a switch channel)."""
    roll: int = 0
    pitch: int = 1
    throttle: int = 2
    yaw: int = 3
    arm: int = 4
    invert: str = ""  # letters of sticks to invert, e.g. "p" or "rpyt"

    @classmethod
    def parse(cls, text: str) -> "StickMap":
        """'r0,p1,t2,y3,a4' plus optional 'inv=p'."""
        m = cls()
        for part in filter(None, (p.strip() for p in text.split(","))):
            if part.startswith("inv="):
                m.invert = part[4:]
                continue
            key, idx = part[0], int(part[1:])
            setattr(m, {"r": "roll", "p": "pitch", "t": "throttle", "y": "yaw", "a": "arm"}[key], idx)
        return m

    def apply(self, s: JoyState) -> tuple[float, float, float, float, bool]:
        sign = lambda k: -1.0 if k in self.invert else 1.0
        roll = sign("r") * s.axes[self.roll]
        pitch = sign("p") * s.axes[self.pitch]
        yaw = sign("y") * s.axes[self.yaw]
        throttle = (sign("t") * s.axes[self.throttle] + 1.0) / 2.0
        return roll, pitch, yaw, throttle, s.axes[self.arm] > 0.5
