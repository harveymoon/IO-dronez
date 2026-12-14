# Air65 vision-only autonomous flight

A stock BETAFPV Air65 flying gate laps from its own FPV video, with the PC sending sticks over ELRS.
Plan: [AIR65_HANDOFF.md](AIR65_HANDOFF.md) and the living build-plan doc linked from it.
Runs on Windows only (the RTX A4500 PC).

## Setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
.venv\Scripts\python -m pytest
```

## Stage 1 tools

| Command | What it does |
| --- | --- |
| `air65 ports` | List COM ports (find the ELRS TX module) |
| `air65 link --port COM5` | Neutral, **disarmed** sticks at 100 Hz; prints real send interval, link quality, RSSI, battery |
| `air65 video --video uvc` / `--video kepyur --mhz 5800` | Preview a video source with frame-rate and jitter stats |
| `air65 joystick` | Live joystick axes, to work out the `--map` for the TX15 over USB |
| `air65 record --video uvc --port COM5 --joystick 0 --preview` | Fly through the PC with the TX15 as a USB joystick; logs video, frame times, sticks sent, telemetry |
| `air65 latency-flash --video uvc --method dtr --flash-port COM7` | Glass-to-glass delay: an LED on a USB-serial adapter's DTR pin, toggled at random times |
| `air65 latency-osd --video uvc --port COM5` | Stick-to-video delay, disarmed: steps a stick and watches Betaflight's OSD stick overlay |

Logs go to `logs/<date>_<time>_<label>/`: `meta.json`, `sticks.csv` (scheduled tick and write time,
channels 1-4 in µs, armed), `telemetry.csv` (battery, link stats), `video.avi` and `frames.csv`
(arrival time of every frame). All times are `time.perf_counter_ns()` on this PC.

## Video sources

- **kepyur** (main route): the RTL8812BU adapter as an SDR, through our Windows fork of kepyur in
  `kepyur/` (branch `windows`, its own git repo, not pushed). Build it with
  `powershell -ExecutionPolicy Bypass -File kepyur\scriptsuild-windows.ps1` (zig + ninja from pip, no
  system installs); `air65` runs `kepyur/build/windows/kp_live.exe --frames --frame-header`. The adapter
  needs the WinUSB driver via Zadig first. Not yet run against a real adapter.
- **uvc** (fallback): analog receiver into the USB capture device. Most grabbers give 30 interlaced
  frames a second; `--fields` splits them into 60 half-height fields.
- **file**: replays a recording, for testing without hardware.

## Betaflight checklist before the first link test

- Receiver channel map `AETR` (the default; `--channel-order` if not). Arm on AUX1 (channel 5) high.
- Failsafe stage 2 procedure: **Drop**.
- OSD: stick overlay element on (for `latency-osd`), plus battery voltage.
- Blackbox: gyro, setpoint, motors, at the highest rate the flash allows.
- Note the rates, filter settings and camera tilt in the flight log `--notes`: the simulator needs them.

## Safety in the link code

The link starts disarmed, arms only with throttle at the bottom, disarms if the sticks go stale for
250 ms, and sends disarmed frames for 0.3 s on close. `link` and `latency-osd` never arm.
