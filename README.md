# IO-dronez

A stock BETAFPV Air65 (a 65 mm analog whoop running Betaflight) flies laps through gates with
nobody steering. The drone's FPV video is the only thing the computer sees. The computer finds the
gate corners in each frame, works out where the drone is, and sends four stick values back over
ELRS 100 times a second, as a pilot's radio would.

**Status:** the whole loop runs in simulation. It takes off from a pad, flies three laps of a
four-gate oval at about 2 s a lap, and lands, using the same code that will fly the real drone.
It has not flown the real drone yet; [HARDWARE_DAY.md](HARDWARE_DAY.md) is the plan for that.

## Thanks

This project exists because of **Saqoosha**, who built an autonomous Air65 that flies gates from
its own analog video, and showed how in his videos:

- [The basics: ten laps of four gates](https://www.youtube.com/watch?v=Xip9WiQ0mCw)
- [Power loops, desk takeoff and landing](https://www.youtube.com/watch?v=rGLkQPZ23mE)

He hasn't released his code. Everything here was written from scratch, but the approach is his:
analog video into a corner-detecting network, a Kalman filter against measured gates, and a
reinforcement-learning policy trained in a simulator with Betaflight's controller inside it. Thank
you for sharing it so clearly.

Also thanks to [kepyur](https://github.com/gilankpam/kepyur) by gilankpam, which turns a cheap
Wi-Fi adapter into an analog video receiver, and to [Betaflight](https://github.com/betaflight/betaflight),
whose rate controller is ported into our simulator.

## How it works

```
analog video ──► corner detector ──► Kalman filter ──► pilot ──► ELRS sticks (100 Hz)
 (kepyur, 60 fps)   (small CNN)       (gates measured     │
                                        in advance)       ├─ takeoff, landing: plain control code
                                                          └─ race: neural-network policy
```

1. **Video.** kepyur decodes the drone's analog signal with an RTL8812BU Wi-Fi adapter. A USB
   capture device with an ordinary receiver is the fallback.
2. **Corner detector.** A small network finds gate corners in every frame (about 4 ms on an RTX
   A4500). It is trained on rendered images with analog noise, tearing and OSD text added, and
   will be fine-tuned on real frames.
3. **State estimator.** An error-state Kalman filter predicts the drone's motion from the sticks
   it was sent, then corrects it with detected corners against the measured gate positions. It
   allows for the video arriving late.
4. **Pilot.** A takeoff controller climbs from the pad to gate height. The policy flies the
   race: a small network that reads the estimated state and the next two gates and outputs four
   sticks. Afterwards a landing controller sinks slowly and stops the motors at the floor. The
   pilot lands if it loses the gates, and disarms if the estimate leaves the safety fence.
5. **Simulator and training.** A batched PyTorch quadcopter model with Betaflight's rate
   controller runs thousands of drones at once on the GPU. Training uses PPO with randomised
   delays, thrust, mass, battery and gate positions, and a speed curriculum.
6. **Dashboard.** `air65 ui` shows the camera with detections, the map, the sticks, pre-flight
   checks and lap times, with go, abort and kill buttons. It also replays past flights.

## Layout

| Path | What's there |
| --- | --- |
| `src/air65/link.py`, `crsf.py` | ELRS link: CRSF sticks at 100 Hz, telemetry, failsafe rules |
| `src/air65/video.py` | Video sources: kepyur, USB capture, recorded file |
| `src/air65/vision/` | Scene renderer, analog artefacts, corner detector and its training |
| `src/air65/estimator/` | Kalman filter, camera model |
| `src/air65/sim/`, `src/air65/rl/` | Simulator, Betaflight port, racing environment, PPO |
| `src/air65/fly/` | Pilot, real-time flight loop, simulator rig |
| `src/air65/ui/` | Flight dashboard |
| `courses/` | Course files (gate positions and shapes) |
| `cad/` | Gate and stand model, fabrication drawing (`cad/PDF/air65_gate_drawing.pdf`) |
| `tests/` | `pytest` suite |

## Setup

Windows, Python 3.12, an NVIDIA GPU for training.

```
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pytest
```

Trained models and flight logs are not in the repo (`runs/`, `logs/`).

## Train and fly in the simulator

```
python -m air65.vision.train --steps 20000 --label det-v1
python -m air65.rl.ppo --course courses/oval-4.json --envs 16384 --iters 300
air65 ui
air65 fly --sim --wait-go --time-scale 0.5 --policy runs/<run>/policy_best.pt --detector runs/<run>/detector.pt
```

`--wait-go` keeps the drone on the pad until you press go in the dashboard, and go stays locked
until every pre-flight check passes. `--time-scale 0.5` runs the simulator at half speed, for a
PC that can't run it and everything else in real time.

## Hardware tools

| Command | What it does |
| --- | --- |
| `air65 ports` | List COM ports (find the ELRS transmitter) |
| `air65 link --port COM5` | Neutral, **disarmed** sticks at 100 Hz; prints send rate, link quality, battery |
| `air65 video --video kepyur --mhz 5800` | Preview a video source with frame-rate stats |
| `air65 record --video uvc --port COM5 --joystick 0` | Fly by hand through the PC and log everything |
| `air65 latency-flash` / `latency-osd` | Glass-to-glass and stick-to-video delay |
| `air65 calib-lens` / `calib-mount` | Camera lens and tilt |
| `air65 replay logs/<flight>` | Run the detector and estimator over a recorded flight |
| `air65 fly --port COM5 --video kepyur ...` | The real thing |

kepyur on Windows runs through our fork in `kepyur/` (its own repo, not included here). The
adapter needs the WinUSB driver, installed with Zadig.

## Safety

The link starts disarmed, arms only with the throttle down, disarms if sticks go stale for
250 ms, and sends disarm frames on exit. `link` and `latency-osd` never arm. In flight, Space or
Esc in the terminal or the dashboard disarms immediately. Set Betaflight's failsafe to **Drop**,
and fly in a netted area.

## Gates

600 mm square boards with a 400 mm opening, 6 mm thick, matte fluorescent orange on both faces,
the opening centred 1.00 m above the floor. The fabrication drawing is in `cad/PDF/`.

## License

GPL-3.0 or later; see [LICENSE](LICENSE). The simulator ports Betaflight's rate controller, and
Betaflight is GPL-3.0.
