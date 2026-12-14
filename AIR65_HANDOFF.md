# Air65 vision-only autonomous flight — handoff for a code session

Full plan (living doc): https://claude.ai/artifact/E9CSWcLSVxPm2Kgco1XTHW

## Goal
A stock BETAFPV Air65 (65 mm analog whoop, Betaflight rate mode) flies laps through gates with no pilot.
The PC's only live input is the drone's FPV video; it sends 4 stick values back over ELRS at 100 Hz.
Separate from GAZE (the mocap / CrazyF405 system). One IR dot on the Air65 + mocap is allowed as a
measuring tool only (ground truth, sim fitting, safety fence) — it never feeds the controller.

## Reference
Saqoosha's build (no code released):
- https://www.youtube.com/watch?v=Xip9WiQ0mCw (basics: 10 laps, ~3.2 s/lap)
- https://www.youtube.com/watch?v=rGLkQPZ23mE (power loops, desk takeoff/landing, battery-aware throttle)
Pipeline: analog video (60 fps) -> gate-corner detector NN (~7 ms) -> Kalman filter + PnP against measured
gate corners (state ~70 ms old, delay-compensated) -> RL policy (115 inputs, 4 sticks out, 100 Hz) -> ELRS.
Trained with RL in his own GPU sim (Betaflight control code ported in, fitted to blackbox logs,
65k drones in parallel, randomised delays and gate positions).

## Already done
- Python sends commands directly to the drone over ELRS.

## Video receiver
kepyur (https://github.com/gilankpam/kepyur): analog + HDZero receiver using an RTL8812BU Wi-Fi adapter as an SDR.
Tested adapters: TP-Link Archer T4U v3 (2357:0115), Archer T3U (2357:012d), Archer T3U Plus (2357:0138).
Runs on Android, Quest, in Chrome/Edge (web version), and as a desktop build (kp_live).
Buying: Archer T3U Plus.

## Stages
1. Link + video bring-up: one Python process reads video at 60 fps, sends sticks at 100 Hz on its own thread,
   logs frames/sticks/battery with timestamps; measure glass-to-glass delay (flash test) and stick-to-motor delay.
2. Gates + course file: 4 identical boards with known corner geometry; measure poses (mocap markers on corners);
   one JSON course file read by every stage. Room scans (Gaussian splats) later.
3. Ground truth: one IR dot, shared mocap/course frame, shared clock (IR flash seen by both), safety fence.
4. Gate-corner detector: calibrate camera through the analog link; train on renders + composites + empty-room
   negatives; validate on real frames auto-labelled from mocap.
5. State estimator: error-state Kalman filter, predict from sent sticks, gate detections to predicted corners
   (few px), PnP correction, delay compensation by replay.
6. Simulator + system ID: GPU-vectorised (PyTorch/JAX) on the RTX A4500; Betaflight rate controller ported;
   fit to blackbox logs and IR-dot paths until replays stay within ~10–15 cm.
7. RL policy: PPO, state-only inputs, heavy randomisation, speed curriculum (5 s -> 4 s -> 3.5 s laps).
8. Flight tests: human kill switch, disarm rules, nets, test ladder from hover to ten laps to loops.

## Open questions
- Flight computer: Mac laptop or RTX A4500 PC?
- Course: four racing gates or a warehouse-specific layout?
- Custom sim vs existing GPU sim?

## Suggested first task
Stage 1: a Python flight-loop skeleton — video capture thread (kepyur/kp_live or UVC), 100 Hz stick sender
using the existing ELRS code, a timestamped logger, and a latency-measurement script.
