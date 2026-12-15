# Hardware day runbook

The order to bring the real Air65 up, each step with the command and what "good" looks like.
Every step writes to `logs/`. Nothing here arms the drone until step 8, and props stay off until
step 7. The policy and detector paths are the current best checkpoints (see the end).

## The dashboard

Start it once in its own terminal and leave it open all day:

    air65 ui                        (this PC only; add --host 0.0.0.0 to watch from a tablet)

It opens http://localhost:8765/. **Live** shows whichever `air65 fly` is running: the camera
with detected corners (white brackets) and the estimated gates (cyan outlines); when they sit
on each other the estimator agrees with the camera. It also shows the course map, the sticks,
the pre-flight checks, and the **go**, **abort and land** and **kill** buttons. Space or Esc
on the page kills too. **Review** plays back any flight in `logs/` with its map and traces.
To rehearse with no hardware:

    air65 fly --sim --wait-go --time-scale 0.5 --policy <POLICY> --detector <DETECTOR>

## 0. Before you go

- Print a checkerboard: 10 x 7 squares (9 x 6 inner corners), 25 mm squares, glued flat to card.
  Measure a square with calipers and use that number for `--square`.
- Gate boards: 600 mm square with a 400 mm square opening, 6 mm sheet, matte fluorescent orange
  (RAL 2005) on both faces: the detector finds corners from either side, so a gate seen from
  behind still gives a position fix. Stand: the opening's centre 1.00 m above the floor. Fabricator
  drawing: `cad/PDF/air65_gate_drawing.pdf` (model `cad/src/gate.py`).
- A start pad mark on the floor, 1 m before gate 0 (as in `courses/oval-4.json`), until the
  course is measured.

## 1. Hardware inventory (no USB until you are ready to plug in)

- [ ] Which Air65: Racing (27000 KV) or Freestyle (23000 KV)? When bought? (firmware version)
- [ ] Betaflight `diff all` saved to `logs/` (CLI tab, copy, save). Claude reads it to set rates,
      PIDs, filters, and the stick channel map in the simulator.
- [ ] `air65 ports`: note the ELRS TX module's COM port. (COM14 is the ESP32-S3, not the TX.)

## 2. Link (drone powered, props OFF, never armed by this command)

    air65 link --port COMx

Good: about 100 packets/s sent, battery telemetry arriving, link stats LQ 100. In Betaflight's
Receiver tab, the sticks sit centred and throttle low.

## 3. Video

    air65 video --video kepyur --mhz <VTX MHz> --preview
    (fallback) air65 video --video uvc --preview

Good: about 59.94 fps, interval p99 under 25 ms, picture locked. Try both routes and note the
frame size they report.

## 4. Latency (props OFF)

    air65 latency-flash --video kepyur --mhz <MHz> --method dtr --flash-port COMy
    air65 latency-osd --video kepyur --mhz <MHz> --port COMx

`latency-flash` gives the video delay (LED on to frame at the PC): use it as `--video-delay-ms`.
`latency-osd` minus that gives link plus flight-controller delay: use it as `--stick-delay-ms`.
Expect roughly 30-45 ms and 15-30 ms.

## 5. Camera lens

    air65 calib-lens --video kepyur --mhz <MHz> --square 0.025 --preview

Move the board slowly over the whole picture, corners included, near and far, tilted. Good: rms
under 1 px, coverage 80 % or more. Writes `cameras/air65.json`.

## 6. Camera mount (tilt)

Set out the gates as in the course file (or measure them and update it). Put the drone level on
the start pad, facing gate 0.

    air65 calib-mount --video kepyur --mhz <MHz> --detector <DETECTOR> --dry-run

Good: 8 or more inliers, camera position error under 10 cm. If the detector finds nothing on
the real gates, record a minute of video (step 7) and stop here: the detector needs real
frames. Without `--dry-run` it writes the tilt into the camera file.

## 7. Recorded hand flights (props ON, you fly through the PC)

    air65 record --video kepyur --mhz <MHz> --port COMx --joystick 0 --preview --label hand

Fly slow laps through the gates for a few minutes, then faster ones. This gives:
- real frames to test and fine-tune the detector (`air65 video --video file --file ...` to replay)
- the sticks the drone actually received, against the video, to check the simulator's motor,
  battery and delay numbers
- with the IR dot and mocap running: ground truth for the estimator

Claude replays these through the detector and estimator before anything flies itself.

## 8. First autonomous hop

Only after step 7's replay shows the estimator tracking. Short and low first:

    air65 fly --port COMx --video kepyur --mhz <MHz> --policy <POLICY> --detector <DETECTOR> ^
        --camera cameras/air65.json --video-delay-ms <step 4> --stick-delay-ms <step 4> --laps 0 --wait-go

With `--wait-go` it sits disarmed on the pad until every check on the dashboard is green and you
press **go** (or G in the terminal). With `--laps 0` it takes off, holds about 1 m in front of
gate 0, and lands once the race phase starts. Space or Esc (terminal or dashboard) disarms at
once; **abort and land** brings it down where it is. Then `--laps 1`, then more.

## Current checkpoints

| What | Path | Simulator result |
|---|---|---|
| Policy | `runs/2026-12-13_225032_curriculum-v1/policy_best.pt` | 2.3 s laps, 6 % crash in 15 s |
| Detector | `runs/2026-12-14_000212_det-v1/detector.pt` | P 0.83 / R 0.84 at 6 px, 1.1 px median, 2.7 ms |
