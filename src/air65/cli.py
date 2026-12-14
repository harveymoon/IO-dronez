"""air65 command line.

  air65 ports                         list COM ports
  air65 joystick                      show live joystick axes (to work out the stick map)
  air65 link --port COM5              send neutral, DISARMED sticks; print send rate + telemetry
  air65 video --video uvc             preview a video source with frame-rate stats
  air65 record --video uvc [--port COM5 --joystick 0]   log a flight (video, sticks, telemetry)
  air65 latency-flash --video uvc --method dtr --flash-port COM7    glass-to-glass delay
  air65 latency-osd --video uvc --port COM5                         stick-to-video delay (disarmed)
  air65 calib-lens --video kepyur --mhz 5800 --preview             fit the lens (checkerboard)
  air65 calib-mount --video kepyur --mhz 5800 --detector D.pt      camera tilt, drone on the pad
  air65 replay logs/<flight> --detector D.pt --video-out r.mp4     detector + estimator offline
  air65 fly --sim --policy P.pt --detector D.pt                    autonomous flight, real-time sim
  air65 fly --port COM5 --video kepyur --mhz 5800 --policy P.pt --detector D.pt   the real thing
  air65 ui                                                         the flight dashboard (browser)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .timing import now_ns, set_console_title, set_timer_resolution_1ms


# ---- shared options ---------------------------------------------------------------------------

def add_video_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("video source")
    g.add_argument("--video", choices=["kepyur", "uvc", "file"], default="kepyur")
    g.add_argument("--kepyur-exe", default="kepyur/build/windows/kp_live.exe")
    g.add_argument("--mhz", type=float, default=5800, help="kepyur: VTX frequency in MHz")
    g.add_argument("--uvc-index", type=int, default=0)
    g.add_argument("--fields", action="store_true", help="uvc: split interlaced frames into 60 fields/s")
    g.add_argument("--bottom-first", action="store_true", help="uvc: bottom field first")
    g.add_argument("--file", help="file: a recorded video to replay")


def make_video(a):
    from . import video
    if a.video == "kepyur":
        return video.KepyurSource(a.kepyur_exe, a.mhz)
    if a.video == "uvc":
        return video.UvcSource(a.uvc_index, split_fields=a.fields, top_field_first=not a.bottom_first)
    if not a.file:
        raise SystemExit("--video file needs --file PATH")
    return video.FileSource(a.file, loop=True)


def add_link_args(p: argparse.ArgumentParser, required: bool) -> None:
    g = p.add_argument_group("ELRS link")
    g.add_argument("--port", required=required, help="ELRS TX module COM port, e.g. COM5")
    g.add_argument("--baud", type=int, default=921600)
    g.add_argument("--rate", type=float, default=100.0, help="stick packets per second")
    g.add_argument("--channel-order", default="AETR", help="Betaflight channel map (default AETR)")


def make_link(a, **hooks):
    from .link import ElrsLink
    return ElrsLink(a.port, a.baud, a.rate, a.channel_order, **hooks)


def first_frame(src, timeout=5.0):
    f = src.wait_next(timeout=timeout)
    if f is None:
        raise SystemExit(f"no video from {src.name}: {src.error or 'timed out'}")
    return f


# ---- commands ---------------------------------------------------------------------------------

def cmd_ports(a) -> None:
    import serial.tools.list_ports
    for p in serial.tools.list_ports.comports():
        print(f"{p.device:8} {p.description}  [{p.hwid}]")


def cmd_joystick(a) -> None:
    from .joystick import AXES, Joystick
    found = Joystick.connected()
    print("joysticks:", found or "none")
    if not found:
        return
    js = Joystick(a.index)
    print("move each stick and switch; Ctrl+C to stop")
    try:
        while True:
            s = js.read()
            if s:
                axes = "  ".join(f"{n}{i}:{v:+.2f}" for i, (n, v) in enumerate(zip(AXES, s.axes)))
                print(f"\r{axes}  buttons:{s.buttons:08x}", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def cmd_link(a) -> None:
    """Neutral sticks, never armed: checks the port, the real send rate and the telemetry."""
    done: list[int] = []
    link = make_link(a, on_sent=lambda tick, sent, ch, armed: done.append(sent))
    with link:
        t_end = time.time() + a.seconds
        while time.time() < t_end:
            time.sleep(1.0)
            st = link.status
            iv = np.diff(np.array(done[-200:])) / 1e6 if len(done) > 2 else np.array([0.0])
            lk = st.link
            bat = st.battery
            print(f"sent {st.sent:6d}  interval {np.median(iv):5.2f} ms (p99 {np.percentile(iv, 99):5.2f}, "
                  f"max {iv.max():5.2f})  overruns {st.overruns}  telem {st.telemetry_frames}  "
                  + (f"LQ {lk.up_lq}% RSSI {lk.up_rssi1_dbm} dBm  " if lk else "no link stats  ")
                  + (f"bat {bat.volts:.1f} V" if bat else "no battery"))
    for e in link.status.events:
        print("event:", e)


def cmd_video(a) -> None:
    import cv2
    src = make_video(a)
    times: list[int] = []
    src.on_frame(lambda f: times.append(f.t_ns))
    with src:
        first_frame(src)
        last_print = time.time()
        while True:
            f = src.latest()
            if a.preview and f is not None:
                cv2.imshow("air65 video", f.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.02)
            if time.time() - last_print >= 1.0:
                last_print = time.time()
                iv = np.diff(np.array(times[-120:])) / 1e6
                extra = getattr(src, "status", {}) or getattr(src, "actual", {})
                print(f"frames {len(times):6d}  {1000 / np.median(iv):5.1f} fps  interval p99 "
                      f"{np.percentile(iv, 99):5.1f} ms max {iv.max():5.1f}  size {f.image.shape[1]}x{f.image.shape[0]}"
                      f"  {json.dumps(extra)[:120] if extra else ''}")
            if src.error:
                raise SystemExit(f"video stopped: {src.error}")


def cmd_record(a) -> None:
    import cv2
    from .log import FlightLog
    src = make_video(a)
    meta = {"command": " ".join(sys.argv), "video": a.video, "port": a.port, "rate_hz": a.rate,
            "channel_order": a.channel_order, "joystick": a.joystick, "notes": a.notes}
    log = FlightLog(a.logs, a.label, meta)
    log.record_video(src)
    link = None
    if a.port:
        on_sent, on_telem = log.link_hooks()
        link = make_link(a, on_sent=on_sent, on_telemetry=on_telem)
    js = smap = None
    if a.joystick is not None:
        if link is None:
            raise SystemExit("--joystick needs --port")
        from .joystick import Joystick, StickMap
        js, smap = Joystick(a.joystick), StickMap.parse(a.map)
    print(f"logging to {log.dir}  (Ctrl+C{' or q in the preview' if a.preview else ''} to stop)")
    src.start()
    if link:
        link.start()
    try:
        first_frame(src)
        from .timing import Ticker
        ticker = Ticker(100.0)
        shown = 0
        t_end = time.time() + a.seconds if a.seconds else None
        while t_end is None or time.time() < t_end:
            ticker.wait()
            if js:
                s = js.read()
                if s is None:
                    link.disarm("disarm: joystick lost")
                else:
                    r, p, y, t, arm = smap.apply(s)
                    link.set_sticks(r, p, y, t)
                    if arm and not link.armed:
                        link.arm()
                    elif not arm and link.armed:
                        link.disarm("disarm: switch")
            elif link:
                link.set_sticks(0, 0, 0, 0)  # PC sends neutral, disarmed: video + telemetry only
            if a.preview and (shown := shown + 1) % 3 == 0:
                f = src.latest()
                if f is not None:
                    cv2.imshow("air65 record", f.image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if src.error:
                print("video stopped:", src.error)
                break
    except KeyboardInterrupt:
        pass
    finally:
        if link:
            link.close()
        src.stop()
        summary = {"video_error": src.error}
        if link:
            st = link.status
            summary.update(sticks_sent=st.sent, overruns=st.overruns, stale_disarms=st.stale_disarms,
                           telemetry_frames=st.telemetry_frames, bad_crc=st.bad_crc, events=st.events)
        log.close(**summary)
        print("saved", log.dir, json.dumps(log.meta["summary"], default=str)[:400])


def _latency_run(a, rec, toggle, n_events: int) -> dict:
    from . import latency
    for i in range(n_events):
        time.sleep(latency.random_gap_s())
        toggle(i % 2 == 0)  # state 1 first, then alternate
        print(f"\r{i + 1}/{n_events}", end="", flush=True)
    time.sleep(0.5)
    print()
    return latency.analyse(rec)


def _report(name: str, res: dict, rec, folder: Path) -> None:
    from . import latency
    latency.save(rec, res, folder, name)
    if not res.get("ok"):
        print(f"{name}: FAILED - {res.get('why')}")
    else:
        print(f"{name}: median {res['median_ms']} ms  (p10 {res['p10_ms']}, p90 {res['p90_ms']}, "
              f"min {res['min_ms']}, max {res['max_ms']})  n={res['n']} misses={res['misses']}  "
              f"frame interval {res['frame_interval_ms']} ms")
    print("saved", folder / f"{name}.json")


def cmd_latency_flash(a) -> None:
    import cv2
    from . import latency
    src = make_video(a)
    with src:
        f0 = first_frame(src)
        flash_win = "air65 flash"
        if a.method == "screen":
            white = np.full((600, 600, 3), 255, np.uint8)
            black = np.zeros_like(white)
            cv2.imshow(flash_win, black)
            cv2.waitKey(300)
        roi = latency.pick_roi(src.latest().image if src.latest() else f0.image,
                               "select the LED / flashing patch, then Enter")
        rec = latency.Recording(roi)
        src.on_frame(lambda f: rec.add_frame(f.t_ns, f.image))

        if a.method == "dtr":
            import serial
            ser = serial.Serial(a.flash_port)

            def toggle(on: bool):
                ser.dtr = on
                rec.events.append((now_ns(), int(on)))
        else:
            def toggle(on: bool):
                cv2.imshow(flash_win, white if on else black)
                cv2.waitKey(1)
                rec.events.append((now_ns(), int(on)))  # display lag still to come: an upper bound
        try:
            res = _latency_run(a, rec, toggle, a.n)
        finally:
            if a.method == "dtr":
                ser.close()
            cv2.destroyAllWindows()
    _report(f"glass_to_glass_{a.method}", res, rec, Path(a.out))
    if a.method == "screen":
        print("note: includes the monitor's own lag (often 10-30 ms); the DTR LED method doesn't")


def cmd_latency_osd(a) -> None:
    """Disarmed: steps one stick back and forth and watches Betaflight's OSD stick overlay."""
    from . import latency
    from .link import ElrsLink
    pending: dict = {}
    rec_holder: dict = {}
    axis_idx = a.channel_order.index({"roll": "A", "pitch": "E", "yaw": "R", "throttle": "T"}[a.stick])

    def on_sent(tick_ns, sent_ns, chans, armed):
        want = pending.get("state")
        if want is None:
            return
        high = chans[axis_idx] > 1500
        if high == bool(want):
            rec_holder["rec"].events.append((sent_ns, want))
            pending.clear()

    link = make_link(a, on_sent=on_sent)
    src = make_video(a)
    with src, link:
        link.set_sticks(0, 0, 0, 0)
        f0 = first_frame(src)
        rec = latency.Recording(latency.pick_roi(f0.image, "select the OSD stick overlay, then Enter"))
        rec_holder["rec"] = rec
        src.on_frame(lambda f: rec.add_frame(f.t_ns, f.image))
        lo = 0.0 if a.stick == "throttle" else -1.0

        def toggle(on: bool):
            v = 1.0 if on else lo
            sticks = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0, a.stick: v}
            pending["state"] = int(on)
            link.set_sticks(sticks["roll"], sticks["pitch"], sticks["yaw"], sticks["throttle"])

        assert not link.armed
        res = _latency_run(a, rec, toggle, a.n)
    _report(f"stick_to_video_{a.stick}", res, rec, Path(a.out))
    print("this is link + flight controller + OSD + video; subtract glass-to-glass for the link part")


class _LiveVbat(dict):
    """vbat_box reading the simulated battery from the rig."""

    def __init__(self, rig):
        super().__init__()
        self.rig = rig

    def __getitem__(self, k):
        return self.rig.v_bat


def cmd_fly(a) -> None:
    """Autonomous flight: the pilot (detector, estimator, takeoff, policy, landing) in real time."""
    from .course import Course
    from .fly.live import run_live
    from .estimator.camera import CameraModel
    from .estimator.eskf import EstimatorConfig
    from .fly.pilot import PilotConfig
    from .log import FlightLog
    set_timer_resolution_1ms()
    course = Course.load(a.course)
    cam = CameraModel() if a.sim else load_camera(a.camera)   # the sim renders with the placeholder model
    meta = {"command": " ".join(sys.argv), "course": a.course, "policy": a.policy, "detector": a.detector,
            "camera": cam.to_dict(),
            "sim": a.sim, "port": a.port, "video": None if a.sim else a.video, "laps": a.laps, "notes": a.notes}
    log = FlightLog(a.logs, a.label or ("fly-sim" if a.sim else "fly"), meta)
    vbat = {"v": 4.2}
    if a.sim:
        from .fly.rigproc import RigCamera, RigLink
        rig = RigLink(a.course, seed=a.seed, scale=a.time_scale)
        link, src = rig, RigCamera(rig)
    else:
        if not a.port:
            raise SystemExit("--port is needed (or --sim)")
        on_sent, on_telem = log.link_hooks()

        def telem(t_ns, ftype, payload, dec):
            on_telem(t_ns, ftype, payload, dec)
            if hasattr(dec, "volts") and dec.volts > 2.5:
                vbat["v"] = dec.volts            # 1S pack: the cell voltage
        link = make_link(a, on_sent=on_sent, on_telemetry=telem)
        src = make_video(a)
    log.record_video(src)
    print(f"logging to {log.dir}   (Space / Esc / Ctrl+C: disarm" + (", G: go)" if a.wait_go else ")"))
    link.start()
    src.start()
    try:
        first_frame(src)
        if a.sim:
            vbat = _LiveVbat(rig)
        truth_fn = None
        if a.sim:
            from .fly.rigproc import _pose_at
            from .timing import now_ns
            truth_fn = lambda: _pose_at(rig.sh, now_ns())                       # noqa: E731
        res = run_live(course, a.policy, a.detector, link, src, log, PilotConfig(laps=a.laps), max_s=a.max_seconds,
                       vbat_box=vbat, cam=cam, time_scale=a.time_scale if a.sim else 1.0,
                       wait_go=a.wait_go, truth_fn=truth_fn, sim=a.sim,
                       camera_note="simulator" if a.sim else ("calibrated" if Path(a.camera).exists() else "placeholder model"),
                       ecfg=EstimatorConfig(video_delay_s=a.video_delay_ms / 1000, stick_delay_s=a.stick_delay_ms / 1000))
    finally:
        link.close()
        src.stop()
    if a.sim:
        res.update({f"sim_{k}": v for k, v in rig.truth.items()})
    log.close(**res)
    print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=2))


def cmd_ui(a) -> None:
    from .ui.server import serve
    serve(a.host, a.port, a.logs, open_browser=not a.no_browser)


def cmd_calib_lens(a) -> None:
    from .calib import cmd_calib_lens as run
    a.out_exists = Path(a.out).exists()
    run(a, make_video, first_frame)


def cmd_calib_mount(a) -> None:
    from .calib import cmd_calib_mount as run
    run(a, make_video, first_frame)


def load_camera(path: str | None):
    from .estimator.camera import CameraModel
    if path and Path(path).exists():
        return CameraModel.load(path)
    print(f"camera file {path} not found: using the placeholder camera model (run calib-lens / calib-mount)")
    return CameraModel()


def cmd_replay(a) -> None:
    from .course import Course
    from .estimator.eskf import EstimatorConfig
    from .replay import replay
    cam = load_camera(a.camera)
    replay(Path(a.log), a.detector, Course.load(a.course), cam,
           EstimatorConfig(video_delay_s=a.video_delay_ms / 1000, stick_delay_s=a.stick_delay_ms / 1000), a.video_out)


# ---- main -------------------------------------------------------------------------------------

def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="air65", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ports", help="list COM ports").set_defaults(fn=cmd_ports)

    s = sub.add_parser("joystick", help="show live joystick axes")
    s.add_argument("--index", type=int, default=0)
    s.set_defaults(fn=cmd_joystick)

    s = sub.add_parser("link", help="neutral disarmed sticks; send-rate and telemetry check")
    add_link_args(s, required=True)
    s.add_argument("--seconds", type=float, default=10)
    s.set_defaults(fn=cmd_link)

    s = sub.add_parser("video", help="preview a video source")
    add_video_args(s)
    s.add_argument("--no-preview", dest="preview", action="store_false")
    s.set_defaults(fn=cmd_video)

    s = sub.add_parser("fly", help="autonomous flight (or --sim: the same in a real-time simulator)")
    add_video_args(s)
    add_link_args(s, required=False)
    s.add_argument("--sim", action="store_true", help="no hardware: a real-time simulator plays the drone and camera")
    s.add_argument("--camera", default="cameras/air65.json", help="camera file from calib-lens / calib-mount")
    s.add_argument("--time-scale", type=float, default=1.0, help="--sim only: run in slow motion (0.5 = half speed)")
    s.add_argument("--wait-go", action="store_true",
                   help="hold on the pad until GO (the UI's button or the G key here) with every pre-flight check passed")
    s.add_argument("--video-delay-ms", type=float, default=35.0, help="capture to arrival at the PC (latency-flash)")
    s.add_argument("--stick-delay-ms", type=float, default=25.0, help="stick sent to motors responding (latency-osd minus video)")
    s.add_argument("--policy", required=True)
    s.add_argument("--detector", required=True)
    s.add_argument("--course", default="courses/oval-4.json")
    s.add_argument("--laps", type=int, default=3)
    s.add_argument("--max-seconds", type=float, default=60)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--logs", default="logs")
    s.add_argument("--label", default="")
    s.add_argument("--notes", default="")
    s.set_defaults(fn=cmd_fly)

    s = sub.add_parser("ui", help="the flight dashboard in the browser: pre-flight checks, live flight, review")
    s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from a tablet on the network")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--logs", default="logs")
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_ui)

    s = sub.add_parser("calib-lens", help="fit the fisheye lens from a checkerboard waved in front of the drone")
    add_video_args(s)
    s.add_argument("--cols", type=int, default=9, help="inner corners across")
    s.add_argument("--rows", type=int, default=6, help="inner corners down")
    s.add_argument("--square", type=float, default=0.025, help="square size, metres")
    s.add_argument("--views", type=int, default=40)
    s.add_argument("--out", default="cameras/air65.json")
    s.add_argument("--preview", action="store_true")
    s.set_defaults(fn=cmd_calib_lens)

    s = sub.add_parser("calib-mount", help="measure the camera tilt with the drone on the start pad")
    add_video_args(s)
    s.add_argument("--camera", default="cameras/air65.json")
    s.add_argument("--detector", required=True)
    s.add_argument("--course", default="courses/oval-4.json")
    s.add_argument("--frames", type=int, default=60)
    s.add_argument("--dry-run", action="store_true", help="report only, don't update the camera file")
    s.set_defaults(fn=cmd_calib_mount)

    s = sub.add_parser("replay", help="run the detector and estimator over a recorded flight")
    s.add_argument("log", help="a logs/<flight> folder")
    s.add_argument("--detector", required=True)
    s.add_argument("--camera", default="cameras/air65.json")
    s.add_argument("--course", default="courses/oval-4.json")
    s.add_argument("--video-delay-ms", type=float, default=35.0)
    s.add_argument("--stick-delay-ms", type=float, default=25.0)
    s.add_argument("--video-out", help="annotated mp4: detections and the estimate's gates")
    s.set_defaults(fn=cmd_replay)

    s = sub.add_parser("record", help="log a flight: video, sticks sent, telemetry")
    add_video_args(s)
    add_link_args(s, required=False)
    s.add_argument("--joystick", type=int, help="fly through the PC with this joystick (e.g. the TX15 over USB)")
    s.add_argument("--map", default="r0,p1,t2,y3,a4", help="axis map, e.g. 'r0,p1,t2,y3,a4,inv=p'")
    s.add_argument("--logs", default="logs")
    s.add_argument("--label", default="")
    s.add_argument("--notes", default="")
    s.add_argument("--preview", action="store_true")
    s.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl+C)")
    s.set_defaults(fn=cmd_record)

    s = sub.add_parser("latency-flash", help="glass-to-glass delay with a flashing LED or screen patch")
    add_video_args(s)
    s.add_argument("--method", choices=["dtr", "screen"], default="dtr")
    s.add_argument("--flash-port", help="dtr: COM port whose DTR line drives the LED")
    s.add_argument("-n", type=int, default=120)
    s.add_argument("--out", default="logs/latency")
    s.set_defaults(fn=cmd_latency_flash)

    s = sub.add_parser("latency-osd", help="stick-to-video delay via the OSD stick overlay (disarmed)")
    add_video_args(s)
    add_link_args(s, required=True)
    s.add_argument("--stick", choices=["roll", "pitch", "yaw", "throttle"], default="yaw")
    s.add_argument("-n", type=int, default=120)
    s.add_argument("--out", default="logs/latency")
    s.set_defaults(fn=cmd_latency_osd)

    a = p.parse_args(argv)
    if a.cmd == "latency-flash" and a.method == "dtr" and not a.flash_port:
        p.error("--method dtr needs --flash-port")
    set_console_title(f"Air65 {a.cmd}")
    set_timer_resolution_1ms()
    a.fn(a)


if __name__ == "__main__":
    main()
