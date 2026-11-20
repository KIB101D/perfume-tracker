#!/usr/bin/env python3
"""Draw a box around every perfume bottle in a video and follow it, keeping the original audio.

    python detect_perfume.py input.mp4 -o out/output.mp4
    python detect_perfume.py input.mp4 -o out/output.mp4 --label --device mps

The detector is models/perfume.pt, trained by train.py on frames labeled by label_with_gemini.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# Audio codecs that can be stream-copied into an MP4 container as-is.
MP4_AUDIO_COPY = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}
# BGR colours when the model has several classes.
PALETTE = [(0, 0, 255), (255, 160, 0), (0, 200, 0), (255, 0, 255), (0, 220, 255), (255, 255, 0)]


@dataclass
class Options:
    model: str = "models/perfume.pt"
    conf: float = 0.3
    alpha: float = 0.35          # base smoothing: lower = smoother; raised automatically on fast motion
    hold: int = 8                # frames to keep (and coast) the box after the bottle is lost
    cut_threshold: float = 30.0  # scene-cut sensitivity (mean pixel difference); 0 disables
    imgsz: int | None = None     # None = the size the model was trained at
    device: str | None = None
    tracker: str = "bytetrack.yaml"
    color: tuple[int, int, int] = (0, 0, 255)  # BGR
    thickness: int = 4
    label: bool = False
    crf: int = 20
    preset: str = "veryfast"


@dataclass
class Result:
    frames: int = 0
    frames_with_box: int = 0
    fps: float = 0.0
    elapsed_s: float = 0.0
    audio: str = "none"
    segments: dict[str, list[tuple[float, float]]] = field(default_factory=dict)


# --------------------------------------------------------------------------- video helpers


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def parse_rate(rate: str | None) -> float:
    if not rate or rate in ("0/0", "0"):
        return 0.0
    num, _, den = rate.partition("/")
    return float(num) / float(den or 1)


# --------------------------------------------------------------------------- box logic


class BoxStabilizer:
    """Keeps one target per class, smooths its box adaptively, coasts it briefly when lost."""

    def __init__(self, alpha: float, hold: int):
        self.alpha = alpha
        self.hold = hold
        self.track_stats: dict[int, list[float]] = {}  # track id -> [conf_sum, count]
        self.target_id: int | None = None
        self.box: np.ndarray | None = None
        self.vel = np.zeros(4)
        self.conf = 0.0
        self.missed = 0

    def reset(self):
        """Drop the current box immediately (e.g. on a scene cut)."""
        self.box, self.target_id, self.missed = None, None, 0
        self.vel = np.zeros(4)

    def _mean_conf(self, tid: int) -> float:
        s, n = self.track_stats[tid]
        return s / n

    def update(self, boxes: np.ndarray, confs: np.ndarray, ids: np.ndarray | None):
        """boxes: (N, 4) xyxy for this class; returns the smoothed xyxy box or None."""
        chosen = None
        if len(boxes):
            if ids is None:  # the tracker has not confirmed a track yet: use the best raw box
                i = int(np.argmax(confs))
                chosen = (None, boxes[i], float(confs[i]))
            else:
                for tid, c in zip(ids, confs):
                    st = self.track_stats.setdefault(int(tid), [0.0, 0])
                    st[0] += float(c)
                    st[1] += 1
                present = {int(t): k for k, t in enumerate(ids)}
                best = max(present, key=self._mean_conf)
                # Stick to the current target unless another track is clearly better.
                if self.target_id in present and self._mean_conf(self.target_id) >= 0.8 * self._mean_conf(best):
                    best = self.target_id
                k = present[best]
                chosen = (best, boxes[k], float(confs[k]))

        if chosen is None:
            self.missed += 1
            if self.box is None:
                return None
            if self.missed > self.hold:
                self.reset()
                return None
            # Coast along the last motion, slowing down, instead of freezing on an empty spot.
            self.vel *= 0.7
            self.box = self.box + self.vel
            return self.box

        tid, raw, conf = chosen
        raw = raw.astype(float)
        switched = tid is not None and self.target_id is not None and tid != self.target_id
        if self.box is None or switched:
            self.box, self.vel = raw, np.zeros(4)
        else:
            # Adaptive smoothing: the faster any edge moves (relative to the box size), the less smoothing,
            # so the box follows moving, approaching and receding bottles without lag.
            prev = self.box
            diag = max(np.hypot(prev[2] - prev[0], prev[3] - prev[1]), 1.0)
            shift = float(np.abs(raw - prev).max()) / diag
            a = min(1.0, self.alpha + 4.0 * shift)
            self.box = a * raw + (1 - a) * prev
            self.vel = 0.5 * self.vel + 0.5 * (self.box - prev)
        if tid is not None:
            self.target_id = tid
        self.conf = conf
        self.missed = 0
        return self.box


class CutDetector:
    """Flags hard scene cuts by comparing tiny grayscale thumbnails of consecutive frames."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.prev: np.ndarray | None = None

    def __call__(self, frame: np.ndarray) -> bool:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        cut = self.prev is not None and float(np.mean(np.abs(small - self.prev))) > self.threshold
        self.prev = small
        return cut


def draw(frame: np.ndarray, box: np.ndarray, color, thickness: int, text: str | None):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.round().astype(int)
    x1, x2 = np.clip([x1, x2], 0, w - 1)
    y1, y2 = np.clip([y1, y2], 0, h - 1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if text:
        scale = max(0.5, h / 1080)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 6
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 8, ty + base), color, -1)
        cv2.putText(frame, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- main pipeline


def process_video(
    src: str | Path,
    dst: str | Path,
    opts: Options | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Result:
    """Detect, track, draw and encode. `progress(done_frames, total_frames)` is called periodically."""
    from ultralytics import YOLO

    opts = opts or Options()
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"input file not found: {src}")
    if not Path(opts.model).is_file():
        raise FileNotFoundError(f"model not found: {opts.model} (train it: see README)")
    dst.parent.mkdir(parents=True, exist_ok=True)

    info = probe(src)
    vstream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    astream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if vstream is None:
        raise ValueError(f"no video stream in {src}")
    fps = parse_rate(vstream.get("avg_frame_rate")) or parse_rate(vstream.get("r_frame_rate")) or 30.0
    total = int(vstream.get("nb_frames") or 0) or int(float(info["format"].get("duration", 0)) * fps)

    model = YOLO(opts.model)
    names = [model.names[i] for i in sorted(model.names)]
    colors = [opts.color] if len(names) == 1 else [PALETTE[i % len(PALETTE)] for i in range(len(names))]

    cap = cv2.VideoCapture(str(src))  # OpenCV applies rotation metadata itself
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"cannot read frames from {src}")
    h, w = frame.shape[:2]

    if astream is None:
        audio_args, audio_desc = [], "none in the input"
    elif astream["codec_name"] in MP4_AUDIO_COPY:
        audio_args, audio_desc = ["-map", "1:a:0", "-c:a", "copy"], f"copied ({astream['codec_name']})"
    else:
        audio_args, audio_desc = ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"], f"re-encoded {astream['codec_name']} -> aac"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-i", str(src),
        "-map", "0:v:0", *audio_args,
        "-c:v", "libx264", "-preset", opts.preset, "-crf", str(opts.crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dst),
    ]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    stabs = [BoxStabilizer(opts.alpha, opts.hold) for _ in names]
    is_cut = CutDetector(opts.cut_threshold) if opts.cut_threshold > 0 else (lambda _f: False)
    res = Result(fps=fps, audio=audio_desc, segments={n: [] for n in names})
    seg_start: list[float | None] = [None] * len(names)
    t0 = time.time()

    try:
        while ok:
            if is_cut(frame):
                for s in stabs:
                    s.reset()  # never carry a held / smoothed box across a scene change
            r = model.track(
                frame, persist=True, conf=opts.conf, tracker=opts.tracker, device=opts.device, verbose=False,
                **({"imgsz": opts.imgsz} if opts.imgsz else {}),
            )[0]
            b = r.boxes
            n = len(b)
            all_boxes = b.xyxy.cpu().numpy() if n else np.empty((0, 4))
            all_confs = b.conf.cpu().numpy() if n else np.empty(0)
            all_cls = b.cls.cpu().numpy().astype(int) if n else np.empty(0, int)
            all_ids = b.id.cpu().numpy().astype(int) if (n and b.id is not None) else None

            t = res.frames / fps
            drawn = False
            for ci, stab in enumerate(stabs):
                m = all_cls == ci
                box = stab.update(all_boxes[m], all_confs[m], all_ids[m] if all_ids is not None else None)
                if box is not None:
                    label = f"{names[ci]} {stab.conf:.2f}" if opts.label else None
                    draw(frame, box, colors[ci], opts.thickness, label)
                    drawn = True
                    if seg_start[ci] is None:
                        seg_start[ci] = t
                elif seg_start[ci] is not None:
                    res.segments[names[ci]].append((seg_start[ci], t))
                    seg_start[ci] = None
            res.frames_with_box += drawn

            ff.stdin.write(frame.tobytes())
            res.frames += 1
            if progress and res.frames % 10 == 0:
                progress(res.frames, total)
            ok, frame = cap.read()
    finally:
        cap.release()
        ff.stdin.close()
        code = ff.wait()

    for ci, start in enumerate(seg_start):
        if start is not None:
            res.segments[names[ci]].append((start, res.frames / fps))
    if code != 0:
        raise RuntimeError(f"ffmpeg exited with code {code}")
    res.elapsed_s = time.time() - t0
    if progress:
        progress(res.frames, res.frames)
    return res


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Draw a box around perfume bottles in a video, keeping the audio.")
    p.add_argument("input", help="input video, e.g. input.mp4")
    p.add_argument("-o", "--output", default="out/output.mp4", help="output file (default: out/output.mp4)")
    p.add_argument("--model", default="models/perfume.pt", help="trained detector (default: models/perfume.pt)")
    p.add_argument("--conf", type=float, default=0.3, help="confidence threshold (default 0.3)")
    p.add_argument("--alpha", type=float, default=0.35, help="base smoothing 0..1, lower = smoother (default 0.35)")
    p.add_argument("--hold", type=int, default=8, help="frames to keep the box after losing the bottle (default 8)")
    p.add_argument("--cut-threshold", type=float, default=30.0,
                   help="scene-cut sensitivity, mean pixel difference 0..255; 0 disables (default 30)")
    p.add_argument("--imgsz", type=int, help="inference size (default: the size the model was trained at)")
    p.add_argument("--device", help="mps, cpu or a CUDA index (default: auto)")
    p.add_argument("--thickness", type=int, default=4)
    p.add_argument("--color", default="0,0,255", help="box colour as B,G,R (default red)")
    p.add_argument("--label", action="store_true", help="draw the class name and confidence above the box")
    p.add_argument("--crf", type=int, default=20, help="x264 quality, lower = better (default 20)")
    a = p.parse_args(argv)

    opts = Options(
        model=a.model, conf=a.conf, alpha=a.alpha, hold=a.hold, cut_threshold=a.cut_threshold, imgsz=a.imgsz,
        device=a.device, thickness=a.thickness, color=tuple(int(c) for c in a.color.split(",")), label=a.label,
        crf=a.crf,
    )
    start = time.time()

    def show(done: int, total: int):
        speed = done / max(time.time() - start, 1e-6)
        pct = f"{100 * done / total:5.1f}%" if total else "     "
        sys.stdout.write(f"\r{pct}  frame {done}/{total or '?'}  {speed:5.1f} fps")
        sys.stdout.flush()

    try:
        res = process_video(a.input, a.output, opts, show)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1

    print(f"\n\nSaved: {Path(a.output).resolve()}")
    print(f"Frames: {res.frames}, with a box: {res.frames_with_box} ({100 * res.frames_with_box / max(res.frames, 1):.0f}%)")
    print(f"Audio: {res.audio}")
    for name, segs in res.segments.items():
        spans = ", ".join(f"{s:.2f}-{e:.2f}s" for s, e in segs) or "not found"
        print(f"  {name}: {spans}")
    if not any(res.segments.values()):
        print("Nothing found. Try a lower --conf, or retrain with more labeled frames (see README).")
    print(f"Time: {res.elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
