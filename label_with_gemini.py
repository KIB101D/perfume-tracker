#!/usr/bin/env python3
"""Auto-label perfume bottles with Gemini: videos / photos -> frames -> boxes in YOLO format.

The output folder is a raw labeled set that build_dataset.py turns into a training dataset:
    <out>/images/<source>__<n>.jpg
    <out>/labels/<source>__<n>.txt      one "0 cx cy w h" line per bottle, empty file = no bottle
    <out>/previews/sheet_<k>.jpg        contact sheets with the boxes drawn, to check by eye
    <out>/log.jsonl                     one line per frame: boxes, tokens, time

Usage:
    export GEMINI_API_KEY=...
    python label_with_gemini.py input.mp4 -o raw/demo --fps 3
    python label_with_gemini.py photos/ -o raw/web            # a folder of perfume photos from the internet
Already labeled frames are skipped, so a run cut by a rate limit can simply be started again.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Paid-tier list prices, USD per 1M tokens (same table as screen-to-bug-report/src/lib/config.ts).
PRICING = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-2.5-flash": (0.30, 2.50),
}

SYSTEM_PROMPT = """You are an object detector. Find every {what} in the image.
Rules:
- A bottle counts even when its shape is unusual (a gold bar, a flower cap, a stone, a figure).
- The box covers the whole bottle including the cap, as tight as possible.
- Never box the hand, the packaging box, phones, glasses or other objects.
- A bottle that is cut by the frame edge or partly hidden still counts; box its visible part.
- No bottle in the image: return an empty list.
Return box_2d as [ymin, xmin, ymax, xmax] normalised to 0-1000."""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
            "label": {"type": "STRING"},
        },
        "required": ["box_2d", "label"],
    },
}

TRANSIENT = re.compile(r"\b(429|500|503|504)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|timed? ?out|deadline", re.I)


# --------------------------------------------------------------------------- inputs


def slug(p: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", p.stem).strip("-") or "src"


def collect(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for s in paths:
        p = Path(s)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXT | IMAGE_EXT)
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"not found: {p}")
    return out


def frames_from(path: Path, fps: float, max_side: int):
    """Yields (name, BGR image). Videos are sampled at `fps`; photos are taken as they are."""
    def fit(img):
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img

    if path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        if img is not None:
            yield f"{slug(path)}__0000", fit(img)
        return
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f"{slug(path)}__{i:05d}", fit(frame)
        i += 1
    cap.release()


# --------------------------------------------------------------------------- Gemini


class GeminiDetector:
    def __init__(self, model: str, what: str, thinking: str | None, resolution: str):
        from google import genai
        from google.genai import types

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("Set GEMINI_API_KEY (https://aistudio.google.com/apikey).")
        self.types = types
        self.client = genai.Client(api_key=key)
        self.model = model
        self.what = what
        self.thinking = thinking
        self.resolution = resolution

    def _config(self, with_thinking: bool):
        t = self.types
        cfg = dict(
            system_instruction=SYSTEM_PROMPT.format(what=self.what),
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0,
            media_resolution=getattr(t.MediaResolution, f"MEDIA_RESOLUTION_{self.resolution}"),
        )
        if with_thinking and self.thinking:
            cfg["thinking_config"] = t.ThinkingConfig(thinking_level=getattr(t.ThinkingLevel, self.thinking))
        return t.GenerateContentConfig(**cfg)

    def detect(self, jpeg: bytes) -> tuple[list[list[float]], dict]:
        """Returns boxes as [x1, y1, x2, y2] in 0..1 and a usage dict."""
        t = self.types
        contents = [t.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), f"Detect every {self.what}."]
        with_thinking = True
        delays = [4, 8, 15, 30]
        for attempt in range(len(delays) + 1):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=contents, config=self._config(with_thinking))
                return parse_boxes(r.text), usage_of(r)
            except Exception as e:  # noqa: BLE001  (SDK raises several error types)
                msg = str(e)
                if with_thinking and "thinking" in msg.lower():
                    with_thinking = False  # this model does not take a thinking level: retry without it
                    continue
                if attempt < len(delays) and TRANSIENT.search(msg):
                    time.sleep(delays[attempt])
                    continue
                raise
        raise RuntimeError("unreachable")


def parse_boxes(text: str | None) -> list[list[float]]:
    data = json.loads(text or "[]")
    boxes = []
    for item in data if isinstance(data, list) else []:
        b = item.get("box_2d") if isinstance(item, dict) else None
        if not b or len(b) != 4:
            continue
        ymin, xmin, ymax, xmax = (min(max(float(v), 0.0), 1000.0) / 1000 for v in b)
        if xmax - xmin > 0.005 and ymax - ymin > 0.005:
            boxes.append([xmin, ymin, xmax, ymax])
    return boxes


def usage_of(r) -> dict:
    u = getattr(r, "usage_metadata", None)
    return {
        "in": getattr(u, "prompt_token_count", 0) or 0,
        "out": (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0),
    }


# --------------------------------------------------------------------------- output


def yolo_lines(boxes: list[list[float]]) -> str:
    return "".join(
        f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n" for x1, y1, x2, y2 in boxes
    )


def contact_sheets(out: Path, names: list[str], per_sheet: int = 24, thumb_h: int = 300):
    prev = out / "previews"
    prev.mkdir(exist_ok=True)
    for old in prev.glob("sheet_*.jpg"):
        old.unlink()
    tiles = []
    for n in names:
        img = cv2.imread(str(out / "images" / f"{n}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        for line in (out / "labels" / f"{n}.txt").read_text().splitlines():
            _, cx, cy, bw, bh = map(float, line.split())
            p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
            p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            cv2.rectangle(img, p1, p2, (0, 0, 255), max(2, w // 200))
        s = thumb_h / h
        t = cv2.resize(img, (round(w * s), thumb_h))
        cv2.putText(t, n.split("__")[-1], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    for k in range(0, len(tiles), per_sheet):
        chunk = tiles[k:k + per_sheet]
        tw = max(t.shape[1] for t in chunk)
        chunk = [cv2.copyMakeBorder(t, 2, 2, 2, 2 + tw - t.shape[1], cv2.BORDER_CONSTANT) for t in chunk]
        cols = 6
        while len(chunk) % cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[i:i + cols]) for i in range(0, len(chunk), cols)]
        cv2.imwrite(str(prev / f"sheet_{k // per_sheet + 1:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def run(sources: list[Path], out: Path, detector, fps: float, max_side: int, workers: int) -> dict:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")
    todo, names = [], []
    for src in sources:
        for name, img in frames_from(src, fps, max_side):
            names.append(name)
            if (out / "labels" / f"{name}.txt").exists():
                continue  # resume: labeled in an earlier run
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            todo.append(name)

    stats = {"frames": len(names), "new": len(todo), "with_box": 0, "boxes": 0, "in": 0, "out": 0, "failed": 0}
    t0 = time.time()

    def job(name: str):
        jpeg = (out / "images" / f"{name}.jpg").read_bytes()
        s = time.time()
        boxes, usage = detector.detect(jpeg)
        return name, boxes, usage, time.time() - s

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, n): n for n in todo}
        for i, f in enumerate(as_completed(futures), 1):
            name = futures[f]
            try:
                name, boxes, usage, dt = f.result()
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                print(f"\n  {name}: {str(e)[:200]}", file=sys.stderr)
                continue
            (out / "labels" / f"{name}.txt").write_text(yolo_lines(boxes))
            log.write(json.dumps({"frame": name, "boxes": boxes, **usage, "sec": round(dt, 2)}) + "\n")
            stats["with_box"] += bool(boxes)
            stats["boxes"] += len(boxes)
            stats["in"] += usage["in"]
            stats["out"] += usage["out"]
            sys.stdout.write(f"\r  {i}/{len(todo)} frames labeled")
            sys.stdout.flush()
    log.close()
    stats["sec"] = round(time.time() - t0, 1)
    contact_sheets(out, [n for n in names if (out / "labels" / f"{n}.txt").exists()])
    return stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Label perfume bottles in videos/photos with Gemini (YOLO format).")
    p.add_argument("inputs", nargs="+", help="videos, photos or folders")
    p.add_argument("-o", "--out", required=True, help="output folder, e.g. raw/demo")
    p.add_argument("--fps", type=float, default=3, help="frames per second taken from videos (default 3)")
    p.add_argument("--max-side", type=int, default=1280, help="longest image side saved and sent (default 1280)")
    p.add_argument("--what", default="perfume bottle", help="what to box (default: 'perfume bottle')")
    p.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    p.add_argument("--thinking", default="MINIMAL", help="MINIMAL | LOW | MEDIUM | HIGH | none (default MINIMAL)")
    p.add_argument("--resolution", default="HIGH", help="media resolution LOW | MEDIUM | HIGH (default HIGH)")
    p.add_argument("--workers", type=int, default=4, help="parallel requests (lower it if you hit 429)")
    a = p.parse_args(argv)

    sources = collect(a.inputs)
    if not sources:
        print("No videos or images found.", file=sys.stderr)
        return 1
    det = GeminiDetector(a.model, a.what, None if a.thinking.lower() == "none" else a.thinking.upper(),
                         a.resolution.upper())
    out = Path(a.out)
    s = run(sources, out, det, a.fps, a.max_side, a.workers)
    price_in, price_out = PRICING.get(a.model, (0, 0))
    usd = s["in"] / 1e6 * price_in + s["out"] / 1e6 * price_out
    print(f"\n\nFrames: {s['frames']} ({s['new']} new), with a bottle: {s['with_box']}, boxes: {s['boxes']}, "
          f"failed: {s['failed']}")
    print(f"Tokens: {s['in']} in / {s['out']} out, about ${usd:.4f} at paid-tier prices, {s['sec']} s")
    print(f"Check the boxes by eye: {(out / 'previews').resolve()}")
    print("Wrong frame? Fix or empty its .txt in labels/, or delete the .txt and run again to relabel it.")
    return 0 if not s["failed"] else 2


if __name__ == "__main__":
    sys.exit(main())
