#!/usr/bin/env python3
"""talking-head-fx: calm, narration-style face effects for talking-head video.

Original implementation on OpenCV + numpy + Pillow. Fully local, no uploads.

Effects (one per run; chain runs to combine):
  pip      face crop as a rounded picture-in-picture window over an
           evidence/background image (person shrinks to the corner,
           evidence takes the screen)
  blurbg   background blur, face and shoulders stay sharp
  ring     a thin rounded ring around the face (pulses gently on video)
  caption  lower-third caption bar with text (needs a CJK font)

Face location: Haar cascade (bundled with OpenCV), largest face wins,
smoothed over time on video. Override any time with --box x,y,w,h.

Usage:
  python3 face_fx.py talk.mp4 --effect pip --over evidence.png --out out.mp4
  python3 face_fx.py portrait.jpg --effect blurbg --out out.png
  python3 face_fx.py talk.mp4 --effect caption --text "先看这组数字" --out out.mp4
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------- face location ----------

_cascade = None


def get_cascade():
    global _cascade
    if _cascade is None:
        path = os.path.join(cv2.data.haarcascades,
                            "haarcascade_frontalface_default.xml")
        _cascade = cv2.CascadeClassifier(path)
        if _cascade.empty():
            sys.exit("face cascade failed to load from OpenCV data")
    return _cascade


def detect_face(frame_bgr):
    """Return (x, y, w, h) of the largest face, or None."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = get_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(max(40, frame_bgr.shape[1] // 12),) * 2)
    if len(faces) == 0:
        return None
    return max((tuple(int(v) for v in f) for f in faces),
               key=lambda b: b[2] * b[3])


def expand_box(box, w_img, h_img, side=0.38, top=0.55, bottom=0.45):
    """Grow a face box into a head-and-shoulders crop, clamped to frame."""
    x, y, w, h = box
    x0 = max(0, int(x - w * side))
    x1 = min(w_img, int(x + w * (1 + side)))
    y0 = max(0, int(y - h * top))
    y1 = min(h_img, int(y + h * (1 + bottom)))
    return x0, y0, x1, y1


class BoxTracker:
    """Detects every N frames, EMA-smooths the box in between."""

    def __init__(self, manual=None, every=5, alpha=0.35):
        self.manual = manual
        self.every = every
        self.alpha = alpha
        self.box = None
        self.count = 0

    def update(self, frame_bgr):
        if self.manual is not None:
            return self.manual
        self.count += 1
        if self.box is None or self.count % self.every == 0:
            found = detect_face(frame_bgr)
            if found is not None:
                if self.box is None:
                    self.box = tuple(float(v) for v in found)
                else:
                    a = self.alpha
                    self.box = tuple(a * f + (1 - a) * b
                                     for f, b in zip(found, self.box))
        if self.box is None:
            return None
        return tuple(int(round(v)) for v in self.box)


# ---------- effects (frame in/out: BGR numpy arrays) ----------

def rounded_mask(w, h, radius_frac=0.16):
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    r = int(min(w, h) * radius_frac)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    return np.asarray(mask).astype(np.float32) / 255.0


def effect_pip(frame, box, bg, pos="br", scale=0.30, accent=(38, 30, 196)):
    """Composite the head-and-shoulders crop as a PiP over bg (BGR)."""
    H, W = bg.shape[:2]
    x0, y0, x1, y1 = expand_box(box, frame.shape[1], frame.shape[0])
    crop = frame[y0:y1, x0:x1]
    pw = int(W * scale)
    ph = int(pw * crop.shape[0] / crop.shape[1])
    if ph > H * 0.6:
        ph = int(H * 0.6)
        pw = int(ph * crop.shape[1] / crop.shape[0])
    crop = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA)
    margin = int(W * 0.03)
    px = W - pw - margin if pos in ("br", "tr") else margin
    py = H - ph - margin if pos in ("br", "bl") else margin
    out = bg.copy()
    # border: draw a slightly larger rounded rect in the accent color first
    border = 6
    canvas = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(canvas)
    r = int(min(pw, ph) * 0.16)
    d.rounded_rectangle([px - border, py - border, px + pw + border,
                         py + ph + border], radius=r + border,
                        fill=(accent[2], accent[1], accent[0]))
    out = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    mask = rounded_mask(pw, ph)[..., None]
    region = out[py:py + ph, px:px + pw].astype(np.float32)
    out[py:py + ph, px:px + pw] = (
        region * (1 - mask) + crop.astype(np.float32) * mask).astype(np.uint8)
    return out


def effect_blurbg(frame, box, blur=31):
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = expand_box(box, W, H, side=0.55, top=0.75, bottom=0.65)
    blurred = cv2.GaussianBlur(frame, (blur, blur), 0)
    mask = np.zeros((H, W), dtype=np.float32)
    center = ((x0 + x1) // 2, (y0 + y1) // 2)
    axes = (max((x1 - x0) // 2, 1), max((y1 - y0) // 2, 1))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (61, 61), 0)[..., None]
    return (frame.astype(np.float32) * mask +
            blurred.astype(np.float32) * (1 - mask)).astype(np.uint8)


def effect_ring(frame, box, accent=(38, 30, 196), t=0.0, pulse=True):
    x, y, w, h = box
    pad = int(w * 0.12)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
    alpha = 0.55 + 0.35 * math.sin(t * 2.2) if pulse else 0.9
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), accent, 5, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyh.ttf",
]


def load_font(size, font_path=None):
    paths = [font_path] if font_path else FONT_CANDIDATES
    for p in paths:
        if p and os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    sys.exit("no usable font found; pass --font with a CJK font path "
             "(e.g. C:/Windows/Fonts/msyh.ttc)")


def effect_caption(frame, text, font_path=None, t=0.0, fade=0.6):
    H, W = frame.shape[:2]
    bar_h = int(H * 0.13)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    alpha = 168 if t >= fade else int(168 * t / fade)
    d.rectangle([0, H - bar_h, W, H], fill=(12, 12, 14, alpha))
    font = load_font(int(bar_h * 0.44), font_path)
    d.text((int(W * 0.045), H - bar_h + int(bar_h * 0.27)), text,
           font=font, fill=(245, 245, 245, 255))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ---------- io ----------

def is_video(path):
    return os.path.splitext(path)[1].lower() in (".mp4", ".mov", ".mkv", ".avi")


def parse_box(s):
    if not s:
        return None
    vals = tuple(int(v) for v in s.split(","))
    if len(vals) != 4:
        sys.exit("--box must be x,y,w,h")
    return vals


def parse_color(s):
    vals = tuple(int(v) for v in s.split(","))
    if len(vals) != 3:
        sys.exit("--accent must be R,G,B")
    r, g, b = vals
    return (b, g, r)  # store as BGR for OpenCV


def main():
    ap = argparse.ArgumentParser(description="Calm face effects for talking-head video.")
    ap.add_argument("input")
    ap.add_argument("--effect", required=True,
                    choices=["pip", "blurbg", "ring", "caption"])
    ap.add_argument("--over", help="background/evidence image (pip only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", help="manual face box x,y,w,h (skips detection)")
    ap.add_argument("--pos", default="br", choices=["br", "bl", "tr", "tl"])
    ap.add_argument("--scale", type=float, default=0.30,
                    help="PiP width as a fraction of frame width")
    ap.add_argument("--accent", default="196,30,38",
                    help="accent color R,G,B")
    ap.add_argument("--text", help="caption text (caption only)")
    ap.add_argument("--font", help="CJK font path (caption only)")
    args = ap.parse_args()

    if args.effect == "pip" and not args.over:
        sys.exit("pip needs --over <evidence image>")
    if args.effect == "caption" and not args.text:
        sys.exit("caption needs --text")

    accent_bgr = parse_color(args.accent)
    tracker = BoxTracker(manual=parse_box(args.box))
    bg = None
    if args.effect == "pip":
        bg = cv2.imread(args.over)
        if bg is None:
            sys.exit(f"cannot read --over image: {args.over}")

    def process(frame, t):
        box = tracker.update(frame)
        if box is None:
            sys.exit("no face detected; rerun with --box x,y,w,h")
        if args.effect == "pip":
            return effect_pip(frame, box, bg, args.pos, args.scale, accent_bgr)
        if args.effect == "blurbg":
            return effect_blurbg(frame, box)
        if args.effect == "ring":
            return effect_ring(frame, box, accent_bgr, t)
        return effect_caption(frame, args.text, args.font, t)

    if not is_video(args.input):
        frame = cv2.imread(args.input)
        if frame is None:
            sys.exit(f"cannot read input: {args.input}")
        out = process(frame, t=1.0)
        if not cv2.imwrite(args.out, out):
            sys.exit(f"cannot write output: {args.out}")
        print(f"wrote {args.out}")
        return

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if args.effect == "pip":
        out_size = (bg.shape[1], bg.shape[0])
    else:
        out_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, out_size)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(process(frame, t=n / fps))
        n += 1
    cap.release()
    writer.release()
    print(f"wrote {args.out} ({n} frames)")


if __name__ == "__main__":
    main()
