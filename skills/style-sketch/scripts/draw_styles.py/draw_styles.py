#!/usr/bin/env python3
"""style-sketch: turn a reference image into stylized frames + a drawing-reveal GIF.

Pure numpy + Pillow, runs fully offline on CPU. Original implementation.

Styles:
  lineart    black line drawing on white paper
  inkwash    grayscale ink-wash with soft edges and paper grain
  papercut   two-tone paper-cut (deep red on paper white) with cut outlines
  woodblock  flat muted color blocks with bold dark outlines
  whiteboard marker-style lines on an off-white board

Usage:
  python3 draw_styles.py INPUT --style lineart --out out/
  python3 draw_styles.py INPUT --style all --out out/ --frames 24 --vertical
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageFilter


# ---------- basic image helpers ----------

def load_image(path, max_dim):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_dim / max(w, h))
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


def to_vertical(img, ratio_w=9, ratio_h=16):
    """Pad with the image's edge-average color to a vertical ratio."""
    w, h = img.size
    target_w = round(h * ratio_w / ratio_h)
    if target_w <= w:  # already vertical enough: center-crop width
        x0 = (w - target_w) // 2
        return img.crop((x0, 0, x0 + target_w, h))
    arr = np.asarray(img).astype(np.float32)
    border = np.concatenate([arr[:, :4].reshape(-1, 3), arr[:, -4:].reshape(-1, 3)])
    bg = tuple(int(v) for v in border.mean(axis=0))
    canvas = Image.new("RGB", (target_w, h), bg)
    canvas.paste(img, ((target_w - w) // 2, 0))
    return canvas


def gray_of(img):
    return np.asarray(img.convert("L")).astype(np.float32) / 255.0


def edge_strength(gray):
    """Sobel gradient magnitude, normalized to 0..1."""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = mag / np.percentile(mag, 99.5)
    return np.clip(mag, 0, 1)


def soft_ink(edges, low=0.08, high=0.55):
    """Map edge strength to ink coverage with a soft ramp."""
    return np.clip((edges - low) / max(high - low, 1e-6), 0, 1)


def thicken(ink):
    """Dilate an ink map by one pixel so lines read at small sizes."""
    img = Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(img).astype(np.float32) / 255.0


def paper_grain(shape, rng, strength=0.05):
    """Low-frequency blotches + fine noise, as a multiplicative texture."""
    h, w = shape
    small = rng.random((max(h // 24, 2), max(w // 24, 2))).astype(np.float32)
    blotch = np.asarray(
        Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    ).astype(np.float32) / 255.0
    fine = rng.random(shape).astype(np.float32)
    tex = 1.0 - strength * (0.7 * (blotch - 0.5) + 0.3 * (fine - 0.5))
    return tex


def compose(base_rgb, ink, ink_color):
    """Paint ink_color over base_rgb where ink map is strong."""
    ink3 = ink[..., None]
    color = np.array(ink_color, dtype=np.float32)[None, None, :]
    out = base_rgb * (1 - ink3) + color * ink3
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ---------- styles: each returns (PIL image, ink-strength map for reveal) ----------

def style_lineart(img, rng):
    g = gray_of(img.filter(ImageFilter.GaussianBlur(0.8)))
    ink = thicken(soft_ink(edge_strength(g)))
    base = np.full((*g.shape, 3), 252.0, dtype=np.float32)
    return compose(base, ink, (26, 26, 30)), ink


def style_inkwash(img, rng):
    g = gray_of(img.filter(ImageFilter.GaussianBlur(1.1)))
    # gentle S-curve for wash contrast
    g2 = np.clip(g * g * (3 - 2 * g) * 0.55 + g * 0.45, 0, 1)
    ink = soft_ink(edge_strength(g), 0.10, 0.6) * 0.75
    base = (g2 * 250.0)[..., None].repeat(3, axis=2)
    base = base * paper_grain(g.shape, rng, 0.10)[..., None]
    out = compose(base.astype(np.float32), ink, (30, 30, 34))
    strength = np.clip((1 - g2) * 0.7 + ink * 0.6, 0, 1)
    return out, strength


def style_papercut(img, rng):
    g = gray_of(img.filter(ImageFilter.GaussianBlur(1.0)))
    red = np.array([196, 30, 38], dtype=np.float32)
    paper = np.array([247, 241, 230], dtype=np.float32)
    dark = g < 0.52
    base = np.where(dark[..., None], red[None, None, :], paper[None, None, :])
    ink = thicken(soft_ink(edge_strength(g), 0.12, 0.5)) * 0.85
    out = compose(base.astype(np.float32), ink, (120, 14, 20))
    strength = dark.astype(np.float32) * 0.8 + ink * 0.5
    return out, np.clip(strength, 0, 1)


def style_woodblock(img, rng):
    palette = Image.new("P", (16, 16))
    muted = [232, 222, 200, 168, 62, 58, 96, 110, 88, 70, 84, 66,
             140, 96, 74, 52, 44, 40, 120, 128, 140, 88, 96, 104]
    palette.putpalette(muted + [0] * (768 - len(muted)))
    flat = img.quantize(palette=palette, dither=Image.Dither.NONE).convert("RGB")
    g = gray_of(img.filter(ImageFilter.GaussianBlur(0.8)))
    ink = thicken(soft_ink(edge_strength(g), 0.14, 0.5))
    base = np.asarray(flat).astype(np.float32)
    out = compose(base, ink * 0.9, (38, 32, 30))
    strength = ink * 0.7 + (1 - g) * 0.3
    return out, np.clip(strength, 0, 1)


def style_whiteboard(img, rng):
    g = gray_of(img.filter(ImageFilter.GaussianBlur(0.8)))
    ink = thicken(soft_ink(edge_strength(g), 0.09, 0.5))
    # marker feel: uneven ink density
    ink = np.clip(ink * (0.8 + 0.35 * rng.random(g.shape).astype(np.float32)), 0, 1)
    base = np.full((*g.shape, 3), 250.0, dtype=np.float32)
    base[..., 2] = 246.0
    return compose(base, ink, (43, 54, 78)), ink


STYLES = {
    "lineart": style_lineart,
    "inkwash": style_inkwash,
    "papercut": style_papercut,
    "woodblock": style_woodblock,
    "whiteboard": style_whiteboard,
}

BACKGROUNDS = {
    "lineart": (252, 252, 252),
    "inkwash": (250, 250, 250),
    "papercut": (247, 241, 230),
    "woodblock": (232, 222, 200),
    "whiteboard": (250, 250, 246),
}


# ---------- reveal animation ----------

def reveal_gif(final_img, strength, bg_color, frames, duration_ms=90, seed=7):
    """Reveal the image stroke-by-stroke: strong ink first, with a
    top-left to bottom-right sweep mixed in, like a hand moving across."""
    rng = np.random.default_rng(seed)
    h, w = strength.shape
    yy, xx = np.mgrid[0:h, 0:w]
    sweep = (xx / max(w - 1, 1) + yy / max(h - 1, 1)) / 2.0
    order = 0.62 * strength + 0.30 * (1.0 - sweep) + 0.08 * rng.random(strength.shape)
    order = order / order.max()
    final = np.asarray(final_img).astype(np.float32)
    bg = np.array(bg_color, dtype=np.float32)[None, None, :]
    out_frames = []
    for i in range(frames):
        t = (i + 1) / frames
        eased = 1 - (1 - t) ** 2  # ease-out: fast start, careful finish
        mask = (order >= 1 - eased)[..., None]
        frame = np.where(mask, final, bg)
        out_frames.append(Image.fromarray(frame.astype(np.uint8)))
    out_frames.append(final_img)  # hold the finished frame
    return out_frames


def main():
    ap = argparse.ArgumentParser(description="Stylize an image and export a reveal GIF.")
    ap.add_argument("input")
    ap.add_argument("--style", default="lineart",
                    choices=list(STYLES) + ["all"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--max-dim", type=int, default=720)
    ap.add_argument("--vertical", action="store_true", help="pad/crop to 9:16")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"input not found: {args.input}")
    os.makedirs(args.out, exist_ok=True)
    img = load_image(args.input, args.max_dim)
    if args.vertical:
        img = to_vertical(img)

    names = list(STYLES) if args.style == "all" else [args.style]
    rng = np.random.default_rng(42)
    for name in names:
        styled, strength = STYLES[name](img, rng)
        png_path = os.path.join(args.out, f"{name}.png")
        styled.save(png_path)
        frames = reveal_gif(styled, strength, BACKGROUNDS[name], args.frames)
        gif_path = os.path.join(args.out, f"{name}-reveal.gif")
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                       duration=90, loop=0)
        print(f"{name}: {png_path} + {gif_path} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
