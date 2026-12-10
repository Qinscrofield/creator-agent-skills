#!/usr/bin/env python3
"""narration-template-video: 把写好的中文口播文案按题材模板渲染成 9:16 竖屏 MP4。

流程：文案分段 -> edge-tts 逐段合成中文配音 -> Pillow 按模板画每段画面
（大字幕与配音同步）-> ffmpeg 拼成片。文案必须由人写好，本脚本不生成
任何文案内容，不克隆音色，唯一联网动作是 edge-tts 合成。
"""

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
MARGIN = 96
SKILL_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = SKILL_DIR / "templates"

# 字体候选：(路径, 族名关键词)。TTC 里自动挑简体中文（SC）字面。
FONT_CANDIDATES = {
    ("serif", "regular"): [
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/STSONG.TTF",
    ],
    ("serif", "bold"): [
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSerifCJK-Bold.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/STSONG.TTF",
    ],
    ("sans", "regular"): [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/Deng.ttf",
    ],
    ("sans", "bold"): [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ],
}

_font_cache = {}


def _sc_index(path: str) -> int:
    """TTC 里找简体中文（SC）字面的下标，找不到回 0。"""
    for i in range(12):
        try:
            name = ImageFont.truetype(path, 20, index=i).getname()[0]
        except Exception:
            break
        if name.endswith(" SC") or "Simplified" in name:
            return i
    return 0


def load_font(family: str, weight: str, size: int, override: str = None) -> ImageFont.FreeTypeFont:
    key = (family, weight, size, override)
    if key in _font_cache:
        return _font_cache[key]
    if override:
        font = ImageFont.truetype(override, size, index=_sc_index(override))
        _font_cache[key] = font
        return font
    for path in FONT_CANDIDATES.get((family, weight), []):
        if Path(path).exists():
            font = ImageFont.truetype(path, size, index=_sc_index(path))
            _font_cache[key] = font
            return font
    raise SystemExit(
        f"找不到{family}/{weight}中文字体。Linux 装 fonts-noto-cjk，"
        "Windows 一般自带微软雅黑/宋体；也可以用 --font 指定字体文件路径。"
    )


# ---------- 文案分段 ----------

SENTENCE_END = "。！？…"
CLAUSE_SPLIT = "，、；："


def parse_script(raw: str):
    """第一行 '# 标题' 是标题（可选）；其余是正文。"""
    title, lines = None, []
    for line in raw.splitlines():
        s = line.strip()
        if title is None and s.startswith("# "):
            title = s[2:].strip()
        elif s.startswith("## "):
            lines.append("")  # 小节标题只作分段
        else:
            lines.append(line)
    return title, "\n".join(lines)


def split_sentences(paragraph: str):
    parts, buf = [], ""
    for ch in paragraph:
        buf += ch
        if ch in SENTENCE_END:
            parts.append(buf.strip())
            buf = ""
    if buf.strip():
        parts.append(buf.strip())
    return [p for p in parts if p]


def split_long(sentence: str, max_chars: int):
    """超长句按逗号类标点切到 max_chars 以内。"""
    if len(sentence) <= max_chars:
        return [sentence]
    chunks, buf = [], ""
    for ch in sentence:
        buf += ch
        if ch in CLAUSE_SPLIT and len(buf) >= max_chars * 0.65:
            chunks.append(buf.strip())
            buf = ""
    if buf.strip():
        chunks.append(buf.strip())
    # 仍有超长的（无标点长串）硬切
    out = []
    for c in chunks:
        while len(c) > max_chars:
            out.append(c[:max_chars])
            c = c[max_chars:]
        if c:
            out.append(c)
    return out


def segment(body: str, max_chars: int):
    """按段落->句子切分，再把短句合并成场景，每场景不超过 max_chars 字。"""
    scenes = []
    for para in re.split(r"\n\s*\n", body):
        para = re.sub(r"\s+", "", para.strip())
        if not para:
            continue
        pieces = []
        for sent in split_sentences(para):
            pieces.extend(split_long(sent, max_chars))
        cur = ""
        for p in pieces:
            if cur and len(cur) + len(p) > max_chars:
                scenes.append(cur)
                cur = p
            else:
                cur += p
        if cur:
            scenes.append(cur)
    return scenes


# ---------- 配音 ----------

async def _tts_one(text: str, voice: str, rate: str, out: Path, proxy: str = None,
                   state: dict = None):
    import edge_tts

    if state is not None and state.get("fallback"):
        await _tts_fallback(text, voice, rate, out, proxy)
        return
    try:
        await edge_tts.Communicate(
            text, voice, rate=rate, proxy=proxy, connect_timeout=15
        ).save(str(out))
    except Exception:
        # 某些代理/网关会改写 WebSocket 握手响应头，aiohttp 会拒绝连接；
        # 退到内置的最小客户端（websockets 库 + 同一公开协议）再试一次，
        # 之后整批都走兜底，不再逐段重试。
        if state is not None:
            state["fallback"] = True
        await _tts_fallback(text, voice, rate, out, proxy)


async def _tts_fallback(text: str, voice: str, rate: str, out: Path, proxy: str = None):
    """最小 Edge readaloud 客户端：发 speech.config + SSML，收 MP3 二进制帧。"""
    import ssl
    import uuid
    from datetime import datetime, timezone
    from xml.sax.saxutils import escape

    try:
        import websockets
    except ImportError:
        raise SystemExit(
            "edge-tts 连接被代理拦截，且未装 websockets 兜底库。"
            "请 pip install websockets 后重试，或换一个网络出口。"
        )
    from edge_tts import drm
    from edge_tts.constants import SEC_MS_GEC_VERSION, WSS_HEADERS, WSS_URL

    url = (f"{WSS_URL}&ConnectionId={uuid.uuid4().hex}"
           f"&Sec-MS-GEC={drm.DRM.generate_sec_ms_gec()}"
           f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}")
    headers = {k: v for k, v in WSS_HEADERS.items() if k != "Sec-WebSocket-Version"}
    ts = datetime.now(timezone.utc).strftime("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")
    config = {
        "context": {"synthesis": {"audio": {
            "metadataoptions": {"sentenceBoundaryEnabled": "false",
                                "wordBoundaryEnabled": "false"},
            "outputFormat": "audio-24khz-48kbitrate-mono-mp3",
        }}}
    }
    ssml = (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='zh-CN'>"
        f"<voice name='{voice}'><prosody pitch='+0Hz' rate='{rate}' volume='+0%'>"
        f"{escape(text)}</prosody></voice></speak>"
    )
    audio = bytearray()
    async with websockets.connect(
        url, proxy=proxy, additional_headers=headers,
        ssl=ssl.create_default_context(), compression=None,
        open_timeout=20, close_timeout=10,
    ) as ws:
        await ws.send(
            f"X-Timestamp:{ts}\r\nContent-Type:application/json; charset=utf-8\r\n"
            f"Path:speech.config\r\n\r\n{json.dumps(config)}"
        )
        await ws.send(
            f"X-RequestId:{uuid.uuid4().hex}\r\nContent-Type:application/ssml+xml\r\n"
            f"X-Timestamp:{ts}Z\r\nPath:ssml\r\n\r\n{ssml}"
        )
        async for message in ws:
            if isinstance(message, bytes):
                header_len = int.from_bytes(message[:2], "big")
                header = message[2:2 + header_len].decode("utf-8", "replace")
                if "Path:audio" in header:
                    audio.extend(message[2 + header_len:])
            elif "Path:turn.end" in message:
                break
    if not audio:
        raise SystemExit("配音合成无音频返回（兜底客户端），检查网络/音色名后重试。")
    out.write_bytes(bytes(audio))


def synthesize(texts, voice: str, rate: str, workdir: Path, proxy: str = None):
    if proxy is None:
        import os
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or None
    paths, state = [], {}
    for i, text in enumerate(texts):
        p = workdir / f"voice_{i:03d}.mp3"
        asyncio.run(_tts_one(text, voice, rate, p, proxy, state))
        if not p.exists() or p.stat().st_size == 0:
            raise SystemExit(f"第 {i + 1} 段配音合成失败（edge-tts 无输出），检查网络后重试。")
        paths.append(p)
    return paths


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


# ---------- 画面渲染 ----------

def hex_rgb(s: str):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def make_background(tpl: dict) -> Image.Image:
    bg = tpl["background"]
    top, bottom = np.array(hex_rgb(bg["top"]), float), np.array(hex_rgb(bg["bottom"]), float)
    if bg.get("type") == "solid":
        img = Image.new("RGB", (W, H), tuple(top.astype(int)))
    else:
        t = np.linspace(0, 1, H)[:, None, None]
        arr = (top[None, None, :] * (1 - t) + bottom[None, None, :] * t)
        arr = np.repeat(arr, W, axis=1).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
    # 柔和光晕
    glow_color = bg.get("glow")
    if glow_color:
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.sqrt(((xx - W * 0.5) / (W * 0.75)) ** 2 + ((yy - H * 0.42) / (H * 0.5)) ** 2)
        alpha = np.clip(1 - d, 0, 1) ** 2 * 0.55
        base = np.asarray(img).astype(float)
        glow = np.array(hex_rgb(glow_color), float)
        img = Image.fromarray((base * (1 - alpha[..., None]) + glow * alpha[..., None]).astype(np.uint8))
    return img


CLOSING_PUNCT = "。！？；：、）】》」』%…—·"
OPENING_PUNCT = "（【《「『"


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int):
    """中文按字宽折行：闭合标点不落行首，开口标点不落行尾。"""
    lines, cur = [], ""
    for ch in text:
        trial = cur + ch
        if cur and font.getlength(trial) > max_width and ch not in CLOSING_PUNCT:
            if cur[-1] in OPENING_PUNCT and len(cur) > 1:
                lines.append(cur[:-1])
                cur = cur[-1] + ch
            else:
                lines.append(cur)
                cur = ch
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def wrap_balanced(text: str, font: ImageFont.FreeTypeFont, max_width: int):
    """标题折行：行数最少的前提下各行宽度尽量均衡，避免末行只剩一两个字。"""
    lines = wrap_text(text, font, max_width)
    if len(lines) < 2:
        return lines
    n = len(lines)
    # 在不超宽的前提下，把字尽量均分到 n 行（按字数近似，中文等宽）
    per = -(-len(text) // n)
    balanced, i = [], 0
    while i < len(text):
        take = per
        while i + take < len(text) and text[i + take] in CLOSING_PUNCT:
            take += 1
        balanced.append(text[i:i + take])
        i += take
    if all(font.getlength(l) <= max_width for l in balanced):
        return balanced
    return lines


def draw_tracked(draw, xy, text, font, fill, tracking=10):
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + tracking
    return x


def tracked_width(text, font, tracking=10):
    return sum(font.getlength(c) + tracking for c in text) - tracking


def draw_decor(img: Image.Image, tpl: dict, scene_text: str, font_override=None):
    decor = tpl.get("decor", "none")
    accent = hex_rgb(tpl["accent"])
    if decor == "big_char":
        ch = next((c for c in scene_text if "一" <= c <= "鿿"), "史")
        font = load_font("serif", "bold", 760, font_override)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.text((W - 430, 210), ch, font=font, fill=accent + (26,))
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"), (0, 0))
    elif decor == "stripe":
        d = ImageDraw.Draw(img, "RGBA")
        d.polygon([(W - 520, 0), (W, 0), (W, 300), (W - 200, 300)], fill=accent + (36,))
        d.polygon([(W - 560, 0), (W - 520, 0), (W - 200, 300), (W - 240, 300)], fill=accent + (200,))
        d.rectangle([0, H - 260, 14, H], fill=accent + (255,))
    return img


def draw_header(draw, tpl: dict, font_override=None):
    kicker_font = load_font(tpl["caption_font"], "bold", 34, font_override)
    draw_tracked(draw, (MARGIN, 118), tpl["kicker"], kicker_font, hex_rgb(tpl["muted"]), tracking=8)
    y = 118 + 34 + 26
    draw.rectangle([MARGIN, y, MARGIN + 72, y + 5], fill=hex_rgb(tpl["accent"]))


def draw_progress(draw, tpl: dict, idx: int, total: int):
    y = H - 58
    track = hex_rgb(tpl["muted"])
    draw.rectangle([MARGIN, y, W - MARGIN, y + 5], fill=track + (70,) if len(track) == 3 else track)
    fill_w = (W - 2 * MARGIN) * (idx + 1) / total
    draw.rectangle([MARGIN, y, MARGIN + fill_w, y + 5], fill=hex_rgb(tpl["accent"]))


def render_scene_frame(tpl, text, idx, total, font_override=None) -> Image.Image:
    img = make_background(tpl)
    img = draw_decor(img, tpl, text, font_override)
    draw = ImageDraw.Draw(img, "RGBA")
    draw_header(draw, tpl, font_override)

    size = tpl["caption_size"]
    font = load_font(tpl["caption_font"], tpl["caption_weight"], size, font_override)
    max_w = W - 2 * MARGIN - (36 if tpl["caption_align"] == "left" else 0)
    lines = wrap_text(text, font, max_w)
    line_h = int(size * 1.58)
    block_h = line_h * len(lines)
    y0 = int(H * tpl["caption_y"] - block_h / 2)
    if tpl["caption_align"] == "left":
        draw.rectangle([MARGIN, y0 + 10, MARGIN + 8, y0 + block_h - 16],
                       fill=hex_rgb(tpl["accent"]))
    for i, line in enumerate(lines):
        if tpl["caption_align"] == "center":
            x = (W - font.getlength(line)) / 2
        else:
            x = MARGIN + 36
        draw.text((x, y0 + i * line_h), line, font=font, fill=hex_rgb(tpl["text"]))
    draw_progress(draw, tpl, idx, total)
    return img


def render_title_frame(tpl, title, n_scenes, total_sec, font_override=None) -> Image.Image:
    img = make_background(tpl)
    img = draw_decor(img, tpl, title, font_override)
    draw = ImageDraw.Draw(img, "RGBA")
    kicker_font = load_font(tpl["title_font"], "bold", 36, font_override)
    kw = tracked_width(tpl["kicker"], kicker_font, tracking=10)
    draw_tracked(draw, ((W - kw) / 2, 560), tpl["kicker"], kicker_font,
                 hex_rgb(tpl["muted"]), tracking=10)
    draw.rectangle([W / 2 - 44, 560 + 36 + 34, W / 2 + 44, 560 + 36 + 39],
                   fill=hex_rgb(tpl["accent"]))
    font = load_font(tpl["title_font"], "bold", 96, font_override)
    lines = wrap_balanced(title, font, W - 2 * MARGIN)
    line_h = int(96 * 1.4)
    y0 = 760
    for i, line in enumerate(lines):
        x = (W - font.getlength(line)) / 2
        draw.text((x, y0 + i * line_h), line, font=font, fill=hex_rgb(tpl["text"]))
    meta_font = load_font(tpl["caption_font"], "regular", 36, font_override)
    meta = f"共 {n_scenes} 段 · 约 {round(total_sec)} 秒"
    x = (W - meta_font.getlength(meta)) / 2
    draw.text((x, y0 + len(lines) * line_h + 56), meta, font=meta_font,
              fill=hex_rgb(tpl["muted"]))
    return img


def render_end_frame(tpl, title, font_override=None) -> Image.Image:
    img = make_background(tpl)
    draw = ImageDraw.Draw(img, "RGBA")
    font = load_font(tpl["title_font"], "bold", 72, font_override)
    text = "— 完 —"
    x = (W - font.getlength(text)) / 2
    draw.text((x, int(H * 0.46)), text, font=font, fill=hex_rgb(tpl["text"]))
    if title:
        small = load_font(tpl["caption_font"], "regular", 38, font_override)
        x = (W - small.getlength(title)) / 2
        draw.text((x, int(H * 0.46) + 130), title, font=small, fill=hex_rgb(tpl["muted"]))
    return img


# ---------- ffmpeg 组装 ----------

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"命令失败：{' '.join(cmd[:6])} ...\n{r.stderr[-1500:]}")


def make_segment(frame: Path, audio: Path, duration: float, transition: str, out: Path):
    vf = "format=yuv420p"
    if transition == "fade" and duration > 0.8:
        vf = (f"fade=t=in:st=0:d=0.35,"
              f"fade=t=out:st={duration - 0.35:.3f}:d=0.35,format=yuv420p")
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(frame),
         "-i", str(audio), "-t", f"{duration:.3f}", "-vf", vf,
         "-af", "apad", "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage",
         "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
         str(out)])


def make_silent_segment(frame: Path, duration: float, transition: str, out: Path):
    vf = "format=yuv420p"
    if transition == "fade" and duration > 0.8:
        vf = (f"fade=t=in:st=0:d=0.35,"
              f"fade=t=out:st={duration - 0.35:.3f}:d=0.35,format=yuv420p")
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(frame),
         "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
         "-t", f"{duration:.3f}", "-vf", vf,
         "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(out)])


def concat_segments(segments, out: Path):
    list_file = segments[0].parent / "concat.txt"
    list_file.write_text("".join(f"file '{s.name}'\n" for s in segments), encoding="utf-8")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(out)])


# ---------- 主流程 ----------

def load_template(name: str) -> dict:
    path = TEMPLATE_DIR / f"{name}.json"
    if not path.exists():
        avail = ", ".join(sorted(p.stem for p in TEMPLATE_DIR.glob("*.json")))
        raise SystemExit(f"没有模板 {name!r}。可用模板：{avail}")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description="口播文案 + 题材模板 -> 9:16 竖屏 MP4")
    ap.add_argument("--script", help="文案文件（.txt，第一行可写 '# 标题'）")
    ap.add_argument("--template", default="philosophy", help="模板名，见 --list-templates")
    ap.add_argument("--out", default="out.mp4", help="输出 MP4 路径")
    ap.add_argument("--title", help="标题（覆盖文案里的 '# 标题'）")
    ap.add_argument("--voice", default="zh-CN-YunxiNeural",
                    help="edge-tts 中文音色，如 zh-CN-XiaoxiaoNeural / zh-CN-YunjianNeural")
    ap.add_argument("--rate", default="+0%", help="语速，如 +10%% / -10%%")
    ap.add_argument("--max-chars", type=int, default=48, help="每场景最多字数（默认 48）")
    ap.add_argument("--proxy", help="edge-tts 用的 HTTP 代理（默认读 https_proxy 环境变量）")
    ap.add_argument("--pad", type=float, default=0.3, help="每段配音后停顿秒数（默认 0.3）")
    ap.add_argument("--font", help="指定中文字体文件，覆盖模板字体族")
    ap.add_argument("--no-title-voice", action="store_true", help="标题卡不朗读，静默 1.4 秒")
    ap.add_argument("--no-end-card", action="store_true", help="不要片尾卡")
    ap.add_argument("--list-templates", action="store_true", help="列出可用模板后退出")
    ap.add_argument("--keep-temp", action="store_true", help="保留中间文件")
    args = ap.parse_args()

    if args.list_templates:
        for p in sorted(TEMPLATE_DIR.glob("*.json")):
            tpl = json.loads(p.read_text(encoding="utf-8"))
            print(f"{tpl['id']:<12} {tpl['label']}")
        return
    if not args.script:
        ap.error("--script 必填（或用 --list-templates）")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"找不到 {tool}，请先安装 ffmpeg。")

    tpl = load_template(args.template)
    raw = Path(args.script).read_text(encoding="utf-8")
    title, body = parse_script(raw)
    title = args.title or title
    scenes = segment(body, args.max_chars)
    if not scenes:
        raise SystemExit("文案是空的，没有可渲染的段落。")

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="narration-"))
    try:
        # 配音：标题（可选朗读）+ 每场景一段
        speak_title = bool(title) and not args.no_title_voice
        texts = ([title] if speak_title else []) + scenes
        print(f"合成配音：{len(texts)} 段，音色 {args.voice} ...")
        audios = synthesize(texts, args.voice, args.rate, workdir, args.proxy)
        durations = [probe_duration(a) for a in audios]
        scene_durs = durations[1:] if speak_title else durations
        total_voice = sum(scene_durs)

        segments, scene_rows = [], []
        seg_idx = 0

        def add_segment(frame_img, audio, dur):
            nonlocal seg_idx
            frame_path = workdir / f"frame_{seg_idx:03d}.png"
            frame_img.save(frame_path)
            seg_path = workdir / f"seg_{seg_idx:03d}.mp4"
            if audio is None:
                make_silent_segment(frame_path, dur, tpl["transition"], seg_path)
            else:
                make_segment(frame_path, audio, dur, tpl["transition"], seg_path)
            segments.append(seg_path)
            seg_idx += 1

        if title:
            frame = render_title_frame(tpl, title, len(scenes), total_voice, args.font)
            if speak_title:
                add_segment(frame, audios[0], durations[0] + args.pad)
            else:
                add_segment(frame, None, 1.4)
        for i, (text, audio, dur) in enumerate(zip(scenes, audios[1:] if speak_title else audios, scene_durs)):
            frame = render_scene_frame(tpl, text, i, len(scenes), args.font)
            add_segment(frame, audio, dur + args.pad)
            scene_rows.append({"index": i + 1, "text": text,
                               "voice_seconds": round(dur, 2),
                               "scene_seconds": round(dur + args.pad, 2)})
        if not args.no_end_card:
            add_segment(render_end_frame(tpl, title, args.font), None, 1.1)

        concat_segments(segments, out)
    finally:
        if args.keep_temp:
            print(f"中间文件保留在 {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    scenes_out = out.with_suffix(".scenes.json")
    scenes_out.write_text(json.dumps(
        {"title": title, "template": tpl["id"], "voice": args.voice,
         "scenes": scene_rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成：{out}")
    print(f"场景清单：{scenes_out}")
    for row in scene_rows:
        print(f"  {row['index']:>2}. [{row['scene_seconds']:>5.1f}s] {row['text']}")
    print(f"正文配音合计 {total_voice:.1f} 秒，共 {len(scene_rows)} 段。")


if __name__ == "__main__":
    main()
