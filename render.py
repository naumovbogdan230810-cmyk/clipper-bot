"""Рендер клипа 1080x1920: размытый фон + видео по центру + хук сверху + жёлтые субтитры снизу."""
import textwrap
from collections.abc import Iterator
from pathlib import Path

import config
from groq_api import Moment, Segment
from pipeline import FFMPEG, INPUT_GUARD, run

W, H = 1080, 1920
FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"  # пакет fonts-dejavu-core
TITLE_SIZE = 64
TITLE_WRAP = 22  # символов в строке хука
TITLE_MAX_LINES = 4
TITLE_BASELINE = 300  # базовая линия первой строки, px
TITLE_LINE_H = 80
CUE_CHARS = 32  # максимум символов в одной реплике субтитров (≈2 строки)
# ASS-цвета &HAABBGGRR: жёлтый текст, чёрная обводка. Размеры — в координатах 384x288 (дефолт SRT в ffmpeg).
SUB_STYLE = (
    "FontName=DejaVu Sans,Bold=1,FontSize=11,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,"
    "BorderStyle=1,Outline=1.5,Shadow=0,Alignment=2,MarginV=55"
)


def make_srt(segments: list[Segment], start: float, end: float) -> str:
    """SRT для окна [start, end] с таймкодами от 0."""
    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        for cue_start, cue_end, text in _cues(seg):
            cue_start, cue_end = max(cue_start, start), min(cue_end, end)
            if cue_end - cue_start >= 0.1:
                cues.append((cue_start - start, cue_end - start, text))
    return "".join(f"{i}\n{_ts(s)} --> {_ts(e)}\n{text}\n\n" for i, (s, e, text) in enumerate(cues, 1))


def _cues(seg: Segment) -> Iterator[tuple[float, float, str]]:
    """Длинный сегмент Whisper → короткие реплики."""
    # ponytail: время делится пропорционально длине текста; нужна точность — word-level timestamps
    text = seg.text.replace("\\", "/").replace("{", "(").replace("}", ")")  # никакой ASS-разметки из речи
    parts = textwrap.wrap(text, CUE_CHARS)
    total = sum(map(len, parts))
    t = seg.start
    for part in parts:
        step = (seg.end - seg.start) * len(part) / total
        yield t, t + step, part
        t += step


def _ts(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def _filter(n: int, title_lines: int, with_subs: bool) -> str:
    graph = (
        "[0:v]split=2[bg][fg];"
        # фон: уменьшить → размыть → растянуть (намного дешевле, чем блюрить 1080x1920)
        f"[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=10:2,scale={W}:{H},setsar=1[bgb];"
        f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[fgs];"
        "[bgb][fgs]overlay=(W-w)/2:(H-h)/2"
    )
    # Текст хука — из файлов (textfile) и с expansion=none: ответ LLM не попадает в синтаксис фильтров.
    # Каждая строка — отдельный drawtext, чтобы центрировать строки на любой версии ffmpeg.
    for i in range(title_lines):
        graph += (
            f",drawtext=fontfile={FONT_FILE}:textfile=title_{n}_{i}.txt:expansion=none"
            f":fontsize={TITLE_SIZE}:fontcolor=white:borderw=5:bordercolor=black"
            f":x=(w-text_w)/2:y={TITLE_BASELINE + i * TITLE_LINE_H}-ascent"
        )
    if with_subs:
        graph += f",subtitles=clip_{n}.srt:force_style='{SUB_STYLE}'"
    return graph + ",format=yuv420p[v]"


async def render_clip(video: Path, moment: Moment, srt: str, work: Path, n: int) -> Path:
    """Все служебные файлы — в work с простыми именами, ffmpeg запускается из work: пути не нужно экранировать."""
    lines = textwrap.wrap(moment.title, TITLE_WRAP, max_lines=TITLE_MAX_LINES, placeholder="…")
    for i, line in enumerate(lines):
        (work / f"title_{n}_{i}.txt").write_text(line, encoding="utf-8")
    if srt:
        (work / f"clip_{n}.srt").write_text(srt, encoding="utf-8")
    out = work / f"clip_{n}.mp4"
    await run([
        *FFMPEG,
        "-ss", f"{moment.start:.3f}", "-t", f"{moment.end - moment.start:.3f}",
        *INPUT_GUARD, "-i", str(video),
        "-filter_complex", _filter(n, len(lines), bool(srt)),
        "-map", "[v]", "-map", "0:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-maxrate", "4M", "-bufsize", "8M",  # 90 с * 4 Мбит/с ≈ 45 МБ < лимита Telegram 50 МБ
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        out.name,
    ], config.RENDER_TIMEOUT, work)
    return out
