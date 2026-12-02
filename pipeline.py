"""Скачивание видео, проверки, извлечение и нарезка аудио. Внешние процессы — только списком аргументов."""
import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import signal
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import config

log = logging.getLogger(__name__)

YTDLP = [
    sys.executable, "-m", "yt_dlp",
    "--ignore-config",  # чужие конфиги не подмешивают опции
    "--no-playlist",
    "--use-extractors", "default,-generic",  # только известные сайты: generic ходит на любой URL (SSRF)
]
_H = f"[height<={config.MAX_HEIGHT}]"
# SDR в приоритете: yt-dlp по умолчанию берёт HDR, а без тонмаппинга в 8-битном клипе он выглядит блёклым
VIDEO_FORMAT = f"bv*{_H}[dynamic_range=SDR]+ba/b{_H}[dynamic_range=SDR]/bv*{_H}+ba/b{_H}"
FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
INPUT_GUARD = ["-protocol_whitelist", "file"]  # подсунутый плейлист в файле не заставит ffmpeg ходить в сеть


class PipelineError(Exception):
    """Ошибка, текст которой можно показать пользователю."""


async def run(args: list[str], timeout: float, cwd: Path | None = None) -> bytes:
    """Запуск без shell с таймаутом. При таймауте/отмене убивает всю группу (ffmpeg внутри yt-dlp тоже)."""
    name = args[2] if args[1:2] == ["-m"] else Path(args[0]).name
    proc = await asyncio.create_subprocess_exec(
        *args, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        raise PipelineError(f"{name}: превышен таймаут {timeout:.0f} с") from None
    finally:
        if proc.returncode is None:
            _kill(proc)
            await proc.wait()
    if proc.returncode != 0:
        tail = config.redact(err.decode(errors="replace").strip()[-600:])
        log.warning("%s завершился с кодом %s: %s", name, proc.returncode, tail)
        last = tail.splitlines()[-1][:200] if tail else "нет подробностей"
        raise PipelineError(f"{name}: {last}")
    return out


def _kill(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # Windows при локальном запуске
            proc.kill()


async def validate_url(raw: str) -> str:
    """Только http(s) и только публичные адреса: без file://, localhost, LAN, link-local/metadata."""
    if len(raw) > 2048:
        raise PipelineError("Слишком длинная ссылка")
    try:
        parts = urlsplit(raw)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise PipelineError("Некорректная ссылка") from None
    if parts.scheme not in ("http", "https") or not host or parts.username or parts.password:
        raise PipelineError("Нужна ссылка вида http(s)://сайт/видео")
    try:
        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(loop.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM), 10)
    except (OSError, UnicodeError, TimeoutError):
        raise PipelineError("Не удалось найти адрес сайта") from None
    if not infos or any(not ipaddress.ip_address(info[4][0]).is_global for info in infos):
        raise PipelineError("Локальные и внутренние адреса запрещены")
    return raw


def check_info(info: Any) -> None:
    """Проверка метаданных yt-dlp до скачивания."""
    if not isinstance(info, dict) or info.get("_type", "video") != "video":
        raise PipelineError("Нужна ссылка на одно видео, не на плейлист или канал")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        raise PipelineError("Прямые эфиры не поддерживаются")
    duration = info.get("duration")
    if not isinstance(duration, (int, float)) or duration <= 0:
        raise PipelineError("Сайт не отдал длительность видео — качать не рискую")
    if duration > config.MAX_DURATION:
        raise PipelineError(f"Видео длиннее {config.MAX_DURATION // 3600} ч")


async def download_url(url: str, work: Path) -> Path:
    raw = await run([*YTDLP, "--dump-single-json", "--flat-playlist", "--", url], config.META_TIMEOUT, work)
    try:
        info = json.loads(raw)
    except ValueError:
        raise PipelineError("yt-dlp вернул некорректные метаданные") from None
    check_info(info)
    out = await run([
        *YTDLP,
        "-f", VIDEO_FORMAT,
        "--merge-output-format", "mp4",
        "--max-filesize", config.MAX_FILESIZE,
        "--match-filters", f"!is_live & duration <= {config.MAX_DURATION}",  # повторно на свежих метаданных
        "-o", "video.%(ext)s",
        "--print", "after_move:filepath",
        "--", url,
    ], config.DOWNLOAD_TIMEOUT, work)
    lines = [line.strip() for line in out.decode(errors="replace").splitlines() if line.strip()]
    path = (work / lines[-1]).resolve() if lines else None
    if path is None or not path.is_file() or not path.is_relative_to(work.resolve()):
        raise PipelineError(f"Видео не скачалось: нет формата до {config.MAX_HEIGHT}p или файл больше лимита")
    return path


async def probe(video: Path) -> float:
    """Длительность файла; заодно проверяет, что это видео со звуком и не длиннее лимита."""
    out = await run([
        "ffprobe", "-v", "error", *INPUT_GUARD,
        "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(video),
    ], config.PROBE_TIMEOUT)
    try:
        data = json.loads(out)
        kinds = {stream["codec_type"] for stream in data["streams"]}
        duration = float(data["format"]["duration"])
    except (ValueError, KeyError, TypeError):
        raise PipelineError("Не удалось прочитать видеофайл") from None
    if not {"video", "audio"} <= kinds:
        raise PipelineError("Нужно видео со звуковой дорожкой")
    if not config.MIN_CLIP <= duration <= config.MAX_DURATION:
        raise PipelineError(f"Нужно видео от {config.MIN_CLIP:.0f} с до {config.MAX_DURATION // 3600} ч")
    return duration


async def extract_audio(video: Path, work: Path) -> list[tuple[Path, float]]:
    """mp3 mono 32 кбит/с кусками по часу (~14 МБ). Возвращает [(файл, смещение в секундах)]."""
    await run([
        *FFMPEG, *INPUT_GUARD, "-i", str(video),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k",
        "-f", "segment", "-segment_time", str(config.AUDIO_CHUNK_SECONDS), "-reset_timestamps", "1",
        "audio_%03d.mp3",
    ], config.AUDIO_TIMEOUT, work)
    chunks = sorted(work.glob("audio_*.mp3"))
    if not chunks:
        raise PipelineError("Не удалось извлечь аудио")
    if any(chunk.stat().st_size >= config.AUDIO_CHUNK_MAX_BYTES for chunk in chunks):
        raise PipelineError("Кусок аудио получился больше 24 МБ")
    # ponytail: смещение = номер * длина куска; сегментер режет по mp3-фреймам, погрешность < 0.05 с
    return [(chunk, float(i * config.AUDIO_CHUNK_SECONDS)) for i, chunk in enumerate(chunks)]
