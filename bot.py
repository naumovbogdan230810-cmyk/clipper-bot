"""Telegram-хендлеры: whitelist, очередь, прогресс, отправка клипов с кнопками. Автопостинга нет."""
import asyncio
import contextlib
import logging
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
    User,
)

import config
import groq_api
import pipeline
import render

log = logging.getLogger("clipper")
router = Router()

URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
HELP = (
    "Пришли ссылку на видео (YouTube и др.) или видеофайл до 20 МБ — "
    "сделаю 3–5 вертикальных клипов с хуком и субтитрами.\nЛимиты: до 2 ч, до 720p."
)
CLIP_KB = InlineKeyboardMarkup(inline_keyboard=[[
    InlineKeyboardButton(text="✅ Годится", callback_data="clip:keep"),
    InlineKeyboardButton(text="❌ Удалить", callback_data="clip:del"),
]])

Fetch = Callable[[Path], Awaitable[Path]]
_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)  # одно задание одновременно на пользователя
_pending: Counter[int] = Counter()  # в работе + в очереди


@router.message(CommandStart())
@router.message(Command("help"))
async def on_help(message: Message) -> None:
    await message.answer(HELP)


@router.message(F.video | F.document)
async def on_file(message: Message, bot: Bot, groq: httpx.AsyncClient) -> None:
    media = message.video or message.document
    if media is None:
        return
    if message.document and not (message.document.mime_type or "").startswith("video/"):
        await message.answer("Это не видео. Пришли видеофайл или ссылку.")
        return
    if (media.file_size or 0) > config.TG_FILE_LIMIT:
        await message.answer("Telegram не отдаёт ботам файлы больше 20 МБ — пришли ссылку.")
        return
    file_id = media.file_id

    async def fetch(work: Path) -> Path:
        dest = work / "upload"  # своё имя файла: имени от пользователя не доверяем
        await bot.download(file_id, destination=dest, timeout=120)
        return dest

    await _submit(message, bot, groq, fetch)


@router.message(F.text)
async def on_text(message: Message, bot: Bot, groq: httpx.AsyncClient) -> None:
    raw_url = _find_url(message)
    if raw_url is None:
        await message.answer(HELP)
        return
    try:
        url = await pipeline.validate_url(raw_url)
    except pipeline.PipelineError as exc:
        await message.answer(f"❌ {exc}")
        return

    async def fetch(work: Path) -> Path:
        return await pipeline.download_url(url, work)

    await _submit(message, bot, groq, fetch)


@router.message(F.chat.type == "private")
async def on_other(message: Message) -> None:
    await message.answer(HELP)  # фото, стикеры, голосовые и т.п.


def _find_url(message: Message) -> str | None:
    """Ссылка из разметки Telegram (в т.ч. скрытая под текстом и без схемы), иначе — регуляркой."""
    text = message.text or ""
    for entity in message.entities or []:
        if entity.type == "text_link" and entity.url:
            return entity.url
        if entity.type == "url":
            url = entity.extract_from(text)
            return url if "://" in url else f"https://{url}"
    match = URL_RE.search(text)
    return match.group(0) if match else None


@router.callback_query(F.data == "clip:keep")
async def on_keep(callback: CallbackQuery) -> None:
    if isinstance(callback.message, Message):
        with contextlib.suppress(TelegramBadRequest):
            await callback.message.edit_reply_markup(reply_markup=None)
    await callback.answer("Оставил ✅ Публикуй вручную")


@router.callback_query(F.data == "clip:del")
async def on_delete(callback: CallbackQuery) -> None:
    if not isinstance(callback.message, Message):
        await callback.answer("Сообщение уже недоступно", show_alert=True)
        return
    try:
        await callback.message.delete()
        await callback.answer("Удалено")
    except TelegramBadRequest:
        await callback.answer("Не удалось удалить: сообщение старше 48 ч", show_alert=True)


async def _submit(message: Message, bot: Bot, groq: httpx.AsyncClient, fetch: Fetch) -> None:
    if message.from_user is None:
        return
    user_id = message.from_user.id
    if _pending[user_id] >= config.MAX_QUEUE + 1:
        await message.answer(f"Очередь заполнена: 1 задание в работе и {config.MAX_QUEUE} ждут.")
        return
    _pending[user_id] += 1
    try:
        lock = _locks[user_id]
        status = await message.answer("⏳ В очереди…" if lock.locked() else "⬇️ Скачиваю…")
        async with lock:
            log.info("Задание пользователя %s: старт", user_id)
            await _run_job(bot, message.chat.id, status, groq, fetch)
    finally:
        _pending[user_id] -= 1


async def _run_job(bot: Bot, chat_id: int, status: Message, groq: httpx.AsyncClient, fetch: Fetch) -> None:
    try:
        # временная папка удаляется после отправки клипов — и при любой ошибке
        with tempfile.TemporaryDirectory(prefix="clipper_") as tmp:
            await _job(bot, chat_id, status, groq, fetch, Path(tmp))
    except (pipeline.PipelineError, groq_api.GroqError, TelegramAPIError) as exc:
        log.warning("Задание прервано: %s", exc)
        await _status(status, f"❌ {exc}")
    except Exception:
        log.exception("Задание упало")
        await _status(status, "❌ Внутренняя ошибка, подробности в логах.")


async def _job(bot: Bot, chat_id: int, status: Message, groq: httpx.AsyncClient, fetch: Fetch, work: Path) -> None:
    await _status(status, "⬇️ Скачиваю…")
    video = await fetch(work)
    duration = await pipeline.probe(video)

    await _status(status, "📝 Расшифровываю…")
    segments = await groq_api.transcribe(groq, await pipeline.extract_audio(video, work))
    if not segments:
        raise pipeline.PipelineError("В видео не нашлось речи")

    await _status(status, "🔎 Ищу вирусные моменты…")
    moments = await groq_api.find_moments(groq, segments, duration)

    sent = 0
    for n, moment in enumerate(moments, 1):
        await _status(status, f"🎬 Рендер {n}/{len(moments)}…")
        try:
            srt = render.make_srt(segments, moment.start, moment.end)
            clip = await render.render_clip(video, moment, srt, work, n)
            await bot.send_video(
                chat_id, FSInputFile(clip),
                caption=_caption(moment, n, len(moments)),  # без parse_mode: текст от LLM не станет разметкой
                reply_markup=CLIP_KB,
                width=render.W, height=render.H, duration=round(moment.end - moment.start),
                supports_streaming=True, request_timeout=300,
            )
            sent += 1
        except (pipeline.PipelineError, TelegramAPIError) as exc:
            log.warning("Клип %d не отправлен: %s", n, exc)
            await bot.send_message(chat_id, f"⚠️ Клип {n}: {exc}")
    await _status(status, f"✅ Готово: {sent}/{len(moments)}. Оцени клипы кнопками.")


async def _status(message: Message, text: str) -> None:
    with contextlib.suppress(TelegramAPIError):  # прогресс не должен ронять задание
        await message.edit_text(text)


def _caption(moment: groq_api.Moment, n: int, total: int) -> str:
    parts = [f"{n}/{total} · {moment.title}", moment.reason, f"⏱ {_hms(moment.start)}–{_hms(moment.end)} в исходнике"]
    return "\n\n".join(part for part in parts if part)


def _hms(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


async def main() -> None:
    settings = config.load_settings()
    config.setup_logging(settings)
    allowed = settings.allowed_user_ids

    dp = Dispatcher()

    # Whitelist на входе всех апдейтов (включая колбэки кнопок): чужих молча игнорируем
    @dp.update.outer_middleware()
    async def whitelist(
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user: User | None = data.get("event_from_user")
        if user is None or user.id not in allowed:
            return None
        return await handler(event, data)

    dp.include_router(router)
    bot = Bot(settings.telegram_token)
    async with groq_api.make_client(settings.groq_api_key) as groq:
        await dp.start_polling(bot, groq=groq)


if __name__ == "__main__":
    asyncio.run(main())
