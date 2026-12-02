"""Настройки, лимиты и логирование с маскировкой секретов."""
import logging
import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

# Groq
GROQ_BASE_URL = "https://api.groq.com/openai/v1/"
WHISPER_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "openai/gpt-oss-120b"  # llama-3.3-70b-versatile в Groq больше недоступна (404)
LLM_MAX_TOKENS = 3000  # у reasoning-модели сюда входят и токены рассуждений
# Транскрипт уходит в LLM частями не длиннее этого (символов): бесплатный Groq даёт 8000 токенов в минуту
# на запрос вместе с ответом. На платном тарифе можно поднять — частей станет меньше.
LLM_WINDOW_CHARS = 9000
HTTP_TIMEOUT = 180.0  # с на чтение/запись; на соединение — 15 с
GROQ_MAX_ATTEMPTS = 3

# Лимиты задания
MAX_DURATION = 2 * 60 * 60  # с, проверяется по метаданным до скачивания
MAX_HEIGHT = 720
MAX_FILESIZE = "1500M"  # на один поток yt-dlp
TG_FILE_LIMIT = 20 * 1024 * 1024  # Bot API не отдаёт ботам файлы больше 20 МБ
MAX_QUEUE = 3  # ждущих заданий на пользователя (+1 в работе)

# Аудио для Whisper: mp3 32 кбит/с ≈ 14.4 МБ в час
AUDIO_CHUNK_SECONDS = 3600
AUDIO_CHUNK_MAX_BYTES = 24 * 1024 * 1024

# Клипы
MIN_CLIP, MAX_CLIP = 15.0, 90.0
MAX_CLIPS = 5

# Таймауты внешних процессов, с
META_TIMEOUT = 120
DOWNLOAD_TIMEOUT = 1800
PROBE_TIMEOUT = 60
AUDIO_TIMEOUT = 900
RENDER_TIMEOUT = 900

REQUIRED_ENV = ("TELEGRAM_BOT_TOKEN", "GROQ_API_KEY", "ALLOWED_USER_IDS")


@dataclass(frozen=True, slots=True)
class Settings:
    telegram_token: str
    groq_api_key: str
    allowed_user_ids: frozenset[int]


def load_settings() -> Settings:
    """Читает секреты из окружения/.env; при ошибке завершает процесс, не печатая значения."""
    load_dotenv()
    env = {name: os.getenv(name, "").strip() for name in REQUIRED_ENV}
    missing = [name for name, value in env.items() if not value]
    if missing:
        raise SystemExit(f"Не заданы переменные окружения: {', '.join(missing)}")
    try:
        ids = frozenset(int(part) for part in env["ALLOWED_USER_IDS"].split(",") if part.strip())
    except ValueError:
        raise SystemExit("ALLOWED_USER_IDS: нужны числовые user_id через запятую") from None
    if not ids:
        raise SystemExit("ALLOWED_USER_IDS пуст")
    return Settings(env["TELEGRAM_BOT_TOKEN"], env["GROQ_API_KEY"], ids)


_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"gsk_[A-Za-z0-9]{8,}"), "gsk_***"),  # ключ Groq
    (re.compile(r"\d{5,}:[A-Za-z0-9_-]{30,}"), "***:***"),  # токен бота, в т.ч. внутри URL api.telegram.org
    (re.compile(r"(https?://[^\s?#\"'<>]+)[?#][^\s\"'<>]*"), r"\1?***"),  # параметры URL
]


def redact(text: str) -> str:
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Маскирующий фильтр логов. Сделан форматтером: видит итоговый текст целиком,
    включая args и трейсбеки, которые logging.Filter пропускает."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(settings: Settings) -> None:
    for secret in (settings.telegram_token, settings.groq_api_key):
        _REDACTIONS.insert(0, (re.compile(re.escape(secret)), "***"))  # точные значения — первыми
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx пишет URL каждого запроса
