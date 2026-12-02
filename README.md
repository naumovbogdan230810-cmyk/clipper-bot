# clipper-bot

Telegram-бот: длинное видео → 3–5 вертикальных клипов 1080×1920 (размытый фон, хук сверху, жёлтые субтитры).
Клипы приходят с кнопками «✅ Годится» / «❌ Удалить». Автопостинга нет, публикуешь вручную.

## Запуск в 5 шагов

1. Поставь Docker с Compose v2.
2. Получи токен бота у [@BotFather](https://t.me/BotFather), ключ Groq на [console.groq.com/keys](https://console.groq.com/keys) и свой user_id у [@userinfobot](https://t.me/userinfobot).
3. `cp .env.example .env` и заполни `TELEGRAM_BOT_TOKEN`, `GROQ_API_KEY`, `ALLOWED_USER_IDS`.
4. `docker compose up -d --build`
5. Напиши боту `/start` и пришли ссылку или видеофайл. Логи: `docker compose logs -f`.

## Ограничения

- Видео до 2 ч и до 720p. Файлы из Telegram до 20 МБ (лимит Bot API), всё что больше — присылай ссылкой.
- Видео короче 15 с не обрабатываются: клип должен длиться от 15 до 90 с.
- LLM — `openai/gpt-oss-120b` (`llama-3.3-70b-versatile` в Groq больше недоступна). Бесплатный тариф даёт 8000 токенов в минуту, поэтому длинный транскрипт уходит частями (`LLM_WINDOW_CHARS` в `config.py`), а лучшие моменты отбираются по оценке `score`. На видео в 2 ч поиск моментов займёт ~10 минут; на платном тарифе подними `LLM_WINDOW_CHARS`, и частей станет меньше.
- Whisper на бесплатном тарифе обрабатывает ~2 ч аудио в час, так что два длинных видео подряд упрутся в лимит.
- Сайты: только те, что поддерживает yt-dlp (generic-экстрактор выключен).
- yt-dlp нужно регулярно обновлять: подними версию в `requirements.txt` и выполни `docker compose up -d --build`.

## Тесты

```bash
python -m unittest tests.test_core
```
