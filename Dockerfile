FROM python:3.12-slim

# XDG_CACHE_HOME: кэши fontconfig / yt-dlp / deno — в единственное доступное на запись место
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XDG_CACHE_HOME=/tmp/.cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Только код: .env и прочие файлы в образ не попадают
COPY bot.py config.py groq_api.py pipeline.py render.py ./

RUN useradd --uid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin app
USER app

CMD ["python", "bot.py"]
