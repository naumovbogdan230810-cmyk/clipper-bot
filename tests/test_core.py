"""Проверки логики на границах доверия: URL, ответ LLM, SRT, маскировка логов. Запуск: python -m unittest tests.test_core"""
import asyncio
import json
import unittest
from unittest.mock import patch

from aiogram.types import Message

import bot
import config
import groq_api
import pipeline
import render
from groq_api import Segment


class RedactTest(unittest.TestCase):
    def test_masks_keys_tokens_and_query(self) -> None:
        text = config.redact(
            "key gsk_abcDEF1234567890xyz url https://api.telegram.org/bot123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw1/getMe "
            "src https://youtube.com/watch?v=abc&token=secret"
        )
        self.assertNotIn("abcDEF", text)
        self.assertNotIn("AAHdqTcv", text)
        self.assertNotIn("secret", text)
        self.assertIn("https://youtube.com/watch?***", text)


class UrlTest(unittest.TestCase):
    def check(self, url: str) -> str:
        return asyncio.run(pipeline.validate_url(url))

    def test_rejects_local_and_bad_schemes(self) -> None:
        for url in (
            "file:///etc/passwd", "ftp://8.8.8.8/x", "http://127.0.0.1/", "http://localhost:8080/",
            "http://10.0.0.5/v", "http://169.254.169.254/latest", "http://[::1]/", "http://user:pw@8.8.8.8/",
            "http://0.0.0.0/", "javascript:alert(1)", "http://8.8.8.8:99999/",
        ):
            with self.subTest(url=url), self.assertRaises(pipeline.PipelineError):
                self.check(url)

    def test_accepts_public_ip(self) -> None:
        self.assertEqual(self.check("https://8.8.8.8/video"), "https://8.8.8.8/video")

    def test_url_taken_from_telegram_entities(self) -> None:
        def message(text: str, entities: list[dict[str, object]]) -> Message:
            return Message.model_validate({
                "message_id": 1, "date": 0, "chat": {"id": 1, "type": "private"}, "text": text, "entities": entities,
            })

        self.assertEqual(
            bot._find_url(message("смотри youtu.be/abc.", [{"type": "url", "offset": 7, "length": 12}])),
            "https://youtu.be/abc",
        )
        self.assertEqual(
            bot._find_url(message("вот тут", [{"type": "text_link", "offset": 0, "length": 3, "url": "https://x.com/v"}])),
            "https://x.com/v",
        )
        self.assertIsNone(bot._find_url(message("file:///etc/passwd", [])))


class InfoTest(unittest.TestCase):
    def test_rejects_playlists_live_unknown_and_long(self) -> None:
        for info in (
            {"_type": "playlist"}, {"duration": 60, "is_live": True}, {"duration": None},
            {"duration": config.MAX_DURATION + 1}, [],
        ):
            with self.subTest(info=info), self.assertRaises(pipeline.PipelineError):
                pipeline.check_info(info)
        pipeline.check_info({"duration": 600})


class MomentsTest(unittest.TestCase):
    def test_valid_items_kept_invalid_dropped(self) -> None:
        content = json.dumps({"clips": [
            {"start": 10, "end": 40.5, "title": "Хук 🔥 " + "очень длинный " * 10, "reason": "эмоция"},
            {"start": 100, "end": 105, "title": "слишком короткий", "reason": ""},
            {"start": 500, "end": 560, "title": "за пределами видео", "reason": ""},
            {"start": True, "end": 40, "title": "bool вместо числа", "reason": ""},
            {"start": 50, "end": 80, "title": "   ", "reason": ""},
            "мусор",
        ]})
        moments = groq_api.parse_moments(content, duration=300)
        self.assertEqual(len(moments), 1)
        self.assertEqual((moments[0].start, moments[0].end), (10.0, 40.5))
        self.assertLessEqual(len(moments[0].title), 60)
        self.assertNotIn("🔥", moments[0].title)

    def test_end_slightly_past_duration_is_clamped(self) -> None:
        content = json.dumps({"clips": [{"start": 10, "end": 34.4, "title": "хук", "reason": "", "score": 7}]})
        moment = groq_api.parse_moments(content, duration=34.0)[0]
        self.assertEqual((moment.end, moment.score), (34.0, 7.0))

    def test_long_transcript_split_ranked_and_bad_part_skipped(self) -> None:
        segments = [Segment(i * 30.0, i * 30.0 + 29.0, f"фраза номер {i} " * 10) for i in range(6)]
        answers = iter([
            {"clips": [{"start": 0, "end": 29, "title": "слабый", "score": 3}]},
            "мусор", "мусор",  # вторая часть невалидна дважды — пропускается
            {"clips": [{"start": 120, "end": 149, "title": "сильный", "score": 9}]},
        ])

        async def fake_post(*_args: object, **_kwargs: object) -> dict[str, object]:
            answer = next(answers)
            content = answer if isinstance(answer, str) else json.dumps(answer)
            return {"choices": [{"message": {"content": content}}]}

        with patch.object(config, "LLM_WINDOW_CHARS", 400), patch.object(groq_api, "_post", fake_post):
            self.assertEqual(len(groq_api._windows([f"{'x' * 150}"] * 6, 400)), 3)
            moments = asyncio.run(groq_api.find_moments(None, segments, duration=180))  # type: ignore[arg-type]
        self.assertEqual([m.title for m in moments], ["сильный", "слабый"])

    def test_invalid_responses_raise(self) -> None:
        for content in ("не json", "[]", '{"clips": []}', '{"clips": [{"start": NaN, "end": 30, "title": "x"}]}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                groq_api.parse_moments(content, duration=300)


class SrtTest(unittest.TestCase):
    def test_window_starts_from_zero_and_splits_long_segments(self) -> None:
        segments = [
            Segment(0.0, 9.0, "до окна"),
            Segment(10.0, 20.0, "первая {\\b1}фраза которая довольно длинная и её надо порезать на куски"),
            Segment(40.0, 50.0, "после окна"),
        ]
        srt = render.make_srt(segments, start=12.0, end=30.0)
        self.assertNotIn("до окна", srt)
        self.assertNotIn("после окна", srt)
        self.assertNotIn("{", srt)
        self.assertIn("00:00:00,000 --> ", srt)
        for line in srt.splitlines():
            if "-->" not in line and not line.isdigit():
                self.assertLessEqual(len(line), render.CUE_CHARS)

    def test_timestamp_format(self) -> None:
        self.assertEqual(render._ts(3661.5), "01:01:01,500")


if __name__ == "__main__":
    unittest.main()
