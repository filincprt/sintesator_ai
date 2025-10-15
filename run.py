# -*- coding: utf-8 -*-
"""
Отладочная/устойчивая версия run.py для работы с Ollama + aiogram + gTTS
"""

import asyncio
import json
import logging
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import List, Dict

import requests
from aiogram import Bot, Dispatcher, executor, types
from gtts import gTTS

ffmpeg_dir = r"C:\Users\vital\Downloads\ffmpeg-2025-10-12-git-0bc54cddb1-full_build\ffmpeg-2025-10-12-git-0bc54cddb1-full_build\bin"
if os.path.isfile(os.path.join(ffmpeg_dir, "ffmpeg.exe")):
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]
    print(f"✅ ffmpeg есть: {ffmpeg_dir}")
else:
    print(f"⚠️ ffmpeg нет: {ffmpeg_dir}")

# ---------------- НАСТРОЙКИ ----------------
TELEGRAM_TOKEN = "ключ не дам"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "моделька твоя"
DEFAULT_SYSTEM_PROMPT = "Вы — хуесос. Отвечай как чмо."
MAX_CONTEXT_MESSAGES = 12
DB_PATH = "contexts.sqlite"
FFMPEG_TIMEOUT = 30  # секунд
OLLAMA_TIMEOUT = 120  # секунд
# -------------------------------------------

# ---------------- ЛОГИ ----------------
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher(bot)


# ---------------- ЭТО БАЗА ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS contexts (
            chat_id INTEGER PRIMARY KEY,
            messages TEXT NOT NULL,
            persona TEXT
        );
    """)
    cur.execute("PRAGMA table_info(contexts);")
    cols = [r[1] for r in cur.fetchall()]
    if "persona" not in cols:
        try:
            cur.execute("ALTER TABLE contexts ADD COLUMN persona TEXT;")
        except Exception:
            pass
    conn.commit()
    conn.close()


init_db()


def get_row(chat_id: int):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT messages, persona FROM contexts WHERE chat_id = ?", (chat_id,))
    row = cur.fetchone()
    conn.close()
    return row


def get_persona(chat_id: int) -> str:
    row = get_row(chat_id)
    if not row:
        return DEFAULT_SYSTEM_PROMPT
    persona = row[1]
    return persona if persona and str(persona).strip() else DEFAULT_SYSTEM_PROMPT


def set_persona(chat_id: int, persona_text: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT messages FROM contexts WHERE chat_id = ?", (chat_id,))
    row = cur.fetchone()
    messages_json = row[0] if row else json.dumps([{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}], ensure_ascii=False)
    cur.execute("REPLACE INTO contexts (chat_id, messages, persona) VALUES (?, ?, ?)",
                (chat_id, messages_json, persona_text))
    conn.commit()
    conn.close()


def reset_persona(chat_id: int):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    messages_json = json.dumps([{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}], ensure_ascii=False)
    cur.execute("REPLACE INTO contexts (chat_id, messages, persona) VALUES (?, ?, ?)",
                (chat_id, messages_json, DEFAULT_SYSTEM_PROMPT))
    conn.commit()
    conn.close()


def get_context(chat_id: int) -> List[Dict]:
    row = get_row(chat_id)
    persona = get_persona(chat_id)
    if not row:
        return [{"role": "system", "content": persona}]
    try:
        msgs = json.loads(row[0])
    except Exception:
        msgs = []
    if not msgs or msgs[0].get("role") != "system":
        msgs.insert(0, {"role": "system", "content": persona})
    else:
        msgs[0]["content"] = persona
    return msgs


def save_context(chat_id: int, messages: List[Dict]):
    persona = get_persona(chat_id)
    non_system = [m for m in messages if m.get("role") != "system"]
    non_system = non_system[-(MAX_CONTEXT_MESSAGES - 1):]
    to_store = [{"role": "system", "content": persona}] + non_system
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("REPLACE INTO contexts (chat_id, messages, persona) VALUES (?, ?, ?)",
                (chat_id, json.dumps(to_store, ensure_ascii=False), persona))
    conn.commit()
    conn.close()


def append_to_context(chat_id: int, role: str, content: str):
    msgs = get_context(chat_id)
    msgs.append({"role": role, "content": content})
    save_context(chat_id, msgs)


# ------------------- OLLAMA И ЧЬЯ-То МАМА -------------------
def _extract_text_from_ollama_json(data: Dict) -> str:
    if not data:
        return ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        parts = []
        for c in choices:
            if isinstance(c, dict):
                msg = c.get("message") or {}
                if isinstance(msg, dict):
                    content = msg.get("content") or msg.get("text")
                    if content:
                        parts.append(str(content))
                        continue
                if c.get("text"):
                    parts.append(str(c.get("text")))
                    continue
                if c.get("content"):
                    parts.append(str(c.get("content")))
                    continue
        if parts:
            return "\n".join(parts).strip()

    if isinstance(data.get("message"), dict):
        content = data["message"].get("content") or data["message"].get("text")
        if content:
            return str(content).strip()

    for key in ("response", "output", "result", "text", "content"):
        if key in data and data[key]:
            return str(data[key]).strip()

    if "data" in data and isinstance(data["data"], dict):
        return _extract_text_from_ollama_json(data["data"])

    return ""


def _call_ollama_blocking(messages: List[Dict]) -> str:
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False}
    logger.debug("OLLAMA request payload: model=%s, messages_count=%d", OLLAMA_MODEL, len(messages))
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
    except requests.RequestException as e:
        logger.exception("Network error on Ollama request")
        raise RuntimeError(f"Ошибка сети при обращении к Ollama: {e}")

    logger.debug("OLLAMA HTTP %s", resp.status_code)
    if not resp.ok:
        body = resp.text
        logger.error("Ollama returned error body: %s", body[:2000])
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {body}")

    try:
        data = resp.json()
    except Exception:
        logger.exception("Ollama returned non-JSON response")
        raise RuntimeError("Ollama вернула не-JSON ответ: " + resp.text[:1000])

    logger.debug("Ollama raw response JSON keys: %s", list(data.keys()))
    content = _extract_text_from_ollama_json(data)
    if not content:
        logger.warning("Не удалось извлечь контент из ответа Ollama. Начало JSON: %s", json.dumps(data)[:2000])
    return content.strip()


async def call_ollama(messages: List[Dict]) -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _call_ollama_blocking, messages)


# ------------------- TTS -------------------
def _gtts_save_mp3(text: str, filename: str):
    tts = gTTS(text=text, lang="ru")
    tts.save(filename)


async def text_to_ogg_opus(text: str) -> Path:
    loop = asyncio.get_event_loop()
    tmp_mp3 = Path(tempfile.mktemp(suffix=".mp3"))
    tmp_ogg = Path(tempfile.mktemp(suffix=".ogg"))
    logger.debug("Saving TTS mp3 to %s", tmp_mp3)
    await loop.run_in_executor(None, _gtts_save_mp3, text, str(tmp_mp3))

    logger.debug("Starting ffmpeg to convert mp3->ogg (timeout %ds)", FFMPEG_TIMEOUT)
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-i", str(tmp_mp3),
        "-ac", "1", "-ar", "48000", "-c:a", "libopus", str(tmp_ogg),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=FFMPEG_TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        logger.exception("ffmpeg timed out")
        tmp_mp3.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg timed out")
    if proc.returncode != 0:
        logger.error("ffmpeg error output: %s", stderr.decode(errors="ignore")[:2000])
        tmp_mp3.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='ignore')}")
    tmp_mp3.unlink(missing_ok=True)
    logger.debug("ffmpeg conversion finished, ogg at %s", tmp_ogg)
    return tmp_ogg


# ------------------- HANDLERS -------------------
@dp.message_handler(commands=["start", "help"])
async def cmd_start(message: types.Message):
    await message.reply(
        "Привет! Я Долбаёб.\n\n"
        "Команды:\n"
        "/setpersona <текст>\n"
        "/getpersona\n"
        "/resetpersona\n"
        "/clear\n"
        "/history\n"
    )


@dp.message_handler(commands=["setpersona"])
async def cmd_setpersona(message: types.Message):
    args = message.get_args().strip()
    if not args:
        await message.reply("Использование: /setpersona <текст>")
        return
    set_persona(message.chat.id, args)
    await message.reply("Персона установлена.")


@dp.message_handler(commands=["getpersona"])
async def cmd_getpersona(message: types.Message):
    persona = get_persona(message.chat.id)
    await message.reply(f"Текущая персона:\n\n{persona}")


@dp.message_handler(commands=["resetpersona"])
async def cmd_resetpersona(message: types.Message):
    reset_persona(message.chat.id)
    await message.reply("Персона сброшена.")


@dp.message_handler(commands=["clear"])
async def cmd_clear(message: types.Message):
    save_context(message.chat.id, [{"role": "system", "content": get_persona(message.chat.id)}])
    await message.reply("Контекст очищен.")


@dp.message_handler(commands=["history"])
async def cmd_history(message: types.Message):
    ctx = get_context(message.chat.id)
    lines = []
    for m in ctx:
        if m["role"] in ("user", "assistant"):
            short = m["content"][:250].replace("\n", " ")
            lines.append(f"{m['role']}: {short}")
    if not lines:
        await message.reply("История пустая.")
    else:
        await message.reply("\n\n".join(lines))


@dp.message_handler(content_types=types.ContentType.TEXT)
async def handle_text(message: types.Message):
    chat_id = message.chat.id

    me = await bot.get_me()
    bot_username = me.username.lower() if me and me.username else None

    should_reply = (
        message.chat.type == "private" or
        (message.entities and any(
            e.type == "mention" and message.text[e.offset:e.offset + e.length].lstrip("@").lower() == bot_username
            for e in message.entities
        )) or
        (message.reply_to_message and message.reply_to_message.from_user.id == me.id)
    )

    if not should_reply:
        return

    await bot.send_chat_action(chat_id, types.ChatActions.RECORD_VOICE)
    logger.debug("Chat action RECORD_VOICE sent for chat %s", chat_id)

    user_text = message.text.strip()
    append_to_context(chat_id, "user", user_text)
    messages = get_context(chat_id)
    logger.info("Chat %s: user -> %s", chat_id, user_text[:200])

    try:
        assistant_text = await call_ollama(messages)
        logger.info("Received assistant_text length=%d", len(assistant_text or ""))
    except Exception as e:
        logger.exception("Ошибка Ollama:")
        await message.reply("Ошибка при обращении к Ollama: " + str(e))
        return

    if not assistant_text:
        assistant_text = "Извини, я не смог сформировать ответ."
        logger.warning("assistant_text пустой, используем fallback message.")

    append_to_context(chat_id, "assistant", assistant_text)

    try:
        ogg_path = await text_to_ogg_opus(assistant_text)
        logger.debug("OGG file ready: %s (size=%d)", ogg_path, ogg_path.stat().st_size if ogg_path.exists() else 0)
        try:
            with open(ogg_path, "rb") as f:
                await bot.send_voice(chat_id, voice=f)
            logger.info("Voice message sent to chat %s", chat_id)
        except Exception as e_send:
            logger.exception("Ошибка при отправке голосового сообщения")
            try:
                await message.reply(assistant_text)
                logger.info("Отправлен текстовый fallback после ошибки send_voice.")
            except Exception:
                logger.exception("Не удалось отправить текстовый fallback.")
        finally:
            try:
                ogg_path.unlink(missing_ok=True)
            except Exception:
                pass
    except Exception as e:
        logger.exception("TTS/ffmpeg error:")
        try:
            await message.reply("Ошибка синтеза речи. Вот текст ответа:\n\n" + assistant_text)
        except Exception:
            logger.exception("Не удалось отправить текстовый ответ после ошибки TTS.")


if __name__ == "__main__":
    logger.info(f"Бот запущен. Используется модель {OLLAMA_MODEL}")
    executor.start_polling(dp, skip_updates=True)
