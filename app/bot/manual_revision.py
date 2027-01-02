"""Ручная замена одного компонента выпуска без обращения к модели."""

import asyncio
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

from app.text_links import caption_length
from app.db.review_queue import PENDING_REVIEW_CHANGES
from app.generation.post_contract import MAXIMUM_POST_LENGTH
from app.generation.temporal_integrity import stale_date
from app.publication.telegram_text import prepare_telegram_text

UPLOAD_DIR = Path("data/images/generated")
MAX_BYTES = 10_000_000


def normalize_upload(data: bytes) -> bytes:
    if len(data) > MAX_BYTES:
        raise ValueError("Размер файла превышает 10 МБ.")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            w, h = image.size
            if getattr(image, "is_animated", False) or w * h > 20_000_000 or max(w, h) > 20 * min(w, h):
                raise ValueError("Нужна статичная картинка до 20 Мп с соотношением сторон до 20:1.")
            image = ImageOps.exif_transpose(image).convert("RGBA")
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image, mask=image.getchannel("A"))
            rgb.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
            while True:
                output = BytesIO()
                rgb.save(output, format="PNG")
                if output.tell() <= MAX_BYTES:
                    return output.getvalue()
                rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Не удалось прочитать изображение. Пришли PNG, JPEG или WebP.") from exc


async def read_upload(message):
    if message.media_group_id:
        raise ValueError("Пришли одну картинку отдельным сообщением.")
    file = message.photo[-1] if message.photo else message.document
    if not file or not file.file_size or file.file_size > MAX_BYTES:
        raise ValueError("Пришли фото или файл PNG, JPEG, WebP до 10 МБ.")
    stream = await message.bot.download(file)
    return await asyncio.to_thread(normalize_upload, stream.getvalue())


def store_png(data, digest):
    folder = UPLOAD_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"manual_{digest}.png"
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return str(path)


async def save_manual_revision(pool, *, post_id, user_id, expected_sha, text=None, png=None):
    if (text is None) == (png is None):
        raise ValueError("Выбери текст или картинку.")
    if text is not None:
        if not text.strip() or caption_length(text) > MAXIMUM_POST_LENGTH:
            raise ValueError(f"Пришли полный текст от 1 до {MAXIMUM_POST_LENGTH} символов.")
        prepare_telegram_text(text, text_format="markdown")
    async with pool.acquire() as db, db.transaction():
        if not await db.fetchval("""SELECT telegram_user_id FROM bot_users WHERE telegram_user_id=$1
                AND is_active AND user_role IN ('admin','reviewer') FOR SHARE""", user_id):
            raise PermissionError("Недостаточно прав.")
        row = await db.fetchrow("""SELECT p.*, b.batch_status, b.publication_date
            FROM generated_posts p JOIN publication_batches b USING(batch_id)
            WHERE p.generated_post_id=$1 AND p.post_status='awaiting_review'
            AND b.batch_status='awaiting_review'
            AND COALESCE(b.metadata->>'editorial_replacement_pending','false') <> 'true'
            FOR UPDATE OF p,b""", post_id)
        if not row or row["image_sha256"] != expected_sha or await db.fetchval(
            f"SELECT EXISTS(SELECT 1 FROM review_actions ra WHERE generated_post_id=$1 AND {PENDING_REVIEW_CHANGES})",
            post_id,
        ):
            raise ValueError("Версия уже недоступна или обрабатывается. Проверь /review.")
        if text and any(stale_date(part, row["publication_date"]) for part in text.split("\n\n")):
            raise ValueError("Проверь дату выпуска в тексте.")
        path, digest = row["image_path"], row["image_sha256"]
        kind = "text" if text else "image"
        if png is not None:
            digest = sha256(png).hexdigest()
            path = await asyncio.to_thread(store_png, png, digest)
        await db.execute("UPDATE generated_posts SET post_status='superseded' WHERE generated_post_id=$1", post_id)
        new_id = await db.fetchval("""INSERT INTO generated_posts
            (batch_id,version_number,post_status,post_text,text_format,image_path,image_sha256,
             image_prompt,image_model_name,image_prompt_version,text_model_name,text_prompt_version,generation_metadata)
            SELECT batch_id,version_number+1,'awaiting_review',$2,$3,$4,$5,
                CASE WHEN $6='text' THEN image_prompt END,
                CASE WHEN $6='text' THEN image_model_name END,
                CASE WHEN $6='text' THEN image_prompt_version END,
                CASE WHEN $6='image' THEN text_model_name END,
                CASE WHEN $6='image' THEN text_prompt_version END,
                generation_metadata || jsonb_build_object('manual_revision',$6::text,
                   'source_generated_post_id',generated_post_id,'post_length',$7::int)
            FROM generated_posts WHERE generated_post_id=$1 RETURNING generated_post_id""",
            post_id, text or row["post_text"], "markdown" if text else row["text_format"], path, digest, kind,
            caption_length(text or row["post_text"], "markdown" if text else row["text_format"]))
        await db.execute("""INSERT INTO review_actions
            (generated_post_id, reviewer_type, reviewer_telegram_user_id, decision,comment_text,review_details)
            VALUES ($1,'human',$2,'comment','Ручная правка в Telegram',
                jsonb_build_object('manual_revision',$3::text,'source_generated_post_id',$4::bigint))""",
            new_id, user_id, kind, post_id)
        return new_id
