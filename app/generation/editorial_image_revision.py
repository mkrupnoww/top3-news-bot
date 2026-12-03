"""Перегенерация иллюстрации для уже сохранённого черновика."""

import json

import asyncpg

from app.config import Settings
from app.db.generation_selection import load_generation_batch_selection
from app.generation.openai_image_factory import create_openai_image_generation_runtime
from app.generation.openai_image_pipeline import (
    ReservedOpenAIImageGenerationResult,
    run_reserved_openai_image_generation,
)


async def run_editorial_image_revision(
    pool: asyncpg.Pool,
    *,
    review_action_id: int,
    settings: Settings,
    runtime_factory=create_openai_image_generation_runtime,
) -> ReservedOpenAIImageGenerationResult | None:
    """Возвращает None, если такой запрос сейчас выполняется."""
    async with pool.acquire() as lock_connection:
        locked = await lock_connection.fetchval(
            "SELECT pg_try_advisory_lock(hashtextextended('editorial_image:' || $1::bigint, 0))",
            review_action_id,
        )
        if not locked:
            return None

        try:
            review = await pool.fetchrow(
                """SELECT ra.generated_post_id, ra.comment_text, ra.issues::text,
                          b.batch_id, b.ranking_run_id
                   FROM review_actions ra
                   JOIN generated_posts p USING (generated_post_id)
                   JOIN publication_batches b USING (batch_id)
                   WHERE ra.review_action_id=$1 AND ra.reviewer_type='human'
                     AND ra.decision='changes_required' AND ra.requested_action='regenerate_image'
                     AND ra.review_details->>'image_preflight_failed' IS NULL
                     AND p.post_status='awaiting_review' AND b.batch_status='awaiting_review'""",
                review_action_id,
            )
            if review is None:
                raise ValueError("Запрос на правку изображения больше не ожидает выполнения.")

            selection = await load_generation_batch_selection(
                pool, ranking_run_id=review["ranking_run_id"], batch_id=review["batch_id"],
            )
            runtime = runtime_factory(settings)
            try:
                return await run_reserved_openai_image_generation(
                    pool, generator=runtime.generator, selection=selection,
                    batch_id=review["batch_id"], generated_post_id=review["generated_post_id"],
                    request_kind="regenerate", review_action_id=review_action_id,
                    editorial_comment=review["comment_text"], issues=tuple(json.loads(review["issues"])),
                )
            finally:
                await runtime.sdk_client.close()
        except Exception:
            # Если сбой произошёл до резерва, черновик можно открыть снова.
            # Состояние отправленного запроса определяет image pipeline.
            await pool.execute(
                """UPDATE review_actions ra
                   SET review_details=review_details || '{"image_preflight_failed":true}'::jsonb
                   WHERE ra.review_action_id=$1 AND ra.requested_action='regenerate_image'
                     AND NOT EXISTS (SELECT 1 FROM image_generation_requests ir
                                     WHERE ir.review_action_id=ra.review_action_id)""",
                review_action_id,
            )
            raise
        finally:
            await lock_connection.execute(
                "SELECT pg_advisory_unlock(hashtextextended('editorial_image:' || $1::bigint, 0))",
                review_action_id,
            )
