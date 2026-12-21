"""Материалы одного события для текста. Исходная тройка и изображение не меняются."""
from dataclasses import replace
from datetime import date
import json

import asyncpg

from app.generation.openai_generator import GenerationNewsItem, RelatedArticle


async def load_text_items(pool: asyncpg.Pool, *, ranking_run_id: int,
                          publication_date: date, items: tuple[GenerationNewsItem, ...]):
    # Keep one article per outlet first, then take recent updates from the same outlet.
    async with pool.acquire() as connection:
        rows = await connection.fetch("""
            WITH related AS (
                SELECT ns.news_id AS selected_id, n.news_id, s.source_name, n.source_url,
                       n.source_published_at, left(coalesce(nullif(n.normalized_title,''),n.raw_title),400) AS title,
                       left(coalesce(nullif(n.normalized_summary,''),nullif(n.raw_summary,''),n.article_text,''),1200) AS summary,
                       row_number() OVER (PARTITION BY ns.news_id,n.source_id
                           ORDER BY n.source_published_at DESC,n.news_id DESC) AS outlet_rank
                FROM news_scores ns
                JOIN ranking_event_members m ON m.ranking_run_id=ns.ranking_run_id
                    AND m.ranking_event_id=ns.ranking_event_id AND m.news_id<>ns.news_id
                JOIN news_items n ON n.news_id=m.news_id
                JOIN sources s ON s.source_id=n.source_id
                WHERE ns.ranking_run_id=$1 AND ns.news_id=ANY($2::bigint[])
                  AND n.source_published_at IS NOT NULL
            )
            SELECT * FROM related ORDER BY selected_id,outlet_rank,source_published_at DESC,news_id DESC
        """, ranking_run_id, [item.news_id for item in items])
    grouped = {item.news_id: [] for item in items}
    for r in rows:
        sources = grouped[r['selected_id']]
        if len(sources) < 5:
            sources.append(RelatedArticle(
                news_id=r['news_id'], source_name=r['source_name'], source_url=r['source_url'],
                source_published_at=r['source_published_at'].isoformat(), title=r['title'], summary=r['summary'],
            ))
    return tuple(replace(item, publication_date=publication_date,
                         related_articles=tuple(grouped[item.news_id])) for item in items)


async def save_text_stage(pool, reservation, stage, result):
    """Отдельная запись до следующего этапа, включая случай последующей ошибки."""
    data = {stage: {'post_text': result.payload.post_text,
                    'response_id': result.model_response.response_id}}
    async with pool.acquire() as connection:
        status = await connection.execute("""
            UPDATE publication_batches SET metadata=metadata || $3::jsonb
            WHERE batch_id=$1 AND generation_request_key=$2 AND batch_status='ranked'
        """, reservation.batch_id, reservation.request_key, json.dumps(data, ensure_ascii=False))
        if status != 'UPDATE 1':
            raise RuntimeError('Не удалось сохранить этап подготовки текста')
