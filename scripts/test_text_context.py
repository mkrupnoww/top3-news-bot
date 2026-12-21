"""Offline regression for conflicting edition dates and source-based ranking context."""
import asyncio
from dataclasses import replace
from datetime import date
import json
from unittest.mock import AsyncMock

from app.generation.openai_generator import OpenAITelegramPostGenerator, RelatedArticle
from app.generation.openai_pipeline import _run_integrity_repairs_if_needed
from app.generation.temporal_integrity import stale_date, temporal_issues
from scripts.test_openai_post_generator import FakeStructuredGenerationClient
from scripts.test_text_integrity_repair import _result, _selection_items


async def main():
    edition = date(2026, 12, 21)
    article = RelatedArticle(77, 'Outlet', 'https://example.com/a', '2026-12-20T15:00:00+00:00',
                             'Film opened to $975 million worldwide', 'Including $365 million domestically')
    items = tuple(replace(x, publication_date=edition, related_articles=(article,) if x.position == 1 else ())
                  for x in _selection_items())
    generator = OpenAITelegramPostGenerator(client=FakeStructuredGenerationClient('{}'), model_name='test')
    requests = [generator.build_request(items),
                generator.build_self_review_request(items, source_post_text='Черновик'),
                generator.build_revision_request(items, source_post_text='Черновик',
                    editorial_comment='Исправить дату', issues=('Дата',))]
    for request in requests:
        data = json.loads(request.input_text)
        assert data['publication_date_utc'] == '2026-12-21'
        assert data['news'][0]['selection_reason'] == items[0].selection_reason
        assert '$975' in data['news'][0]['related_articles'][0]['title']
        assert not data['news'][1]['related_articles']
        assert 'прежних прогнозов' in request.instructions
    assert stale_date('На 27 сентября 2026 года старт ещё впереди.', edition)
    assert stale_date('Сегодня — 27.09.2026.', edition)
    assert not stale_date('Премьера назначена на 27 сентября 2027 года.', edition)
    assert not stale_date('По состоянию на 27 сентября 2026 года продали 200 билетов.', edition)
    assert not stale_date('Сегодня, 21 декабря 2026 года, вышел трейлер.', edition)
    tail = ('Подтверждена главная роль актёра в новом фильме.', 'Актриса рассказала о съёмках комедии.')
    good = _result(('Фильм собрал $975 млн за первый уикенд по всему миру.', *tail), token_base=12)
    bad = _result(('На 27 сентября 2026 года декабрьский старт ещё впереди.', *tail), token_base=20)
    denial = _result(('Сборы пока неизвестны.', *tail), token_base=13)
    cast = replace(items[0], summary="The actor is set to make his first South Indian film.")
    speculative = good.payload.items[0].model_copy(update={"headline": "Актёр может сыграть главную роль"})
    assert temporal_issues(good.payload.model_copy(update={"items": [speculative, *good.payload.items[1:]]}),
                           (cast, *items[1:]))
    assert not stale_date("Герой из будущего едет на встречу 27 сентября 2027 года.", edition)
    assert temporal_issues(denial.payload, items)
    assert not temporal_issues(good.payload, items)
    result = await _run_integrity_repairs_if_needed(generator, items=items,
        initial_generation=bad, primary_generation=good)
    assert result.final_payload == good.payload and result.model_generations == (bad,)
    generator.generate_prepared_revision_request = AsyncMock(return_value=good)
    result = await _run_integrity_repairs_if_needed(generator, items=items,
        initial_generation=bad, primary_generation=denial)
    assert result.final_payload == good.payload
    generator.generate_prepared_revision_request.assert_awaited_once()
    generator.generate_prepared_revision_request = AsyncMock(return_value=bad)
    try:
        await _run_integrity_repairs_if_needed(generator, items=items,
            initial_generation=bad, primary_generation=bad)
    except ValueError as exc:
        assert 'противоречие' in str(exc)
    else:
        raise AssertionError('Unresolved contradiction accepted')
    assert generator.generate_prepared_revision_request.await_count == 2
    print('PASS: context, historical comparisons, review rollback, correction, persistent conflict')


if __name__ == '__main__':
    asyncio.run(main())
