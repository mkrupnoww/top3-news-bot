"""Проверки встроенных ссылок без сетевых вызовов."""
import asyncio
from dataclasses import replace
import json

from aiogram.types import MessageEntity

from app.publication.telegram_text import convert_project_markdown_to_html
from app.text_links import caption_length, editor_markdown
from app.generation.openai_generator import OpenAIGeneratedPostPayload
from scripts.test_openai_post_generator import build_generator, build_news_items, build_valid_response


async def main():
    url = "https://example.org/list_(film)?a=1&b=2__3"
    entities = [
        MessageEntity(type="text_link", offset=3, length=6, url=url),
        MessageEntity(type="bold", offset=3, length=6),
        MessageEntity(type="text_link", offset=12, length=4, url="https://example.org/date"),
    ]
    text = editor_markdown("🎬 список и даты", entities)
    assert convert_project_markdown_to_html(text) == (
        '🎬 <b><a href="https://example.org/list_%28film%29?a=1&amp;b=2__3">список</a></b>'
        ' и <a href="https://example.org/date">даты</a>')
    assert caption_length("x"*994 + "[список](https://example.org)") == 1000
    for bad in ["[текст](javascript:bad)", "[текст](https://)", "[текст](https://bad url)"]:
        try:
            editor_markdown(bad, [])
        except ValueError:
            continue
        raise AssertionError(bad)
    items = list(build_news_items())
    link = "https://example.org/" + "a"*560
    items[0] = replace(items[0], source_url=link, title="The most anticipated movies", summary="Full list of movies")
    items = tuple(items)
    obj = json.loads(build_valid_response())
    obj["items"][0].update(headline="Объявлена программа", body="Объявлена программа. Опубликован [полный список фильмов](source).")
    obj["items"][1]["body"] += " [Не тот адрес](https://wrong.example.org/)."
    generator, client = build_generator(json.dumps(obj))
    result = await generator.generate_detailed(items)
    for stage in range(3):
        post = result.payload.post_text
        assert f"[полный список фильмов]({link})" in post and 'wrong.example.org' not in post
        assert len(post) > 1000 >= caption_length(post)
        OpenAIGeneratedPostPayload.model_validate(result.payload.model_dump())
        assert "(source)" in client.requests[-1].instructions
        if stage == 0:
            result = await generator.generate_self_review_detailed(items, source_post_text=post)
        elif stage == 1:
            args = dict(source_post_text=post, editorial_comment="Сохрани список", issues=("Сохрани список",))
            request = generator.build_revision_request(items, **args)
            result = await generator.generate_prepared_revision_request(items, request, **args)
    print("PASS: native Telegram links, HTML, length, source binding, generation, review and revision")


if __name__ == "__main__":
    asyncio.run(main())
