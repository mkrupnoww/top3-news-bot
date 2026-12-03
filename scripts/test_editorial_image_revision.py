"""Проверяет маршрутизацию замечаний к иллюстрации без вызовов API."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.bot import handlers
from app.generation.editorial_intent import image_revision_requested, replacement_positions


COMMENT = (
    "На иллюстрации к первой новости, в космическом скафандре должен быть изображен "
    "Райан Гослинг, а не произвольное изображение человека.\nПеределай картинку"
)


async def test_image_comment_uses_image_pipeline():
    image_sha256 = "a" * 64
    new_sha256 = "b" * 64
    post_id = 210
    message = SimpleNamespace(from_user=SimpleNamespace(id=1), text=COMMENT, answer=AsyncMock())
    state = SimpleNamespace(clear=AsyncMock(), get_data=AsyncMock(return_value={
        "generated_post_id": post_id, "image_sha256": image_sha256,
    }))
    draft = SimpleNamespace(generated_post_id=post_id, image_sha256=new_sha256)
    image_result = SimpleNamespace(completed=True, image_status="completed")

    with (
        patch.object(handlers, "get_authorized_user", return_value=SimpleNamespace(telegram_user_id=1)),
        patch.object(handlers, "can_review", return_value=True),
        patch.object(handlers, "get_settings"),
        patch.object(handlers, "record_human_review_decision", return_value=SimpleNamespace(review_action_id=3)) as record,
        patch.object(handlers, "create_openai_generation_runtime") as text_runtime,
        patch.object(handlers, "run_editorial_image_revision", return_value=image_result) as image_revision,
        patch.object(handlers, "get_review_draft_by_id", return_value=draft),
        patch.object(handlers, "send_review_draft_preview") as send_preview,
    ):
        await handlers.handle_revision_comment(message, object(), state)

    assert record.call_args.kwargs["requested_action"] == "regenerate_image"
    assert record.call_args.kwargs["comment_text"] == COMMENT
    assert record.call_args.kwargs["expected_image_sha256"] == image_sha256
    assert image_revision.call_args.kwargs["review_action_id"] == 3
    text_runtime.assert_not_called()
    state.clear.assert_awaited_once()
    markup = send_preview.call_args.kwargs["reply_markup"]
    assert markup.inline_keyboard[0][0].callback_data == f"review:approve:{post_id}:{new_sha256[:16]}"


def main():
    assert image_revision_requested(COMMENT)
    assert image_revision_requested("Замени картинку к первой новости")
    assert image_revision_requested("На картинке неверный цвет костюма")
    assert not image_revision_requested("Исправь формулировку в первой новости")
    assert not image_revision_requested("Замени третью новость, это дубль вчерашней")
    assert replacement_positions("Замени третью новость, это дубль вчерашней") == (3,)
    try:
        image_revision_requested("Замени третью новость и переделай картинку")
    except ValueError:
        pass
    else:
        raise AssertionError("Смешанные замечания должны запросить раздельную правку")

    asyncio.run(test_image_comment_uses_image_pipeline())
    print("Editorial image routing, fresh preview and text isolation: OK")


if __name__ == "__main__":
    main()
