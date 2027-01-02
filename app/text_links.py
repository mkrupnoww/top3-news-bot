"""Общий формат ссылок редактора, генератора и Telegram."""

import re
from urllib.parse import urlsplit

PROJECT_LINK_PATTERN = re.compile(
    r"\[(?P<label>[^\[\]\r\n]+)\]\((?P<url>https?://[^\s<>()]+)\)", re.I
)


def caption_length(text: str, text_format: str = "markdown") -> int:
    """Сохраняем запас на разметку, исключая скрытые адреса ссылок."""
    if text_format != "markdown":
        return len(text)
    return len(PROJECT_LINK_PATTERN.sub(lambda m: m["label"], text))


def link_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        valid = (parts.scheme in ("http", "https") and parts.hostname and not parts.username
                 and not parts.password and parts.port != 0)
    except ValueError:
        valid = False
    if not valid or len(value) > 2048 or re.search(r'[\s\x00-\x1f<>\\"]', value):
        raise ValueError("Укажи корректный адрес ссылки с https:// или http://.")
    return value.replace("(", "%28").replace(")", "%29")


def editor_markdown(text, entities):
    """Переносит Telegram text_link и выделение из диапазонов UTF-16."""
    offsets = {0: 0}
    units = 0
    for i, char in enumerate(text, 1):
        units += 2 if ord(char) > 65535 else 1
        offsets[units] = i
    links = []
    styles = []
    for entity in entities or ():
        if entity.type not in ("text_link", "bold", "italic"):
            continue
        a, b = offsets[entity.offset], offsets[entity.offset + entity.length]
        if entity.type == "text_link":
            if not text[a:b].strip() or re.search(r"[\[\]\r\n]", text[a:b]):
                raise ValueError("Выдели для ссылки слова в одной строке без квадратных скобок.")
            links.append((a, b, link_url(entity.url or "")))
        else:
            styles.append((a, b, "**" if entity.type == "bold" else "__"))
    # Ссылка неделима. При частичном пересечении выделения приоритет у ссылки.
    spans = [(a, b, "[", f"]({url})") for a, b, url in links]
    for a, b, mark in styles:
        if not any(a < y and b > x and not (a <= x and b >= y) for x, y, _ in links):
            for m in re.finditer(r"\S(?:[^\r\n]*\S)?", text[a:b]):
                spans.append((a + m.start(), a + m.end(), mark, mark))
    starts, ends = {}, {}
    for a, b, left, right in sorted(spans, key=lambda x: (x[0], -x[1], x[2] == "[")):
        starts[a] = starts.get(a, "") + left
        ends[b] = right + ends.get(b, "")
    result = "".join(ends.get(i, "") + starts.get(i, "") + ch for i, ch in enumerate(text))
    result += ends.get(len(text), "")
    for match in PROJECT_LINK_PATTERN.finditer(result):
        link_url(match["url"])
    if "](" in PROJECT_LINK_PATTERN.sub("", result):
        raise ValueError("Проверь формат ссылки. Пример — [список](https://example.com).")
    if len(result) > 4096:
        raise ValueError("Сократи адреса ссылок, чтобы исходник поместился в одно сообщение.")
    return result
