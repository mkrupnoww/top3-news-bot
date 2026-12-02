from dataclasses import dataclass
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class TrailerPublisher:
    name: str
    aliases: tuple[str, ...]
    hosts: tuple[str, ...]
    youtube_handle: str
    youtube_channel_id: str
    evidence_url: str


def _load_publishers() -> tuple[TrailerPublisher, ...]:
    path = Path(__file__).resolve().parents[2] / "config" / "trailer_publishers.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    return tuple(TrailerPublisher(
        name=row["name"], aliases=tuple(row["aliases"]), hosts=tuple(row["hosts"]),
        youtube_handle=row["youtube_handle"], youtube_channel_id=row["youtube_channel_id"],
        evidence_url=row["evidence_url"],
    ) for row in records)


PUBLISHERS = _load_publishers()


def publisher_for_channel(author_url: str) -> TrailerPublisher | None:
    try:
        url = urlsplit(author_url)
    except ValueError:
        return None
    if url.scheme != "https" or url.netloc.casefold() not in {"youtube.com", "www.youtube.com"}:
        return None
    path = url.path.rstrip("/")
    return next((publisher for publisher in PUBLISHERS if (
        path == f"/channel/{publisher.youtube_channel_id}"
        or path.casefold() == f"/@{publisher.youtube_handle.casefold()}"
    )), None)


def publisher_for_site(page_url: str) -> TrailerPublisher | None:
    url = urlsplit(page_url)
    if url.scheme != "https":
        return None
    host = url.netloc.casefold().removeprefix("www.")
    return next((publisher for publisher in PUBLISHERS if host in publisher.hosts), None)


def publishers_mentioned(source_text: str) -> tuple[TrailerPublisher, ...]:
    words = " ".join(re.findall(r"\w+", source_text.casefold()))
    matches = []
    for publisher in PUBLISHERS:
        aliases = (alias for alias in publisher.aliases if f" {alias} " in f" {words} ")
        longest = max(map(len, aliases), default=0)
        if longest:
            matches.append((-longest, publisher.name, publisher))
    return tuple(publisher for _, _, publisher in sorted(matches))
