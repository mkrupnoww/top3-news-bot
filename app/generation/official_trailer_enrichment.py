import asyncio
from dataclasses import dataclass, replace
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
import re
from urllib.parse import urljoin, urlsplit

import httpx

from app.collectors.article_http import (
    AddressResolver,
    ArticleDownloadError,
    download_article_document,
)
from app.collectors.feed_http import (
    resolve_host_addresses,
)
from app.generation.openai_generator import (
    GenerationNewsItem,
)
from app.generation.official_trailer_verifier import (
    matching_trailer_project,
    verify_official_trailer,
)
from app.generation.trailer_extractor import (
    build_youtube_watch_url,
    extract_youtube_document_urls,
)
from app.generation.trailer_publishers import (
    TrailerPublisher, publisher_for_channel, publisher_for_site, publishers_mentioned,
)
from app.generation.youtube_oembed import (
    YouTubeOEmbedError,
    fetch_youtube_oembed_metadata,
)


_TRAILER_MARKERS = (
    "trailer",
    "teaser",
    "трейлер",
    "тизер",
)

_VIDEO_RENDERER_ID = re.compile(r'"videoRenderer"\s*:\s*\{\s*"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')
_ANNOUNCEMENT_LABEL = re.compile(
    r"official (?:film |movie )?(?:website|site|trailer page|press release)|официальн\w* (?:сайт|страниц\w*|пресс-релиз)", re.I,
)


def _is_trailer_title(title: str) -> bool:
    return any(marker in title.casefold() for marker in _TRAILER_MARKERS)


def _quoted_project(title: str) -> str | None:
    for match in re.finditer(r'[«“‘"]([^»”’"]{2,100})[»”’"]', title):
        project = match[1].strip()
        if project:
            return project
    return None


class _AnnouncementLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.href = None
        self.label = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            attributes = dict(attrs)
            self.href = attributes.get("href")
            self.label = [attributes.get("title") or "", attributes.get("aria-label") or ""]

    def handle_data(self, data):
        if self.href:
            self.label.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            if _ANNOUNCEMENT_LABEL.search(" ".join(self.label)):
                self.links.append(self.href)
            self.href = None


def _announcement_links(document: str, article_url: str) -> tuple[str, ...]:
    parser = _AnnouncementLinkParser()
    parser.feed(document)
    source_host = urlsplit(article_url).hostname
    links = set()
    for href in parser.links:
        try:
            url = urlsplit(urljoin(article_url, href))
        except ValueError:
            continue
        if (url.scheme == "https" and url.hostname and url.hostname != source_host
                and url.username is None and url.password is None
                and url.hostname.removeprefix("www.") not in {"youtube.com", "youtu.be"}):
            links.add(url._replace(fragment="", query="").geturl().rstrip("/"))
    return tuple(sorted(links))


async def _search_publisher_trailers(
    publisher: TrailerPublisher, project: str, *, timeout: float, transport: httpx.AsyncBaseTransport | None,
) -> tuple[str, ...]:
    """Ищет несколько кандидатов внутри канала компании, без общего поиска."""
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            async with client.stream(
                "GET", f"https://www.youtube.com/@{publisher.youtube_handle}/search", params={"query": project},
            ) as response:
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    content.extend(chunk)
                    if len(content) >= 2_000_000:
                        break
    except httpx.HTTPError:
        return ()
    video_ids = tuple(dict.fromkeys(_VIDEO_RENDERER_ID.findall(content.decode("utf-8", errors="replace"))))
    return tuple(build_youtube_watch_url(video_id) for video_id in video_ids[:4])


@dataclass(frozen=True, slots=True)
class OfficialTrailerEnrichmentResult:
    """Результат enrichment официального трейлера."""

    attempted: bool
    verified: bool
    official_trailer_url: str | None
    reason: str
    article_final_url: str | None
    youtube_candidate_urls: tuple[str, ...]
    checked_video_urls: tuple[str, ...]
    verification_reasons: tuple[str, ...]
    oembed_error_count: int
    error_type: str | None
    official_trailer_channel_name: str | None = None
    evidence: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class OfficialTrailerPreflightResult:
    """TOP-3 после best-effort проверки trailer contract."""

    items: tuple[
        GenerationNewsItem,
        GenerationNewsItem,
        GenerationNewsItem,
    ]
    required_news_ids: tuple[int, ...]
    verified_news_ids: tuple[int, ...]
    unverified_required_news_ids: tuple[int, ...]
    reasons_by_news_id: tuple[tuple[int, str], ...]
    evidence_by_news_id: tuple[tuple[int, dict[str, str]], ...] = ()

    @property
    def ready(self) -> bool:
        """Все trailer-news имеют verified official URL."""

        return not self.unverified_required_news_ids


OfficialTrailerEnricher = Callable[
    ...,
    Awaitable[OfficialTrailerEnrichmentResult],
]


def _required_string(
    value: str,
    *,
    field_name: str,
) -> str:
    """Проверяет обязательную непустую строку."""

    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} должен быть строкой."
        )

    normalized_value = value.strip()

    if not normalized_value:
        raise ValueError(
            f"{field_name} не может быть пустым."
        )

    return normalized_value


def source_requires_official_trailer(
    source_title: str,
    source_summary: str,
) -> bool:
    """
    Определяет, относится ли событие к trailer/teaser.

    Правило намеренно простое и прозрачное: если title
    или summary исходной новости прямо содержат trailer,
    teaser, трейлер или тизер, production пытается
    приложить официальный ролик.
    """

    if not isinstance(source_title, str):
        raise TypeError(
            "source_title должен быть строкой."
        )

    if not isinstance(source_summary, str):
        raise TypeError(
            "source_summary должен быть строкой."
        )

    source_text = (
        source_title
        + " "
        + source_summary
    ).casefold()

    return any(
        marker in source_text
        for marker in _TRAILER_MARKERS
    )


def _decode_html_document(
    content: bytes,
) -> str:
    """Декодирует HTML-документ."""

    return content.decode(
        "utf-8",
        errors="replace",
    )


async def enrich_official_trailer(
    *,
    source_url: str,
    source_title: str,
    source_summary: str,
    article_timeout_seconds: float = 15.0,
    article_max_response_bytes: int = 2_000_000,
    article_max_redirects: int = 3,
    youtube_timeout_seconds: float = 10.0,
    resolver: AddressResolver = resolve_host_addresses,
    article_transport: (
        httpx.AsyncBaseTransport | None
    ) = None,
    youtube_transport: (
        httpx.AsyncBaseTransport | None
    ) = None,
    youtube_search_transport: httpx.AsyncBaseTransport | None = None,
    related_source_urls: tuple[str, ...] = (),
) -> OfficialTrailerEnrichmentResult:
    """
    Ищет официальный трейлер внутри исходной статьи.

    Проверяются iframe, обычные ссылки, lazy-loaded
    атрибуты и YouTube URL внутри script/JSON. Каждый
    кандидат подтверждается через YouTube oEmbed и
    conservative verifier.

    Ошибки HTTP считаются best-effort failure и сами
    по себе не должны ронять daily workflow.
    """

    normalized_source_url = _required_string(
        source_url,
        field_name="source_url",
    )
    normalized_source_title = _required_string(
        source_title,
        field_name="source_title",
    )

    if not isinstance(source_summary, str):
        raise TypeError(
            "source_summary должен быть строкой."
        )

    normalized_source_summary = source_summary.strip()

    if not source_requires_official_trailer(
        normalized_source_title,
        normalized_source_summary,
    ):
        return OfficialTrailerEnrichmentResult(
            attempted=False,
            verified=False,
            official_trailer_url=None,
            reason="source_is_not_trailer_news",
            article_final_url=None,
            youtube_candidate_urls=(),
            checked_video_urls=(),
            verification_reasons=(),
            oembed_error_count=0,
            error_type=None,
        )

    source_text = f"{normalized_source_title} {normalized_source_summary}"
    candidates: list[str] = []
    checked: list[str] = []
    reasons: list[str] = []
    metadata_cache = {}
    announcement_sources: dict[str, set[str]] = {}
    article_final_url = None
    project = None
    article_error = None
    oembed_errors = 0

    async def download(url):
        return await download_article_document(
            url, timeout_seconds=article_timeout_seconds,
            max_response_bytes=article_max_response_bytes,
            max_redirects=article_max_redirects, resolver=resolver,
            transport=article_transport,
        )

    def result(reason, *, verification=None, evidence=None):
        return OfficialTrailerEnrichmentResult(
            attempted=True,
            verified=verification is not None,
            official_trailer_url=verification.official_trailer_url if verification else None,
            reason=reason,
            article_final_url=article_final_url,
            youtube_candidate_urls=tuple(candidates),
            checked_video_urls=tuple(checked),
            verification_reasons=tuple(reasons),
            oembed_error_count=oembed_errors,
            error_type=article_error if reason == "article_download_failed" else None,
            official_trailer_channel_name=verification.official_trailer_channel_name if verification else None,
            evidence=evidence,
        )

    async def check_candidates(urls, *, article_url=None, recognized_page=False, search_publisher=None):
        nonlocal oembed_errors, project
        for video_url in urls:
            if video_url not in metadata_cache:
                candidates.append(video_url)
                try:
                    metadata_cache[video_url] = await fetch_youtube_oembed_metadata(
                        video_url, timeout_seconds=youtube_timeout_seconds, transport=youtube_transport,
                    )
                except YouTubeOEmbedError:
                    metadata_cache[video_url] = None
                    oembed_errors += 1
                    continue
                checked.append(video_url)
            metadata = metadata_cache[video_url]
            if metadata is None:
                continue
            channel = publisher_for_channel(metadata.author_url)
            if search_publisher is not None and channel != search_publisher:
                continue
            verification = verify_official_trailer(
                metadata, source_title=normalized_source_title,
                source_summary=normalized_source_summary, rights_holder_page=recognized_page,
            )
            reasons.append(verification.reason)
            if verification.verified:
                if channel is not None:
                    publisher_page = f"https://www.youtube.com/channel/{channel.youtube_channel_id}"
                    basis = "official_channel"
                elif recognized_page:
                    publisher_page = article_url
                    basis = "rights_holder_announcement"
                else:
                    publisher_page = article_url
                    basis = "article_and_channel_attribution"
                return result(verification.reason, verification=verification, evidence={
                    "basis": basis, "url": publisher_page, "video_url": video_url,
                })
            if project is None:
                project = matching_trailer_project(metadata.title, source_text)
        return None

    try:
        async with asyncio.timeout(25):
            for source in dict.fromkeys((normalized_source_url, *related_source_urls[:3])):
                try:
                    article = await download(source)
                except ArticleDownloadError as error:
                    if source == normalized_source_url:
                        article_error = type(error).__name__
                    continue
                if article_final_url is None:
                    article_final_url = article.final_url
                document = _decode_html_document(article.content)
                urls = extract_youtube_document_urls(document)
                is_announcement = len(urls) == 1 and _is_trailer_title(normalized_source_title)
                verified = await check_candidates(
                    urls[:6], article_url=article.final_url,
                    recognized_page=is_announcement and publisher_for_site(article.final_url) is not None,
                )
                if verified:
                    return verified
                origin = urlsplit(article.final_url).hostname
                if origin is not None:
                    for link in _announcement_links(document, article.final_url):
                        announcement_sources.setdefault(link, set()).add(origin.removeprefix("www."))

            # Ссылку нового правообладателя принимаем для этой новости после
            # независимых ссылок на одну страницу, привязанную к тому же ролику.
            leads = [url for url, origins in announcement_sources.items() if len(origins) >= 2 or publisher_for_site(url)]
            for lead in leads[:2]:
                try:
                    article = await download(lead)
                except ArticleDownloadError:
                    continue
                if article.final_url.rstrip("/") != lead.rstrip("/") and not publisher_for_site(article.final_url):
                    continue
                urls = extract_youtube_document_urls(_decode_html_document(article.content))
                if len(urls) == 1:
                    verified = await check_candidates(urls, article_url=article.final_url, recognized_page=True)
                    if verified:
                        return verified

            if project is None:
                project = _quoted_project(normalized_source_title)
            if project:
                for publisher in publishers_mentioned(source_text)[:2]:
                    urls = await _search_publisher_trailers(
                        publisher, project, timeout=youtube_timeout_seconds,
                        transport=youtube_search_transport,
                    )
                    verified = await check_candidates(urls, search_publisher=publisher)
                    if verified:
                        return verified
    except TimeoutError:
        return result("trailer_lookup_timeout")

    if not candidates:
        return result("article_download_failed" if article_final_url is None else "youtube_candidate_not_found")
    return result("youtube_oembed_unavailable" if not checked else "official_trailer_not_verified")

async def preflight_generation_official_trailers(
    items: tuple[
        GenerationNewsItem,
        GenerationNewsItem,
        GenerationNewsItem,
    ],
    *,
    trailer_enricher: OfficialTrailerEnricher = (
        enrich_official_trailer
    ),
    related_source_loader: Callable[[int], Awaitable[tuple[str, ...]]] | None = None,
) -> OfficialTrailerPreflightResult:
    """
    Проверяет trailer contract до платной text generation.

    Ненайденный официальный URL не вызывает исключение.
    Он возвращается как ``unverified_required_news_ids``;
    daily orchestrator может заменить ranking combination.
    """

    if len(items) != 3:
        raise ValueError(
            "Для trailer preflight требуется ровно три новости."
        )

    enriched_items: list[GenerationNewsItem] = []
    required_news_ids: list[int] = []
    verified_news_ids: list[int] = []
    unverified_news_ids: list[int] = []
    reasons: list[tuple[int, str]] = []
    evidence: list[tuple[int, dict[str, str]]] = []

    for item in items:
        required = source_requires_official_trailer(
            item.title,
            item.summary,
        )

        if not required:
            enriched_items.append(item)
            continue

        required_news_ids.append(item.news_id)

        if item.official_trailer_url is not None:
            verified_news_ids.append(item.news_id)
            reasons.append(
                (item.news_id, "already_verified")
            )
            enriched_items.append(item)
            continue

        related_urls = ()
        if related_source_loader is not None:
            try:
                related_urls = await related_source_loader(item.news_id)
            except TimeoutError:
                pass
        enrichment = await trailer_enricher(
            source_url=item.source_url,
            source_title=item.title,
            source_summary=item.summary,
            **({"related_source_urls": related_urls} if related_urls else {}),
        )

        reasons.append(
            (item.news_id, enrichment.reason)
        )

        if (
            enrichment.verified
            and enrichment.official_trailer_url
            is not None
        ):
            verified_news_ids.append(item.news_id)
            if enrichment.evidence is not None:
                evidence.append((item.news_id, enrichment.evidence))
            enriched_items.append(
                replace(
                    item,
                    official_trailer_url=(
                        enrichment.official_trailer_url
                    ),
                    official_trailer_channel_name=(
                        enrichment
                        .official_trailer_channel_name
                    ),
                )
            )
        else:
            unverified_news_ids.append(
                item.news_id
            )
            enriched_items.append(item)

    return OfficialTrailerPreflightResult(
        items=(
            enriched_items[0],
            enriched_items[1],
            enriched_items[2],
        ),
        required_news_ids=tuple(
            required_news_ids
        ),
        verified_news_ids=tuple(
            verified_news_ids
        ),
        unverified_required_news_ids=tuple(
            unverified_news_ids
        ),
        reasons_by_news_id=tuple(reasons),
        evidence_by_news_id=tuple(evidence),
    )
