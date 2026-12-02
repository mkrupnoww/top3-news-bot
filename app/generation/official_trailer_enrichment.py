from dataclasses import dataclass, replace
from collections.abc import Awaitable, Callable
import re
from urllib.parse import urlsplit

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

_RIGHTS_HOLDER_HOSTS = frozenset({
    "starwars.com", "www.starwars.com", "lucasfilm.com", "www.lucasfilm.com",
    "press.amazonmgmstudios.com", "www.primevideo.com", "primevideo.com",
})

_VIDEO_RENDERER_ID = re.compile(r'"videoRenderer"\s*:\s*\{\s*"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')
_PRIME_VIDEO_CHANNEL_URLS = frozenset({
    "https://www.youtube.com/@primevideo", "https://youtube.com/@primevideo",
})


async def _search_prime_video_trailers(
    project: str, *, timeout: float, transport: httpx.AsyncBaseTransport | None,
) -> tuple[str, ...]:
    """Ищет несколько кандидатов внутри канала Prime Video, без общего поиска."""
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            async with client.stream(
                "GET", "https://www.youtube.com/@PrimeVideo/search", params={"query": project},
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

    try:
        article = await download_article_document(
            normalized_source_url,
            timeout_seconds=article_timeout_seconds,
            max_response_bytes=article_max_response_bytes,
            max_redirects=article_max_redirects,
            resolver=resolver,
            transport=article_transport,
        )
    except ArticleDownloadError as error:
        return OfficialTrailerEnrichmentResult(
            attempted=True,
            verified=False,
            official_trailer_url=None,
            reason="article_download_failed",
            article_final_url=None,
            youtube_candidate_urls=(),
            checked_video_urls=(),
            verification_reasons=(),
            oembed_error_count=0,
            error_type=type(error).__name__,
        )

    html_content = _decode_html_document(
        article.content
    )

    youtube_candidate_urls = list(extract_youtube_document_urls(html_content))

    if not youtube_candidate_urls:
        return OfficialTrailerEnrichmentResult(
            attempted=True,
            verified=False,
            official_trailer_url=None,
            reason="youtube_candidate_not_found",
            article_final_url=article.final_url,
            youtube_candidate_urls=(),
            checked_video_urls=(),
            verification_reasons=(),
            oembed_error_count=0,
            error_type=None,
        )

    checked_video_urls: list[str] = []
    verification_reasons: list[str] = []
    oembed_error_count = 0
    # Страница анонса с несколькими роликами не доказывает официальный статус
    # каждого из них. В таком случае используем обычную проверку канала и текста.
    final_url = urlsplit(article.final_url)
    rights_holder_page = (
        len(youtube_candidate_urls) == 1
        and final_url.scheme == "https"
        and final_url.netloc in _RIGHTS_HOLDER_HOSTS
        and any(marker in normalized_source_title.casefold() for marker in _TRAILER_MARKERS)
    )
    source_text = f"{normalized_source_title} {normalized_source_summary}"
    can_search_prime_video = bool(re.search(r"\b(?:amazon|prime\s+video)\b", source_text, re.I))
    original_candidate_count = len(youtube_candidate_urls)
    searched_prime_video = False

    for candidate_index, video_url in enumerate(youtube_candidate_urls):
        try:
            metadata = await fetch_youtube_oembed_metadata(
                video_url,
                timeout_seconds=youtube_timeout_seconds,
                transport=youtube_transport,
            )
        except YouTubeOEmbedError:
            oembed_error_count += 1
            continue

        checked_video_urls.append(
            metadata.canonical_url
        )

        verification = verify_official_trailer(
            metadata,
            source_title=normalized_source_title,
            source_summary=normalized_source_summary,
            rights_holder_page=rights_holder_page and candidate_index < original_candidate_count,
        )

        verification_reasons.append(
            verification.reason
        )

        from_prime_search = candidate_index >= original_candidate_count
        if (
            verification.verified
            and verification.official_trailer_url
            is not None
            and (
                not from_prime_search
                or metadata.author_url.casefold().rstrip("/") in _PRIME_VIDEO_CHANNEL_URLS
            )
        ):
            return OfficialTrailerEnrichmentResult(
                attempted=True,
                verified=True,
                official_trailer_url=(
                    verification.official_trailer_url
                ),
                reason="verified_official_trailer",
                article_final_url=article.final_url,
                youtube_candidate_urls=(
                    tuple(youtube_candidate_urls)
                ),
                checked_video_urls=tuple(
                    checked_video_urls
                ),
                verification_reasons=tuple(
                    verification_reasons
                ),
                oembed_error_count=oembed_error_count,
                error_type=None,
                official_trailer_channel_name=(
                    verification
                    .official_trailer_channel_name
                ),
            )

        if can_search_prime_video and not searched_prime_video:
            project = matching_trailer_project(metadata.title, source_text)
            if project:
                searched_prime_video = True
                alternatives = await _search_prime_video_trailers(
                    project, timeout=youtube_timeout_seconds, transport=youtube_search_transport,
                )
                youtube_candidate_urls.extend(url for url in alternatives if url not in youtube_candidate_urls)

    if oembed_error_count == len(
        youtube_candidate_urls
    ):
        reason = "youtube_oembed_unavailable"
    else:
        reason = "official_trailer_not_verified"

    return OfficialTrailerEnrichmentResult(
        attempted=True,
        verified=False,
        official_trailer_url=None,
        reason=reason,
        article_final_url=article.final_url,
        youtube_candidate_urls=(
            tuple(youtube_candidate_urls)
        ),
        checked_video_urls=tuple(
            checked_video_urls
        ),
        verification_reasons=tuple(
            verification_reasons
        ),
        oembed_error_count=oembed_error_count,
        error_type=None,
    )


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

        enrichment = await trailer_enricher(
            source_url=item.source_url,
            source_title=item.title,
            source_summary=item.summary,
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
    )
