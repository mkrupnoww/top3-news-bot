"""Conservative checks for a stale 'today' or a denial of already reported results."""
from datetime import date
import re

_MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_AS_OF = re.compile(
    r"\b(?P<anchor>сегодня|текущая дата|по состоянию на|на)\s*[,—:]?\s*"
    r"(?:(\d{1,2})\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})|"
    r"(\d{1,2})\.(\d{1,2})\.(\d{4})|(\d{4})-(\d{2})-(\d{2}))\b", re.I)
_FUTURE = re.compile(
    r"ещ[её] (?:только )?впереди|(?:релиз|премьера|старт|прокат) .{0,30}?"
    r"(?:не состоял|не начался|только предстоит)|пока не вышел|"
    r"сборы (?:пока |ещ[её] )?неизвестны|нельзя (?:приводить|считать) как фактические", re.I)
_REPORTED = re.compile(r"(?:grossed|earned|delivered|powered to|climbed to|opened to|debuted to|"
                       r"launched to|collected|собрал[аи]?)\b.{0,65}?\$\s*\d", re.I)
_DISCLAIMER = re.compile(r"(?:пока нельзя|невозможно|не могу) подтвердить.{0,70}?"
                         r"(?:рассказал|заявил|сообщил)|(?:из будущего|будущей датой)", re.I)


def stale_date(text: str, edition: date) -> bool:
    for m in _AS_OF.finditer(text):
        anchor, d, month, y, dd, mm, yyyy, iy, im, iday = m.groups()
        try:
            stated = date(int(y or yyyy or iy), _MONTHS.index(month.lower()) + 1
                          if month else int(mm or im), int(d or dd or iday))
        except ValueError:
            return True
        if stated == edition:
            continue
        # A historical comparison, premiere date or quote alone is legitimate.
        if anchor.lower() in ('сегодня', 'текущая дата') or _FUTURE.search(text):
            return True
    return False


def temporal_issues(payload, items) -> tuple[str, ...]:
    issues = []
    for news, source in zip(payload.items, items, strict=True):
        if source.publication_date is None:
            continue
        text = f'{news.headline} {news.body}'
        evidence = ' '.join(f'{a.title} {a.summary}' for a in (source, *source.related_articles))
        if (stale_date(text, source.publication_date)
                or (_REPORTED.search(evidence) and _FUTURE.search(text))
                or _DISCLAIMER.search(text)):
            issues.append(
                f'Новость {news.position}: сверь дату выпуска {source.publication_date} и факты '
                'по материалам события. Убери ошибочное опровержение и изложи подтверждённый '
                'результат или заявление со ссылкой на автора без служебных оговорок.'
            )
    return tuple(issues)
