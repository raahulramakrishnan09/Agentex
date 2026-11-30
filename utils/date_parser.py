"""Natural-language date and time parsing using only the standard library.

Supported (case-insensitive):
  * ISO:            2026-12-01     2026-12-01 14:30     2026-12-01T14:30
  * relative:       in 2 hours     in 30 minutes     in an hour     in 3 days     in 2 weeks
  * days:           today  tomorrow  day after tomorrow  monday  next friday  (weekday = next one after today)
  * calendar dates: december 5     5 dec     5th of december     december 5 2027
  * times:          5pm  5:30pm  17:30  noon  midnight        (combine with a day: "tomorrow at 5pm")
  * time only:      "at 5pm" means today if still ahead, otherwise tomorrow

Deliberately rejected as ambiguous (a clear message asks for a safer form):
  * "5" or "5:30" without am/pm   (use 5pm, 5:30pm or 17:30)
  * 12/05/2026 style dates         (day/month order is unclear; use 2026-12-05 or "december 5")
Everything uses local time without time zones.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

HELP = "Try 'tomorrow at 5pm', 'monday 9:30am', 'in 2 hours', 'december 5 at 14:00' or '2026-12-01 14:30'."


class DateParseError(ValueError):
    """The text is not a usable date/time. The message is safe to show to the user."""


_WEEKDAYS = {
    name: index
    for index, names in enumerate(
        [("monday", "mon"), ("tuesday", "tue", "tues"), ("wednesday", "wed"), ("thursday", "thu", "thur", "thurs"),
         ("friday", "fri"), ("saturday", "sat"), ("sunday", "sun")]
    )
    for name in names
}
_MONTHS = {
    name: index
    for index, names in enumerate(
        [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
         ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
         ("november", "nov"), ("december", "dec")],
        start=1,
    )
    for name in names
}

_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:[ t]+(\d{1,2}):(\d{2}))?")
_RELATIVE = re.compile(r"in (?P<n>\d+|an?|half an) (?P<unit>minutes?|mins?|hours?|hrs?|days?|weeks?)")
_NOON = re.compile(r"\b(noon|midnight)\b")
_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)?(?!\d)")
_HOUR_AMPM = re.compile(r"\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)(?![a-z])")
_BARE_AT = re.compile(r"\bat (\d{1,2})(?![\d:])")
_FILLER = re.compile(r"\b(at|on|the|of)\b")


@dataclass(frozen=True)
class ParsedWhen:
    """A day, with an optional time of day."""

    day: date
    at: time | None = None

    @property
    def has_time(self) -> bool:
        return self.at is not None

    def to_datetime(self) -> datetime:
        if self.at is None:
            raise DateParseError("A time of day is needed, for example 'tomorrow at 5pm'.")
        return datetime.combine(self.day, self.at)

    def iso(self) -> str:
        """``YYYY-MM-DD`` or ``YYYY-MM-DDTHH:MM`` (sorts correctly as text)."""
        if self.at is None:
            return self.day.isoformat()
        return datetime.combine(self.day, self.at).strftime("%Y-%m-%dT%H:%M")


def format_iso(value: str) -> str:
    """Human-friendly form of a stored value: '2026-12-01 17:00' or '2026-12-01'."""
    return value.replace("T", " ")


def _to_24h(hour: int, minute: int, meridiem: str | None, raw: str) -> time:
    if minute > 59:
        raise DateParseError(f"'{raw}' is not a valid time. {HELP}")
    if meridiem:
        if not 1 <= hour <= 12:
            raise DateParseError(f"'{raw}' is not a valid 12-hour time. {HELP}")
        is_pm = meridiem.startswith("p")
        hour = (hour % 12) + (12 if is_pm else 0)
        return time(hour, minute)
    if hour > 23:
        raise DateParseError(f"'{raw}' is not a valid time. {HELP}")
    if 1 <= hour <= 12:
        raise DateParseError(
            f"'{raw}' is ambiguous (am or pm?). Write {hour}:{minute:02d}am, {hour}:{minute:02d}pm "
            f"or 24-hour time such as 17:30."
        )
    return time(hour, minute)


def _extract_time(s: str) -> tuple[time | None, str]:
    """Find a time of day in ``s``; return it with the text that remains."""
    match = _NOON.search(s)
    if match:
        return (time(12, 0) if match.group(1) == "noon" else time(0, 0)), s[:match.start()] + " " + s[match.end():]
    match = _CLOCK.search(s)
    if match:
        meridiem = match.group(3)
        when = _to_24h(int(match.group(1)), int(match.group(2)), meridiem.replace(".", "") if meridiem else None, match.group(0))
        return when, s[:match.start()] + " " + s[match.end():]
    match = _HOUR_AMPM.search(s)
    if match:
        when = _to_24h(int(match.group(1)), 0, match.group(2).replace(".", ""), match.group(0))
        return when, s[:match.start()] + " " + s[match.end():]
    match = _BARE_AT.search(s)
    if match:
        hour = int(match.group(1))
        raise DateParseError(
            f"'at {hour}' is ambiguous (am or pm?). Write {hour}am, {hour}pm or 24-hour time such as 17:00."
        )
    return None, s


def _calendar_date(month: int, day: int, year: int | None, today: date) -> date:
    try:
        if year is not None:
            return date(year, month, day)
        candidate = date(today.year, month, day)
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError as exc:
        raise DateParseError(f"That date does not exist (month {month}, day {day}).") from exc


def _parse_day(s: str, today: date) -> date:
    if s == "today":
        return today
    if s == "tomorrow":
        return today + timedelta(days=1)
    if s == "day after tomorrow":
        return today + timedelta(days=2)

    weekday = re.fullmatch(r"(?:(?:next|this) )?([a-z]+)", s)
    if weekday and weekday.group(1) in _WEEKDAYS:
        ahead = (_WEEKDAYS[weekday.group(1)] - today.weekday()) % 7 or 7
        return today + timedelta(days=ahead)

    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if iso:
        return _calendar_date(int(iso.group(2)), int(iso.group(3)), int(iso.group(1)), today)

    if re.fullmatch(r"\d{1,2}/\d{1,2}(?:/\d{2,4})?", s):
        raise DateParseError(
            f"'{s}' is ambiguous (day/month or month/day?). Use 2026-12-05 or write the month, like 'december 5'."
        )

    month_first = re.fullmatch(r"([a-z]+) (\d{1,2})(?:st|nd|rd|th)?(?: (\d{4}))?", s)
    if month_first and month_first.group(1) in _MONTHS:
        year = int(month_first.group(3)) if month_first.group(3) else None
        return _calendar_date(_MONTHS[month_first.group(1)], int(month_first.group(2)), year, today)
    day_first = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)? ([a-z]+)(?: (\d{4}))?", s)
    if day_first and day_first.group(2) in _MONTHS:
        year = int(day_first.group(3)) if day_first.group(3) else None
        return _calendar_date(_MONTHS[day_first.group(2)], int(day_first.group(1)), year, today)

    raise DateParseError(f"I couldn't understand the date '{s}'. {HELP}")


def parse_when(text: str, now: datetime | None = None, require_time: bool = False) -> ParsedWhen:
    """Parse a date and/or time. With ``require_time`` a time of day must be present."""
    now = (now or datetime.now()).replace(second=0, microsecond=0)
    s = re.sub(r"\s+", " ", (text or "").lower().replace(",", " ")).strip()
    if not s:
        raise DateParseError(f"The date/time is empty. {HELP}")

    iso = _ISO.fullmatch(s)
    if iso:
        day = _calendar_date(int(iso.group(2)), int(iso.group(3)), int(iso.group(1)), now.date())
        clock = None
        if iso.group(4) is not None:
            hour, minute = int(iso.group(4)), int(iso.group(5))
            if hour > 23 or minute > 59:
                raise DateParseError(f"'{s}' is not a valid time. {HELP}")
            clock = time(hour, minute)
        result = ParsedWhen(day, clock)
    else:
        relative = _RELATIVE.fullmatch(s)
        if relative:
            result = _parse_relative(relative, now, s)
        else:
            clock, rest = _extract_time(s)
            rest = re.sub(r"\s+", " ", _FILLER.sub(" ", rest)).strip()
            if not rest and clock is None:
                raise DateParseError(f"I couldn't understand '{s}'. {HELP}")
            if not rest:  # time only: the next time that clock reading occurs
                day = now.date() if datetime.combine(now.date(), clock) > now else now.date() + timedelta(days=1)
            else:
                day = _parse_day(rest, now.date())
            result = ParsedWhen(day, clock)

    if require_time and not result.has_time:
        raise DateParseError("Please include a time of day, for example 'tomorrow at 5pm'.")
    return result


def _parse_relative(match: re.Match[str], now: datetime, raw: str) -> ParsedWhen:
    unit = match.group("unit")
    count_text = match.group("n")
    if count_text == "half an":
        if not unit.startswith("hour") and not unit.startswith("hr"):
            raise DateParseError(f"I couldn't understand '{raw}'. {HELP}")
        delta = timedelta(minutes=30)
    else:
        count = 1 if count_text in ("a", "an") else int(count_text)
        if count < 1 or count > 5000:
            raise DateParseError(f"'{raw}' is outside the supported range. {HELP}")
        if unit.startswith("min"):
            delta = timedelta(minutes=count)
        elif unit.startswith(("hour", "hr")):
            delta = timedelta(hours=count)
        elif unit.startswith("day"):
            delta = timedelta(days=count)
        else:
            delta = timedelta(weeks=count)
    target = now + delta
    return ParsedWhen(target.date(), target.time().replace(second=0, microsecond=0))


def ensure_future(moment: datetime, now: datetime | None = None) -> None:
    """Raise if ``moment`` is not after ``now`` (used for reminders)."""
    now = (now or datetime.now()).replace(second=0, microsecond=0)
    if moment <= now:
        raise DateParseError(
            f"That time ({moment:%Y-%m-%d %H:%M}) is in the past; it is now {now:%Y-%m-%d %H:%M}. "
            "Choose a later time."
        )


@dataclass(frozen=True)
class DayFilter:
    """Which due dates a task list should show."""

    kind: str                 # "overdue" or "range"
    start: date | None = None
    end: date | None = None


def parse_day_filter(text: str, now: datetime | None = None) -> DayFilter:
    """Parse 'today', 'tomorrow', 'this week', 'overdue' or any date into a filter."""
    now = now or datetime.now()
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    today = now.date()
    if s == "overdue":
        return DayFilter("overdue")
    if s == "today":
        return DayFilter("range", today, today)
    if s == "tomorrow":
        day = today + timedelta(days=1)
        return DayFilter("range", day, day)
    if s in ("this week", "week"):
        return DayFilter("range", today, today + timedelta(days=6 - today.weekday()))
    day = parse_when(s, now=now, require_time=False).day
    return DayFilter("range", day, day)
