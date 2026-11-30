from datetime import date, datetime

import pytest

from utils.date_parser import (
    DateParseError, ensure_future, format_iso, parse_day_filter, parse_when,
)

NOW = datetime(2026, 11, 30, 10, 0)   # a Monday, 10:00


def iso(text, require_time=False, now=NOW):
    return parse_when(text, now=now, require_time=require_time).iso()


def message(text, **kwargs):
    try:
        parse_when(text, now=NOW, **kwargs)
    except DateParseError as exc:
        return str(exc)
    raise AssertionError(f"{text!r} should have been rejected")


# --- ISO and absolute dates
def test_iso_dates_and_times():
    assert iso("2026-12-05") == "2026-12-05"
    assert iso("2026-12-05 14:30") == "2026-12-05T14:30"
    assert iso("2026-12-05T14:30") == "2026-12-05T14:30"


def test_month_names_and_ordinals():
    assert iso("december 5 at 14:00") == "2026-12-05T14:00"
    assert iso("5 dec") == "2026-12-05"
    assert iso("5th of december") == "2026-12-05"
    assert iso("Dec 5th, 2027") == "2027-12-05"


def test_a_calendar_date_without_year_that_has_passed_means_next_year():
    assert iso("january 5") == "2027-01-05"
    assert iso("november 1") == "2027-11-01"
    assert iso("november 30") == "2026-11-30"     # today is still today


# --- relative
def test_relative_times():
    assert iso("in 30 minutes") == "2026-11-30T10:30"
    assert iso("in 2 hours") == "2026-11-30T12:00"
    assert iso("in an hour") == "2026-11-30T11:00"
    assert iso("in half an hour") == "2026-11-30T10:30"
    assert iso("in 3 days") == "2026-12-03T10:00"
    assert iso("in 2 weeks") == "2026-12-14T10:00"


# --- named days
def test_today_tomorrow_and_weekdays():
    assert iso("tomorrow at 5pm") == "2026-12-01T17:00"
    assert iso("day after tomorrow 9am") == "2026-12-02T09:00"
    assert iso("friday") == "2026-12-04"
    assert iso("next friday at 5pm") == "2026-12-04T17:00"
    assert iso("this friday 5pm") == "2026-12-04T17:00"


def test_todays_weekday_means_next_week():
    assert iso("monday") == "2026-12-07"
    assert iso("next monday 9am") == "2026-12-07T09:00"


# --- times of day
def test_time_formats():
    assert iso("tomorrow 5pm") == "2026-12-01T17:00"
    assert iso("tomorrow 5:30 pm") == "2026-12-01T17:30"
    assert iso("tomorrow at 17:30") == "2026-12-01T17:30"
    assert iso("5 p.m. tomorrow") == "2026-12-01T17:00"
    assert iso("tomorrow at noon") == "2026-12-01T12:00"
    assert iso("tomorrow at midnight") == "2026-12-01T00:00"
    assert iso("tomorrow 12am") == "2026-12-01T00:00"
    assert iso("tomorrow 12pm") == "2026-12-01T12:00"
    assert iso("tomorrow 00:15") == "2026-12-01T00:15"


def test_time_only_means_the_next_time_it_occurs():
    assert iso("at 5pm") == "2026-11-30T17:00"       # still ahead today
    assert iso("9am") == "2026-12-01T09:00"          # already passed today
    assert iso("10:00pm") == "2026-11-30T22:00"


def test_case_and_whitespace_are_ignored():
    assert iso("  Tomorrow   AT  5PM ") == "2026-12-01T17:00"


# --- require_time
def test_a_time_can_be_required():
    assert "time of day" in message("tomorrow", require_time=True)
    assert "time of day" in message("2026-12-05", require_time=True)
    assert iso("tomorrow", require_time=False) == "2026-12-01"


# --- ambiguity and invalid input
def test_ambiguous_times_are_rejected_with_a_helpful_message():
    for text in ("at 5", "tomorrow at 5:30", "tomorrow 12:30"):
        assert "ambiguous" in message(text)
    assert "5pm" in message("at 5")


def test_ambiguous_slash_dates_are_rejected():
    assert "ambiguous" in message("12/05/2026")
    assert "ambiguous" in message("5/12")


def test_invalid_input_is_rejected():
    for text in ("", "   ", "blah", "someday", "tomorrow at 13pm", "25:00", "tomorrow at 17:75", "tonight"):
        message(text)
    assert "does not exist" in message("february 30")
    assert "does not exist" in message("2026-02-31")


def test_relative_input_out_of_range_is_rejected():
    message("in 0 minutes")
    message("in 99999 days")
    message("in half an day")


# --- helpers
def test_ensure_future():
    ensure_future(datetime(2026, 11, 30, 10, 1), NOW)
    with pytest.raises(DateParseError):
        ensure_future(datetime(2026, 11, 30, 9, 59), NOW)
    with pytest.raises(DateParseError):
        ensure_future(datetime(2026, 11, 30, 10, 0), NOW)


def test_format_iso():
    assert format_iso("2026-12-05T14:30") == "2026-12-05 14:30"
    assert format_iso("2026-12-05") == "2026-12-05"


def test_day_filters():
    assert parse_day_filter("today", NOW).start == date(2026, 11, 30)
    assert parse_day_filter("tomorrow", NOW).start == date(2026, 12, 1)
    week = parse_day_filter("this week", NOW)
    assert (week.start, week.end) == (date(2026, 11, 30), date(2026, 12, 6))
    assert parse_day_filter("overdue", NOW).kind == "overdue"
    assert parse_day_filter("2026-12-09", NOW).end == date(2026, 12, 9)
    with pytest.raises(DateParseError):
        parse_day_filter("whenever", NOW)
