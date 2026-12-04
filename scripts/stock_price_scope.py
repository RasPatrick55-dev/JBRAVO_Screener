"""Pure day-session data checks; never authorize trading or infer entitlements."""
from datetime import datetime, time, timezone
import re
from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')
EXECUTION_FEEDS = frozenset({'iex', 'sip'})


def aware_stamp(value):
    if isinstance(value, str):
        # Alpaca emits nanosecond RFC3339 stamps. Normalize fractional precision
        # for hosted Python 3.10 while callers retain the original provider text.
        value = re.sub(r'\.(\d{1,9})(?=(?:Z|[+-]\d{2}:\d{2})$)',
                       lambda match: '.' + match[1].ljust(6, '0')[:6], value)
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('stock_price_timestamp_requires_offset')
    return value.astimezone(timezone.utc)


def day_block(value):
    local = aware_stamp(value).astimezone(NY)
    clock = local.time()
    block = ('premarket' if time(4) <= clock < time(9, 30) else
             'regular' if time(9, 30) <= clock < time(16) else
             'after_hours' if time(16) <= clock < time(20) else None)
    return local.date(), block


def current_day_reference(timestamp, *, feed, observed, max_age_seconds=60):
    """Exclude indicative/delayed/overnight feeds and cross-session last prints.

    A recent SIP overnight print is still outside JBravo's daytime reference
    scope. Calendar and order-window authorization remain with existing callers.
    """
    try:
        if feed not in EXECUTION_FEEDS:
            return False
        stamp, receipt = aware_stamp(timestamp), aware_stamp(observed)
        block = day_block(receipt)
        return (block[1] is not None and day_block(stamp) == block and
                -1 <= (receipt - stamp).total_seconds() <= max_age_seconds)
    except (ValueError, TypeError, OverflowError):
        return False


def iex_fallback_window(start, end, timeframe):
    """Only one explicit daytime minute-bar interval can degrade to IEX.

    Daily/multi-day/overnight aggregates cannot retain SIP coverage on IEX.
    Missing offsets cannot establish a session and fail closed.
    """
    try:
        first, last = aware_stamp(start).astimezone(NY), aware_stamp(end).astimezone(NY)
        return (timeframe == '1Min' and first <= last and first.date() == last.date()
                and time(4) <= first.time() <= last.time() < time(20))
    except (ValueError, TypeError, OverflowError):
        return False
