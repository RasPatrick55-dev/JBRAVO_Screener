"""Offline December 6 feed/session regressions. No orders or database writes."""
from datetime import datetime
import socket
from types import SimpleNamespace

import pytest

from scripts.stock_price_scope import current_day_reference
from scripts.utils.http_alpaca import fetch_bars_http
from utils.env import AlpacaUnauthorizedError
from tests.test_http_alpaca import _make_response
from tests.test_strategy_execution_broker import ENV, PaperBroker, Response, Session
from tests.test_pricing_adapter_prototype import contract, bar

pytestmark = pytest.mark.alpaca_optional
NOW = datetime.fromisoformat('2026-12-07T09:00:10+00:00')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError('External connections forbidden')
    monkeypatch.setattr(socket.socket, 'connect', deny)


@pytest.mark.parametrize('timestamp,feed,valid', [
    ('2026-12-07T09:00:09Z', 'sip', True),
    ('2026-12-07T09:00:09Z', 'iex', True),
    ('2026-12-07T09:00:09.123456789Z', 'sip', True),
    ('2026-12-07T04:00:09.1-05:00', 'iex', True),
    ('2026-12-07T08:59:59Z', 'sip', False),  # fresh overnight print
    ('2026-12-07T08:45:10Z', 'sip', False),  # delayed print
    ('2026-12-07T09:00:12Z', 'sip', False),
    ('2026-12-07T09:00:09', 'sip', False),
    (None, 'sip', False),
    ('2026-12-07T09:00:09Z', 'overnight', False),
    ('2026-12-07T09:00:09Z', 'boats', False),
    ('2026-12-07T09:00:09Z', 'delayed_sip', False),
])
def test_latest_reference_requires_real_time_day_session(timestamp, feed, valid):
    assert current_day_reference(timestamp, feed=feed, observed=NOW) is valid


@pytest.mark.parametrize('observed,stamp,valid', [
    ('2026-12-07T08:59:59Z', '2026-12-07T08:59:59Z', False),
    ('2026-12-07T14:30:01Z', '2026-12-07T14:29:59Z', False),
    ('2026-12-07T21:00:01Z', '2026-12-07T20:59:59Z', False),
    ('2026-12-08T01:00:00Z', '2026-12-08T00:59:59Z', False),
    ('2026-06-08T08:00:10Z', '2026-06-08T08:00:00Z', True),  # DST
    ('2026-12-08T02:00:00Z', '2026-12-08T02:00:00Z', False),  # new NMS hours
])
def test_data_scope_does_not_expand_with_sip_hours(observed, stamp, valid):
    assert current_day_reference(stamp, feed='sip', observed=observed) is valid


def test_completed_minute_bar_age_allows_publication_without_widening_sessions():
    assert current_day_reference('2026-12-07T09:00:00Z', feed='iex',
                                 observed='2026-12-07T09:01:30Z', max_age_seconds=120)
    assert not current_day_reference('2026-12-07T09:00:00Z', feed='iex',
                                     observed='2026-12-07T09:02:01Z', max_age_seconds=120)


@pytest.mark.parametrize('kind', ['trade', 'quote'])
@pytest.mark.parametrize('stamp,feed,usable', [
    ('2026-12-07T09:00:09Z', 'sip', True),
    ('2026-12-07T09:00:09Z', 'iex', True),
    ('2026-12-07T08:59:59Z', 'sip', False),
    (None, 'sip', False),
    ('2026-12-07T09:00:09Z', 'overnight', False),
    ('2026-12-07T09:00:09Z', 'boats', False),
])
def test_legacy_executor_validates_provider_timestamp(monkeypatch, kind, stamp, feed, usable):
    from scripts import execute_trades as execute
    calls = []
    monkeypatch.setattr(execute, 'get_alpaca_creds', lambda: ('inert', 'inert', ENV['APCA_API_BASE_URL'], 'iex'))
    monkeypatch.setattr(execute, '_ny_now', lambda: NOW)
    payload = {kind: dict(t=stamp, p=10, bp=9.99, ap=10)}
    def get(*args, **kwargs):
        calls.append(kwargs['params'].copy())
        return _make_response(200, payload)
    monkeypatch.setattr(execute.requests, 'get', get)
    result = getattr(execute, '_fetch_latest_' + kind + '_from_alpaca')('PTCT', feed=feed)
    assert bool(result) is usable
    assert calls == ([] if feed in {'overnight', 'boats'} else [{'feed': feed}])
    if usable:
        assert result['timestamp'] == stamp and result['feed'] == feed


def test_native_quote_rejects_fresh_overnight_print_at_premarket_open():
    session = Session(Response(dict(quotes={'PTCT': dict(t='2026-12-07T08:59:59Z', bp=10, ap=10.01)})))
    broker = PaperBroker(ENV, session=session, now=lambda: NOW)
    with pytest.raises(ValueError, match='outside_day_session'):
        broker.quotes(['PTCT'], now=NOW)
    assert len(session.calls) == 1 and session.calls[0][0][0] == 'GET'


@pytest.mark.parametrize('mode', ['auto', 'premarket', 'regular'])
@pytest.mark.parametrize('at', [
    '2026-12-07T03:59:59-05:00', '2026-12-06T20:30:00-05:00',
    '2026-12-06T21:00:00-05:00', '2026-12-07T00:00:00-05:00',
])
def test_broker_open_clock_cannot_enable_overnight_execution(monkeypatch, mode, at):
    from scripts import execute_trades as execute
    instant = datetime.fromisoformat(at)
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)
    monkeypatch.setattr(execute, 'datetime', Frozen)
    monkeypatch.setenv('JBRAVO_PREMARKET_START', '0400')
    monkeypatch.setenv('JBRAVO_PREMARKET_END', '0930')
    executor = execute.TradeExecutor(execute.ExecutorConfig(time_window=mode, extended_hours=True),
                                     None, execute.ExecutionMetrics())
    monkeypatch.setattr(executor, '_get_trading_clock', lambda: SimpleNamespace(is_open=True))
    assert executor.evaluate_time_window(log=False)[0] is False


@pytest.mark.parametrize('mode,at', [
    ('auto', '2026-12-07T04:00:00-05:00'),
    ('premarket', '2026-12-07T04:00:00-05:00'),
    ('auto', '2026-12-07T09:30:00-05:00'),
    ('regular', '2026-12-07T09:30:00-05:00'),
])
def test_existing_windows_remain_available(monkeypatch, mode, at):
    from scripts import execute_trades as execute
    instant = datetime.fromisoformat(at)
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)
    monkeypatch.setattr(execute, 'datetime', Frozen)
    monkeypatch.setenv('JBRAVO_PREMARKET_START', '0400')
    monkeypatch.setenv('JBRAVO_PREMARKET_END', '0930')
    executor = execute.TradeExecutor(execute.ExecutorConfig(time_window=mode, extended_hours=True),
                                     None, execute.ExecutionMetrics())
    monkeypatch.setattr(executor, '_get_trading_clock', lambda: SimpleNamespace(is_open=True))
    assert executor.evaluate_time_window(log=False)[0] is True


@pytest.mark.parametrize('stamp,usable', [
    ('2026-12-07T09:00:00Z', True),
    ('2026-12-07T08:59:00Z', False),
    ('2026-12-06T09:00:00Z', False),
    (None, False),
])
@pytest.mark.parametrize('bulk', [True, False])
def test_latest_minute_bar_cannot_supply_an_overnight_reference(monkeypatch, stamp, usable, bulk):
    from scripts import execute_trades as execute
    calls = []
    monkeypatch.setattr(execute, 'get_alpaca_creds', lambda: ('inert', 'inert', ENV['APCA_API_BASE_URL'], 'sip'))
    monkeypatch.setattr(execute, '_ny_now', lambda: NOW)
    item = dict(t=stamp, c=10, v=100)
    def get(*args, **kwargs):
        calls.append(kwargs['params'])
        return _make_response(200, dict(bars={'PTCT': item}) if bulk else dict(bar=item))
    monkeypatch.setattr(execute.requests, 'get', get)
    result = execute._fetch_latest_daily_bars(['PTCT']) if bulk else execute._fetch_latest_close_from_alpaca('PTCT')
    assert bool(result) is usable
    assert calls[0]['feed'] == 'sip' and 'timeframe' not in calls[0]


@pytest.mark.parametrize('name,argument', [
    ('_fetch_latest_close_from_alpaca', 'PTCT'),
    ('_fetch_prevclose_snapshot', 'PTCT'),
    ('_fetch_prev_close_from_alpaca', 'PTCT'),
    ('_fetch_latest_daily_bars', ['PTCT']),
])
@pytest.mark.parametrize('feed', ['overnight', 'boats', 'delayed_sip'])
def test_overnight_configuration_cannot_become_a_legacy_anchor(monkeypatch, name, argument, feed):
    from scripts import execute_trades as execute
    monkeypatch.setattr(execute, 'get_alpaca_creds', lambda: ('inert', 'inert', ENV['APCA_API_BASE_URL'], feed))
    def deny(*args, **kwargs):
        raise AssertionError('Unsupported execution feed must fail before HTTP')
    monkeypatch.setattr(execute.requests, 'get', deny)
    assert not getattr(execute, name)(argument)


def http_responses(monkeypatch, responses):
    calls = []
    def get(*args, **kwargs):
        calls.append(kwargs['params'].copy())
        return responses.pop(0)
    monkeypatch.setattr('scripts.utils.http_alpaca.requests.get', get)
    monkeypatch.setattr('scripts.utils.http_alpaca._rate_limit_guard', lambda *args: None)
    return calls


@pytest.mark.parametrize('start,end,timeframe,status', [
    ('2026-12-07T08:59:00Z', '2026-12-07T09:10:00Z', '1Min', 403),
    ('2026-12-08T00:59:00Z', '2026-12-08T01:00:00Z', '1Min', 403),
    ('2026-12-04', '2026-12-07', '1Day', 403),
    ('2026-12-07T09:00:00', '2026-12-07T10:00:00', '1Min', 403),
    ('2026-12-07T09:00:00Z', '2026-12-07T10:00:00Z', '1Min', 401),
])
def test_sip_failure_does_not_erase_overnight_coverage_or_mask_authentication(monkeypatch, start, end, timeframe, status):
    calls = http_responses(monkeypatch, [_make_response(status)])
    with pytest.raises(AlpacaUnauthorizedError):
        fetch_bars_http(['PTCT'], start, end, feed='sip', timeframe=timeframe)
    assert len(calls) == 1 and calls[0]['feed'] == 'sip'


def test_daytime_fallback_reports_actual_feed_and_uses_iex_cursors(monkeypatch):
    calls = http_responses(monkeypatch, [
        _make_response(403),
        _make_response(200, dict(bars={'PTCT': [bar('2026-12-07T09:00:00Z')]}, next_page_token='iex-next')),
        _make_response(200, dict(bars={}, next_page_token=None)),
    ])
    rows, stats = fetch_bars_http(['PTCT'], '2026-12-07T09:00:00Z', '2026-12-07T10:00:00Z',
                                  feed='sip', timeframe='1Min')
    assert len(rows) == 1
    assert stats['requested_feed'] == 'sip' and stats['feed'] == 'iex' and stats['feed_fallback'] is True
    assert [p['feed'] for p in calls] == ['sip', 'iex', 'iex']
    assert 'page_token' not in calls[1] and calls[2]['page_token'] == 'iex-next'


def test_later_page_forbidden_never_combines_sip_and_iex(monkeypatch):
    calls = http_responses(monkeypatch, [
        _make_response(200, dict(bars={'PTCT': [bar('2026-12-07T09:00:00Z')]}, next_page_token='sip-next')),
        _make_response(403),
    ])
    with pytest.raises(AlpacaUnauthorizedError):
        fetch_bars_http(['PTCT'], '2026-12-07T09:00:00Z', '2026-12-07T10:00:00Z',
                        feed='sip', timeframe='1Min')
    assert [p['feed'] for p in calls] == ['sip', 'sip']


def test_latest_overnight_feed_is_not_remapped_on_historical_endpoint(monkeypatch):
    calls = http_responses(monkeypatch, [])
    with pytest.raises(ValueError, match='historical overnight bars require boats'):
        fetch_bars_http(['PTCT'], '2026-12-07T02:00:00Z', '2026-12-07T03:00:00Z', feed='overnight')
    assert calls == []


def test_pipeline_keeps_prior_friday_reference_and_excludes_sunday_overnight(contract):
    pricing, rules, _ = contract
    args = dict(symbol='PTCT', signal_session='2026-12-04', observed_at='2026-12-07T02:00:00Z',
                feed='iex', adjustment='raw', currency='USD', complete=True)
    reference = rules.after_hours_reference([bar('2026-12-05T00:59:00Z')], **args)
    result = pricing.pipeline_price_reference(reference)
    assert result['reference_at'] == '2026-12-05T00:59:00Z'
    assert result['reference_kind'] == 'AFTER_HOURS_BAR'
    for stamp in ('2026-12-05T01:00:00Z', '2026-12-07T02:00:00Z'):
        with pytest.raises(ValueError, match='outside_session'):
            rules.after_hours_reference([bar(stamp)], **args)
