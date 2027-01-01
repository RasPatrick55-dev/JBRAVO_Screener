"""Direct R004 native reporting regression: synthetic external ports only.

Unlike the shared V2 compatibility fixture, this builds real native V1
selection and actual temporary Primary/control receipts. No real provider,
database, trading operation, or production file write.
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import socket
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import (
    db, pipeline_postflight as health, research_store,
    setup_selection as native, strategy_backtest, strategy_dashboard as dashboard,
    strategy_execution as rules, strategy_metrics, strategy_pipeline as pipeline,
    strategy_pipeline_store, strategy_webull_market_data as market,
    strategy_webull_selection as webull,
)
from scripts.research_dataset import canonical_hash
from scripts.research_strategies import CHALLENGER
from scripts.strategy_library import get_strategy
from tests.test_setup_selection import proposal as ranked_proposal
from tests.test_strategy_pipeline import NOW, archive, calendar, report

pytestmark = pytest.mark.alpaca_optional
ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = datetime(2026, 10, 26, 7, 50, tzinfo=timezone.utc)
READ = PUBLISHED + timedelta(seconds=1)
CAPTURED = '2026-10-24T00:15:00Z'
FIELDS = (
    'primary_candidate_count', 'primary_archive_id', 'primary_scan_run_id',
    'unified_original_count', 'unified_priced_count', 'unified_excluded_count',
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail('Native reporting fixture attempted an external connection')
    monkeypatch.setattr(socket.socket, 'connect', deny)
    monkeypatch.setattr(socket.socket, 'connect_ex', deny)
    monkeypatch.setattr(socket, 'create_connection', deny)


class FixtureDatabase:
    """Committed rows only; independent readback and exact SQL shape."""
    def __init__(self, primary_id):
        self.primary_id = primary_id
        self.rows = {}
        self.connections = []
        self.required = json.loads(
            re.search(r"result @> '([^']+)'::jsonb", research_store.SCHEMA_SQL).group(1)
        )

    def connect(self, *, write=False, env=None):
        database = self

        class Connection:
            def __init__(self):
                self.pending = None
                self.selected = None
                self.closed = False
                self.committed = False
                self.session = None

            def set_session(self, **kwargs):
                assert not write and kwargs == dict(
                    readonly=True, isolation_level='REPEATABLE READ', autocommit=False)
                self.session = kwargs

            def cursor(self):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params=None):
                sql = ' '.join(sql.split())
                if sql.startswith('SET LOCAL '):
                    assert not write and self.session is not None
                    assert sql in ("SET LOCAL statement_timeout='5000ms'",
                                   "SET LOCAL lock_timeout='1000ms'")
                    return
                if sql == ('INSERT INTO jbravo_research.research_runs '
                           '(run_id,specification_sha256,result_sha256,result) VALUES (%s,%s,%s,%s::jsonb)'):
                    assert write and self.pending is None
                    run, spec_sha, result_sha, raw = params
                    record = json.loads(raw)
                    assert all(record.get(k) is v for k, v in database.required.items())
                    assert run == record['run_id'] and run not in database.rows
                    assert spec_sha == native.digest(record['specification'])
                    assert result_sha == native.digest(record)
                    self.pending = (run, (spec_sha, result_sha, record))
                elif sql == ('SELECT specification_sha256,result_sha256,result '
                             'FROM jbravo_research.research_runs WHERE run_id=%s'):
                    assert not write and len(params) == 1
                    self.selected = deepcopy(database.rows.get(params[0]))
                elif sql == 'SELECT run_id FROM public.screener_strategy_batches_app WHERE run_ts_utc=%s':
                    assert not write and self.session is not None
                    assert len(params) == 1 and params[0] == NOW
                    self.selected = (database.primary_id,)
                else:
                    raise AssertionError('unexpected fixture SQL')

            def fetchone(self):
                return deepcopy(self.selected)

            def commit(self):
                assert write and self.pending is not None and not self.committed
                run, row = self.pending
                database.rows[run] = deepcopy(row)
                self.pending = None
                self.committed = True

            def rollback(self):
                self.pending = None

            def close(self):
                self.closed = True

        conn = Connection()
        self.connections.append(conn)
        return conn


def bound_sources(tmp_path):
    """Actual source readback with two exact, explicitly disabled fixture configs."""
    result = {}
    for relative in dict.fromkeys((*health.SOURCE_FILES, *pipeline.EXTRA_SOURCES)):
        source = health._read(ROOT / relative, health.MAX_SOURCE_BYTES)
        if relative in ('config/strategy_companions.json', 'config/chart_pattern_companions.json'):
            config = json.loads(source)
            config['enabled'] = False
            source = pipeline.encoded(config)
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source)
        result[relative] = health._binding(source)
    assert pipeline.enabled(tmp_path) is True
    assert native.required_strategies(tmp_path) == [CHALLENGER]
    return result


def make_primary(tmp_path, count, *, use_webull=False):
    """Existing archive + native report/metrics + candidate-row constructors."""
    cfg, session, value = archive(positive=bool(count))
    if use_webull:
        session = pipeline.session_context(calendar(), NOW, webull_early_close_cutoffs={})
        session['webull_data_environment'] = 'sandbox'
    proposals = []
    if count:
        original = value['handoff']['proposals'][0]
        symbols = [original['symbol']] + [s for s in cfg['symbols'] if s != original['symbol']]
        episode = value['summary']['strategies'][0]['episode_id']
        for i, symbol in enumerate(symbols[:count]):
            item = deepcopy(original)
            item['symbol'] = symbol
            item['signal_id'] = canonical_hash(dict(
                strategy_id=CHALLENGER, version='2', episode_id=episode,
                symbol=symbol, signal_session=session['signal_session']))
            item['setup_ranking'] = ranked_proposal(CHALLENGER, symbol, 10-i)['setup_ranking']
            proposals.append(item)
    value['summary']['top_candidates'] = deepcopy(proposals)
    value['handoff']['proposals'] = deepcopy(proposals)
    archive_row = None
    if use_webull:
        # Same accepted synthetic candle transport shape as test_webull_paper_workflow.
        def fetch(symbols, start, end, tag):
            assert tag in ('ATH', 'RTH')
            stamp = (end - timedelta(minutes=1)).isoformat()
            price = '105' if tag == 'ATH' else '100'
            return [dict(symbol=s, result=[dict(time=stamp, open=price, high=price,
                low=price, close=price, volume='100', trading_session=tag)]) for s in symbols]
        capture = market.capture_after_hours(
            {p['symbol'] for p in proposals}, session['webull_hours'], fetch=fetch,
            now=lambda: datetime(2026, 10, 24, 0, 30, tzinfo=timezone.utc),
            environment='sandbox')
        value['webull_after_hours'] = capture
        session[webull.ARCHIVE_KEY] = dict(id=value['run_id'], sha256=native.digest(value),
                                         capture_sha256=native.digest(capture))
        archive_row = (value['run_id'], (value['configuration_sha256'], native.digest(value), deepcopy(value)))

    batch = pipeline.selection_batch(value, session)
    base = report()
    primary_id = base['run_id']
    definition = get_strategy(CHALLENGER).describe()
    spec = dict(universe=dict(symbols=cfg['symbols'], benchmark=cfg['benchmark']),
                portfolio=cfg['portfolio'], cost_cases=[cfg['cost_case']], folds=[])
    data = SimpleNamespace(
        provenance=dict(feed='iex', currency='USD', execution_prices='raw',
                        feature_prices='split', dataset_sha256=value['summary']['dataset_sha256']),
        raw={p['symbol']: pd.DataFrame(
            {'close': [p['signal_close_raw']], 'volume': [1000]},
            index=[session['signal_session']]) for p in proposals})
    data.raw[cfg['benchmark']] = pd.DataFrame({'close': [100.], 'volume': [1000]},
                                             index=[session['signal_session']])
    # As in test_strategy_backtest's accepted synthetic replay shape, current
    # proposals explicitly have no fills or future outcome; no historical claims.
    current = [dict(signal_id=p['signal_id'], symbol=p['symbol'],
        strategy_id=p['strategy_id'], strategy_version=p['strategy_version'],
        signal_session=p['signal_session'], status='UNFILLED_PROPOSAL',
        bought_quantity=0, sold_quantity=0, fills=[]) for p in proposals]
    replay = dict(as_of=session['signal_session'], top_candidates=proposals,
                  strategy=definition, metrics={}, lifecycle=current, observations=[]) if count else None
    backtest = strategy_backtest.report_from_replay(
        batch, replay, primary_run_id=primary_id, dataset=data, specification=spec)
    backtest['strategy_definition'] = json.loads(json.dumps(definition))
    backtest['result_id'] = strategy_backtest.digest({k:v for k,v in backtest.items() if k != 'result_id'})
    metric = strategy_metrics.build_metrics(batch, backtest, primary_run_id=primary_id)
    primary = dict(base, session=session, batch=dict(batch, backtest=backtest, metrics=metric),
        handoff=value['handoff'], backtest=backtest, metrics=metric,
        candidate_run_ts_utc=NOW.isoformat(), source_bindings=bound_sources(tmp_path))
    primary['stages'].update(backtest=backtest['status'], metrics=metric['status'])
    rows = pipeline.candidate_rows(value, data, NOW)
    assert len(rows) == count
    assert pipeline.assess(primary, now=datetime.fromisoformat(primary['finished_at']), inspection=True)['status'] == 'ok'

    folder = tmp_path / 'reports/pipeline_postflight'
    folder.mkdir(parents=True)
    raw = (json.dumps(primary, sort_keys=True) + '\n').encode()
    (folder / 'latest.json').write_bytes(raw)
    (folder / ('run-' + primary_id + '.json')).write_bytes(raw)
    (folder / 'active-primary.json').write_text(json.dumps(dict(id=primary_id, started_at=primary['started_at'])))
    (folder / 'completed-primary.json').write_text(json.dumps(dict(id=primary_id, report_binding=health._binding(raw))))
    assert dashboard.primary_receipt(tmp_path, now=READ) == (primary, raw)
    return primary, rows, archive_row


def verified_case(tmp_path, monkeypatch, count, priceable, *, use_webull=False):
    primary, rows, archive_row = make_primary(tmp_path, count, use_webull=use_webull)
    database = FixtureDatabase(primary['run_id'])
    if archive_row is not None:
        database.rows[archive_row[0]] = archive_row[1]
    monkeypatch.setattr(research_store, 'connect', database.connect)
    monkeypatch.setattr(db, 'get_db_conn', database.connect)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return PUBLISHED if tz is None else PUBLISHED.astimezone(tz)

    monkeypatch.setattr(native, 'datetime', FixedClock)
    monkeypatch.setattr(webull, 'datetime', FixedClock)

    # ONLY the external market-capture port is substituted. The real native
    # after-hours/regular validators build evidence; native replay revalidates.
    def capture(selected, parent, *, env, missing_kinds):
        result = {}
        for setup in selected['selected_setups']:
            symbol = setup['proposal']['symbol']
            bars = [dict(t='2026-10-23T23:59:00Z', o=6.7, h=6.7, l=6.7, c=6.7, v=100)] if symbol in priceable else []
            reference = rules.after_hours_reference(bars, symbol=symbol,
                signal_session=parent['session']['signal_session'], observed_at=CAPTURED,
                feed='iex', adjustment='raw', currency='USD', complete=True)
            if symbol not in priceable:
                reference['regular'] = native._regular_reference(
                    [], symbol, parent['session']['signal_session'], CAPTURED,
                    reference, 'EXPLICIT_EMPTY', 'EXPLICIT_EMPTY')
                missing_kinds[symbol] = 'EXPLICIT_EMPTY'
            result[symbol] = reference
        return result

    if use_webull:
        monkeypatch.setattr(native, 'capture_limit_references',
                            lambda *a, **k: pytest.fail('Webull route called native IEX capture'))
    else:
        monkeypatch.setattr(native, 'capture_limit_references', capture)
    status = webull.publish(primary, env={}, base_dir=tmp_path)
    assert status['status'] == 'COMPLETED_UNIFIED_SETUP_SELECTION', status
    assert status['result_sha256'] == native.digest(database.rows[status['run_id']][2])
    assert len([c for c in database.connections if c.committed]) == 1
    assert all(c.closed for c in database.connections)

    # Same synthetic database retrieval seams as existing test_shared_web_api;
    # no monkeypatch of primary_receipt, display_selection, read_selection,
    # check_report, prepare_handoff, pricing_reporting, or snapshot.
    batch = (datetime.fromisoformat(primary['session']['signal_session']).date(),
             NOW, count, primary['batch'])
    monkeypatch.setattr(pipeline, 'latest_batch', lambda cursor: deepcopy(batch))
    def frame(connection, day, *, exact_run_ts):
        assert day == batch[0] and exact_run_ts == NOW
        return pd.DataFrame(deepcopy(rows)), NOW
    monkeypatch.setattr(strategy_pipeline_store, 'candidate_frame', frame)
    return SimpleNamespace(primary=primary, rows=rows, database=database,
                           status=status, base_dir=tmp_path)


def payload(case, kind='candidates', args=None):
    result = dashboard.api_payload(kind, args or {}, base_dir=case.base_dir, now=READ)
    assert all(c.closed for c in case.database.connections)
    return result


def assert_no_authority(result):
    assert result['order_submission_authorized'] is False
    assert result['research_qualified'] is False
    assert result['operating_acceptance'] is False
    assert result['completion_scope'] == 'STRATEGY_COMPUTATION_ONLY'


@pytest.mark.parametrize('count,priceable,outcome,expected', [
    (0, (), 'NO_SIGNALS', (0, 0, 0)),
    (2, (), 'NO_PRICEABLE_SELECTION', (2, 0, 2)),
    (2, ('SRRK',), 'PARTIALLY_PRICED', (2, 1, 1)),
    (2, ('SRRK', 'ALK'), 'ALL_PRICED', (2, 2, 0)),
])
def test_native_r004_four_pricing_outcomes(tmp_path, monkeypatch, count, priceable, outcome, expected):
    case = verified_case(tmp_path, monkeypatch, count, priceable)
    result = payload(case)
    assert result['ok'] is True, result
    assert result['computation_complete'] is True
    assert result['pricing_outcome'] == outcome
    assert result['pricing_evidence_state'] == 'VERIFIED_SOURCE_BOUND'
    assert (result['unified_original_count'], result['unified_priced_count'],
            result['unified_excluded_count']) == expected
    assert result['primary_candidate_count'] == count
    assert result['primary_archive_id'] == case.primary['batch']['archive_id']
    assert result['primary_scan_run_id'] == case.primary['batch']['scan_run_id']
    assert result['rows_final'] == expected[1]
    assert_no_authority(result)
    if not expected[1]:
        assert result['entry_ready'] is False
        assert 'unified_selection_no_buy_signals' in result['entry_block_reasons']
    else:
        assert result['entry_ready'] is True
        assert result['broker_preflight_required'] is True


def test_native_r004_filtered_rows_do_not_change_total(tmp_path, monkeypatch):
    case = verified_case(tmp_path, monkeypatch, 2, ('SRRK', 'ALK'))
    for kind in ('candidates', 'metrics', 'backtest'):
        result = payload(case, kind, {'limit': 1})
        assert result['ok'] is True and result['rows_final'] == 1
        assert result['pricing_outcome'] == 'ALL_PRICED'
        assert (result['unified_original_count'], result['unified_priced_count'],
                result['unified_excluded_count']) == (2, 2, 0)
        assert_no_authority(result)


@pytest.mark.parametrize('kind', ['candidates', 'metrics', 'backtest'])
def test_native_r004_generation_mismatch_clears_bound_counts(tmp_path, monkeypatch, kind):
    case = verified_case(tmp_path, monkeypatch, 2, ('SRRK', 'ALK'))
    result = payload(case, kind, {'run_ts_utc': (NOW-timedelta(hours=1)).isoformat()})
    assert result['ok'] is False and result['rows'] == [] and result['rows_final'] == 0
    assert result['pricing_outcome'] == 'UNKNOWN'
    assert result['pricing_evidence_state'] == 'GENERATION_MISMATCH'
    assert all(result[k] is None for k in FIELDS)
    assert result['entry_ready'] is False and result['computation_complete'] is False
    assert_no_authority(result)


def test_native_r004_real_webull_receipt_is_not_iex_pricing(tmp_path, monkeypatch):
    case = verified_case(tmp_path, monkeypatch, 2, (), use_webull=True)
    result = payload(case)
    assert result['ok'] is True and result['computation_complete'] is True
    assert result['setup_selection']['policy'] == webull.POLICY
    assert result['rows_final'] == 2
    assert result['pricing_outcome'] == 'UNKNOWN'
    assert result['pricing_evidence_state'] == 'UNKNOWN_OR_MISMATCH'
    assert all(result[k] is None for k in FIELDS)
    assert_no_authority(result)


def test_native_r004_actual_control_mismatch_fails_closed(tmp_path, monkeypatch):
    case = verified_case(tmp_path, monkeypatch, 2, ('SRRK', 'ALK'))
    control = tmp_path / 'reports/strategy_companions/unified_setups/latest.json'
    value = json.loads(control.read_bytes())
    value['result_sha256'] = '0' * 64
    control.write_text(json.dumps(value))
    result = payload(case)
    assert result['ok'] is False and not result['rows'] and result['entry_ready'] is False
    assert result['pricing_outcome'] == 'UNKNOWN'
    assert result['pricing_evidence_state'] == 'UNAVAILABLE'
    assert all(result[k] is None for k in FIELDS)
    assert result['computation_complete'] is False
    assert_no_authority(result)
