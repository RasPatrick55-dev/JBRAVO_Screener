"""Run-bound pipeline health recording and an inert, filesystem-only checker.

The producer is called by the primary pipeline. The checker never imports the
pipeline, loads authentication, queries a database or dispatches work.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import uuid

from scripts import signal_handoff

ROOT = Path(__file__).resolve().parents[1]
PROVISIONAL_ENV = 'JBR_PRIMARY_PROVISIONAL_CONTEXT'


def validate_provisional_context(value, *, now=None):
    """A short-lived manual invocation label, never a data/entry permit."""
    fields = {'mode', 'id', 'started_at', 'expires_at', 'signal_session',
              'qualified_daily', 'entry_ready'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('invalid_provisional_context')
    if (value['mode'] != 'MANUAL_PROVISIONAL_PIPELINE_V1'
            or not isinstance(value['id'], str) or not re.fullmatch('[0-9a-f]{32}', value['id'])
            or value['qualified_daily'] is not False or value['entry_ready'] is not False):
        raise ValueError('invalid_provisional_context')
    started, expires = _utc(value['started_at']), _utc(value['expires_at'])
    if not started < expires <= started + timedelta(minutes=22):
        raise ValueError('invalid_provisional_window')
    if now is not None and not started <= now < expires:
        raise ValueError('provisional_context_expired_or_future')
    day = value['signal_session']
    if day is not None and (type(day) is not str or date.fromisoformat(day).isoformat() != day):
        raise ValueError('invalid_provisional_session')
    return dict(value)


def provisional_context():
    raw = os.environ.get(PROVISIONAL_ENV)
    if raw is None:
        return None
    if len(raw.encode()) > 2048:
        raise ValueError('invalid_provisional_context')
    return validate_provisional_context(json.loads(raw), now=datetime.now(timezone.utc))


def label_provisional_result(payload):
    context = provisional_context()
    if context is None:
        return payload
    return dict(payload, provisional_context=context, qualified_daily=False,
                entry_ready=False, run_type='PROVISIONAL functional test: not qualified daily')


def metadata_context_matches(metadata):
    return (metadata or {}).get('provisional_context') == provisional_context()


def provisional_artifact_type(artifact_type, *, writing=False):
    """Run-private artifacts use the existing TEXT key, without new schema/grants.

    Read-only model/monitor history remains an explicit baseline input. The six
    artifacts produced by the fixed primary chain can only read this run's key.
    """
    context = provisional_context()
    if context is None:
        return artifact_type
    outputs = {'daily_bars', 'labels', 'features', 'predictions',
               'predictions_scoped', 'ranker_eval'}
    if writing or artifact_type in outputs:
        return 'provisional:' + context['id'] + ':' + artifact_type
    return artifact_type


def provisional_output_directory(directory):
    """Never replace an ordinary ML file/sidecar during a provisional run."""
    context = provisional_context()
    directory = Path(directory)
    if context is None:
        return directory
    return directory / 'manual_provisional' / context['id']


def mark_provisional_source(value, context):
    prefix = 'PROVISIONAL:' + context['id'] + ':'
    original = '' if value is None else str(value)
    if original.startswith('PROVISIONAL:'):
        if not original.startswith(prefix):
            raise ValueError('provisional_source_from_another_run')
        return original
    result = prefix + original
    if len(result) > 2048:
        raise ValueError('provisional_source_too_long')
    return result


REQUIRED_STEPS = ('screener', 'backtest', 'metrics', 'labels', 'ranker_eval')
SOURCE_FILES = ('scripts/run_pipeline.py', 'scripts/pipeline_postflight.py',
                'scripts/primary_pipeline.py', 'scripts/primary_paper_pipeline.py',
                'scripts/ops/run_primary_pipeline.sh',
                'scripts/ops/run_canary_smoke.sh', 'scripts/utils/ml_health_guard.py',
                'scripts/signal_handoff.py', 'scripts/db_queries.py',
                'scripts/utils/calendar.py', 'scripts/screener.py')
SOURCE_FILES += ('scripts/label_generator.py', 'scripts/feature_generator.py',
                 'scripts/ranker_predict.py', 'scripts/ranker_eval.py',
                 'scripts/production_score_capture.py', 'scripts/production_evidence.py',
                 'scripts/ranker_monitor.py', 'scripts/ranker_strategy_eval.py')
SOURCE_FILES += ('scripts/executor_health.py', 'scripts/metrics.py', 'scripts/db.py',
                 'scripts/gross_paper_accounting.py', 'scripts/trade_disposition.py',
                 'scripts/trade_allocation.py', 'scripts/trade_performance.py',
                 'dashboards/data_io.py', 'dashboards/dashboard_app.py')
SOURCE_FILES += ('dashboards/operational_status.py',)
SOURCE_FILES += ('scripts/pythonanywhere_primary_pipeline.py',
                 'scripts/ops/run_pythonanywhere_primary_pipeline.sh',
                 'scripts/candidate007_worker_fence.py')
MAX_REPORT_BYTES = 64 * 1024
MAX_SOURCE_BYTES = 1024 * 1024
ML_PROVENANCE_FIELDS = ('monitor_run_date', 'monitor_run_date_source', 'monitor_artifact_run_date',
                        'monitor_generated_at', 'monitor_generation_age_seconds',
                        'monitor_input_coverage', 'monitor_input_age_days', 'monitor_input_source',
                        'monitor_refresh_due', 'monitor_refresh_headroom_days',
                        'monitor_input_valid_through', 'monitor_generation_valid_until',
                        'monitor_observed_at', 'monitor_input_reference_date', 'max_age_days', 'source', 'mode',
                        'monitor_provenance_required', 'monitor_provenance_reasons',
                        'monitor_contract_version', 'model_comparison_scope', 'production_drift_established')
PIPELINE_ONLY = 'pipeline_only_no_new_entries'
RESEARCH_PENDING_REASONS = frozenset(('action_investigate', 'stale_monitor',
                                    'stale_monitor_input_dataset_end', 'stale_monitor_input_recent_end'))


def _save_control(base_dir, name, record):
    directory = Path(base_dir) / 'reports' / 'pipeline_postflight'
    _ordinary(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(record, sort_keys=True, allow_nan=False) + '\n').encode()
    path = directory / name
    _ordinary(path)
    temporary = directory / (uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(data)
    if _read(temporary, MAX_REPORT_BYTES) != data:
        raise OSError('control_readback_failed')
    os.replace(temporary, path)
    if _read(path, MAX_REPORT_BYTES) != data:
        raise OSError('control_readback_failed')


def begin_primary(base_dir, started):
    invocation = {'id': uuid.uuid4().hex, 'started_at': started.isoformat()}
    # Invalidate prior completion BEFORE dispatch. Failed or interrupted work
    # cannot borrow an earlier green report from the same signal session.
    _save_control(base_dir, 'active-primary.json', invocation)
    return invocation


def complete_primary(base_dir, invocation, result):
    if result['status'] != 'ok' or not result.get('session') or result.get('provisional'):
        raise ValueError('postflight_not_eligible')
    _save_control(base_dir, 'completed-primary.json',
                  {'id': invocation['id'], 'report_binding': result['report_binding']})


PRIMARY_FAILURE_CODES = frozenset((
    'strategy_scan_not_archived_for_session', 'strategy_scan_source_changed',
    'exceptional_signal_session_requires_review', 'unverified_webull_early_close',
    'webull_calendar_close_mismatch', 'unsupported_webull_regular_open',
    'webull_capture_archive_missing',
    'strategy_archive_scope_mismatch', 'incomplete_strategy_scan',
    'strategy_postflight_unified_selection_unavailable',
    'strategy_primary_invocation_mismatch', 'strategy_primary_source_changed_during_run',
))


# The selector reports fixed labels in a rolling companion. Copy only a
# matching pair into the existing exclusive failure history before it rolls.
_REFERENCE_DETAILS = {
    'PAPER_CONTEXT': {'PAPER_DECLARATION_OR_ENDPOINT', 'CREDENTIALS_UNAVAILABLE', 'FEED_REFUSED'},
    'REFERENCE_CAPTURE': {'HTTP_FAILURE', 'TRANSPORT_FAILURE', 'SYMBOL_SCOPE',
                          'REFERENCE_NOT_YET_AVAILABLE', 'DETAIL_WITHHELD'},
    'REFERENCE_RESPONSE': {'INVALID_JSON', 'RESPONSE_OVERSIZE', 'RESPONSE_SHAPE',
                           'INCOMPLETE_RESPONSE', 'BAR_POPULATION', 'BAR_TIME_OR_ORDER',
                           'INVALID_BAR', 'INVALID_NUMBER', 'AMBIGUOUS_TIMESTAMP', 'INVALID_TIMESTAMP'},
    'LIMIT_TICKET': {'REFERENCE_POPULATION', 'ENTRY_WINDOW_CLOSED', 'PROPOSAL_SESSION',
                     'REFERENCE_UNAVAILABLE', 'SELECTED_REFERENCE_MISSING', 'NONPOSITIVE_LIMIT',
                     'DETAIL_WITHHELD'},
    'RECORD_ASSEMBLY': {'DETAIL_WITHHELD'},
    'SOURCE_READBACK': {'SOURCE_PIN_MISMATCH', 'SOURCE_READ_FAILED', 'SOURCE_REFUSED', 'DETAIL_WITHHELD'},
}


def _reference_failure(directory, run_id):
    """Optional diagnostic only. A missing or unrelated companion cannot explain this run."""
    path = directory.parent / 'strategy_companions/unified_setups/latest.json'
    try:
        def parse(raw):
            return json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_invalid_constant)

        def canonical_sha(value):
            raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            return hashlib.sha256(raw).hexdigest()

        raw = _read(path, MAX_REPORT_BYTES)
        result = parse(raw)
        step, detail = result['failure_step'], result['failure_detail']
        if (result['status'] != 'UNIFIED_SETUP_SELECTION_UNAVAILABLE' or
                result['phase'] != 'UNIFIED_LIMIT_REFERENCE_CAPTURE' or
                result['primary_run_id'] != run_id or detail not in _REFERENCE_DETAILS.get(step, ())):
            return None
        parent = parse(_read(directory / ('run-' + run_id + '.json'), MAX_REPORT_BYTES))
        pins = parent['source_bindings']
        for name in ('setup_selection', 'strategy_runtime_diagnostics',
                     'strategy_execution_broker', 'strategy_execution'):
            pin = pins['scripts/' + name + '.py']
            if not re.fullmatch('[0-9a-f]{64}', pin['sha256']) or type(pin['bytes']) is not int or pin['bytes'] <= 0:
                return None
        if (parent['run_id'] != run_id or parent['invocation_id'] != run_id or
                parent['status'] != 'PRIMARY_STAGES_COMPLETE_PENDING_UNIFIED_SELECTION' or
                parent['entry_ready'] is not False or parent['order_submission_authorized'] is not False or
                canonical_sha(parent) != result['parent_report_sha256'] or
                _read(path, MAX_REPORT_BYTES) != raw):
            return None
        return dict(phase=result['phase'], failure_step=step, failure_detail=detail,
                    parent_report_sha256=result['parent_report_sha256'],
                    expected_sources_sha256=canonical_sha(pins),
                    companion_sha256=hashlib.sha256(raw).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        # Never lose the original failure or serialize an exception from this optional read.
        return None


def fail_primary(base_dir, invocation, *, phase, reason, error=None, pipeline_rc=None):
    """Retain a terminal failure without rewriting hash-bound stage reports.

    Exception messages, arguments and traceback locals are never retained. Only
    explicitly reviewed validation codes can supplement the fixed caller reason.
    """
    if (not isinstance(invocation, dict) or
            re.fullmatch('[0-9a-f]{32}', invocation.get('id', '')) is None or
            phase not in {'PIPELINE', 'POSTFLIGHT', 'COMPLETION'} or
            reason not in {'pipeline_unsuccessful', 'pipeline_exception', 'postflight_failed',
                           'postflight_exception', 'postflight_completion_record_failed'}):
        raise ValueError('invalid_primary_failure')
    _utc(invocation['started_at'])
    directory = Path(base_dir) / 'reports/pipeline_postflight'
    active = json.loads(_read(directory/'active-primary.json', 4096))
    if active != invocation:
        raise ValueError('primary_failure_invocation_mismatch')
    known_types = (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError)
    error_type = next((kind.__name__ for kind in known_types if isinstance(error, kind)),
                      'Exception' if error is not None else None)
    code = (str(error) if type(error) is ValueError and str(error) in PRIMARY_FAILURE_CODES
            else None)
    record = dict(schema='jbravo.primary-failure.v1', status='failed',
        run_id=invocation['id'], started_at=invocation['started_at'],
        finished_at=datetime.now(timezone.utc).isoformat(), phase=phase, reason=reason,
        error_type=error_type, code=code,
        pipeline_rc=pipeline_rc if type(pipeline_rc) is int and -255 <= pipeline_rc <= 255 else None,
        entry_ready=False, operating_acceptance=False, research_qualified=False)
    if phase == 'PIPELINE' and reason == 'pipeline_unsuccessful' and record['pipeline_rc'] == 1:
        reference = _reference_failure(directory, invocation['id'])
        if reference is not None:
            record['reference_failure'] = reference
    name = 'failure-'+invocation['id']+'.json'
    # Exclusive history survives a lost response and refuses a second attempt.
    _ordinary(directory/name)
    raw = (json.dumps(record, sort_keys=True, allow_nan=False)+'\n').encode()
    with (directory/name).open('xb') as handle:
        handle.write(raw)
    if _read(directory/name, MAX_REPORT_BYTES) != raw:
        raise OSError('primary_failure_readback_failed')
    _save_control(base_dir, 'failed-primary.json',
                  dict(id=invocation['id'], report_binding=_binding(raw)))
    return record


def current_primary_failure(base_dir):
    """Return only the active invocation's fully bound failure; old ones remain history."""
    directory = Path(base_dir) / 'reports/pipeline_postflight'
    try:
        raw = _read(directory/'failed-primary.json', 4096)
    except FileNotFoundError:
        return None
    pointer = json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_invalid_constant)
    active = json.loads(_read(directory/'active-primary.json', 4096))
    if pointer['id'] != active['id']:
        return None
    if re.fullmatch('[0-9a-f]{32}', pointer['id']) is None:
        raise ValueError('invalid_primary_failure')
    raw = _read(directory/('failure-'+pointer['id']+'.json'), MAX_REPORT_BYTES)
    record = json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_invalid_constant)
    if (pointer != dict(id=active['id'], report_binding=_binding(raw)) or
            record.get('schema') != 'jbravo.primary-failure.v1' or record.get('status') != 'failed' or
            record.get('run_id') != active['id'] or record.get('started_at') != active['started_at']):
        raise ValueError('primary_failure_binding_mismatch')
    return record


def _utc(value):
    if not isinstance(value, str):
        raise ValueError('invalid_timestamp')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('ambiguous_timestamp')
    return parsed.astimezone(timezone.utc)


def _ordinary(path):
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError('symlink_path')
        try:
            attributes = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(attributes.st_mode) or getattr(attributes, 'st_file_attributes', 0) & 0x400:
            raise ValueError('redirected_path')


def _read(path, limit):
    _ordinary(path)
    with path.open('rb') as handle:
        data = handle.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError('empty_or_oversize_input')
    return data


def _binding(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate_json_key')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError('nonfinite_json')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def assess(record, *, now, expected_day, max_age_seconds=7200, not_before=None, require_session=False,
           allow_provisional=False):
    """Assess declared outcomes; success is not trading or research acceptance."""
    failures, warnings, research_reasons = [], [], []
    policy = record.get('readiness_policy', 'coupled') if isinstance(record, dict) else None
    if policy not in ('coupled', PIPELINE_ONLY):
        raise ValueError('invalid_readiness_policy')
    if not isinstance(record, dict) or type(record.get('schema_version')) is not int or record['schema_version'] != 1:
        raise ValueError('unsupported_schema')
    run_id = record.get('run_id')
    if not isinstance(run_id, str) or not re.fullmatch('[0-9a-f]{32}', run_id):
        raise ValueError('invalid_run_id')
    started, finished = _utc(record.get('started_at')), _utc(record.get('finished_at'))
    provisional = record.get('provisional_context')
    if provisional is not None:
        validate_provisional_context(provisional, now=finished)
        if record.get('invocation_id') != provisional['id'] or record.get('session') is not None:
            raise ValueError('provisional_invocation_mismatch')
        if (provisional['signal_session'] is None
                or not _utc(provisional['started_at']) <= started <= finished
                or date.fromisoformat(provisional['signal_session']) > _utc(provisional['started_at']).date()):
            raise ValueError('provisional_run_window_or_session_mismatch')
        if not allow_provisional:
            failures.append('provisional_session_not_qualified')
    elif allow_provisional:
        raise ValueError('provisional_context_missing')
    session = record.get('session')
    if require_session and session is None:
        failures.append('session_handoff_missing')
    if session is not None:
        signal_handoff.validate_session(session, started=started, finished=finished, now=now)
        snapshot = record.get('frozen_candidates')
        # A failed session run deliberately has no frozen entry candidates.
        # Record that absence as a failure; never fabricate a snapshot or let
        # success, unknown return codes, or malformed supplied snapshots pass.
        omitted_on_failure = ('frozen_candidates' in record and snapshot is None
                              and type(record.get('pipeline_rc')) is int
                              and record['pipeline_rc'] != 0)
        if omitted_on_failure:
            failures.append('frozen_candidates_missing_failed_run')
        else:
            if (not isinstance(snapshot, dict) or type(snapshot.get('count')) is not int or snapshot['count'] <= 0
                    or snapshot.get('binding_version') != 1 or snapshot.get('query_contract') != 'candidate_ranker_join_v1'
                    or snapshot.get('count') != record.get('coverage', {}).get('total')
                    or not isinstance(snapshot.get('references'), list)
                    or len(snapshot['references']) != snapshot['count']
                    or not isinstance(snapshot.get('value_binding'), dict)):
                raise ValueError('invalid_frozen_candidates')
            value_binding = snapshot['value_binding']
            if (type(value_binding.get('bytes')) is not int or not 0 < value_binding['bytes'] <= 4 * 1024 * 1024
                    or not isinstance(value_binding.get('sha256'), str)
                    or not re.fullmatch('[0-9a-f]{64}', value_binding['sha256'])):
                raise ValueError('invalid_frozen_candidate_binding')
            references = snapshot['references']
            if len({r['symbol'] for r in references}) != len(references):
                raise ValueError('duplicate_frozen_reference')
            for item in references:
                signal_handoff.reference(snapshot, item['symbol'])
                if (item['field'] != 'close' or signal_handoff.utc(item['bar_timestamp']) !=
                        signal_handoff._at(date.fromisoformat(session['signal_session']), '00:00')):
                    raise ValueError('frozen_reference_session_mismatch')
    if started > finished or finished > now or (session is None and (now - started).total_seconds() > max_age_seconds):
        failures.append('invalid_or_stale_run_window')
    if provisional is not None:
        # The invocation may legitimately cross UTC midnight in one signal session.
        if not _utc(provisional['started_at']).date() <= expected_day <= finished.date():
            failures.append('wrong_run_day')
    elif session is None and (started.date() != expected_day or finished.date() != expected_day):
        failures.append('wrong_run_day')
    if not_before is not None and started < not_before:
        failures.append('report_predates_invocation')
    if type(record.get('pipeline_rc')) is not int or record['pipeline_rc'] != 0:
        failures.append('pipeline_failed_or_unknown')
    if record.get('degraded') is not False:
        warnings.append('pipeline_degraded_or_unknown')
    steps, stages = record.get('steps'), record.get('stages')
    if not isinstance(steps, list) or any(not isinstance(s, str) for s in steps) or len(set(steps)) != len(steps):
        raise ValueError('invalid_steps')
    if not isinstance(stages, dict):
        raise ValueError('invalid_stages')
    for step in REQUIRED_STEPS:
        outcome = stages.get(step)
        if step not in steps or not isinstance(outcome, dict):
            failures.append('missing_stage_' + step)
        elif type(outcome.get('rc')) is not int or outcome['rc'] != 0:
            failures.append('failed_stage_' + step)
        elif not _number(outcome.get('seconds')) or outcome['seconds'] <= 0:
            failures.append('skipped_or_unmeasured_stage_' + step)
    for step, outcome in stages.items():
        if not isinstance(outcome, dict) or type(outcome.get('rc')) is not int or outcome['rc'] != 0:
            failures.append('auxiliary_stage_failed_or_unknown')
    if type(record.get('labels_rows')) is not int or record['labels_rows'] <= 0:
        failures.append('labels_empty_or_unknown')
    predictions = record.get('predictions')
    if not isinstance(predictions, dict):
        failures.append('predictions_missing')
    else:
        if predictions.get('stale') is not False or predictions.get('compatible') is not True:
            failures.append('predictions_stale_incompatible_or_unknown')
        predict_rc = predictions.get('predict_rc')
        # None means compatible existing predictions were reused, not a failed call.
        if predict_rc is not None and (type(predict_rc) is not int or predict_rc != 0):
            failures.append('prediction_refresh_failed')
        try:
            snapshot_day = date.fromisoformat(predictions.get('snapshot_date'))
            if snapshot_day > started.date():
                failures.append('future_prediction_snapshot')
            if provisional is not None and snapshot_day.isoformat() != provisional['signal_session']:
                failures.append('provisional_prediction_session_mismatch')
        except (TypeError, ValueError):
            failures.append('prediction_snapshot_unknown')
    controls = record.get('controls')
    if not isinstance(controls, dict) or any(controls.get(k) is not True for k in
            ('strict_predictions_meta', 'strict_auto_refresh_predictions', 'auto_refresh_features',
             'auto_refresh_predictions', 'use_champion', 'ml_health_guard', 'refresh_predictions_for_candidates')):
        failures.append('required_ml_controls_missing')
    health = record.get('ml_health')
    # Only explicitly identified research-fold diagnostics may become advisory.
    # Their original verdict/provenance stays intact. Missing/malformed health,
    # production-derived alerts, unknown reasons and stale predictions still block.
    health_reasons = health.get('reasons') if isinstance(health, dict) else None
    research_pending = (policy == PIPELINE_ONLY and isinstance(health, dict)
        and type(health.get('monitor_contract_version')) is int and health['monitor_contract_version'] == 2
        and health.get('model_comparison_scope') == 'cross_model_diagnostic'
        and health.get('production_drift_established') is False and health.get('decision') == 'warn'
        and isinstance(health_reasons, list) and bool(health_reasons)
        and all(isinstance(reason, str) and reason in RESEARCH_PENDING_REASONS for reason in health_reasons)
        and 'action_investigate' in health_reasons)
    if not isinstance(health, dict) or health.get('decision') not in ('allow', 'warn', 'block'):
        warnings.append('ml_health_unknown')
    elif research_pending:
        research_reasons.extend(health_reasons)
    elif health['decision'] != 'allow':
        warnings.append('ml_health_' + health['decision'])
    if isinstance(health, dict):
        reasons = health.get('reasons')
        if not isinstance(reasons, list) or any(not isinstance(r, str) or not re.fullmatch('[a-z0-9_:-]{1,80}', r) for r in reasons):
            warnings.append('ml_health_reasons_unknown')
        elif reasons and not research_pending:
            warnings.extend('ml_health_reason_' + r for r in reasons)
    coverage = record.get('coverage')
    if not isinstance(coverage, dict):
        failures.append('coverage_missing')
    else:
        total, scored, pct = coverage.get('total'), coverage.get('non_null'), coverage.get('pct')
        if type(total) is not int or type(scored) is not int or total < 0 or not 0 <= scored <= total or not _number(pct):
            failures.append('coverage_invalid')
        elif not math.isclose(pct, 100.0 * scored / total if total else 0.0, abs_tol=1e-7):
            failures.append('coverage_inconsistent')
        elif total == 0:
            warnings.append('zero_candidates_no_coverage')
        elif scored != total:
            warnings.append('incomplete_candidate_scores')
        if type(total) is int and total > 0:
            try:
                candidate_time = _utc(coverage.get('run_ts_utc'))
                if not started <= candidate_time <= finished:
                    failures.append('coverage_not_from_this_run')
            except (ValueError, TypeError):
                failures.append('coverage_run_unknown')
    if record.get('paper_gross_required') is not None:
        try:
            if record['paper_gross_required'] is not True or policy != PIPELINE_ONLY:
                raise ValueError('paper_gross_scope_invalid')
            _validate_paper_gross_evidence(record.get('paper_gross_evidence'), started, finished,
                sources=record.get('source_bindings', {}),
                expected_provisional=provisional if allow_provisional else None)
        except (ValueError, TypeError, KeyError):
            failures.append('paper_gross_performance_unproved')
    status = 'failed' if failures else 'degraded' if warnings else 'ok'
    return {'run_id': run_id, 'status': status, 'provisional': provisional is not None,
            'functional_pass': status == 'ok', 'qualified_daily': status == 'ok' and provisional is None,
            'failures': sorted(set(failures)), 'qualifications': sorted(set(warnings)),
            'readiness_policy': policy, 'pipeline_ready': status == 'ok' and provisional is None,
            'entry_ready': False if policy == PIPELINE_ONLY or provisional is not None else status == 'ok',
            'research_status': 'pending' if research_reasons else 'unqualified',
            'research_reasons': sorted(set(research_reasons)),
            'research_qualified': False, 'operating_acceptance': False}


def publish_health(base_dir, *, started_at, finished_at, pipeline_rc, steps, step_rcs,
                   stage_times, degraded, labels_rows, freshness, coverage, ml_health, controls,
                   session=None, frozen_candidates=None, invocation_id=None, readiness_policy='coupled',
                   paper_gross_required=False, paper_gross_evidence=None):
    """The pipeline writes selected facts from this invocation, not shared-log greps."""
    base_dir = Path(base_dir)
    freshness = freshness if isinstance(freshness, dict) else {}
    compatible = freshness.get('pred_compatible')
    if isinstance(compatible, str) and compatible.lower() in ('true', 'false'):
        compatible = compatible.lower() == 'true'
    health = ml_health if isinstance(ml_health, dict) else {}
    reasons = health.get('reasons')
    if isinstance(reasons, list):
        reasons = [r if isinstance(r, str) and re.fullmatch('[a-z0-9_:-]{1,80}', r)
                   else 'unknown_ml_health_reason' for r in reasons]
    record = {
        'schema_version': 1, 'run_id': uuid.uuid4().hex,
        'readiness_policy': readiness_policy,
        'started_at': started_at.isoformat(), 'finished_at': finished_at.isoformat(),
        'pipeline_rc': pipeline_rc, 'degraded': degraded, 'steps': list(steps),
        'stages': {name: {'rc': value, 'seconds': stage_times.get(name)} for name, value in step_rcs.items()},
        'labels_rows': labels_rows,
        'predictions': { 'stale': freshness.get('stale'), 'compatible': compatible,
                         'predict_rc': freshness.get('predict_rc'), 'snapshot_date': freshness.get('snapshot_date')},
        'coverage': {key: (coverage or {}).get(key) for key in ('total', 'non_null', 'pct', 'run_ts_utc')},
        'ml_health': {'decision': health.get('decision') if health.get('decision') in ('allow', 'warn', 'block') else None,
                      'reasons': reasons if isinstance(reasons, list) else None,
                      **{field: health[field] for field in ML_PROVENANCE_FIELDS if field in health}},
        'controls': dict(controls), 'source_bindings': {},
    }
    if paper_gross_required or paper_gross_evidence is not None:
        record.update(paper_gross_required=paper_gross_required, paper_gross_evidence=paper_gross_evidence)
    provisional = provisional_context()
    if provisional is not None:
        if invocation_id != provisional['id'] or provisional['signal_session'] is None:
            raise ValueError('provisional_invocation_mismatch')
        record.update(provisional_context=provisional, invocation_id=provisional['id'])
    if session is not None:
        record.update(session=session, frozen_candidates=frozen_candidates, invocation_id=invocation_id)
    for relative in SOURCE_FILES:
        record['source_bindings'][relative] = _binding(_read(base_dir / relative, MAX_SOURCE_BYTES))
    # Ensure malformed facts cannot silently become successful JSON.
    assess(record, now=finished_at, expected_day=started_at.date())
    data = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError('oversize_report')
    directory = base_dir / 'reports' / 'pipeline_postflight'
    _ordinary(directory)
    directory.mkdir(parents=True, exist_ok=True)
    history = directory / ('run-' + record['run_id'] + '.json')
    with history.open('xb') as handle:
        handle.write(data)
    if _read(history, MAX_REPORT_BYTES) != data:
        raise OSError('history_readback_failed')
    latest = directory / 'latest.json'
    _ordinary(latest)
    temporary = directory / ('latest-' + record['run_id'] + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(data)
    if _read(temporary, MAX_REPORT_BYTES) != data:
        raise OSError('temporary_readback_failed')
    os.replace(temporary, latest)
    if _read(latest, MAX_REPORT_BYTES) != data:
        raise OSError('latest_readback_failed')
    return record


def _validate_paper_gross_evidence(evidence, started, finished, *, sources=None, expected_provisional=None):
    """A successful gross stage never certifies net accounting or new entries."""
    if not isinstance(evidence, dict):
        raise ValueError('paper_gross_evidence_missing')
    if evidence.get('provisional_context') != expected_provisional:
        raise ValueError('paper_gross_provisional_context_mismatch')
    if (type(evidence.get('schema_version')) is not int or evidence['schema_version'] != 1
            or evidence.get('pnl_basis') != 'PAPER_GROSS_RECORDED_PRICES_AND_AUDITED_FILLS_V1'
            or evidence.get('fees_status') != 'UNKNOWN' or evidence.get('net_status') != 'UNKNOWN'
            or evidence.get('gross_input_complete') is not True):
        raise ValueError('paper_gross_evidence_invalid')
    for field in ('net_eligible', 'accounting_complete', 'recovery_complete',
                  'activity_ingestion_complete', 'entry_ready', 'operating_acceptance'):
        if evidence.get(field) is not False:
            raise ValueError('paper_gross_hold_missing')
    for field in ('publication_fingerprint', 'input_fingerprint', 'sources_fingerprint', 'candidate_fingerprint'):
        if not isinstance(evidence.get(field), str) or not re.fullmatch('[0-9a-f]{64}', evidence[field]):
            raise ValueError('paper_gross_binding_invalid')
    if (not isinstance(evidence.get('publication_id'), str)
            or not re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', evidence['publication_id'])):
        raise ValueError('paper_gross_publication_id_invalid')
    if not started <= _utc(evidence.get('published_at')) <= finished:
        raise ValueError('paper_gross_publication_stale')
    if not isinstance(evidence.get('run_date'), str) or date.fromisoformat(evidence['run_date']).isoformat() != evidence['run_date']:
        raise ValueError('paper_gross_run_date_invalid')
    for field in ('candidate_count', 'total_trades', 'policy_revision'):
        value = evidence.get(field)
        if type(value) is not int or value < (1 if field == 'candidate_count' else 0):
            raise ValueError('paper_gross_count_invalid')
    if evidence['candidate_count'] > 10000 or evidence['total_trades'] > 10000:
        raise ValueError('paper_gross_count_invalid')
    if sources is not None:
        from scripts import gross_paper_accounting as gross
        selected = {name: sources[name] for name in gross.SOURCE_PATHS}
        if gross.D.fingerprint(selected) != evidence['sources_fingerprint']:
            raise ValueError('paper_gross_source_binding_mismatch')


def check_health(base_dir=ROOT, *, now=None, expected_day=None, max_age_seconds=7200, not_before=None,
                 require_session=False, require_completion=False, require_paper_gross=False,
                 allow_provisional=False):
    now = now or datetime.now(timezone.utc)
    expected_day = expected_day or now.date()
    if not _number(max_age_seconds) or not 0 < max_age_seconds <= 86400:
        raise ValueError('invalid_age_limit')
    base_dir = Path(base_dir)
    path = base_dir / 'reports' / 'pipeline_postflight' / 'latest.json'
    try:
        failure = current_primary_failure(base_dir)
        if failure is not None:
            return dict(status='failed', failures=['primary_invocation_failed'],
                        run_id=failure['run_id'], primary_failure=failure,
                        qualifications=[], research_qualified=False, operating_acceptance=False)
        data = _read(path, MAX_REPORT_BYTES)
        record = json.loads(data.decode('utf-8'), object_pairs_hook=_strict_object, parse_constant=_invalid_constant)
        from scripts import strategy_pipeline
        if record.get('schema') == strategy_pipeline.SCHEMA:
            if require_paper_gross or allow_provisional:
                raise ValueError('strategy_screen_is_not_broker_performance')
            return strategy_pipeline.check_report(record, data, base_dir, now=now,
                max_age_seconds=max_age_seconds, not_before=not_before, require_completion=require_completion)
        result = assess(record, now=now, expected_day=expected_day, max_age_seconds=max_age_seconds,
                        not_before=not_before, require_session=require_session, allow_provisional=allow_provisional)
        if require_paper_gross and record.get('paper_gross_required') is not True:
            raise ValueError('paper_gross_performance_required')
        for relative in SOURCE_FILES:
            if record.get('source_bindings', {}).get(relative) != _binding(_read(base_dir / relative, MAX_SOURCE_BYTES)):
                raise ValueError('source_binding_mismatch')
        history = path.parent / ('run-' + record['run_id'] + '.json')
        if _read(history, MAX_REPORT_BYTES) != data:
            raise ValueError('history_binding_mismatch')
        if require_session or require_completion or allow_provisional:
            active = json.loads(_read(path.parent / 'active-primary.json', MAX_REPORT_BYTES),
                                object_pairs_hook=_strict_object, parse_constant=_invalid_constant)
            if (record.get('invocation_id') != active['id'] or not re.fullmatch('[0-9a-f]{32}', active['id'])
                    or _utc(record['started_at']) < _utc(active['started_at'])):
                raise ValueError('primary_invocation_binding_mismatch')
            if require_completion:
                completion = json.loads(_read(path.parent / 'completed-primary.json', MAX_REPORT_BYTES),
                                        object_pairs_hook=_strict_object, parse_constant=_invalid_constant)
                if completion != {'id': active['id'], 'report_binding': _binding(data)}:
                    raise ValueError('postflight_completion_binding_mismatch')
        result['report_binding'] = _binding(data)
        # Display provenance only after source/history saved-byte checks pass.
        result['ml_health'] = record['ml_health']
        if require_completion and result.get('readiness_policy') == PIPELINE_ONLY:
            result.update(status='failed', failures=sorted(set(result['failures'] +
                          ['new_entries_blocked_by_pipeline_only_policy'])))
        if record.get('session') is not None:
            result.update(session=record['session'], frozen_candidates=record['frozen_candidates'])
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as failure:
        reason = str(failure) if type(failure) is ValueError and re.fullmatch('[a-z_]{1,80}', str(failure)) else 'missing_malformed_or_unbound_report'
        return {'status': 'failed', 'failures': [reason],
                'qualifications': [], 'research_qualified': False, 'operating_acceptance': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only primary pipeline postflight; no repair or refresh')
    parser.add_argument('--expected-run-date', type=date.fromisoformat)
    parser.add_argument('--max-age-seconds', type=float, default=7200)
    args = parser.parse_args(argv)
    try:
        result = check_health(expected_day=args.expected_run_date, max_age_seconds=args.max_age_seconds)
    except ValueError:
        result = {'status': 'failed', 'failures': ['invalid_check_settings']}
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 0 if result['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
