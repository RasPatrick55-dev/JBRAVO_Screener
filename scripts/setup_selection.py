"""One source-bound setup ranking across all enabled strategies; inert on import."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,json,math
from pathlib import Path

from scripts.strategy_backtest import require,digest

ROOT=Path(__file__).resolve().parents[1]
MODEL='COMMON_TECHNICAL_COMPOSITE_V1'
POLICY='UNIFIED_BEST_SETUPS_V1'
PIPELINE_LIMIT_POLICY='RAW_IEX_AFTER_HOURS_CLOSE_PLUS_0_5_PCT_V1'


def model_sha256():
    return digest({n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest()
                   for n in ('setup_selection.py','backtest_core.py')})


def contract():
    return dict(strategy_id='ALL_STRATEGIES',strategy_version='1',definition_sha256=model_sha256())


def enrich(frame,split):
    """Apply the identical existing technical score, in split-price units.

    Detector-specific scores stay intact for their historical replay. MACD and
    signal are converted back from raw units; all other composite features
    retain the shared indicator preparation's split-price basis.
    """
    from scripts.backtest_core import composite_score
    result=frame.copy();features=frame.copy()
    factor=frame.close/split.close.reindex(frame.index)
    for name in ('open','high','low','close','volume'):
        features[name]=split[name].reindex(frame.index)
    for name in ('macd','macd_signal'):
        features[name]=frame[name]/factor
    result['setup_score']=composite_score(features)
    result['setup_volume_ratio']=split.volume/split.volume.shift(1).rolling(20).mean()
    return result


def evidence(row,session):
    # Legacy synthetic replay fixtures can omit enrichment. They cannot enter
    # a unified selection: rank_setups requires this evidence on every proposal.
    if 'setup_score' not in row:return {}
    value=dict(model=MODEL,model_sha256=model_sha256(),signal_session=session,
               score=float(row['setup_score']),relative_volume=float(row['setup_volume_ratio']),
               feature_basis='COMPLETED_SPLIT_BARS',signal_volume_raw=float(row['volume']))
    require(all(math.isfinite(value[k]) for k in ('score','relative_volume','signal_volume_raw')) and
            value['relative_volume']>0 and value['signal_volume_raw']>0,'setup_ranking_features_invalid')
    return dict(setup_ranking=value)


def key(proposal):
    value=proposal.get('setup_ranking')
    require(isinstance(value,dict) and value.get('model')==MODEL and
        value.get('model_sha256')==model_sha256() and value.get('feature_basis')=='COMPLETED_SPLIT_BARS' and
        value.get('signal_session')==proposal['signal_session'],'setup_ranking_missing_or_changed')
    for name in ('score','relative_volume','signal_volume_raw'):
        require(type(value.get(name)) in (int,float) and math.isfinite(value[name]) and
                (name=='score' or value[name]>0),'setup_ranking_features_invalid')
    # No strategy name, registry order, detector score or reserved family slot.
    # Equal stock-level scores use a deterministic hash for exit-plan ownership.
    return (-value['score'],-value['relative_volume'],proposal['symbol'],
            hashlib.sha256(proposal['signal_id'].encode()).hexdigest())


def rank_setups(proposals,*,limit=3):
    require(type(limit) is int and 0<limit<=3,'setup_selection_limit_invalid')
    require(len({p['signal_session'] for p in proposals})<=1 and
            len({p['next_session'] for p in proposals})<=1,'setup_selection_mixed_session')
    require(len({p['signal_id'] for p in proposals})==len(proposals),'setup_selection_duplicate_signal')
    ordered=sorted(proposals,key=key)
    groups={}
    for proposal in ordered:groups.setdefault(proposal['symbol'],[]).append(proposal)
    ranked=[]
    for symbol,matches in groups.items():
        first=matches[0]
        # The same symbol/session must have the same completed bar features.
        require(all(p['signal_session']==first['signal_session'] and
                    p['signal_close_raw']==first['signal_close_raw'] and
                    p['setup_ranking']==first['setup_ranking'] for p in matches),
                'setup_selection_mixed_symbol_evidence')
        ranked.append(dict(proposal=deepcopy(first),rank=len(ranked)+1,
            matching_strategies=sorted({p['strategy_id'] for p in matches})))
    return dict(policy=POLICY,model=MODEL,model_sha256=model_sha256(),
        qualifying_finalists=len(proposals),unique_symbols=len(ranked),ranked_setups=ranked,
        selected_setups=ranked[:limit],selected_signal_ids=[r['proposal']['signal_id'] for r in ranked[:limit]],
        tie_break='SCORE_DESC_RELATIVE_VOLUME_DESC_SYMBOL_SIGNAL_HASH',strategy_priority=False)


def selection_id(primary_run_id):
    return digest(dict(schema='jbravo.unified-setup-selection-id.v1',primary_run_id=primary_run_id))


def parent_context(primary):
    from scripts import strategy_execution as rules
    from datetime import date,time
    opening=datetime.combine(date.fromisoformat(primary['session']['next_session']),time(4),rules.NY)
    return dict(primary_run_id=primary['run_id'],primary_report_sha256=digest(primary),
        source_bindings=primary['source_bindings'],session=primary['session'],proposals=primary['batch']['proposals'],
        execution_policy=dict(entry_open_at=opening.isoformat()))


def required_strategies(base_dir=ROOT):
    from scripts.research_strategies import CHALLENGER
    from scripts.bull_flag_companion import configuration
    from scripts.bull_flag_strategy import BULL_FLAG
    from scripts.pattern_strategy import enabled_ids
    return sorted([CHALLENGER]+([BULL_FLAG] if configuration(base_dir) else [])+list(enabled_ids(base_dir)))


def inputs(connection,parent,*,now,base_dir=ROOT):
    from scripts.research_strategies import CHALLENGER
    from scripts.bull_flag_companion import read_handoff,_row,primary_id
    handoffs={CHALLENGER:parent};references={CHALLENGER:parent['primary_report_sha256']}
    for strategy_id in required_strategies(base_dir):
        if strategy_id==CHALLENGER:continue
        handoff=read_handoff(connection,parent,now=now,inspection=True,base_dir=base_dir,strategy_id=strategy_id)
        require(handoff is not None,'unified_selection_required_strategy_unavailable')
        handoffs[strategy_id]=handoff
        references[strategy_id]=_row(connection,primary_id(parent['primary_run_id'],strategy_id))[1].strip()
    proposals=[p for h in handoffs.values() for p in h['proposals']]
    require(all(p['strategy_id']==sid for sid,h in handoffs.items() for p in h['proposals']),
            'unified_selection_strategy_lineage_changed')
    return handoffs,references,rank_setups(proposals)


def _selection_failure(error,phase,step,started):
    """Only fixed labels leave this boundary, never exception text or response data."""
    import sys
    from scripts.strategy_runtime_diagnostics import diagnostic
    kind=type(error)
    reason=error.args[0] if kind is ValueError and len(error.args)==1 and type(error.args[0]) is str else None
    detail='DETAIL_WITHHELD'
    safe=error if kind in (ValueError,KeyError,TypeError,OSError,FileNotFoundError,PermissionError) else Exception()
    if step=='REFERENCE_CAPTURE':
        if kind is getattr(sys.modules.get('scripts.strategy_execution_broker'),'BrokerError',None):
            safe=error
            if type(error.http_status) is int and 400<=error.http_status<=599:
                detail='HTTP_FAILURE'
            elif error.http_status is None and error.args==('strategy_broker_transport_outcome_unknown',):
                detail='TRANSPORT_FAILURE'
        elif issubclass(kind,json.JSONDecodeError):
            step,detail='REFERENCE_RESPONSE','INVALID_JSON'
            if kind is json.JSONDecodeError:safe=error
        else:
            step,detail={
                'strategy_paper_process_context_required':('PAPER_CONTEXT','PAPER_DECLARATION_OR_ENDPOINT'),
                'strategy_paper_credentials_unavailable':('PAPER_CONTEXT','CREDENTIALS_UNAVAILABLE'),
                'strategy_quote_feed_requires_iex':('PAPER_CONTEXT','FEED_REFUSED'),
                'strategy_reference_symbol_scope':('REFERENCE_CAPTURE','SYMBOL_SCOPE'),
                'strategy_reference_not_available':('REFERENCE_CAPTURE','REFERENCE_NOT_YET_AVAILABLE'),
                'strategy_broker_response_oversize':('REFERENCE_RESPONSE','RESPONSE_OVERSIZE'),
                'strategy_broker_response_malformed':('REFERENCE_RESPONSE','RESPONSE_SHAPE'),
                'strategy_reference_response_incomplete':('REFERENCE_RESPONSE','INCOMPLETE_RESPONSE'),
                'execution_reference_population_invalid':('REFERENCE_RESPONSE','BAR_POPULATION'),
                'execution_reference_bar_outside_session':('REFERENCE_RESPONSE','BAR_TIME_OR_ORDER'),
                'execution_reference_bar_invalid':('REFERENCE_RESPONSE','INVALID_BAR'),
                'execution_invalid_number':('REFERENCE_RESPONSE','INVALID_NUMBER'),
                'execution_ambiguous_timestamp':('REFERENCE_RESPONSE','AMBIGUOUS_TIMESTAMP'),
                'execution_invalid_timestamp':('REFERENCE_RESPONSE','INVALID_TIMESTAMP'),
            }.get(reason,(step,detail))
    elif step=='LIMIT_TICKET':
        detail={
            'pipeline_limit_reference_population_changed':'REFERENCE_POPULATION',
            'pipeline_limit_publication_after_entry_window':'ENTRY_WINDOW_CLOSED',
            'pipeline_limit_proposal_session_changed':'PROPOSAL_SESSION',
            'pipeline_limit_reference_unavailable':'REFERENCE_UNAVAILABLE',
            'pipeline_limit_nonpositive':'NONPOSITIVE_LIMIT',
        }.get(reason,detail)
        if reason=='pipeline_limit_reference_unavailable' and getattr(error,'missing_reference',False) is True:
            detail='SELECTED_REFERENCE_MISSING'
    elif step=='SOURCE_READBACK':
        if reason=='unified_selection_sources_changed':detail='SOURCE_PIN_MISMATCH'
        elif kind in (FileNotFoundError,PermissionError,OSError):detail='SOURCE_READ_FAILED'
        elif reason in ('symlink_path','redirected_path','empty_or_oversize_input'):detail='SOURCE_REFUSED'
    return dict(diagnostic(safe,phase,started),failure_step=step,failure_detail=detail)


REGULAR_POLICY='RAW_IEX_REGULAR_1559_CLOSE_PLUS_0_5_PCT_V1'
PRICE_FILTER='PAPER_IEX_AFTER_HOURS_THEN_REGULAR_1559_V2'


def _regular_reference(bars,symbol,day,observed,after,shape,regular_shape):
    """Only the last minute of the verified ordinary session, never an earlier print."""
    from datetime import date,time,timedelta
    from scripts import strategy_execution as rules
    end=datetime.combine(date.fromisoformat(day),time(16),rules.NY)
    require(after['status']=='NO_AFTER_HOURS_REFERENCE' and after['bars']==[] and
            shape in ('SYMBOL_OMITTED','EXPLICIT_EMPTY') and
            regular_shape in ('SYMBOL_OMITTED','EXPLICIT_EMPTY','PRESENT') and
            rules.utc(observed)>=rules.utc(after['observed_at']),'strategy_reference_response_incomplete')
    require(isinstance(bars,list) and len(bars)<=30 and bool(bars)==(regular_shape=='PRESENT'),
            'execution_reference_population_invalid')
    prev=None
    for b in bars:
        require(isinstance(b,dict) and isinstance(b.get('t'),str) and
                all(type(b.get(k)) in (float,int) for k in ('o','h','l','c','v')),
                'execution_reference_bar_invalid')
        t=rules.utc(b['t'])
        require(end-timedelta(minutes=30)<=t<end and t.second==t.microsecond==0 and
                (prev is None or t>prev),'execution_reference_bar_outside_session')
        o,h,l,c,volume=[rules.number(b[k],positive=True) for k in ('o','h','l','c','v')]
        require(l<=min(o,c)<=max(o,c)<=h,'execution_reference_bar_invalid')
        prev=t
    # A complete sparse page is valid evidence, but only a 15:59 print sets a price.
    final=bool(bars) and prev==end-timedelta(minutes=1)
    value=dict(symbol=symbol,signal_session=day,feed='iex',currency='USD',adjustment='raw',complete=True,
               after_hours_id=after['reference_id'],after_hours_shape=shape,response=regular_shape,
               status='AVAILABLE' if final else 'NO_REGULAR_REFERENCE',
               absence_reason=None if final else ('NO_FINAL_MINUTE' if bars else 'NO_BARS'),
               observed_at=rules.utc(observed).isoformat(),
               bars=deepcopy(bars),bars_sha256=digest(bars),last_bar_at=bars[-1]['t'] if bars else None,
               price=bars[-1]['c'] if final else None)
    value['reference_id']=digest(value)
    return value


def _complete_missing(broker,refs,missing,day):
    from datetime import date,time,timedelta
    from scripts.strategy_execution import NY,utc
    if not missing:return refs
    end=datetime.combine(date.fromisoformat(day),time(16),NY)
    response=broker.request('GET','/v2/stocks/bars',data=True,params=dict(symbols=','.join(missing),
        start=(end-timedelta(minutes=30)).isoformat(),end=(end-timedelta(microseconds=1)).isoformat(),
        timeframe='1Min',adjustment='raw',feed='iex',currency='USD',sort='asc',limit=1000))
    require(isinstance(response,dict) and set(response)<={'bars','next_page_token'} and
        isinstance(response.get('bars'),dict) and response.get('next_page_token') is None and
        set(response['bars'])<=set(missing),'strategy_reference_response_incomplete')
    observed=utc(broker.now()).isoformat()
    for symbol,shape in list(missing.items()):
        bars=response['bars'].get(symbol,[])
        kind='SYMBOL_OMITTED' if symbol not in response['bars'] else 'PRESENT' if bars else 'EXPLICIT_EMPTY'
        item=_regular_reference(bars,symbol,day,observed,refs[symbol],shape,kind)
        refs[symbol]['regular']=item
        if item['status']=='AVAILABLE':del missing[symbol]
    return refs


def _priced_selection(ranked,parent,price_inputs,missing_kinds,published_at,specification):
    """Partition only the original capped selection. Replay uses the same evidence."""
    require(isinstance(missing_kinds,dict),'pipeline_limit_reference_population_changed')
    tickets=build_pipeline_limit_orders(ranked,parent,price_inputs,published_at=published_at,
                                        missing_kinds=missing_kinds)
    kept=[];excluded=[]
    for setup in ranked['selected_setups']:
        p=setup['proposal']
        if p['signal_id'] in tickets:
            kept.append(setup)
        else:
            excluded.append(dict(signal_id=p['signal_id'],rank=setup['rank'],
                signal_session=p['signal_session'],reason='NO_PRICEABLE_IEX_REFERENCE',
                response=missing_kinds[p['symbol']],regular_reason=price_inputs[p['symbol']]['regular']['absence_reason'],
                regular_response=price_inputs[p['symbol']]['regular']['response']))
    require(len(excluded)==len(missing_kinds) and len(kept)==len(tickets),
            'pipeline_limit_reference_population_changed')
    outcome=('NO_SIGNALS' if not ranked['selected_setups'] else
             'NO_PRICEABLE_SELECTION' if not kept else
             'PARTIALLY_PRICED' if excluded else 'ALL_PRICED')
    summary=dict(policy=PRICE_FILTER,outcome=outcome,
        original_signal_ids=ranked['selected_signal_ids'],exclusions=excluded)
    selection=dict(ranked,selected_setups=kept,selected_signal_ids=list(tickets),pricing=summary)
    specification.update(execution_limit_policy=PIPELINE_LIMIT_POLICY,regular_limit_policy=REGULAR_POLICY,price_filter=PRICE_FILTER,
        price_evidence_sha256=digest(dict(inputs=price_inputs,missing=missing_kinds,summary=summary)))
    return selection,tickets


def publish(primary,*,env,base_dir=ROOT):
    """Publish only after every enabled strategy has a complete, exact result."""
    from scripts.research_store import connect
    from scripts.bull_flag_companion import _publish,_status
    import time
    started=time.monotonic();phase='UNIFIED_INPUT_READBACK'
    failure_step='INPUT_READBACK'
    now=datetime.now(timezone.utc);parent=parent_context(primary)
    try:
        require(primary.get('order_submission_authorized') is False and primary.get('entry_ready') is False,
                'unified_selection_parent_authority_changed')
        connection=connect(env=env)
        try:handoffs,references,selection=inputs(connection,parent,now=now,base_dir=base_dir)
        finally:connection.rollback();connection.close()
        specification=dict(policy=POLICY,model_sha256=model_sha256(),required_strategies=sorted(handoffs),
                           strategy_result_sha256=references)
        phase='UNIFIED_LIMIT_REFERENCE_CAPTURE'
        failure_step='REFERENCE_CAPTURE'
        missing_kinds={}
        price_inputs=capture_limit_references(selection,parent,env=env,missing_kinds=missing_kinds)
        # Capture completion precedes publication. A displayed signal close is
        # never a replacement for the independently validated minute bars.
        now=datetime.now(timezone.utc)
        failure_step='LIMIT_TICKET'
        selection,orders=_priced_selection(selection,parent,price_inputs,missing_kinds,now.isoformat(),specification)
        failure_step='RECORD_ASSEMBLY'
        record=dict(schema='jbravo.unified-setup-selection.v1',status='COMPLETED_UNIFIED_SETUP_SELECTION',
            run_id=selection_id(primary['run_id']),primary_run_id=primary['run_id'],
            parent_report_sha256=digest(primary),source_bindings=deepcopy(primary['source_bindings']),
            session=primary['session'],specification=specification,selection=selection,
            finished_at=now.isoformat(),execution_price_inputs=price_inputs,execution_orders=orders,
            execution_missing_kinds=missing_kinds,
            paper_only=True,research_qualified=False,
            execution_authorized=False,order_submission_authorized=False)
        failure_step='SOURCE_READBACK'
        from scripts import pipeline_postflight as health
        require(all(health._binding(health._read(Path(base_dir)/n,health.MAX_SOURCE_BYTES))==pin
                    for n,pin in record['source_bindings'].items()),'unified_selection_sources_changed')
        phase='UNIFIED_PUBLICATION'
        failure_step='PUBLICATION'
        _publish(record,digest(specification),env=env)
        status=dict(status=record['status'],run_id=record['run_id'],result_sha256=digest(record),
                    primary_run_id=primary['run_id'],parent_report_sha256=digest(primary),
                    selected_signal_ids=selection['selected_signal_ids'],pricing=selection['pricing'],
                    order_submission_authorized=False)
    except Exception as error:
        status=dict(status='UNIFIED_SETUP_SELECTION_UNAVAILABLE',primary_run_id=primary['run_id'],
                    parent_report_sha256=digest(primary),**_selection_failure(error,phase,failure_step,started))
    _status(status,base_dir,'unified_setups')
    return status


def capture_limit_references(selection,parent,*,env,missing_kinds=None):
    """Paper only. Validate all extended bars before a single missing-symbol request."""
    from scripts.strategy_execution_broker import PaperBroker
    symbols=[setup['proposal']['symbol'] for setup in selection['selected_setups']]
    if not symbols:return {}
    broker=PaperBroker(env,max_requests=2)
    try:
        day=parent['session']['signal_session']
        missing={}
        refs=broker.references(symbols,day,now=datetime.now(timezone.utc),missing_kinds=missing)
        refs=_complete_missing(broker,refs,missing,day)
        if missing_kinds is not None:missing_kinds.update(missing)
        return refs
    finally:
        broker.close()


def read_selection(connection,parent,*,now,base_dir=ROOT):
    """Reconstruct the ranking from exact immutable inputs before using it."""
    from scripts.bull_flag_companion import _row
    row=_row(connection,selection_id(parent['primary_run_id']))
    require(row is not None,'unified_selection_not_published')
    spec_sha,result_sha,record=row
    require(result_sha.strip()==digest(record) and record.get('schema')=='jbravo.unified-setup-selection.v1' and
        record.get('status')=='COMPLETED_UNIFIED_SETUP_SELECTION' and
        record['run_id']==selection_id(parent['primary_run_id']) and
        record['primary_run_id']==parent['primary_run_id'] and
        record['parent_report_sha256']==parent['primary_report_sha256'] and
        record['source_bindings']==parent['source_bindings'] and record['session']==parent['session'] and
        record.get('paper_only') is True and record.get('research_qualified') is False and
        record.get('execution_authorized') is False and
        record.get('order_submission_authorized') is False and
        datetime.fromisoformat(record['finished_at'])<=now,'unified_selection_lineage_changed')
    handoffs,references,selection=inputs(connection,parent,now=now,base_dir=base_dir)
    specification=dict(policy=POLICY,model_sha256=model_sha256(),required_strategies=sorted(handoffs),
                       strategy_result_sha256=references)
    # A missing price policy or missing tickets must never downgrade this generation.
    require(record['specification'].get('price_filter')==PRICE_FILTER and
            isinstance(record.get('execution_orders'),dict),'pipeline_limit_policy_required')
    selection,expected=_priced_selection(selection,parent,record['execution_price_inputs'],
        record['execution_missing_kinds'],record['finished_at'],specification)
    require(digest(record['execution_orders'])==digest(expected),'pipeline_published_limit_changed')
    require(record['specification']==specification and spec_sha.strip()==digest(specification) and
            digest(record['selection'])==digest(selection),'unified_selection_ranking_changed')
    return dict(record=record,result_sha256=result_sha.strip(),handoffs=handoffs)


def execution_queue(verified):
    from scripts import strategy_execution as rules
    record=verified['record'];result=[]
    for setup in record['selection']['selected_setups']:
        proposal=setup['proposal'];handoff=deepcopy(verified['handoffs'][proposal['strategy_id']])
        handoff['unified_selection']=dict(run_id=record['run_id'],result_sha256=verified['result_sha256'],
            rank=setup['rank'],selected_signal_ids=record['selection']['selected_signal_ids'])
        handoff.pop('handoff_id',None);handoff['handoff_id']=rules.digest(handoff)
        result.append(dict(handoff=handoff,proposal=proposal,rank=setup['rank']))
    return result


def dashboard_selection(connection,batch,primary_run_id,*,base_dir=ROOT):
    from scripts import pipeline_postflight as health,strategy_pipeline as pipeline
    from scripts.bull_flag_companion import _row,primary_id
    from scripts.research_strategies import CHALLENGER
    raw=health._read(Path(base_dir)/'reports/pipeline_postflight/latest.json',health.MAX_REPORT_BYTES)
    primary=json.loads(raw)
    require(primary['run_id']==primary_run_id and primary['batch']==batch[3],
            'unified_dashboard_primary_changed')
    now=datetime.now(timezone.utc)
    pipeline.check_report(primary,raw,base_dir,now=now,max_age_seconds=43200,not_before=None,
                          require_completion=True,inspection=True)
    verified=read_selection(connection,parent_context(primary),now=now,base_dir=base_dir)
    reports={CHALLENGER:dict(backtest=primary['backtest'],metrics=primary['metrics'])}
    for sid in verified['handoffs']:
        if sid==CHALLENGER:continue
        record=_row(connection,primary_id(primary_run_id,sid))[2]
        reports[sid]=dict(backtest=record['backtest'],metrics=record['metrics'])
    verified.update(reports=reports,primary=primary)
    return verified


def dashboard_rows(verified):
    from scripts.strategy_execution import NY
    from datetime import date,time
    record=verified['record'];result=[];day=record['session']['signal_session']
    for setup in record['selection']['selected_setups']:
        p=setup['proposal'];score=p['setup_ranking']['score']
        result.append(dict(symbol=p['symbol'],score=score,final_score=score,run_date=day,
            run_ts_utc=verified['primary']['candidate_run_ts_utc'],close=p['signal_close_raw'],
            entry_price=p['signal_close_raw'],volume=p['setup_ranking']['signal_volume_raw'],
            timestamp=datetime.combine(date.fromisoformat(day),time.min,NY).isoformat(),
            score_breakdown=dict(proposal=p,setup_ranking=p['setup_ranking'],
                matching_strategies=setup['matching_strategies'],unified_selection_run_id=record['run_id']),
            source='unified_strategy_screen_v1',passed_gates=True,gate_fail_reason=None,ml_weight_used=0.))
    return result


def dashboard_reports(kind,result,selection,reports,args):
    """Each selected setup retains its own Metrics/Backtest identity, never pooled P&L."""
    rows=[]
    for setup in selection['selected_setups']:
        proposal=setup['proposal'];report=reports[proposal['strategy_id']]
        if kind=='metrics':
            matches=[r for r in report['metrics']['rows'] if r['signal_id']==proposal['signal_id']]
        else:
            matches=[dict(r,signal_id=r['current_signal_id'],trades=r['closed_signals'],
                wins=r['winning_signals'],losses=r['losing_signals'],win_rate=r['win_rate_pct'],
                net_pnl=r['closed_trade_net_pnl'],expectancy=r['expectancy_net_per_closed_signal'],
                max_drawdown=r['max_closed_signal_drawdown_cash'],drawdown_units='USD_CLOSED_SIGNAL_PNL')
                for r in report['backtest']['results'] if r['current_signal_id']==proposal['signal_id']]
        require(len(matches)==1,'unified_dashboard_candidate_history_missing')
        rows.append(dict(matches[0],rank=setup['rank'],strategy_id=proposal['strategy_id'],
            strategy_version=proposal['strategy_version'],setup_score=proposal['setup_ranking']['score'],
            backtest_result_id=report['backtest']['result_id'],metrics_result_id=report['metrics']['result_id']))
    query=str(args.get('q') or '').strip().upper()
    if query:rows=[r for r in rows if query in (r['symbol']+' '+r['strategy_id']).upper()]
    if args.get('filter')=='with_history':rows=[r for r in rows if r['trades']>0]
    if args.get('filter')=='no_history':rows=[r for r in rows if r['trades']==0]
    try:limit=max(1,min(200,int(args.get('limit') or 50)))
    except (ValueError,TypeError):limit=50
    rows=rows[:limit]
    return dict(result,rows=rows,rows_final=len(rows),**contract(),
        metric_basis='STRATEGY_RESEARCH_SIMULATION',strategy_priority=False,
        **({'metrics_status':'COMPLETED_UNIFIED_SETUP_METRICS'} if kind=='metrics' else
           {'backtest_status':'COMPLETED_UNIFIED_SETUP_BACKTEST'}))


def build_pipeline_limit_orders(selection,parent,price_inputs,*,published_at,missing_kinds=None):
    """Pure publication/replay of the unchanged after-hours pricing formula."""
    from decimal import Decimal,ROUND_FLOOR
    from datetime import date,time,timedelta
    from scripts import strategy_execution as rules
    selected=selection['selected_setups']
    require(isinstance(price_inputs,dict) and set(price_inputs)=={r['proposal']['symbol'] for r in selected},
        'pipeline_limit_reference_population_changed')
    published=rules.utc(published_at)
    opening=datetime.combine(date.fromisoformat(parent['session']['next_session']),time(4),rules.NY)
    require(published<opening+timedelta(minutes=35),'pipeline_limit_publication_after_entry_window')
    result={}
    for setup in selected:
        proposal=setup['proposal'];symbol=proposal['symbol'];reference=price_inputs[symbol]
        require(proposal['signal_session']==parent['session']['signal_session'] and
            proposal['next_session']==parent['session']['next_session'],
            'pipeline_limit_proposal_session_changed')
        require(isinstance(reference,dict),'pipeline_limit_reference_unavailable')
        # Reuse the exact former reference validator, including IEX/raw/USD,
        # the 16:00-20:00 New York session and >=20:15 capture availability.
        checked=rules.after_hours_reference(reference['bars'],symbol=symbol,
            signal_session=parent['session']['signal_session'],observed_at=reference['observed_at'],
            feed=reference['feed'],adjustment=reference['adjustment'],currency=reference['currency'],
            complete=reference['complete'])
        require(checked=={k:v for k,v in reference.items() if k!='regular'},'pipeline_limit_reference_unavailable')
        kind='AFTER_HOURS'
        policy=PIPELINE_LIMIT_POLICY
        if checked['status']=='NO_AFTER_HOURS_REFERENCE':
            reg=reference.get('regular')
            require(isinstance(reg,dict),'pipeline_limit_reference_unavailable')
            checked=_regular_reference(reg['bars'],symbol,proposal['signal_session'],reg['observed_at'],
                                       checked,reg['after_hours_shape'],reg['response'])
            require(checked==reg and rules.utc(checked['observed_at'])<=published,'pipeline_limit_reference_unavailable')
            if checked['status']=='NO_REGULAR_REFERENCE':
                require(isinstance(missing_kinds,dict) and missing_kinds.get(symbol)==reg['after_hours_shape'],
                        'pipeline_limit_reference_unavailable')
                continue
            kind='REGULAR_SESSION_1559'
            policy=REGULAR_POLICY
        else:
            require('regular' not in reference,'pipeline_limit_reference_unavailable')
        require(not missing_kinds or symbol not in missing_kinds,'pipeline_limit_reference_unavailable')
        if checked['status']!='AVAILABLE':
            error=ValueError('pipeline_limit_reference_unavailable')
            error.missing_reference=checked['status']=='NO_AFTER_HOURS_REFERENCE' and checked['bars']==[]
            raise error
        require(rules.utc(checked['observed_at'])<=published,'pipeline_limit_reference_unavailable')
        price=(rules.number(checked['price'],positive=True)*Decimal('1.005')).quantize(Decimal('.01'),rounding=ROUND_FLOOR)
        require(price>0,'pipeline_limit_nonpositive')
        provenance=dict(provider='alpaca',feed='iex',adjustment='raw',currency='USD',
            policy=policy,reference_kind=kind,reference_price=str(rules.number(checked['price'],positive=True)),
            reference_at=checked['last_bar_at'],captured_at=checked['observed_at'],
            reference_id=checked['reference_id'],bars_sha256=checked['bars_sha256'],
            multiplier='1.005',rounding='ROUND_FLOOR',tick_size='0.01')
        result[proposal['signal_id']]=dict(schema='jbravo.pipeline-paper-limit-order.v2',
            primary_run_id=parent['primary_run_id'],selection_run_id=selection_id(parent['primary_run_id']),
            signal_id=proposal['signal_id'],symbol=symbol,signal_session=proposal['signal_session'],
            next_session=proposal['next_session'],limit_price=format(price,'.2f'),currency='USD',
            price_basis=policy,price_as_of=checked['last_bar_at'],
            valid_from=published.isoformat(),valid_until=(opening+timedelta(minutes=35)).isoformat(),
            price_provenance=provenance)
    return result
