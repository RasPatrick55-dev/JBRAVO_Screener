"""Pipeline-owned prices survive publication and executor replay; no external I/O."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import socket

import pytest

from scripts import setup_selection as selection, strategy_execution as rules
from scripts import strategy_execution_runtime as runtime, research_store, bull_flag_companion as companion
from test_setup_selection import verified_fixture

pytestmark=pytest.mark.alpaca_optional
NOW=datetime(2026,10,26,7,50,tzinfo=timezone.utc)


@pytest.fixture
def publication(monkeypatch):
    monkeypatch.setattr(socket.socket,'connect',lambda *a:pytest.fail('network forbidden'))
    base,_,handoffs,_=verified_fixture(monkeypatch)
    primary=dict(run_id=base['primary_run_id'],session=base['session'],source_bindings={},
                 batch=dict(proposals=base['proposals']))
    parent=selection.parent_context(primary)
    ranked=selection.rank_setups([p for h in handoffs.values() for p in h['proposals']])
    monkeypatch.setattr(selection,'inputs',lambda *a,**kw:(handoffs,{},deepcopy(ranked)))
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):return NOW
    monkeypatch.setattr(selection,'datetime',Clock)
    prices={p['proposal']['symbol']:rules.after_hours_reference(
        [dict(t='2026-10-23T23:59:00Z',o=6.7,h=6.7,l=6.7,c=6.7,v=100)],
        symbol=p['proposal']['symbol'],signal_session='2026-10-23',
        observed_at='2026-10-24T00:15:00Z',feed='iex',adjustment='raw',currency='USD',complete=True)
        for p in ranked['selected_setups']}
    monkeypatch.setattr(selection,'capture_limit_references',lambda *a,**kw:deepcopy(prices))
    rows={};commits=[];statuses=[]
    class Connection:
        def cursor(self):return self
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def execute(self,sql,args):
            if sql.startswith('INSERT'):
                assert args[0] not in rows
                rows[args[0]]=(args[1],args[2],json.loads(args[3]))
            else:
                assert sql.startswith('SELECT')
                self.row=rows.get(args[0])
        def fetchone(self):return self.row
        def commit(self):commits.append(True)
        def rollback(self):pass
        def close(self):pass
    monkeypatch.setattr(research_store,'connect',lambda **kw:Connection())
    monkeypatch.setattr(companion,'_status',lambda status,*a:statuses.append(status))
    return primary,parent,ranked,prices,rows,commits,statuses,Connection


def test_committed_record_replays_then_hands_exact_price_to_executor(publication):
    primary,parent,ranked,prices,rows,commits,statuses,Connection=publication
    status=selection.publish(primary,env={})
    assert status['status']=='COMPLETED_UNIFIED_SETUP_SELECTION' and len(commits)==1
    verified=selection.read_selection(Connection(),parent,now=NOW)
    queue=runtime.pipeline_execution_queue(verified)
    assert len(queue)==2
    assert verified['record']['execution_price_inputs']==prices
    for setup in queue:
        ticket=setup['handoff']['pipeline_limit_order']
        assert ticket['limit_price']=='6.73'  # Display close in these proposals is 100.
        assert ticket['price_provenance']['reference_at']=='2026-10-23T23:59:00Z'
        assert ticket['price_provenance']['feed']=='iex'
        assert ticket['primary_run_id']==primary['run_id']
        assert ticket['signal_id']==setup['proposal']['signal_id']
    assert verified['record']['order_submission_authorized'] is False


@pytest.mark.parametrize('change',['missing_orders','partial_orders','price','signal','session',
    'feed','reference','provenance','missing_inputs','extra_inputs','policy'])
def test_rehashed_malformed_publication_fails_replay(publication,change):
    primary,parent,ranked,prices,rows,commits,statuses,Connection=publication
    assert selection.publish(primary,env={})['status']=='COMPLETED_UNIFIED_SETUP_SELECTION'
    key=selection.selection_id(primary['run_id']);spec,_,record=rows[key]
    ticket=next(iter(record['execution_orders'].values()))
    if change=='missing_orders':record.pop('execution_orders')
    if change=='partial_orders':record['execution_orders'].pop(next(iter(record['execution_orders'])))
    if change=='price':ticket['limit_price']='100.00'
    if change=='signal':ticket['signal_id']='another_signal'
    if change=='session':ticket['next_session']='2026-10-27'
    if change=='feed':next(iter(record['execution_price_inputs'].values()))['feed']='sip'
    if change=='reference':next(iter(record['execution_price_inputs'].values()))['price']=100
    if change=='provenance':ticket['price_provenance']['multiplier']='1.5'
    if change=='missing_inputs':record.pop('execution_price_inputs')
    if change=='extra_inputs':record['execution_price_inputs']['OTHER']=next(iter(prices.values()))
    if change=='policy':record['specification']['execution_limit_policy']='OTHER'
    rows[key]=(selection.digest(record['specification']),selection.digest(record),record)
    with pytest.raises((ValueError,KeyError)):
        runtime.pipeline_execution_queue(selection.read_selection(Connection(),parent,now=NOW))
    assert len(commits)==1


@pytest.mark.parametrize('failure',['capture','empty','partial','future','source_drift','readback'])
def test_capture_or_publication_failure_never_reports_complete(publication,monkeypatch,failure):
    primary,parent,ranked,prices,rows,commits,statuses,Connection=publication
    def capture(*a,**kw):
        if failure=='capture':raise ValueError('capture unavailable')
        if failure=='empty':return {}
        result=deepcopy(prices)
        if failure=='partial':result.pop(next(iter(result)))
        if failure=='future':next(iter(result.values()))['observed_at']='2026-10-26T08:00:00Z'
        if failure=='source_drift':primary['source_bindings']['missing.py']={'bytes':1,'sha256':'f'*64}
        return result
    monkeypatch.setattr(selection,'capture_limit_references',capture)
    if failure=='readback':monkeypatch.setattr(companion,'_row',lambda *a:None)
    status=selection.publish(primary,env={})
    assert status['status']=='UNIFIED_SETUP_SELECTION_UNAVAILABLE'
    assert len(commits)==(1 if failure=='readback' else 0)
    assert statuses==[status]


@pytest.mark.parametrize('empty',[False,True])
def test_capture_only_selected_symbols_single_request_and_always_closes(publication,monkeypatch,empty):
    _,parent,ranked,_,_,_,_,_=publication
    from scripts import strategy_execution_broker as broker
    # Restore real capture helper replaced by the publication fixture.
    import importlib.util
    spec=importlib.util.spec_from_file_location('capture_selection',selection.__file__)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    calls=[]
    class Reader:
        def __init__(self,env,**kw):calls.append(('construct',kw));assert kw=={'max_requests':1}
        def references(self,symbols,session,**kw):
            calls.append(('references',symbols,session));raise ValueError('fixture failure')
        def close(self):calls.append(('close',))
    monkeypatch.setattr(broker,'PaperBroker',Reader)
    if empty:
        assert module.capture_limit_references(dict(selected_setups=[]),parent,env={})=={}
        assert not calls
    else:
        with pytest.raises(ValueError,match='fixture failure'):
            module.capture_limit_references(ranked,parent,env={})
        assert calls[1][1]==[s['proposal']['symbol'] for s in ranked['selected_setups']]
        assert calls[-1]==('close',)
