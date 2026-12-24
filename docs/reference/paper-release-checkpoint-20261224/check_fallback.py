"""Offline AST fixture for reviewed canonical fallback. No application imports."""
import ast, copy, hashlib, json, pathlib, sys, types
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parents[3]
for name in ('pipeline_postflight','setup_selection','strategy_execution_broker'):
    compile((ROOT/'scripts'/f'{name}.py').read_bytes(),name,'exec')
tree=ast.parse((ROOT/'scripts/setup_selection.py').read_bytes())
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_regular_reference')
def require(ok,reason):
    if not ok:raise ValueError(reason)
def utc(x):return datetime.fromisoformat(x)
def number(x,positive=False):
    n=Decimal(str(x));require(not positive or n>0,'invalid_number');return n
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
sys.modules['scripts']=types.SimpleNamespace(strategy_execution=types.SimpleNamespace(NY=ZoneInfo('America/New_York'),utc=utc,number=number))
ns=dict(datetime=datetime,require=require,deepcopy=copy.deepcopy,digest=digest)
exec(compile(ast.Module(body=[fn],type_ignores=[]),'exact_ast','exec'),ns)
after=dict(status='NO_AFTER_HOURS_REFERENCE',bars=[],observed_at='2026-12-21T21:00:00-05:00',reference_id='synthetic')
def bar(minute):return dict(t=f'2026-12-21T15:{minute}:00-05:00',o=10,h=11,l=9,c=10,v=1)
def call(bars,shape):return ns['_regular_reference'](bars,'SYNTH','2026-12-21','2026-12-21T21:45:00-05:00',after,'SYMBOL_OMITTED',shape)
assert call([bar(59)],'PRESENT')['price']==10
assert call([bar(58)],'PRESENT')['absence_reason']=='NO_FINAL_MINUTE'
assert call([],'EXPLICIT_EMPTY')['absence_reason']=='NO_BARS'
for bad in ([bar(59),bar(58)],[bar(29)]):
    try:call(bad,'PRESENT')
    except ValueError:pass
    else:raise AssertionError('invalid bars accepted')
print('5 fallback cases and 3 source syntax checks passed; synthetic AST only')
