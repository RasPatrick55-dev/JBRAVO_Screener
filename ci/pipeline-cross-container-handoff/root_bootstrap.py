"""Single trusted root bootstrap framing (source-only). No actual launch."""
import base64,hashlib,json,re,sys
from root_preflight import need,h
ACTUAL_GATE=None
ACTUAL_BUNDLE_SHA=None
ACTUAL_LOADER_SHA=None
from root_loader import inspect_bundle
# In actual reviewed launcher, exact fixed -c loader compiled from approved
# source bytes must be embedded as a literal, not inherited from writable cwd.
# This small inert source never executes a validated module bundle.
def launch_argv(loader_source,bundle_sha,gate_sha,now_mono_ns,expiry_mono_ns,parent_pid,parent_start):
    need(type(parent_pid)is int and parent_pid>0 and type(parent_start)is int and parent_start>0)
    need(type(now_mono_ns)is int and type(expiry_mono_ns)is int and 0<=now_mono_ns and expiry_mono_ns-now_mono_ns>=630*10**9)
    need(ACTUAL_GATE is not None and gate_sha==ACTUAL_GATE and ACTUAL_BUNDLE_SHA is not None and bundle_sha==ACTUAL_BUNDLE_SHA)
    need(type(loader_source)is str and 0<len(loader_source)<=16384 and h(bundle_sha) and h(gate_sha) and h(ACTUAL_LOADER_SHA) and hashlib.sha256(loader_source.encode("ascii")).hexdigest()==ACTUAL_LOADER_SHA)
    return ("/usr/bin/sudo","-n","--","/usr/bin/env","-i","PATH=/usr/bin:/bin","LANG=C","LC_ALL=C","HOME=/nonexistent","/usr/bin/python3.12","-I","-B","-S","-c",loader_source,bundle_sha,gate_sha,str(parent_pid),str(parent_start))
def outer_terminal(x,scope,origin_ns,deadline_ns):
    # Actual independently observed closed root launcher, not a self-report.
    need(type(x)is dict and set(x)=={"scope_sha256","started_ns","ended_ns","exit","stdin_closed","stdout_eof","stderr_eof","owned_reaped","no_unknown_descendants","parent_namespace","outer_namespace","controller_namespace","terminal_sha256","root_receipt_sha256"})
    need(x["scope_sha256"]==scope and h(scope) and all(h(x[k]) for k in ("terminal_sha256","root_receipt_sha256")))
    need(all(type(y)is int and y>=0 for y in (origin_ns,deadline_ns,x["started_ns"],x["ended_ns"])) and origin_ns<=x["started_ns"]<=x["ended_ns"]<=deadline_ns and deadline_ns-origin_ns<=600*10**9)
    need(type(x["exit"])is int and x["exit"]==0)
    need(all(x[k] is True for k in ("stdin_closed","stdout_eof","stderr_eof","owned_reaped","no_unknown_descendants")))
    for k in ("parent_namespace","outer_namespace","controller_namespace"):need(type(x[k])is tuple and len(x[k])==2 and all(type(i)is int and i>0 for i in x[k]))
    need(x["parent_namespace"]==x["outer_namespace"] and x["controller_namespace"]!=x["outer_namespace"])
    return "OUTER_CLOSED_REVIEW_ONLY"
def dispatch(*a,**k):raise RuntimeError("HOLD_EXTERNAL_ACTUAL_ROOT_ADAPTER_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_ROOT_BOOTSTRAP_UNBOUND")
