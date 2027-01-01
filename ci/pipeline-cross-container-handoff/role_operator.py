"""Inert two-role operator seam. No actual command executor or root mount.
Only exact synthetic scripted port callable while real adapter unbound.
"""
import hashlib,json,re
from handoff_contract import need,close,Hold
from oci_roles import role_args,check_before,check_spec,parse_child
ACTUAL_SEAL=None
ACTUAL_PORT_TYPE=None
NS=10**9
FORWARD=60*NS
TOTAL=70*NS
START_RESERVE=50*NS
RECONCILE=10*NS

def canonical(x):return json.dumps(x,separators=(",",":"),sort_keys=True,ensure_ascii=True,allow_nan=False).encode("ascii")
def sha(b):return hashlib.sha256(b).hexdigest()
def cid_of(raw):
    need(type(raw)is bytes and 0<len(raw)<=32768)
    cid=raw.decode("ascii").strip();need(re.fullmatch(r"[a-f0-9]{64}",cid) is not None);return cid

def rc(raw):
    need(type(raw)is bytes and 0<len(raw)<=32)
    s=raw.decode("ascii").strip();need(re.fullmatch(r"[0-9]{1,3}",s) is not None and int(s)<=255);return int(s)
def terminal(x,cid):
    need(type(x)is dict and x.get("Id")==cid and type(x.get("State")) is dict)
    s=x["State"];need(s.get("Running") is False and s.get("Restarting") is False and type(s.get("Pid")) is int and s["Pid"]==0 and s.get("Status")=="exited" and type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255)
    return s

def command_projection(d):
    need(type(d)is dict)
    result=d.get("result");need(type(result)is str and result in ("RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED","DEADLINE_BEFORE_COMMAND"))
    out={"result":result}
    for k in ("returncode","stdout_bytes","stderr_bytes"):
        v=d.get(k);need(v is None or (type(v)is int and -(2**31)<=v<2**31 and (k=="returncode" or v>=0)));out[k]=v
    v=d.get("output_cap_ok");need(v is None or type(v)is bool);out["output_cap_ok"]=v
    return out

def command_ok(d):
    need(type(d)is dict and d.get("result")=="RETURNED_ZERO" and type(d.get("returncode")) is int and d["returncode"]==0 and d.get("output_cap_ok") is True)
    for k in ("stdout_bytes","stderr_bytes"):need(type(d.get(k)) is int and 0<=d[k]<=32768)

class FixturePort:
    """Strictly local scripted replies; no callbacks, subprocess, paths or I/O.
    Future real port must be deliberately bound by separately reviewed source.
    """
    def __init__(self,replies,now_ns):
        need(type(replies)is list and type(now_ns)is int and now_ns>=0)
        self.replies=list(replies);self.now=now_ns;self.calls=[];self.clock_reads=0;self.clock_fault=None
        self.guard_fault=False
        self.graph="/private/graph";self.expected_policy={"defaultAction":"SCMP_ACT_ERRNO","defaultErrnoRet":1,"architectures":["SCMP_ARCH_X86_64"],"syscalls":[]}
    def now_ns(self):
        self.clock_reads+=1
        if type(self.clock_fault)is tuple and self.clock_reads==self.clock_fault[0]:
            if self.clock_fault[1]=="EXCEPTION":raise Hold("FIXTURE_CLOCK_ERROR")
            if self.clock_fault[1]=="REGRESSION":return -1
        return self.now
    def take(self,kind):
        self.calls.append(kind);need(bool(self.replies));tag,value,elapsed=self.replies.pop(0)
        need(tag==kind and type(elapsed)is int and elapsed>=0);self.now+=elapsed
        if value=="HOLD":raise Hold("FIXTURE_HOLD")
        return value
    def guard(self,kind,deadline,reserve):
        need(self.now+reserve<=deadline);self.calls.append("GUARD_"+kind)
        if self.guard_fault and kind=="RECONCILE":raise Hold("FIXTURE_RECONCILE_GUARD")
    def create(self,args,end):return self.take("CREATE")
    def inspect(self,cid,end):return self.take("INSPECT")
    def init(self,cid,end):return self.take("INIT")
    def spec(self,x,cid,end):return self.take("SPEC")
    def start(self,cid,end):return self.take("START")
    def wait(self,cid,end):return self.take("WAIT")
    def logs(self,cid,end):return self.take("LOGS")
    def closure(self,cid,end):return self.take("CLOSURE")
    def reconcile(self,cid,end):return self.take("RECONCILE")
    def static_dir(self,cid):
        from pathlib import PurePosixPath
        return PurePosixPath("/private/static")
    def run_dir(self,cid):
        from pathlib import PurePosixPath
        return PurePosixPath("/private/run")
    def bundle(self,cid):
        from pathlib import PurePosixPath
        return PurePosixPath("/private/bundle")
    def verify_policy(self,x):need(x==self.expected_policy);return "d"*64

def run_role(port,profile,review_dir,nonce,role,scope_sha,child_gate_sha,origin_ns,expiry_mono_ns,state):
    # No actual route admission until a frozen separately approved successor
    # explicitly binds exact root-local adapter type and genuine owner seal.
    fixture=type(port)is FixturePort
    need(fixture or (ACTUAL_SEAL is not None and scope_sha==ACTUAL_SEAL and ACTUAL_PORT_TYPE is not None and type(port)is ACTUAL_PORT_TYPE))
    need(role in ("WRITER","READER") and type(scope_sha)is str and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
    need(type(child_gate_sha)is str and re.fullmatch(r"[a-f0-9]{64}",child_gate_sha) is not None and child_gate_sha!=scope_sha)
    need(type(state)is dict and not state and type(origin_ns)is int and type(expiry_mono_ns)is int and origin_ns>=0 and origin_ns+TOTAL+30*NS<=expiry_mono_ns)
    try:
        initial=port.now_ns();need(type(initial)is int and origin_ns<=initial<origin_ns+NS)
    except Exception:raise Hold("HOLD_INITIAL_CLOCK")
    end=origin_ns+TOTAL;forward=end-RECONCILE
    state.update(role=role,stage="ADMISSION",status="HOLD_NO_RETRY",created=False,closure="UNKNOWN",child_receipt_sha256=None,operational_authority=False,fixture_only=fixture)
    cid=None;closed=False;last_ns=initial;clock_broken=False
    def checked_now():
        nonlocal last_ns,clock_broken
        if clock_broken:raise Hold("HOLD_CLOCK")
        try:
            n=port.now_ns();need(type(n)is int and last_ns<=n)
        except Exception:
            clock_broken=True;state["clock_status"]="UNKNOWN_OR_REGRESSED";raise Hold("HOLD_CLOCK")
        last_ns=n;return n
    def guard(stage,reserve=NS):
        state["stage"]=stage
        if not fixture:port.last_command=None;port.checkpoint=None;port.parent_observation=None
        need(checked_now()+reserve<=forward and end+30*NS<=expiry_mono_ns)
        port.guard(stage,forward,reserve);need(checked_now()+reserve<=forward)
    def finish_window():need(checked_now()<=forward)
    try:
        name,args,tail=role_args(profile,review_dir,nonce,role,scope_sha,child_gate_sha)
        guard("CREATE");state["created"]=None;raw,d=port.create(args,forward);state["create_command"]=command_projection(d);command_ok(d);finish_window();cid=cid_of(raw);state["created"]=True
        guard("INSPECT_PRESTART");x=port.inspect(cid,forward);finish_window();check_before(port,x,cid,name,None)
        guard("INIT");d=port.init(cid,forward);state["init_command"]=command_projection(d);command_ok(d);finish_window()
        guard("OCI_SPEC");x=port.inspect(cid,forward);need(x.get("Id")==cid);spec=port.spec(x,cid,forward);finish_window()
        obs={};state["oci"]=obs;state["policy_sha256"]=check_spec(port,spec,cid,review_dir,nonce,role,scope_sha,child_gate_sha,tail,obs)
        # 45s native timeout plus five seconds for terminal observation; no
        # start after reserve is insufficient. Scope/clock recheck is external.
        guard("START",START_RESERVE);d=port.start(cid,forward);state["start_command"]=command_projection(d);command_ok(d);finish_window()
        guard("WAIT");wait=rc(port.wait(cid,forward));finish_window()
        guard("INSPECT_TERMINAL");s=terminal(port.inspect(cid,forward),cid);finish_window();need(s["ExitCode"]==wait)
        state.update(wait_exit=wait,inspect_exit=s["ExitCode"],closure="EXITED_PID0_ONLY")
        # Independent external closure proof, not inferred from PID0. Exact
        # owner cgroup/descendants/launcher evidence must be validated by port.
        guard("CLOSURE");cl=port.closure(cid,forward);finish_window();close(cl);need(wait==0 and s.get("OOMKilled") is False);closed=True
        state["closure"]="INDEPENDENT_ROLE_CLOSURE_VERIFIED";state["closure_sha256"]=cl["terminal_sha256"]
        guard("CHILD_RECEIPT");raw=port.logs(cid,forward);finish_window();v=parse_child(raw,scope_sha,role,wait)
        state.update(stage="TERMINAL",status="FICTIONAL_ROLE_PASS",child_receipt_sha256=v["receipt_sha256"])
        # Return raw only to private controller; public state excludes CID,
        # raw child, device/inode/namespace and arbitrary exception data.
        return raw,v,cl
    except Exception:
        if not fixture:
            state["last_command_at_hold"]=port.last_command;state["port_checkpoint"]=port.checkpoint;state["parent_observation"]=port.parent_observation
            state["first_observer_failure"]=port.observer.last_observer_failure
        # At most one exact-known-ID bounded reconciliation, no name lookup,
        # retry, removal, mount cleanup or infer closure on failed read.
        if cid is not None and not closed and not clock_broken:
            try:
                # Fresh monotonic and external source/clock/identity guard;
                # read-only reconciliation only, never kill/start/remove.
                need(checked_now()+NS<=end and end+30*NS<=expiry_mono_ns)
                port.guard("RECONCILE",end,NS);need(checked_now()+NS<=end)
                r=port.reconcile(cid,end);need(checked_now()<=end)
                if type(r)is dict and r.get("status")=="EXACT_ID_RECONCILIATION_OBSERVED":state["reconciliation"]="OBSERVED_NOT_PASS"
                else:state["reconciliation"]="UNKNOWN"
            except Exception:state["reconciliation"]="UNKNOWN"
        elif clock_broken:state["reconciliation"]="NOT_ADMITTED_CLOCK_HOLD"
        raise Hold("HOLD_ROLE_NO_RETRY")

def dispatch(*args,**kwargs):raise Hold("HOLD_REAL_ROLE_ADAPTER_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_ROLE_OPERATOR_UNBOUND")
