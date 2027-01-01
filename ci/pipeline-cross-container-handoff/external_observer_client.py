"""Exact controller-side observer client. Actual FD comes only from outer launcher."""
from handoff_contract import need
import observer_protocol as p
from observer_commands import identify
ACTUAL_SEAL=None
class ObserverClient:
    def __init__(self,g,fd,identity):
        need(ACTUAL_SEAL is not None and g["scope_sha256"]==ACTUAL_SEAL)
        self.scope=g["scope_sha256"];self.nonce=g["nonce"];self.expiry=g["expiry_mono_ns"];self.seq=0;self.sock=p.attach(fd,identity);self.wd=None;self.child_sha=None;self.last_cli_failure=None;self.last_observer_failure=None
    def call(self,op,args,end):
        self.last_observer_failure=None
        need(type(end)is int and end+30*10**9<=self.expiry)
        q=p.request(self.scope,self.nonce,self.seq,op,args,end);qsha=p.send(self.sock,q,end)
        x,_=p.receive(self.sock,end)
        if type(x)is dict and x.get("status")=="HOLD":
            # Verify exact request bindings with existing shape checker;
            # never accept HOLD as PASS or increment seq.
            v=p.check_response(dict(x,status="PASS"),qsha,self.scope,self.nonce,self.seq,op)
            need(type(v)is dict and set(v)=={"cli","operation","checkpoint","guard"} and v["operation"]==op)
            self.last_observer_failure=v
            if op=="CLI":self.last_cli_failure=v["cli"]
            raise RuntimeError("HOLD_OBSERVER_CLI")
        v=p.check_response(x,qsha,self.scope,self.nonce,self.seq,op)
        self.seq+=1;return v
    def bind_engine(self,wd,scope,end):
        need(self.wd is None and scope==self.scope);self.call("BIND_ENGINE",(wd,scope),end);self.wd=wd
    def command(self,args,deadline,cap=32768,diag=None):
        self.last_cli_failure=None
        end=int(deadline*10**9);need(self.wd is not None)
        if diag is not None:diag["client_stage"]="ARGV_IDENTIFY"
        q=identify(args,cap,self.wd,self.nonce,self.scope,self.child_sha)
        if diag is not None:diag["client_stage"]="OBSERVER_REQUEST"
        try:x=self.call("CLI",(q,),end)
        except Exception:
            if diag is not None:diag["observer_failure"]=self.last_cli_failure
            raise
        if diag is not None:diag["client_stage"]="OBSERVER_RESPONSE"
        need(type(x)is dict and set(x)=={"raw","diagnostic"} and type(x["raw"])is bytes and type(x["diagnostic"])is dict)
        if diag is not None:
            # Success is the original exact native diagnostic, not mixed with
            # client-only transport markers; MOUNT/UMOUNT_RECEIPT compare it.
            diag.pop("client_stage",None);diag.update(x["diagnostic"])
        return x["raw"]
    def verify_child_scope(self,*a):
        x=self.call("VERIFY_CHILD_SCOPE",a[:-1],a[-1]);self.child_sha=a[-2];return x
    def bind_current_root_namespace(self,*a):return self.call("BIND_ROOT_NAMESPACE",a[:-1],a[-1])
    def guard_clock_and_owner(self,stage,end,reserve):return self.call("GUARD",(stage,reserve),end)
    def verify_root_tools_and_owner(self,*a):return self.call("VERIFY_ROOT_TOOLS",a[:-1],a[-1])
    def root_preflight(self,*a):return self.call("ROOT_PREFLIGHT",a[:-1],a[-1])
    def record_mount_intent(self,*a):return self.call("MOUNT_INTENT",a[:-1],a[-1])
    def capture_mount_command(self,*a):return self.call("MOUNT_RECEIPT",a[:-1],a[-1])
    def compare_host_view(self,*a):return self.call("HOST_VIEW",a[:-1],a[-1])
    def record_unmount_intent(self,*a):return self.call("UMOUNT_INTENT",a[:-1],a[-1])
    def capture_unmount(self,*a):return self.call("UMOUNT_RECEIPT",a[:-1],a[-1])
    def verify_root_post(self,*a):return self.call("ROOT_POST",a[:-1],a[-1])
    def resolve_cgroup(self,*a):return self.call("CGROUP_MAPPING",a[:-1],a[-1])
    def capture_pre_cgroup(self,*a):return self.call("CGROUP_PRE",a[:-1],a[-1])
    def capture_post_and_owned(self,*a):return self.call("CGROUP_POST",a[:-1],a[-1])
    def record_cgroup_parent_intent(self,*a):return self.call("CGROUP_PARENT_INTENT",a[:-1],a[-1])
    def record_cgroup_control_intent(self,*a):return self.call("CGROUP_CONTROL_INTENT",a[:-1],a[-1])
    def capture_cgroup_parent_ready(self,*a):return self.call("CGROUP_PARENT_READY",a[:-1],a[-1])
    def record_cgroup_parent_remove_intent(self,*a):return self.call("CGROUP_PARENT_REMOVE_INTENT",a[:-1],a[-1])
    def close(self):self.sock.close()
def connect(g,fd,identity):return ObserverClient(g,fd,identity)
