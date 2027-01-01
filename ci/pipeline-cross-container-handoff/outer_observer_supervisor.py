"""Outer root supervisor, separately launched observer before gated controller."""
import os,stat,subprocess,socket,selectors,time,hashlib,json,re
from handoff_contract import need,Hold
import observer_protocol as p
from observer_cli import GATE,migrate_exact,controller_path
from native_child import proc
from pid_cgroup_policy import stat_start,unified
from pidfd_observation import fdinfo_pid,poll_exited
from cgroup_parent import node,events,no_children,ident
from mount_controller import validate_complete,check_rows,dig,stage_window
from handoff_contract import verify
ACTUAL_GATE=None
ACTUAL_OBSERVER_LOADER_SHA=None
ACTUAL_CONTROLLER_LOADER_SHA=None
ACTUAL_OWNER_EXPIRY_WALL_NS=None
ACTUAL_WALL_ORIGIN_NS=None
ENV={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"}
PY="/usr/bin/python3.12"
def fdid(fd):
    s=os.fstat(fd);return s.st_dev,s.st_ino
def argv_fd(fd):return [str(fd),*(str(x) for x in fdid(fd))]
def create_outer(nonce,end,guard):
    need(time.monotonic_ns()<end)
    tab=proc("/proc/self/mountinfo",65536)
    rows=[l.split(b" ") for l in tab.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==b"/sys/fs/cgroup"]
    need(len(rows)==1 and rows[0][3]==b"/" and rows[0][rows[0].index(b"-")+1]==b"cgroup2")
    root=os.open("/sys/fs/cgroup",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC);fd=None
    try:
        rid=ident(root);need(rows[0][0]==str(rid[2]).encode())
        ctr=node(root,"cgroup.controllers",1024);sub=node(root,"cgroup.subtree_control",1024);name=controller_path(nonce)[1:]
        guard();need(time.monotonic_ns()<end);os.mkdir(name,0o755,dir_fd=root);guard()
        fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root);pi=ident(fd)
        need(pi[0]==rid[0] and pi[2]==rid[2] and pi[1]!=rid[1] and events(node(fd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and node(fd,"cgroup.procs",65536)==b"");no_children(fd)
        need(node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        ret=(root,fd,rid,pi,ctr,sub);root=None;fd=None;return ret
    finally:
        if fd is not None:os.close(fd)
        if root is not None:os.close(root)
def process(procobj):
    pid=procobj.pid;start=stat_start(proc("/proc/"+str(pid)+"/stat",4096),pid);fd=os.pidfd_open(pid,0)
    try:need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not poll_exited(fd));return pid,start,fd
    except BaseException:os.close(fd);raise
def pump_input(child,raw,end):
    need(type(raw)is bytes and 0<len(raw)<=384*1024)
    fd=child.stdin.fileno();os.set_blocking(fd,False);sel=selectors.DefaultSelector();sel.register(fd,selectors.EVENT_WRITE)
    try:
        off=0
        while off<len(raw):
            left=(end-time.monotonic_ns())/1e9;need(left>0)
            for _,_ in sel.select(min(0.1,left)):
                try:n=os.write(fd,raw[off:off+4096])
                except BlockingIOError:continue
                need(n>0);off+=n
    finally:sel.close();child.stdin.close()
def wait_output(child,pidfd,end,cap=65536):
    sel=selectors.DefaultSelector();out=bytearray();err=bytearray()
    try:
        for stream,buf in ((child.stdout,out),(child.stderr,err)):
            os.set_blocking(stream.fileno(),False);sel.register(stream,selectors.EVENT_READ,buf)
        while sel.get_map():
            left=(end-time.monotonic_ns())/1e9;need(left>0)
            for k,_ in sel.select(min(0.1,left)):
                try:b=os.read(k.fileobj.fileno(),min(4096,cap-len(k.data)+1))
                except BlockingIOError:continue
                if not b:sel.unregister(k.fileobj)
                else:k.data.extend(b);need(len(k.data)<=cap)
        left=(end-time.monotonic_ns())/1e9;need(left>0)
        rc=child.wait(timeout=left);need(poll_exited(pidfd))
        return bytes(out),dict(exit=rc,stdin_closed=True,stdout_eof=True,stderr_eof=True,owned_reaped=True,pidfd_exit=True,stderr_bytes=len(err))
    finally:sel.close();child.stdout.close();child.stderr.close()
def prevalidate_body(body,observed,g,now):
    need(type(body)is dict and set(body)=={"result","state"} and type(body["state"])is dict)
    state=body["state"];need(state.get("status")=="ROOT_HANDOFF_BODY_COMPLETE_EXTERNAL_CLOSURE_REQUIRED" and all(state.get(k) is True for k in ("writer_pass","reader_pass","unmount_verified","cgroup_parent_removed")))
    x=body["result"];need(type(x)is dict and set(x)=={"rows","views","closures","final_started_ns","final_deadline_ns","origin_ns","scope_sha256","nonce","authority"})
    scope=g["scope_sha256"];nonce=g["nonce"];need(x["scope_sha256"]==scope and x["nonce"]==nonce and x["authority"] is False)
    need(all(type(x[k])is int for k in ("final_started_ns","final_deadline_ns","origin_ns")) and g["origin_mono_ns"]<=x["origin_ns"]<=x["final_started_ns"]<=now<x["final_deadline_ns"]<=g["outer_deadline_ns"])
    need(x["final_deadline_ns"]==stage_window(x["origin_ns"],x["final_started_ns"],8,g["expiry_mono_ns"]))
    need(type(x["rows"])is list and len(x["rows"])==8 and check_rows(x["rows"],scope,nonce,x["origin_ns"],g["expiry_mono_ns"])=="NEXT_REVIEW_ONLY")
    need(x["rows"][-1]["end_ns"]<=x["final_started_ns"] and now+10**9<=min(x["final_deadline_ns"],x["final_started_ns"]+10*10**9))
    need(type(x["views"])is list and len(x["views"])==5 and type(x["closures"])is list and len(x["closures"])==2)
    views=[]
    for z in x["views"]:
        need(type(z)is dict and type(z.get("namespace"))is list);v=dict(z,namespace=tuple(z["namespace"]));views.append(v)
    cl=x["closures"];verify(views[0],views[1],cl[0],views[2],views[3],cl[1],views[4])
    need(type(observed)is dict and observed.get("role_count")==2 and type(observed.get("role_count"))is int and observed.get("scope")==scope and observed.get("nonce")==nonce and type(observed.get("observer_namespace"))is list and tuple(observed["observer_namespace"])==views[0]["namespace"])
    ro=observed.get("role_receipts");need(type(ro)is list and len(ro)==2 and all(type(r)is dict and set(r)=={"role","cid_sha256","child_sha256","closure_sha256"} for r in ro) and [r["role"] for r in ro]==["WRITER","READER"] and ro[0]["cid_sha256"]!=ro[1]["cid_sha256"] and all(p.h(r["cid_sha256"]) for r in ro))
    need(observed.get("host_view_sha256")==[views[j]["receipt_sha256"] for j in (0,2,4)])
    for row,v in zip((2,4,6),(views[0],views[2],views[4])):need(x["rows"][row]["evidence_sha256"]==v["receipt_sha256"])
    for j,row,idx in ((0,3,1),(1,5,3)):
        need(ro[j]["child_sha256"]==views[idx]["receipt_sha256"] and ro[j]["closure_sha256"]==cl[j]["terminal_sha256"] and x["rows"][row]["evidence_sha256"]==dig(dict(view_sha256=views[idx]["receipt_sha256"],closure_sha256=cl[j]["terminal_sha256"])))
    return x,views,cl
def ready_guard(g):
    need(ACTUAL_GATE is not None and p.sha(p.canon(g))==ACTUAL_GATE and type(ACTUAL_OWNER_EXPIRY_WALL_NS)is int and type(ACTUAL_WALL_ORIGIN_NS)is int)
    n=time.monotonic_ns();w=time.time_ns();origin=g["origin_mono_ns"]
    need(type(origin)is int and 0<=n-origin<=30*10**9 and g["outer_deadline_ns"]==origin+600*10**9 and g["expiry_mono_ns"]>=g["outer_deadline_ns"]+30*10**9 and w+30*10**9<=ACTUAL_OWNER_EXPIRY_WALL_NS and abs((w-ACTUAL_WALL_ORIGIN_NS)-(n-origin))<=2*10**9)
def dispatch(g,observer_loader,observer_bundle,controller_loader,controller_bundle):
    need(ACTUAL_GATE is not None and p.sha(p.canon(g))==ACTUAL_GATE and ACTUAL_OBSERVER_LOADER_SHA is not None and ACTUAL_CONTROLLER_LOADER_SHA is not None)
    need(p.sha(observer_loader.encode("ascii"))==ACTUAL_OBSERVER_LOADER_SHA and p.sha(controller_loader.encode("ascii"))==ACTUAL_CONTROLLER_LOADER_SHA)
    ready_guard(g);need(os.getuid()==os.geteuid()==0 and type(ACTUAL_OWNER_EXPIRY_WALL_NS)is int and type(ACTUAL_WALL_ORIGIN_NS)is int)
    origin=g["origin_mono_ns"];now=time.monotonic_ns();need(type(origin)is int and 0<=now-origin<=30*10**9 and g["outer_deadline_ns"]==origin+600*10**9 and g["expiry_mono_ns"]>=g["outer_deadline_ns"]+30*10**9)
    end=g["outer_deadline_ns"];nonce=g["nonce"];scope=g["scope_sha256"]
    def guard():
        n=time.monotonic_ns();w=time.time_ns();need(n<end and w+30*10**9<=ACTUAL_OWNER_EXPIRY_WALL_NS and abs((w-ACTUAL_WALL_ORIGIN_NS)-(n-origin))<=2*10**9)
    guard()
    guard();hold=create_outer(nonce,end,guard);guard();root,cgfd,rid,pi,ctr,sub=hold
    ctrl_a,ctrl_b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    role_a,role_b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    observer=None;controller=None;opfd=None;cpfd=None;go_r=None;go_w=None
    try:
        # Exact observer outside dedicated controller cgroup, launched first.
        oargs=[PY,"-I","-B","-S","-c",observer_loader,p.sha(observer_bundle),ACTUAL_GATE,*argv_fd(ctrl_b.fileno()),*argv_fd(role_b.fileno()),*argv_fd(cgfd)]
        guard();observer=subprocess.Popen(oargs,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env=ENV,close_fds=True,pass_fds=(ctrl_b.fileno(),role_b.fileno(),cgfd))
        opid,ostart,opfd=process(observer);need(unified(proc("/proc/"+str(opid)+"/cgroup",1024))!=controller_path(nonce))
        ctrl_b.close();role_b.close();pump_input(observer,observer_bundle,end)
        ready,_=p.receive(ctrl_a,end);need(ready==dict(scope=scope,nonce=nonce,status="OBSERVER_READY"))
        go_r,go_w=os.pipe2(os.O_CLOEXEC)
        argv=["/usr/bin/unshare","--mount","--propagation","private","--",PY,"-I","-B","-S","-c",controller_loader,p.sha(controller_bundle),ACTUAL_GATE,*argv_fd(role_a.fileno())]
        ah=p.sha(json.dumps(argv,separators=(",",":"),ensure_ascii=True).encode("ascii"))
        guard();controller=subprocess.Popen([PY,"-I","-B","-S","-c",GATE,str(go_r),ah,*argv],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env=ENV,close_fds=True,pass_fds=(go_r,role_a.fileno()))
        os.close(go_r);go_r=None
        cpid,cstart,cpfd=process(controller);guard();migrate_exact(cgfd,cpid,controller_path(nonce))
        need(stat_start(proc("/proc/"+str(cpid)+"/stat",4096),cpid)==cstart)
        p.send(ctrl_a,dict(scope=scope,nonce=nonce,status="BIND_CONTROLLER",pid=cpid,start=cstart),end)
        ack,_=p.receive(ctrl_a,end);need(ack==dict(scope=scope,nonce=nonce,status="CONTROLLER_BOUND"))
        guard();need(os.write(go_w,b"G")==1);os.close(go_w);go_w=None;role_a.close();pump_input(controller,controller_bundle,end)
        raw,closed=wait_output(controller,cpfd,end);need(closed["exit"]==0)
        p.send(ctrl_a,dict(scope=scope,nonce=nonce,status="VERIFY_CONTROLLER_TERMINAL",terminal_sha256=p.sha(raw),closure=closed),end)
        result,_=p.receive(ctrl_a,end);need(type(result)is dict and result.get("scope")==scope and result.get("nonce")==nonce and result.get("status")=="OUTER_CONTROLLER_CGROUP_EMPTY" and result.get("controller_terminal_sha256")==p.sha(raw) and result.get("role_count")==2)
        obsraw,obsclosed=wait_output(observer,opfd,end);need(obsclosed["exit"]==0)
        need(ident(root)==rid and ident(cgfd)==pi and events(node(cgfd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and node(cgfd,"cgroup.procs",65536)==b"")
        no_children(cgfd);need(node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        need(p.decode(obsraw)==result)
        body=p.decode(raw);x,views,closures=prevalidate_body(body,result,g,time.monotonic_ns())
        final_start=x["final_started_ns"];final_deadline=min(x["final_deadline_ns"],final_start+10*10**9)
        guard();need(time.monotonic_ns()+10**9<=final_deadline);os.rmdir(controller_path(nonce)[1:],dir_fd=root);guard()
        try:os.stat(controller_path(nonce)[1:],dir_fd=root,follow_symlinks=False)
        except FileNotFoundError:pass
        else:raise Hold("HOLD_OUTER_PARENT_REMOVE")
        need(ident(root)==rid and node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        final_end=time.monotonic_ns();need(final_start<=final_end<=final_deadline)
        need(tuple(result["observer_namespace"])==views[0]["namespace"])
        outer_receipt=dict(controller_body_sha256=p.sha(raw),observer_terminal_sha256=p.sha(obsraw),controller_closure=closed,observer_closure=obsclosed,outer_cgroup_empty=True,outer_cgroup_removed=True,final_end_ns=final_end)
        terminal_sha=p.sha(p.canon(outer_receipt))
        host=dict(mount_parent_identity_verified=True,mount_namespace=views[0]["namespace"],same_namespace_continuity=True,ordinary_umount_verified=True,underlying_identity_unchanged=True,owned_root_controller_reaped=True,no_unknown_children=True,terminal_sha256=terminal_sha)
        rows=x["rows"];rows.append(dict(phase="FINAL",scope_sha256=scope,nonce=nonce,start_ns=final_start,end_ns=final_end,status="PASS",evidence_sha256=terminal_sha))
        proof=validate_complete(rows,scope,nonce,x["origin_ns"],g["expiry_mono_ns"],tuple(views),tuple(closures),host)
        return dict(status="FICTIONAL_HANDOFF_EXTERNAL_REVIEW_REQUIRED",controller_body_sha256=p.sha(raw),observer_terminal_sha256=p.sha(obsraw),outer_receipt_sha256=terminal_sha,authority=False)
    finally:
        # No kill/container/force cleanup on uncertain role/outer closure.
        # External hard cutoff must cover unknown process lifetime.
        for f in (go_r,go_w,opfd,cpfd,cgfd,root):
            if f is not None:os.close(f)
        for q in (ctrl_a,ctrl_b,role_a,role_b):q.close()
