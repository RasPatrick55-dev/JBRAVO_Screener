"""One private local AF_UNIX READY/PIDFD/GO handshake. Actual scope unset."""
import array,hashlib,json,os,re,socket,stat,struct,time
ACTUAL_SCOPE=None
NS_GET_NSTYPE=0xB703
CAP=8192
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_OUTER_READY")
def h(v):return type(v)is str and re.fullmatch(r"[a-f0-9]{64}",v) is not None
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def decode(raw):
    need(type(raw)is bytes and 0<len(raw)<=CAP and raw.endswith(b"\n"))
    def pairs(v):
        d={}
        for k,x in v:need(k not in d);d[k]=x
        return d
    def bad(v):raise Hold("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad);need(raw==canon(x));return x
def paths(nonce):
    need(h(nonce));d="/tmp/jbravo-handoff-ready-"+nonce;return d,d+"/ready.sock"
def proc_identity(pid):
    need(type(pid)is int and pid>0)
    path="/proc/"+str(pid)+"/stat";fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        raw=os.read(fd,4097);need(0<len(raw)<=4096 and os.read(fd,1)==b"" and raw.startswith(str(pid).encode()+b" (") and raw.endswith(b"\n"))
        a=raw.rfind(b")");f=raw[a+2:].split();need(a>0 and len(f)>=20 and re.fullmatch(rb"[0-9]+",f[1]) and re.fullmatch(rb"[1-9][0-9]*",f[19]));return int(f[1]),int(f[19])
    finally:os.close(fd)
def start_of(pid):return proc_identity(pid)[1]
def exact_lineage(pid,start,sudo_pid,sudo_start,read=proc_identity):
    need(all(type(v)is int and v>0 for v in (pid,start,sudo_pid,sudo_start)))
    seen=set();chain=[];current=pid
    for _ in range(8):
        need(current>0 and current not in seen);seen.add(current)
        par,st=read(current);need(type(par)is int and type(st)is int and st>0)
        chain.append((current,par,st))
        if current==pid:need(st==start)
        if current==sudo_pid:
            need(st==sudo_start and all(read(p)==(q,t) for p,q,t in chain));return tuple(chain)
        current=par
    raise Hold("HOLD_OUTER_LINEAGE")
class RetainedReady:
    def __init__(self):
        self.pidfd=None;self.pid=None;self.start=None;self.lineage=None;self.go_attempted=False;self.go_issued=False;self.go_status="NOT_ATTEMPTED"
    def accept(self,pfd,pid,start,lineage):
        need(self.pidfd is None and self.go_attempted is False and type(pfd)is int and pfd>=3 and type(lineage)is tuple and lineage)
        self.pidfd=pfd;self.pid=pid;self.start=start;self.lineage=lineage
    def attempted(self):
        need(self.pidfd is not None and self.go_attempted is False);self.go_attempted=True;self.go_status="UNKNOWN"
    def issued(self):
        need(self.go_attempted is True and self.go_status=="UNKNOWN");self.go_issued=True;self.go_status="ISSUED"
    def close(self):
        if self.pidfd is not None:os.close(self.pidfd);self.pidfd=None
def ident(fd):
    s=os.fstat(fd);return s.st_dev,s.st_ino
def nstype(fd,kind):
    import fcntl
    expected={"mnt":0x00020000,"pid":0x20000000}[kind]
    need(fcntl.ioctl(fd,NS_GET_NSTYPE)==expected);return ident(fd)
def own_ns():
    f=[]
    try:
        for k in ("mnt","pid"):f.append(os.open("/proc/self/ns/"+k,os.O_RDONLY|os.O_CLOEXEC))
        return tuple(f)
    except BaseException:
        for x in f:os.close(x)
        raise
def peer(q):
    raw=q.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,struct.calcsize("3i"));need(len(raw)==struct.calcsize("3i"))
    p,u,g=struct.unpack("3i",raw);need(p>0 and u>=0 and g>=0);return p,u,g
def dstat(nonce,uid,gid):
    d,path=paths(nonce);tmp=os.lstat("/tmp");need(stat.S_ISDIR(tmp.st_mode) and tmp.st_uid==tmp.st_gid==0 and stat.S_IMODE(tmp.st_mode)==0o1777)
    s=os.lstat(d);need(stat.S_ISDIR(s.st_mode) and s.st_uid==uid and s.st_gid==gid and stat.S_IMODE(s.st_mode)==0o700 and os.path.realpath(d)==d)
    return (s.st_dev,s.st_ino,s.st_uid,s.st_gid),path
def socket_stat(path,uid,gid):
    s=os.lstat(path);need(stat.S_ISSOCK(s.st_mode) and s.st_uid==uid and s.st_gid==gid and stat.S_IMODE(s.st_mode)==0o600);return s.st_dev,s.st_ino
def remaining(end):
    v=(end-time.monotonic_ns())/1e9;need(v>0);return v
def validate_ready(raw,scope,nonce,gate_sha,bundle_sha,pid,start):
    x=decode(raw);need(type(x)is dict and set(x)=={"schema","scope","nonce","gate_sha256","bundle_sha256","root_pid","root_start","operation_started"})
    need(x["schema"]=="OUTER_ROOT_READY_R001" and x["scope"]==scope and x["nonce"]==nonce and x["gate_sha256"]==gate_sha and x["bundle_sha256"]==bundle_sha and type(x["root_pid"])is int and x["root_pid"]==pid and type(x["root_start"])is int and x["root_start"]==start and x["operation_started"] is False)
    return x
def root_ready(g,gate_sha,bundle_sha,parent_pid,parent_start,end):
    need(ACTUAL_SCOPE is not None and g["scope_sha256"]==ACTUAL_SCOPE and os.geteuid()==os.getuid()==os.getegid()==os.getgid()==0)
    nonce=g["nonce"];d,path=paths(nonce);a=os.lstat(d);need(a.st_uid>0)
    di,path=dstat(nonce,a.st_uid,a.st_gid);si=socket_stat(path,a.st_uid,a.st_gid)
    q=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET);fds=[]
    try:
        q.settimeout(remaining(end));q.connect(path);pid,uid,gid=peer(q)
        need(pid==parent_pid and start_of(pid)==parent_start and uid==a.st_uid and gid==a.st_gid and dstat(nonce,uid,gid)[0]==di and socket_stat(path,uid,gid)==si)
        fds=own_ns();nstype(fds[0],"mnt");nstype(fds[1],"pid")
        msg=canon(dict(schema="OUTER_ROOT_READY_R001",scope=g["scope_sha256"],nonce=nonce,gate_sha256=gate_sha,bundle_sha256=bundle_sha,root_pid=os.getpid(),root_start=start_of(os.getpid()),operation_started=False))
        q.settimeout(remaining(end));need(q.sendmsg([msg],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array("i",fds))])==len(msg))
        q.settimeout(remaining(end));raw,anc,flags,_=q.recvmsg(2,0);need(raw==b"G" and not anc and not flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC) and remaining(end)>0)
        need(peer(q)==(pid,uid,gid) and start_of(pid)==parent_start)
    finally:
        for f in fds:os.close(f)
        q.close()
def listener(scope,nonce,end):
    need(ACTUAL_SCOPE is not None and scope==ACTUAL_SCOPE and os.geteuid()==os.getuid() and os.getuid()>0)
    d,path=paths(nonce);remaining(end);os.mkdir(d,0o700);uid=os.getuid();gid=os.getgid();di,path=dstat(nonce,uid,gid)
    q=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    try:
        remaining(end);q.bind(path);os.chmod(path,0o600);si=socket_stat(path,uid,gid);q.listen(1);return q,di,si
    except BaseException:q.close();raise
def issue_go(retained,c,end,guard):
    need(type(retained)is RetainedReady and retained.pidfd is not None and retained.go_attempted is False)
    c.settimeout(remaining(end));retained.attempted();need(c.send(b"G")==1);retained.issued();guard()
def parent_go(listener_state,scope,nonce,gate_sha,bundle_sha,end,guard,sudo_pid,sudo_start,retained):
    need(ACTUAL_SCOPE is not None and scope==ACTUAL_SCOPE and type(retained)is RetainedReady and retained.pidfd is None and retained.go_attempted is False)
    q,di,si=listener_state;uid=os.getuid();gid=os.getgid();_,path=paths(nonce)
    need(dstat(nonce,uid,gid)[0]==di and socket_stat(path,uid,gid)==si)
    q.settimeout(remaining(end));c,_=q.accept();fds=[];mine=[];pfd=None
    try:
        pid,pu,pg=peer(c);need(pu==pg==0);start=start_of(pid);pfd=os.pidfd_open(pid,0)
        def fd_pid():
            f=os.open("/proc/self/fdinfo/"+str(pfd),os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
            try:
                raw=os.read(f,1025);need(0<len(raw)<=1024 and os.read(f,1)==b"")
                vals=[l[len(b"Pid:"):].strip() for l in raw.splitlines() if l.startswith(b"Pid:")];need(vals==[str(pid).encode("ascii")])
            finally:os.close(f)
        fd_pid()
        c.settimeout(remaining(end));raw,anc,flags,_=c.recvmsg(CAP+1,socket.CMSG_SPACE(2*array.array("i").itemsize),socket.MSG_CMSG_CLOEXEC)
        # Close all received descriptors even in malformed messages.
        for lvl,typ,data in anc:
            if lvl==socket.SOL_SOCKET and typ==socket.SCM_RIGHTS:
                arr=array.array("i");arr.frombytes(data[:len(data)-len(data)%arr.itemsize]);fds.extend(arr)
        need(not flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC) and len(anc)==1 and anc[0][0:2]==(socket.SOL_SOCKET,socket.SCM_RIGHTS) and len(fds)==2 and all(not os.get_inheritable(x) for x in fds))
        validate_ready(raw,scope,nonce,gate_sha,bundle_sha,pid,start)
        mine=own_ns()
        for j,k in enumerate(("mnt","pid")):need(nstype(fds[j],k)==nstype(mine[j],k))
        import select
        poll=select.poll();poll.register(pfd,select.POLLIN);need(not poll.poll(0) and peer(c)==(pid,0,0) and start_of(pid)==start and dstat(nonce,uid,gid)[0]==di and socket_stat(path,uid,gid)==si)
        fd_pid();lineage=exact_lineage(pid,start,sudo_pid,sudo_start);guard()
        # Transfer ownership BEFORE any GO attempt. Caller retains exact
        # PIDFD through sudo/root closure even if send/postguard is ambiguous.
        retained.accept(pfd,pid,start,lineage);pfd=None
        issue_go(retained,c,end,guard)
        return retained
    finally:
        for f in (*fds,*mine):os.close(f)
        if pfd is not None:os.close(pfd)
        c.close();q.close()
