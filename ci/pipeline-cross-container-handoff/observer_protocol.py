"""Private exact local sequenced AF_UNIX packet protocol; no network."""
import base64,hashlib,json,os,re,socket,stat
from handoff_contract import need,Hold
CAP=192*1024
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def pack(x,depth=0):
    need(depth<=12)
    if type(x)is bytes:return {"$bytes":base64.b64encode(x).decode("ascii")}
    if type(x)is tuple:return {"$tuple":[pack(v,depth+1) for v in x]}
    if type(x)is list:return [pack(v,depth+1) for v in x]
    if type(x)is dict:
        need(all(type(k)is str and not k.startswith("$") for k in x));return {k:pack(v,depth+1) for k,v in x.items()}
    need(x is None or type(x) in (str,int,bool));return x
def unpack(x,depth=0):
    need(depth<=12)
    if type(x)is dict:
        if set(x)=={"$bytes"}:
            s=x["$bytes"];need(type(s)is str);v=base64.b64decode(s,validate=True);need(base64.b64encode(v).decode("ascii")==s);return v
        if set(x)=={"$tuple"}:need(type(x["$tuple"])is list);return tuple(unpack(v,depth+1) for v in x["$tuple"])
        need(all(type(k)is str and not k.startswith("$") for k in x));return {k:unpack(v,depth+1) for k,v in x.items()}
    if type(x)is list:return [unpack(v,depth+1) for v in x]
    need(x is None or type(x) in (str,int,bool));return x
def decode(raw):
    need(type(raw)is bytes and 0<len(raw)<=CAP and raw.endswith(b"\n"))
    def pairs(p):
        d={}
        for k,v in p:need(k not in d);d[k]=v
        return d
    def bad(v):raise Hold("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad);need(raw==canon(x));return x
def attach(fd,identity):
    need(type(fd)is int and 3<=fd<=65535 and type(identity)is tuple and len(identity)==2 and all(type(x)is int and x>0 for x in identity))
    s=os.fstat(fd);need(stat.S_ISSOCK(s.st_mode) and (s.st_dev,s.st_ino)==identity)
    q=socket.socket(fileno=fd);need(q.family==socket.AF_UNIX and q.getsockopt(socket.SOL_SOCKET,socket.SO_TYPE)==socket.SOCK_SEQPACKET and q.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF)>=CAP+4096 and q.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF)>=CAP+4096)
    return q
def send(q,x,deadline_ns):
    import time
    raw=canon(x);need(len(raw)<=CAP);left=(deadline_ns-time.monotonic_ns())/1e9;need(left>0)
    q.settimeout(left);need(q.send(raw)==len(raw));return sha(raw)
def receive(q,deadline_ns):
    import time
    left=(deadline_ns-time.monotonic_ns())/1e9;need(left>0);q.settimeout(left)
    raw,anc,flags,_=q.recvmsg(CAP+1,0);need(not anc and not flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC) and len(raw)<=CAP)
    return decode(raw),sha(raw)
def request(scope,nonce,seq,op,args,end):
    need(h(scope) and h(nonce) and type(seq)is int and 0<=seq<2048 and type(op)is str and re.fullmatch(r"[A-Z_]{1,48}",op) and type(end)is int and end>0)
    return dict(scope=scope,nonce=nonce,seq=seq,op=op,args=pack(args),deadline_ns=end)
def check_request(x,scope,nonce,seq):
    need(type(x)is dict and set(x)=={"scope","nonce","seq","op","args","deadline_ns"})
    need(type(x["seq"])is int and x["seq"]==seq and x["scope"]==scope and x["nonce"]==nonce and request(scope,nonce,seq,x["op"],unpack(x["args"]),x["deadline_ns"])==x)
    return x["op"],unpack(x["args"]),x["deadline_ns"]
def response(qsha,scope,nonce,seq,op,status,result):
    need(h(qsha) and status in ("PASS","HOLD"))
    return dict(scope=scope,nonce=nonce,seq=seq,op=op,request_sha256=qsha,status=status,result=pack(result))
def check_response(x,qsha,scope,nonce,seq,op):
    need(type(x)is dict and set(x)=={"scope","nonce","seq","op","request_sha256","status","result"} and x["scope"]==scope and x["nonce"]==nonce and type(x["seq"])is int and x["seq"]==seq and x["op"]==op and x["request_sha256"]==qsha and x["status"]=="PASS")
    return unpack(x["result"])
