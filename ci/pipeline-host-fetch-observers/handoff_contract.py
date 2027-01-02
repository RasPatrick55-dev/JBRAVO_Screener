"""Inert fictional-only cross-mount handoff evidence contract. No host operations."""
import hashlib,json,re
ACTUAL_SEAL=None
PAYLOAD=b"JBRAVO synthetic handoff fixture v1\n"
PAY_SHA=hashlib.sha256(PAYLOAD).hexdigest()
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_NO_RETRY")
def h(v):return type(v)is str and re.fullmatch(r"[a-f0-9]{64}",v) is not None
def ns(v):return type(v)is tuple and len(v)==2 and all(type(i)is int and i>0 for i in v)
def shape(x,k):need(type(x)is dict and set(x)==set(k))
def bind(x):
    shape(x,("device","inode","uid","gid","mode"))
    need(all(type(x[k])is int and x[k]>0 for k in ("device","inode")))
    need(type(x["uid"])is int and type(x["gid"])is int and (x["uid"],x["gid"])==(65532,65532))
    need(type(x["mode"])is int and x["mode"]==0o700)
def file(x):
    shape(x,("device","inode","uid","gid","mode","nlink","bytes","sha256"))
    need(all(type(x[k])is int and x[k]>0 for k in ("device","inode")))
    need(all(type(x[k])is int for k in ("uid","gid","mode","nlink","bytes")))
    need((x["uid"],x["gid"],x["mode"],x["nlink"],x["bytes"],x["sha256"])==(65532,65532,0o400,1,len(PAYLOAD),PAY_SHA))
def view(x,role):
    shape(x,("role","namespace","mount_id","root","file","noexec","nosuid","nodev","private","readonly","exact_entries","receipt_sha256"))
    need(x["role"]==role and ns(x["namespace"]) and type(x["mount_id"])is int and x["mount_id"]>0 and h(x["receipt_sha256"]))
    bind(x["root"])
    for k in ("noexec","nosuid","nodev","private","exact_entries"):need(x[k] is True)
    need(x["readonly"] is (role=="READER"))
    if role=="HOST_EMPTY":need(x["file"] is None)
    else:file(x["file"]);need(x["file"]["device"]==x["root"]["device"] and x["file"]["inode"]!=x["root"]["inode"])
def close(x):
    shape(x,("exit","pid","reaped","unknown_descendants","terminal_sha256"))
    need(type(x["exit"])is int and x["exit"]==0 and type(x["pid"])is int and x["pid"]==0 and x["reaped"] is True and x["unknown_descendants"] is False and h(x["terminal_sha256"]))
def verify(a,w,wclose,b,r,rclose,c):
    for x,role in ((a,"HOST_EMPTY"),(w,"WRITER"),(b,"HOST_AFTER_WRITE"),(r,"READER"),(c,"HOST_AFTER_READER")):view(x,role)
    close(wclose);close(rclose)
    need(a["root"]==w["root"]==b["root"]==r["root"]==c["root"])
    need(w["file"]==b["file"]==r["file"]==c["file"])
    need(a["namespace"]==b["namespace"]==c["namespace"] and a["mount_id"]==b["mount_id"]==c["mount_id"])
    need(len({a["namespace"],w["namespace"],r["namespace"]})==3)
    need(len({x["receipt_sha256"] for x in (a,w,b,r,c)})==5 and wclose["terminal_sha256"]!=rclose["terminal_sha256"])
    return {"status":"FICTIONAL_HANDOFF_RECEIPT_SHAPE_PASS","authority":False,"native_proof":False}
def dispatch(*a,**k):raise Hold("HOLD_ACTUAL_SOURCE_MOUNT_AUTHORITY_UNBOUND")
