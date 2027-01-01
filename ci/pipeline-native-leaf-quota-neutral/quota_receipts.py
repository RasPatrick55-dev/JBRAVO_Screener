"""Pure exact fictional quota/leaf receipt predicates. No runtime or authority."""
import json,hashlib,re
CAPS={"archive":(320*1024*1024,4096),"tree":(640*1024*1024,262144)}
MARKER=b"JBRAVO native mount neutral archive marker\n"
NATIVE_WRITE={"cat":False,"_struct.so":False}
NATIVE_READ={"cat":{"held_fd_readonly_identity":True,"held_fd_execveat":True,"cooperative_exec_status_eof_live":True,"owned_direct_child":True,"external_proc_exe_witness":False,"pidfd_exited":True,"fixed_pipe_eof":True,"exit_zero":True},"_struct.so":{"exact_readonly_leaf_mapping":True,"executable_segment":True,"no_writable_executable_segment":True}}
ACTIONS=("CREATE","HOST_BEFORE_WRITE","HOST_AFTER_WRITE","HOST_BEFORE_READER","HOST_AFTER_READER")
def need(v):
    if not v:raise ValueError("HOLD")
def h(b):return hashlib.sha256(b).hexdigest()
def hex64(s):return type(s)is str and re.fullmatch(r"[a-f0-9]{64}",s) is not None
def canonical(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode("ascii")
def positive(v):return type(v)is int and v>0
def namespace(v):return type(v)is list and len(v)==2 and all(positive(x) for x in v)
def root_map(r):
    need(type(r)is dict and set(r)==set(CAPS))
    for k,q in r.items():
        need(type(q)is dict and set(q)=={"device","inode","uid","gid","mode","mount_id","bytes","inodes"})
        need(all(positive(q[x]) for x in ("device","inode","mount_id","uid","gid","mode","bytes","inodes")) and (q["uid"],q["gid"],q["mode"])==(65532,65532,0o700) and (q["bytes"],q["inodes"])==CAPS[k])
    need(r["archive"]["device"]!=r["tree"]["device"] and r["archive"]["mount_id"]!=r["tree"]["mount_id"])
    return True
def same_root_contents(a,b):
    root_map(a);root_map(b)
    return all({k:v for k,v in a[n].items() if k!="mount_id"}=={k:v for k,v in b[n].items() if k!="mount_id"} for n in CAPS)
def file_map(files,roots,empty=False):
    need(type(files)is dict and set(files)==set(CAPS) and all(type(files[k])is dict for k in CAPS))
    if empty:need(files=={"archive":{},"tree":{}});return True
    need(set(files["archive"])=={"marker"} and set(files["tree"])=={"cat","_struct.so"})
    for group,v in files.items():
        inodes=set()
        for n,x in v.items():
            need(type(x)is dict and set(x)=={"device","inode","uid","gid","mode","nlink","bytes","sha256"})
            need(all(positive(x[k]) for k in ("device","inode","uid","gid","mode","nlink","bytes")) and hex64(x["sha256"]))
            need((x["uid"],x["gid"],x["nlink"])==(65532,65532,1) and x["device"]==roots[group]["device"] and x["inode"]!=roots[group]["inode"] and x["inode"] not in inodes);inodes.add(x["inode"])
            if n=="marker":need((x["mode"],x["bytes"],x["sha256"])==(0o400,len(MARKER),h(MARKER)))
            elif n=="cat":need(x["mode"]==0o500 and x["bytes"]<=1024*1024)
            else:need(n=="_struct.so" and x["mode"]==0o400 and x["bytes"]<=2*1024*1024)
    return True
def host_receipt(x,action):
    need(type(x)is dict and set(x)=={"action","authority","namespace","parent","roots","files"} and x["action"]==action and action in ACTIONS and x["authority"] is False and namespace(x["namespace"]))
    r=x["parent"];need(type(r)is dict and set(r)=={"device","inode","uid","gid","mode"} and positive(r["device"]) and positive(r["inode"]) and type(r["uid"])is int and type(r["gid"])is int and type(r["mode"])is int and (r["uid"],r["gid"],r["mode"])==(0,0,0o711))
    root_map(x["roots"]);file_map(x["files"],x["roots"],action in ("CREATE","HOST_BEFORE_WRITE"));return True
def native_ok(o,want):
    if type(want)is bool:return o is want
    return type(o)is dict and set(o)==set(want) and all(native_ok(o[k],v) for k,v in want.items())
def child_view(v,role):
    need(type(v)is dict and set(v)=={"namespace","roots","files","mount_ids","native","source_hashes","receipt_sha256"} and role in ("WRITER","READER") and namespace(v["namespace"]) and hex64(v["receipt_sha256"]))
    root_map(v["roots"]);file_map(v["files"],v["roots"])
    ids=v["mount_ids"];names={"/archive","/tree"}|({"/tree/cat","/tree/_struct.so"} if role=="READER" else set())
    need(type(ids)is dict and set(ids)==names and all(positive(x) for x in ids.values()) and len(set(ids.values()))==len(ids) and ids["/archive"]==v["roots"]["archive"]["mount_id"] and ids["/tree"]==v["roots"]["tree"]["mount_id"])
    need(native_ok(v["native"],NATIVE_WRITE if role=="WRITER" else NATIVE_READ))
    x=v["source_hashes"];need(type(x)is dict and set(x)=={"cat","_struct.so"} and all(hex64(x[n]) and x[n]==v["files"]["tree"][n]["sha256"] for n in x))
    return True
HOLD_CHECKS=frozenset(('ADMISSION', 'ADMISSION_SCOPE', 'CAT_EXECVEAT_SYMBOL', 'CAT_EXEC_STATUS', 'CAT_EXEC_STATUS_EOF', 'CAT_EXEC_STATUS_LIVE', 'CAT_FORK', 'CAT_FORK_ADMISSION', 'CAT_GO', 'CAT_HELD_CONTENT', 'CAT_HELD_FD', 'CAT_HELD_FD_METADATA', 'CAT_HELD_NAME_ID', 'CAT_INPUT', 'CAT_OWNED_WAIT', 'CAT_PIDFD_EXIT', 'CAT_PIDFD_OPEN', 'CAT_PIPE_EOF', 'CAT_POST_IDENTITY', 'CAT_PRE_GO_IDENTITY', 'CAT_PRIVATE_PIPES', 'CONTEXT_ENV', 'CONTEXT_FLAGS', 'CONTEXT_IDENTITY', 'CONTEXT_NETWORK', 'CONTEXT_ROOT_RO_SOCKETS', 'DISTINCT_LEAVES', 'ELF_ENTRY', 'ELF_HEADER', 'ELF_INTERPRETER', 'ELF_LENGTH', 'ELF_LOAD_POLICY', 'ELF_MAGIC', 'ELF_SEGMENT_RANGE', 'ELF_TYPE', 'ENTRY_SET', 'FD_EXEC_FLAG', 'FD_MOUNT_ID', 'FD_NOSUID_NODEV', 'FD_QUOTA', 'FD_RO_FLAG', 'FD_STATVFS', 'GATE_DISTINCT_LEAVES', 'GATE_DISTINCT_ROOTS', 'GATE_HASH', 'GATE_LEAF_EOF', 'GATE_LEAF_IDENTITY', 'GATE_LEAF_METADATA', 'GATE_LEAF_STAT', 'GATE_MARKER', 'GATE_OPEN', 'GATE_READ', 'GATE_READER_FILE_SET', 'GATE_ROOT', 'GATE_ROOT_FILE_SETS', 'GATE_ROOT_STABLE', 'GATE_SCHEMA', 'GATE_WRITER_EMPTY', 'LEAF_BODY_EOF', 'LEAF_BODY_READ', 'LEAF_HOST_RECORD', 'LEAF_IDENTITY', 'LEAF_OPEN', 'LEAF_SOURCE_MATCH', 'LEAF_STAT', 'MOUNTINFO_ALIAS', 'MOUNTINFO_BASE_FLAGS', 'MOUNTINFO_DEVICE', 'MOUNTINFO_DISTINCT_DEVICES', 'MOUNTINFO_EXACT_SET', 'MOUNTINFO_EXEC_POLICY', 'MOUNTINFO_HEADER', 'MOUNTINFO_ID', 'MOUNTINFO_LEAF_PARENT', 'MOUNTINFO_OPTION_GRAMMAR', 'MOUNTINFO_PROC', 'MOUNTINFO_READ', 'MOUNTINFO_ROOT_SOURCE', 'MOUNTINFO_ROW', 'MOUNTINFO_ROW_SHAPE', 'MOUNTINFO_SUPER_RW', 'POST_ENTRY_SET', 'POST_LEAF_STABLE', 'POST_NAMESPACE_MOUNT_STABLE', 'POST_ROOT_STABLE', 'ROLE_GATE', 'ROOT_GATE_BIND', 'ROOT_METADATA', 'ROOT_OPEN', 'STATUS_CAPS', 'STATUS_NNP_SECCOMP', 'STATUS_UNIQUE', 'STOCK_BODY_READ', 'STOCK_ELF', 'STOCK_EOF_IDENTITY', 'STOCK_METADATA', 'STOCK_OPEN', 'STOCK_PATH', 'STOCK_RO_READ', 'STOCK_STAT', 'STRUCT_DLOPEN', 'STRUCT_MAPS', 'STRUCT_MAPS_BOUNDS', 'STRUCT_MAPS_EXECUTABLE', 'STRUCT_MAPS_LENGTH', 'STRUCT_MAPS_PERMISSION', 'STRUCT_MAPS_READ', 'STRUCT_MAPS_ROW', 'STRUCT_POST_IDENTITY', 'STRUCT_SOURCE_RECHECK', 'WRITER_BODY', 'WRITER_CHMOD', 'WRITER_EMPTY', 'WRITER_EXCLUSIVE_CREATE', 'WRITER_FSYNC', 'WRITER_NEW_IDENTITY', 'WRITER_ROOT_FSYNC', 'WRITER_SEAL', 'WRITER_WRITE', 'WRITER_WRITTEN_IDENTITY'))
HOLD_TARGETS={"NONE","OTHER","ARCHIVE","TREE","CAT","STRUCT","MARKER","REVIEW"}
HOLD_KINDS={"CHECK_REFUSED","CHECK_ERROR","OS_EACCES","OS_EPERM","OS_ENOENT","OS_EINVAL","OS_ENOSYS","OS_EIO","OS_TIMEOUT","OS_OTHER","TIMEOUT"}
def parse_wait(raw):
    need(type(raw)is bytes and re.fullmatch(rb"(?:0|[1-9][0-9]{0,2})\n",raw) is not None)
    n=int(raw[:-1]);need(0<=n<=255);return n
def parse_hold(raw,scope,role,exit_code):
    try:
        need(type(raw)is bytes and 0<len(raw)<=4096 and raw.isascii() and type(exit_code)is int and exit_code==2 and hex64(scope) and role in ("WRITER","READER"))
        def unique(pairs):
            d={}
            for k,v in pairs:need(k not in d);d[k]=v
            return d
        def bad(v):raise ValueError("HOLD")
        x=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=bad)
        need(raw==canonical(x) and type(x)is dict and set(x)=={"authority","status","scope_sha256","role","check","target","kind"})
        need(x["authority"] is False and x["status"]=="FICTIONAL_NATIVE_QUOTA_ROLE_HOLD" and x["scope_sha256"]==scope and x["role"]==role)
        need(type(x["check"])is str and x["check"] in HOLD_CHECKS and type(x["target"])is str and x["target"] in HOLD_TARGETS and type(x["kind"])is str and x["kind"] in HOLD_KINDS)
        return {k:x[k] for k in ("check","target","kind")}
    except (ValueError,TypeError,KeyError,UnicodeError,RecursionError):return None
def parse_child(raw,scope,role,exit_code):
    need(type(raw)is bytes and 0<len(raw)<=4096 and raw.isascii() and raw.endswith(b"\n") and type(exit_code)is int and exit_code==0 and hex64(scope))
    def unique(p):
        d={}
        for k,v in p:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=bad)
    need(raw==canonical(x) and type(x)is dict and set(x)=={"authority","status","scope_sha256","role","view"} and x["authority"] is False and x["status"]=="FICTIONAL_NATIVE_QUOTA_ROLE_PASS" and x["scope_sha256"]==scope and x["role"]==role)
    need(type(x["view"])is dict and "receipt_sha256" not in x["view"]);v=dict(x["view"],receipt_sha256=h(raw));child_view(v,role);return v
def proof(x,role,v):
    need(type(x)is dict and set(x)=={"role","cid_sha256","receipt_sha256","start_ns","end_ns","closure","cli_eof","wait_exit","inspect_exit","pid","oom_killed"})
    need(x["role"]==role and hex64(x["cid_sha256"]) and x["receipt_sha256"]==v["receipt_sha256"] and positive(x["start_ns"]) and positive(x["end_ns"]) and x["start_ns"]<x["end_ns"])
    c=x["closure"];need(type(c)is dict and set(c)=={"init","conmon","both_pidfd_exited","historical_descendant_closure"} and c["both_pidfd_exited"] is True and c["historical_descendant_closure"]=="UNKNOWN" and all(c[k] in ("SAME_SCOPE_CURRENT_EMPTY","SCOPE_ABSENT_HISTORICAL_UNKNOWN") for k in ("init","conmon")))
    need(x["cli_eof"] is True and x["oom_killed"] is False and all(type(x[k])is int and x[k]==0 for k in ("wait_exit","inspect_exit","pid")))
    return True
def compare(hosts,w,r,wp,rp,host_times):
    a,aw,b,br,c=hosts;out={}
    def check(n,fn):
        try:out[n]=fn() is True
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):out[n]=False
    for x,n in zip(hosts,ACTIONS):check("HOST_"+n,lambda x=x,n=n:host_receipt(x,n))
    check("WRITER_VIEW",lambda:child_view(w,"WRITER"));check("READER_VIEW",lambda:child_view(r,"READER"))
    check("WRITER_TERMINAL",lambda:proof(wp,"WRITER",w));check("READER_TERMINAL",lambda:proof(rp,"READER",r))
    check("SAME_HOST_ROOTS",lambda:all(x["roots"]==a["roots"] and x["parent"]==a["parent"] for x in (aw,b,br,c)))
    check("SAME_CHILD_BACKING",lambda:same_root_contents(a["roots"],w["roots"]) and same_root_contents(a["roots"],r["roots"]))
    check("SAME_EXACT_FILES",lambda:all(x["files"]==b["files"] for x in (br,c,w,r)))
    check("SAME_IMAGE_SOURCE_HASHES",lambda:w["source_hashes"]==r["source_hashes"])
    check("STABLE_HOST_NAMESPACE",lambda:all(x["namespace"]==a["namespace"] for x in (aw,b,br,c)))
    check("ROLE_PRIVATE_FROM_HOST",lambda:w["namespace"]!=a["namespace"] and r["namespace"]!=a["namespace"])
    check("DISTINCT_ROLES",lambda:w["receipt_sha256"]!=r["receipt_sha256"] and wp["cid_sha256"]!=rp["cid_sha256"])
    def chronology():
        need(type(host_times)is dict and set(host_times)==set(ACTIONS))
        seq=[host_times["CREATE"],host_times["HOST_BEFORE_WRITE"],(wp["start_ns"],wp["end_ns"]),host_times["HOST_AFTER_WRITE"],host_times["HOST_BEFORE_READER"],(rp["start_ns"],rp["end_ns"]),host_times["HOST_AFTER_READER"]]
        need(all(type(x)is tuple and len(x)==2 and all(positive(t) for t in x) and x[0]<x[1] for x in seq))
        return all(x[1]<=y[0] for x,y in zip(seq,seq[1:]))
    check("SEQUENTIAL_HOST_ROLE_CHRONOLOGY",chronology)
    relation="UNKNOWN"
    if out["WRITER_VIEW"] and out["READER_VIEW"]:relation="NUMERIC_EQUAL_REUSE_OR_UNPROVEN_HISTORICAL_RELATION" if w["namespace"]==r["namespace"] else "NUMERIC_DIFFERENT_SEQUENTIAL_OBSERVATIONS"
    return out,relation
