"""Inert trusted fixed-role controller shape. Actual dispatch is unconditionally HOLD."""
import hashlib,json,re
import noexec_dirfd_role as role
ACTUAL_CONTROLLER_SEAL=None
R031="c8ace45edd6e392465ed7a5846d8aebb3fd28fc8462466ee03bce0ba48037b9a"
R032="b1e9247758d0062f2dd2d3de0c134af09f297c668ea85a868efc133236f1d0e0"
SEMANTIC="0739231d46b257b3de8933c8b6ff50686694e8301122af914d5c4a40b9ef9793"
OPTIONAL="e8d5ad90fc187e3705acc1fb4c121c36ca5ae44d4ea43c807e673371a1681f61"
ROWS_SHA="9118f3ecb5c54c59c7be910f33f42596e05de0e1facdd2bdb21dde3c5a16830d"
FACTS_SHA="54fb2d2fef8e384f5c4515b5a261807a9c69674f61661d2ea7de859e29127f70"
DISPOSITIONS=("ALL_ORDINARY_AND_NATIVE_FILES_0400_NOEXEC","NO_BIN_LINK_OR_SCRIPT_EXECUTION","TWO_EXACT_MANIFEST_MODE_TREATMENTS","TWO_EXACT_RESOLVE_EMPTY_FIXTURES_NONEMITTED","47_EXACT_FIELD_DISPOSITIONS","85_OPTIONAL_EDGE_STATIC_QA_POLICY","STATIC_NATIVE_ONLY_ABI_UNQUALIFIED")
def need(ok,c):
    if not ok:raise ValueError(c)
def h(x):return type(x)is str and re.fullmatch("[0-9a-f]{64}",x) is not None
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")).hexdigest()
def exact(x,keys,c):need(type(x)is dict and set(x)==set(keys),c)
def plan_sha(plan):
    role.plan_inventory(plan)
    return digest({k:plan[k] for k in ("files","dirs","omitted","original","bytes","fixture_only","authority")})
def context(c,plan):
    exact(c,("run","claim","nonce","transport","archive_custody","scope","owner","review","plan","fixture_only","authority"),"CONTEXT")
    need(all(h(c[k]) for k in set(c)-{"fixture_only","authority"}) and c["fixture_only"] is plan["fixture_only"] and c["authority"] is False and c["plan"]==plan_sha(plan),"CONTEXT_BIND")
    return digest(c)
def bind_current(c,plan,history,observer1,observer2,owner):
    ctx=context(c,plan)
    exact(history,("r031","r032","semantic","optional","rows_sha","facts_sha","placement_count","archive_count","facts_count","authority"),"HISTORY")
    need((history["r031"],history["r032"],history["semantic"],history["optional"])==(R031,R032,SEMANTIC,OPTIONAL) and all(h(history[k]) for k in ("rows_sha","facts_sha")) and history["authority"] is False,"HISTORY_BIND")
    # Actual expected historical row/fact digests come from exact pinned docs.
    expected=(1,1,1) if c["fixture_only"] else (225,223,187)
    if not c["fixture_only"]:need((history["rows_sha"],history["facts_sha"])==(ROWS_SHA,FACTS_SHA),"HISTORICAL_ROWS")
    need((history["placement_count"],history["archive_count"],history["facts_count"])==expected,"HISTORY_COUNT")
    exact(owner,("context","owner_receipt","review_receipt","dispositions","semantic","optional","authority","fixture_only"),"OWNER")
    need(owner["context"]==ctx and owner["owner_receipt"]==c["owner"] and owner["review_receipt"]==c["review"] and tuple(owner["dispositions"])==DISPOSITIONS and (owner["semantic"],owner["optional"])==(SEMANTIC,OPTIONAL) and owner["authority"] is False and owner["fixture_only"] is c["fixture_only"],"OWNER_SCOPE")
    for i,o in enumerate((observer1,observer2),1):
        exact(o,("context","role","transport","archive_custody","rows_sha","facts_sha","terminal_sha","exit","pid","direct_reaped","eof","authority","fixture_only"),"OBSERVER")
        need(o["context"]==ctx and o["role"]==i and (o["transport"],o["archive_custody"])==(c["transport"],c["archive_custody"]) and (o["rows_sha"],o["facts_sha"])==(history["rows_sha"],history["facts_sha"]) and h(o["terminal_sha"]) and type(o["exit"])is int and o["exit"]==0 and type(o["pid"])is int and o["pid"]==0 and o["direct_reaped"] is True and o["eof"] is True and o["authority"] is False and o["fixture_only"] is c["fixture_only"],"OBSERVER_BIND")
    need(observer1["terminal_sha"]!=observer2["terminal_sha"],"OBSERVER_DISTINCT")
    return ctx
def phase_guard(port,last,end,reserve):
    n=port.now_ns();need(type(n)is int and n>=last and n+reserve<end,"DEADLINE")
    port.guard(n,end,reserve)
    v=port.now_ns();need(type(v)is int and v>=n and v+reserve<end,"DEADLINE")
    return v
def closure(r,ctx,kind):
    exact(r,("context","role","terminal_sha","exit","pid","direct_reaped","eof","scope_absent_now","historical_descendants","authority"),"CLOSURE")
    need(r["context"]==ctx and r["role"]==kind and h(r["terminal_sha"]) and type(r["exit"])is int and r["exit"]==0 and type(r["pid"])is int and r["pid"]==0 and r["direct_reaped"] is True and r["eof"] is True and r["scope_absent_now"] is True and r["historical_descendants"]=="UNKNOWN" and r["authority"] is False,"CLOSURE_BIND")
    return r["terminal_sha"]
def inventory_sha(plan,sealed):
    dirs,files,_=role.plan_inventory(plan)
    return digest({"dirs":[[p,0o500 if sealed else 0o700] for p in sorted(dirs)],"files":[[p,*v] for p,v in sorted(files.items())],"omitted_absent":sorted(plan["omitted"]),"bytes":plan["bytes"]})
def readback(r,ctx,kind,plan,snapshot,sealed):
    exact(r,("closure","snapshot_sha","plan_sha","inventory_sha","local_mount_id","mount_sha","mode_policy","readonly","files","dirs","bytes","omitted","authority"),"READBACK")
    terminal=closure(r["closure"],ctx,kind)
    need(r["snapshot_sha"]==digest(snapshot) and r["plan_sha"]==plan_sha(plan) and r["inventory_sha"]==inventory_sha(plan,sealed) and h(r["mount_sha"]) and type(r["local_mount_id"])is int and r["local_mount_id"]>0 and r["mode_policy"]==("DIR0500_FILE0400" if sealed else "DIR0700_FILE0400") and r["readonly"] is True and r["authority"] is False,"READBACK_BIND")
    dirs,files,_=role.plan_inventory(plan)
    need((r["files"],r["dirs"],r["bytes"],r["omitted"])==(len(files),len(dirs),plan["bytes"],len(plan["omitted"])),"READBACK_COUNTS")
    role.local_custody(snapshot,plan,r["local_mount_id"],sealed=sealed)
    return terminal
def run_fixture(port,c,plan,history,observer1,observer2,owner,start_ns,end_ns,reserve_ns):
    """Fictional bounded port chronology only. No actual Port/dispatch authorized."""
    need(plan["fixture_only"] is True and c["fixture_only"] is True,"ACTUAL_CONTROLLER_UNBOUND")
    need(type(start_ns)is int and type(end_ns)is int and type(reserve_ns)is int and 0<=start_ns<end_ns and reserve_ns>0,"CLOCK")
    ctx=bind_current(c,plan,history,observer1,observer2,owner);last=start_ns
    # Port methods are privately reviewed future fixed operations, no raw data logs.
    # Never use a failure to launch later roles, retry or cleanup.
    last=phase_guard(port,last,end_ns,reserve_ns)
    w=port.writer_start(ctx,plan,end_ns)
    exact(w,("context","role","snapshot","snapshot_sha","writer_process","quiescent","authority"),"WRITER_PAUSE")
    need(w["context"]==ctx and w["role"]=="WRITER" and h(w["writer_process"]) and w["quiescent"] is True and w["authority"] is False and w["snapshot_sha"]==digest(w["snapshot"]),"WRITER_PAUSE_BIND")
    snap=w["snapshot"];need(snap[1]=="jbravo-qa-"+c["nonce"][:32],"ROOT_NONCE")
    role.local_custody(snap,plan,snap[2],sealed=False)
    last=phase_guard(port,last,end_ns,reserve_ns)
    r1=port.readonly_reader_one(ctx,plan,w,end_ns)
    t1=readback(r1,ctx,"READER_1",plan,snap,False)
    need(t1 not in (observer1["terminal_sha"],observer2["terminal_sha"]),"TERMINALS_DISTINCT")
    last=phase_guard(port,last,end_ns,reserve_ns)
    # Trusted live writer must still be quiescent; exact reader terminal ack only.
    final=port.writer_seal_close(ctx,w,t1,end_ns)
    exact(final,("closure","pre_snapshot_sha","reader_one_terminal","writer_process","snapshot","snapshot_sha","authority"),"WRITER_SEAL")
    tw=closure(final["closure"],ctx,"WRITER")
    need(tw not in (observer1["terminal_sha"],observer2["terminal_sha"],t1),"TERMINALS_DISTINCT")
    after=final["snapshot"]
    need(final["pre_snapshot_sha"]==digest(snap) and final["reader_one_terminal"]==t1 and final["writer_process"]==w["writer_process"] and final["snapshot_sha"]==digest(after) and after[:5]==snap[:5] and final["authority"] is False,"WRITER_SEAL_BIND")
    role.local_custody(after,plan,after[2],sealed=True)
    last=phase_guard(port,last,end_ns,reserve_ns)
    r2=port.readonly_reader_two(ctx,plan,final,end_ns)
    t2=readback(r2,ctx,"READER_2",plan,after,True)
    need(len({observer1["terminal_sha"],observer2["terminal_sha"],t1,tw,t2})==5,"TERMINALS_DISTINCT")
    phase_guard(port,last,end_ns,reserve_ns)
    return {"status":"FIXTURE_NOEXEC_CONTROLLER_SHAPE_ONLY","context":ctx,"plan_sha":plan_sha(plan),"files":len(plan["files"]),"original":plan["original"],"omitted":len(plan["omitted"]),"readbacks":2,"terminal_hashes":[t1,tw,t2],"historical_descendants":"UNKNOWN","actual_process_independence":False,"actual_materialization":False,"actual_abi":False,"authority":False}
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_CONTROLLER_UNBOUND")
