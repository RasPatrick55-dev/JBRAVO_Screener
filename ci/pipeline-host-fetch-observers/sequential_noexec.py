"""Inert sequential writer + two independently RO postseal roles. No live dispatch."""
import noexec_controller as c
import noexec_dirfd_role as role
import inspection_replay_noexec as replay
import materialization as m
ACTUAL_SEQUENTIAL_SEAL=None
def need(ok,k):c.need(ok,k)
def internal_readback(writer,plan,guard,*,sealed):
    dirs,files,children=role.plan_inventory(plan)
    guard();snapshot=writer.custody_snapshot()
    role.local_custody(snapshot,plan,snapshot[2],sealed=sealed)
    for p in sorted(dirs):guard();writer.verify_dir(p,children[p])
    for p,(size,sha,mode) in sorted(files.items()):guard();writer.readback_spec(p,size,sha,mode)
    for p in sorted(dirs):guard();writer.verify_dir(p,children[p])
    guard();after=writer.custody_snapshot()
    need(after==snapshot,"INTERNAL_CUSTODY_DRIFT")
    return snapshot,c.inventory_sha(plan,sealed)
def fixture_writer(plan,read_location,guard,factory,file_type):
    # Pure fictional role; actual NoexecWriter constructor independently unbound.
    need(plan["fixture_only"] is True and plan["authority"] is False,"ACTUAL_SEQUENTIAL_UNBOUND")
    _,expected,_=role.plan_inventory(plan);written=set()
    guard();writer=factory(plan);closed=False
    try:
        guard();writer.begin()
        for d in plan["dirs"]:guard();writer.create_dir(d)
        for o in plan["observations"]:
            guard();raw=read_location(o["record"]);guard()
            files,omitted=replay.replay(o,raw,fictional=True)
            need(not omitted,"FIXTURE_OMISSION_UNBOUND")
            for leaf,(body,_) in sorted(files.items()):
                guard();p=m.parts(o["record"]["location"])+m.parts(leaf)
                need(p in expected and p not in written and expected[p]==(len(body),replay.sha(body),0o400),"WRITE_BIND")
                writer.create_file(file_type(p,body,expected[p][1],0o400));written.add(p)
            del files,raw
        need(written==set(expected),"WRITE_SET")
        before,pre=internal_readback(writer,plan,guard,sealed=False)
        for d in reversed(plan["dirs"]):guard();writer.seal_dir(d)
        guard();writer.seal_dir(())
        after,post=internal_readback(writer,plan,guard,sealed=True)
        need(after[:5]==before[:5],"SEAL_IDENTITY")
        guard();writer.finish();writer.close();closed=True
        return {"pre_snapshot":before,"post_snapshot":after,"pre_inventory_sha":pre,"post_inventory_sha":post,"plan_sha":c.plan_sha(plan),"internal_readbacks":2,"authority":False,"actual_writer":False}
    finally:
        if not closed:writer.close()
def writer_return(w,ctx,plan,nonce):
    c.exact(w,("closure","pre_snapshot","post_snapshot","pre_inventory_sha","post_inventory_sha","plan_sha","internal_readbacks","authority"),"WRITER_RETURN")
    tw=c.closure(w["closure"],ctx,"WRITER")
    before=w["pre_snapshot"];after=w["post_snapshot"]
    need(type(before)is tuple and len(before)==6 and type(after)is tuple and len(after)==6 and before[1]=="jbravo-qa-"+nonce[:32],"WRITER_ROOT")
    role.local_custody(before,plan,before[2],sealed=False);role.local_custody(after,plan,after[2],sealed=True)
    need(before[:5]==after[:5] and w["pre_inventory_sha"]==c.inventory_sha(plan,False) and w["post_inventory_sha"]==c.inventory_sha(plan,True) and w["plan_sha"]==c.plan_sha(plan) and type(w["internal_readbacks"])is int and w["internal_readbacks"]==2 and w["authority"] is False,"WRITER_RETURN_BIND")
    return tw,after
def run_fixture(port,ctx,plan,history,observer1,observer2,owner,start_ns,end_ns,reserve_ns):
    need(plan["fixture_only"] is True and ctx["fixture_only"] is True,"ACTUAL_SEQUENTIAL_UNBOUND")
    need(type(start_ns)is int and type(end_ns)is int and type(reserve_ns)is int and 0<=start_ns<end_ns and reserve_ns>0,"CLOCK")
    binding=c.bind_current(ctx,plan,history,observer1,observer2,owner)
    last=c.phase_guard(port,start_ns,end_ns,reserve_ns)
    # Sole writer finishes and exits before either independent reader starts.
    w=port.writer_write_seal_close(binding,plan,end_ns)
    tw,snap=writer_return(w,binding,plan,ctx["nonce"])
    known={observer1["terminal_sha"],observer2["terminal_sha"]}
    need(tw not in known,"TERMINALS_DISTINCT");known.add(tw)
    last=c.phase_guard(port,last,end_ns,reserve_ns)
    r1=port.readonly_reader_one(binding,plan,w,end_ns)
    t1=c.readback(r1,binding,"READER_1",plan,snap,True)
    need(t1 not in known,"TERMINALS_DISTINCT");known.add(t1)
    last=c.phase_guard(port,last,end_ns,reserve_ns)
    r2=port.readonly_reader_two(binding,plan,w,end_ns)
    t2=c.readback(r2,binding,"READER_2",plan,snap,True)
    need(t2 not in known,"TERMINALS_DISTINCT")
    c.phase_guard(port,last,end_ns,reserve_ns)
    return {"status":"FIXTURE_SEQUENTIAL_NOEXEC_SHAPE_ONLY","binding":binding,"plan_sha":c.plan_sha(plan),"files":len(plan["files"]),"original":plan["original"],"omitted":len(plan["omitted"]),"internal_readbacks":2,"independent_reader_roles":2,"terminal_hashes":[tw,t1,t2],"historical_descendants":"UNKNOWN","actual_process_independence":False,"actual_writer":False,"actual_abi":False,"authority":False}
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_SEQUENTIAL_UNBOUND")
def derive_current_plan_shape(scope_raw,fetch_raw,transport,read,guard,r31,r32,semantic,optional):
    """Pure future held-byte replay data only. Not an actual activation or owner seal.
    Historical replay validates exact 225 observation rows and selected 187 fact rows;
    current run/claim/custody and independent observer proofs bind externally.
    """
    plan=replay.historical_replay_shape(scope_raw,fetch_raw,transport,read,guard,r31,r32,semantic,optional)
    need(plan["fixture_only"] is False and plan["authority"] is False,"PLAN_SHAPE")
    return plan,c.plan_sha(plan)
