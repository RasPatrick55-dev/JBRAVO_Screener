"""Fixed stock container materialization role, future activation hard-unbound."""
import os,stat
import stock_work_lane as work
import sequential_noexec as seq
import noexec_controller as c
import noexec_dirfd_role as role
import inspection_replay_noexec as replay
import held_archive_reader as ar
import private_result_lane as result
import role_adapters as old
import inspection_workflow as flow
import batch_inspection as batch
import dirfd_writer as dw
import materialization as m
ACTUAL_STOCK_ROLE_SEAL="1a24d6c446a48fc0c41a5fcffd6a0d25c8a9e85805ce705241b3bfdb60601cb9"
ROLE_PHASE="ENTRY"
def mark(k):
    global ROLE_PHASE
    ROLE_PHASE=k
def need(x,k):
    if not x:raise ValueError(k)
def plan_wire(p):
    return {k:p[k] for k in ("files","dirs","omitted","original","bytes","fixture_only","authority")}
def context(g,plan):
    return {"run":g["run_sha256"],"claim":g["claim_sha256"],"nonce":g["nonce"],"transport":g["transport"]["transport_sha256"],"archive_custody":g["transport"]["custody_sha256"],"scope":g["scope_sha256"],"owner":g["owner_receipt_sha256"],"review":g["review_sha256"],"plan":c.plan_sha(plan),"fixture_only":False,"authority":False}
def exact_adoption(g):
    need(tuple(g["dispositions"])==c.DISPOSITIONS and (g["semantic_sha256"],g["optional_sha256"])==(c.SEMANTIC,c.OPTIONAL),"DISPOSITIONS")
def writer_body(g,data,guard):
    need(ACTUAL_STOCK_ROLE_SEAL is not None,"ACTUAL_STOCK_ROLE_UNBOUND");exact_adoption(g)
    mark("CONTEXT");old.role_context(True);tr=g["transport"];tr["rows"]=tuple(tuple(x) for x in tr["rows"])
    archive=tuple(g["archive_key"]);key=tuple(g["result_key"])
    mark("WORK_ROOT");lane=work.WorkLane(key,archive,g["nonce"],g["prior"],guard,False)
    reader=None;writer=None
    try:
        mark("CURRENT_OBSERVERS");lane.verify_prior()
        b1=lane.read("observer-1.json");b2=lane.read("observer-2.json")
        need(b1==b2,"CURRENT_OBSERVER_MISMATCH")
        first=old.parse_observation(b1);second=old.parse_observation(b2);del b1,b2
        t1,t2=g["observer_terms"]
        compare=flow.compare_observations(first,second,t1,t2,g["observer_source_sha256"],tr["transport_sha256"],tr["custody_sha256"])
        current=flow.public_projection(data["SCOPE.json"],data["FIXED_FETCH_SCOPE.json"],first,compare)
        need(replay.sha(current)==g["current_projection_sha256"],"CURRENT_PROJECTION")
        mark("CURRENT_REPLAY");reader=ar.HeldArchiveReader(archive,tuple(tuple(x) for x in g["file_keys"]),tr)
        plan,ph=seq.derive_current_plan_shape(data["SCOPE.json"],data["FIXED_FETCH_SCOPE.json"],tr,reader,guard,data["R031.json"],data["R032.json"],data["SEMANTIC.json"],data["OPTIONAL.json"])
        need(c.digest(plan["observations"])==c.digest(first["observations"]),"CURRENT_REPLAY")
        del first,second
        ctx=context(g,plan);binding=c.context(ctx,plan)
        # The exact owner disposition scope is authenticated by outer gate, not
        # the dynamic plan's predicted digest. Fresh current replay is complete.
        mark("QUOTA");v=os.fstatvfs(lane.fd);work.quota_admission(plan,v.f_frsize,v.f_bavail,v.f_favail);guard();lane.check("EMPTY")
        st=os.fstat(lane.fd);identity=(st.st_dev,st.st_ino,st.st_uid,st.st_gid,stat.S_IMODE(st.st_mode))
        mark("WRITER_BEGIN");guard();writer=role.NoexecWriter(lane.fd,identity,lane.rootname,lane.mid,plan,guard)
        dirs,expected,_=role.plan_inventory(plan);written=set();guard();writer.begin()
        for d in plan["dirs"]:guard();writer.create_dir(d)
        targets,_=batch.scope_plan(data["SCOPE.json"],data["FIXED_FETCH_SCOPE.json"],fictional=False)
        by={(n,v):i for i,n,v,_,_ in targets}
        mark("WRITER_REPLAY")
        for o in plan["observations"]:
            guard();raw=reader(by[(o["record"]["name"],o["record"]["version"])]);guard()
            files,omitted=replay.replay(o,raw,fictional=False)
            for leaf,(body,_) in sorted(files.items()):
                guard();p=m.parts(o["record"]["location"])+m.parts(leaf)
                need(p in expected and p not in written and expected[p]==(len(body),replay.sha(body),0o400),"WRITE_BIND")
                writer.create_file(dw.File(p,body,expected[p][1],0o400));written.add(p)
            del files,raw
        need(written==set(expected),"WRITE_SET")
        reader.check_root();reader.close();reader=None
        mark("INTERNAL_PRESEAL");before,pre=seq.internal_readback(writer,plan,guard,sealed=False)
        mark("SEAL")
        for d in reversed(plan["dirs"]):guard();writer.seal_dir(d)
        guard();writer.seal_dir(())
        mark("INTERNAL_POSTSEAL");after,post=seq.internal_readback(writer,plan,guard,sealed=True);need(after[:5]==before[:5],"SEAL_IDENTITY")
        guard();writer.finish();writer.close();writer=None
        # Private result; exact full identity/path/hash plan stays on disposable tmpfs.
        receipt={"schema":"NOEXEC_WRITER_PRIVATE_R001","context":ctx,"binding":binding,"plan":plan_wire(plan),"plan_sha":ph,
                 "pre_snapshot":before,"post_snapshot":after,"pre_inventory_sha":pre,"post_inventory_sha":post,"internal_readbacks":2,
                 "current_projection_sha256":g["current_projection_sha256"],"authority":False}
        mark("PRIVATE_RECEIPT");pin=lane.emit(receipt);guard()
        return {"role":"WRITER","binding":binding,"plan_sha":ph,"result_pin":pin,"files":8084,"original":8086,"omitted":2,"authority":False}
    finally:
        if writer is not None:writer.close()
        if reader is not None:reader.close()
        lane.close()
def decode_writer(raw,g):
    o=result.strict_private_json(result.split_frame(raw))
    c.exact(o,("schema","context","binding","plan","plan_sha","pre_snapshot","post_snapshot","pre_inventory_sha","post_inventory_sha","internal_readbacks","current_projection_sha256","authority"),"WRITER_RECEIPT")
    need(o["schema"]=="NOEXEC_WRITER_PRIVATE_R001" and o["authority"] is False and type(o["internal_readbacks"])is int and o["internal_readbacks"]==2 and o["current_projection_sha256"]==g["current_projection_sha256"],"WRITER_RECEIPT")
    plan=work.thaw_plan(o["plan"]);ctx=context(g,plan)
    need(o["context"]==ctx and o["binding"]==c.context(ctx,plan) and o["plan_sha"]==c.plan_sha(plan)==g["writer_plan_sha256"],"WRITER_PLAN")
    before=work.snapshot_lists(o["pre_snapshot"]);after=work.snapshot_lists(o["post_snapshot"])
    role.local_custody(before,plan,before[2],sealed=False);role.local_custody(after,plan,after[2],sealed=True)
    need(before[:5]==after[:5] and before[1]=="jbravo-qa-"+g["nonce"][:32] and o["pre_inventory_sha"]==c.inventory_sha(plan,False) and o["post_inventory_sha"]==c.inventory_sha(plan,True),"WRITER_SNAPSHOT")
    return plan,after,o["binding"]
def reader_body(g,data,guard):
    need(ACTUAL_STOCK_ROLE_SEAL is not None,"ACTUAL_STOCK_ROLE_UNBOUND");exact_adoption(g)
    need(g["role"] in ("READER_1","READER_2"),"READER_ROLE");old.role_context(True)
    mark("READER_ROOT");lane=work.WorkLane(tuple(g["result_key"]),tuple(g["archive_key"]),g["nonce"],g["prior"],guard,True)
    try:
        mark("READER_RECEIPT");lane.verify_prior();plan,snap,binding=decode_writer(lane.read(work.WRITER_RECEIPT),g)
        mark("READER_VERIFY");q=role.NoexecReader(lane.fd,snap,lane.mid,plan,guard,sealed=True).verify_exact()
        lane.check("SEALED");lane.verify_prior()
        return {"role":g["role"],"binding":binding,"plan_sha":c.plan_sha(plan),"snapshot_sha":c.digest(snap),"inventory_sha":c.inventory_sha(plan,True),
                "files":q["files"],"dirs":q["directories"],"bytes":q["bytes"],"omitted":q["omitted"],"mount_sha":q["mount_sha256"],"local_mount_id":q["mount_id"],"authority":False}
    finally:lane.close()
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_STOCK_ROLE_UNBOUND")
