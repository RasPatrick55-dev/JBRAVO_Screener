"""Inert fixed noexec replay/writer seam. Actual activation is unconditionally HOLD."""
import hashlib,json
import materialization as m
import archive_inspection as obs
import batch_inspection as batch
import package_admission as pkg
import admission_glue as a
ACTUAL_NOEXEC_SEAL=None
R031="c8ace45edd6e392465ed7a5846d8aebb3fd28fc8462466ee03bce0ba48037b9a"
R032="b1e9247758d0062f2dd2d3de0c134af09f297c668ea85a868efc133236f1d0e0"
SEMANTIC="0739231d46b257b3de8933c8b6ff50686694e8301122af914d5c4a40b9ef9793"
OPTIONAL="e8d5ad90fc187e3705acc1fb4c121c36ca5ae44d4ea43c807e673371a1681f61"
REVIEWABLE=frozenset(("BIN_UNPROJECTED_REVIEW","DECLARATION_DRIFT","EXACT_SOURCE_EXCEPTION_REVIEW","INSTALL_BEHAVIOR_REVIEW","SCRIPT_PRESENCE_DRIFT","UNPROJECTED_METADATA"))
def need(x,c):
    if not x:raise ValueError(c)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(v):return a.digest(v)
def bound_json(raw,pin,cap):
    need(type(raw)is bytes and 0<len(raw)<=cap and sha(raw)==pin,"DOCUMENT_PIN")
    return pkg.strict_json(raw,cap)
def history(r31,r32,semantic,optional):
    p=bound_json(r31,R031,65536);q=bound_json(r32,R032,90000);s=bound_json(semantic,SEMANTIC,131072);t=bound_json(optional,OPTIONAL,65536)
    f=q["diagnostic"]["observer"]["child_hold"]["review_facts"]
    need(p["status"]=="REVIEW_HOLD" and p["authority"] is False and p["batch_sha256"]==batch.FACTS_PRIOR_BATCH and len(p["rows"])==225,"R031")
    need(batch.valid_review_facts(f,True) and f["authority"] is False and f["prior_batch_sha256"]==p["batch_sha256"],"R032")
    need(s["source_terminal_sha256"]==R032 and s["prior_batch_sha256"]==p["batch_sha256"] and s["authority"] is False and len(s["field_changes"])==47,"SEMANTIC")
    need(t["authority"] is False and len(t["rows"])==85 and sum(x["nearest"] is not None for x in t["rows"])==8,"OPTIONAL")
    need([r[0] for r in p["rows"]]==list(range(225)) and [r[0] for r in f["rows"]]==[r[0] for r in batch.FACTS_ROWS],"ORDINALS")
    return p,f,s,t
def replay(o,raw,*,fictional):
    r,z=o["record"],o["receipt"];lim=m.Limits()
    need(type(raw)is bytes and len(raw)==r["compressed_bytes"] and sha(raw)==z["archive_sha256"],"HELD_SHA")
    m.validate_receipt_shape(z,lim)
    if fictional:files,current=m.package_review(raw,r,lim);evidence=None
    else:files,current,evidence=m.package_review_inspection(raw,r,lim)
    need(current==z and evidence==o["source_exception_evidence"],"REPLAY_BIND")
    omitted=m.validate_inspection_evidence(r,z,evidence)
    need(tuple((k,len(v),m.sha(v),x) for k,(v,x) in sorted(files.items()))==z["files"],"REPLAY_FILES")
    return files,omitted
def compare_public(o,row,classes,holds):
    need(digest(o)==row[1] and o["receipt"]["archive_sha256"]==row[2],"HISTORICAL_ROW")
    need(tuple(o["file_class_counts"].get(k,0) for k in classes)==tuple(row[3]) and sum(1<<holds.index(k) for k in set(o["holds"]))==row[4],"HISTORICAL_CLASS")
def preflight(scope_raw,fetch_raw,transport,read,guard,*,fictional,history_doc=None):
    # Future actual driver is intentionally not present. Fixture role uses same
    # existing strict batch and replay geometry before any writer factory.
    need(fictional is True and history_doc is None,"ACTUAL_NOEXEC_UNBOUND")
    guard();summary=batch._batch(scope_raw,fetch_raw,transport,lambda i:(guard(),read(i))[1],fictional=True);guard()
    return metadata_plan(summary,fictional=True)
def historical_preflight_shape(summary,history_doc):
    # Pure metadata only; genuine historical custody supplied by external bootstrap later.
    p,f,s,t=history_doc;need(summary["fixture_only"] is False and len(summary["observations"])==225,"CURRENT_BATCH")
    for o,row in zip(summary["observations"],p["rows"]):compare_public(o,row,p["class_order"],p["hold_order"])
    need(summary["files"]==8086,"ORIGINAL_COUNT")
    return metadata_plan(summary,fictional=False)
def metadata_plan(summary,*,fictional):
    cap=m.BatchLimits();seen={};spelling={};dirs=set();files=[];omitted_paths=[];total=0;original=0;chars=0
    need(summary["fixture_only"] is fictional and summary["authority"] is False and summary["materialized"] is False,"SUMMARY")
    for o in summary["observations"]:
        r,z=o["record"],o["receipt"];base=r["location"]
        need(set(o["holds"])<=REVIEWABLE and not any(o["file_class_counts"].get(k,0) for k in ("UNEXPECTED_NATIVE_OR_LOADABLE_HOLD","ARCHIVE_OR_COMPRESSED_REVIEW_HOLD")),"CLASS_REVIEW")
        omitted=m.validate_inspection_evidence(r,z,o["source_exception_evidence"])
        for leaf,size,h,orig_exec in (*z["files"],*omitted):
            path=base+"/"+leaf;xs=m.parts(base)+m.parts(leaf);key=path.lower()
            need(key not in seen,"ORIGINAL_COLLISION");seen[key]=path;total+=size;original+=1
            need(total<=cap.physical and original<=cap.files,"CAP")
            for j in range(1,len(xs)+1):
                x="/".join(xs[:j]);k=x.lower()
                if k not in spelling:spelling[k]=x;chars+=len(x)
                else:need(spelling[k]==x,"CASE_COLLISION")
                need(len(spelling)<=cap.path_nodes and chars<=cap.path_chars,"PATH_CAP")
        for leaf,size,h,_ in omitted:omitted_paths.append(base+"/"+leaf)
        for leaf,size,h,_ in z["files"]:
            parts=m.parts(base)+m.parts(leaf)
            need("node_modules" not in (x.lower() for x in m.parts(leaf)),"EMBEDDED")
            need(".bin" not in (x.lower() for x in parts),"BIN_LINK")
            for j in range(1,len(parts)):dirs.add(parts[:j])
            files.append((parts,size,h,0o400))
    for key in seen:
        x=key.split("/");need(not any("/".join(x[:j]) in seen for j in range(1,len(x))),"ORIGINAL_PARENT_ALIAS")
    need(original==summary["files"] and total==summary["physical_bytes"] and len(files)+len(omitted_paths)==original,"COUNTS")
    if not fictional:need(original==8086 and len(files)==8084 and len(omitted_paths)==2,"HISTORICAL_COUNT")
    return {"observations":summary["observations"],"files":tuple(sorted(files)),"dirs":tuple(sorted(dirs,key=lambda d:(len(d),d))),"omitted":tuple(sorted(omitted_paths)),"original":original,"bytes":total,"fixture_only":fictional,"authority":False}
def fixture_write(plan,read_location,guard,writer_factory,reader_factory,file_type):
    # Fixture-only test port. Actual process/mount/FD identities are external,
    # not established by distinct Python objects.
    need(plan["fixture_only"] is True and plan["authority"] is False,"ACTUAL_NOEXEC_UNBOUND")
    expected={x[0]:x for x in plan["files"]};done=set();guard();writer=writer_factory(plan);closed=False
    try:
        guard();writer.begin()
        for d in plan["dirs"]:guard();writer.create_dir(d)
        for o in plan["observations"]:
            guard();raw=read_location(o["record"]);guard();files,omitted=replay(o,raw,fictional=True)
            for leaf,(v,_) in files.items():
                guard();p=m.parts(o["record"]["location"])+m.parts(leaf);f=expected.get(p)
                need(f is not None and p not in done and len(v)==f[1] and sha(v)==f[2],"WRITE_BIND")
                writer.create_file(file_type(p,v,f[2],0o400));done.add(p)
            del files,raw
        need(done==set(expected),"WRITE_SET")
        # Fixed first full readback, then seal, close, separate second readback.
        guard();first=reader_factory(plan,1);need(first is not writer,"READER_DISTINCT")
        try:guard();first.verify_exact(plan,False);guard()
        finally:first.close()
        for d in reversed(plan["dirs"]):guard();writer.seal_dir(d)
        guard();writer.seal_dir(());guard();writer.finish();writer.close();closed=True
        guard();second=reader_factory(plan,2);need(second is not writer and second is not first,"READER_DISTINCT")
        try:guard();second.verify_exact(plan,True);guard()
        finally:second.close()
        return {"files":len(done),"original":plan["original"],"bytes":plan["bytes"],"two_readbacks":True,"actual_process_independence":False,"actual_writer":False,"authority":False}
    finally:
        if not closed:writer.close()
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_NOEXEC_UNBOUND")
def historical_replay_shape(scope_raw,fetch_raw,transport,read,guard,r31,r32,semantic,optional):
    """Pure byte replay shape only, no dispatch. Future trusted held-reader required.
    All accepted historical digests are exact external immutable bytes; current
    fresh custody/owner acceptance and process identities remain separate.
    """
    hd=history(r31,r32,semantic,optional)
    targets,paths=batch.scope_plan(scope_raw,fetch_raw,fictional=False)
    guard();summary=batch._batch(scope_raw,fetch_raw,transport,lambda i:(guard(),read(i))[1],fictional=False);guard()
    plan=historical_preflight_shape(summary,hd)
    prior={r[0]:r for r in batch.FACTS_ROWS};facts={r[0]:r for r in hd[1]["rows"]}
    by={(n,v):i for i,n,v,_,_ in targets}
    for i,(o,(p,n,v)) in enumerate(zip(plan["observations"],paths)):
        guard();need(o["record"]["location"]==p,"LOCATION")
        raw=read(by[(n,v)]);guard()
        files,omitted=replay(o,raw,fictional=False)
        if i in prior:
            expected=pkg.scope_entry(scope_raw,p)
            current=batch.project_review_row(o,files,expected,prior[i])
            need(current==facts[i],"R032_CURRENT_FACTS")
        del files,raw;guard()
    # No writer factory called. Current owner/independent comparison, exact
    # writer source pins, guard/FD/transport evidence not established by shape.
    return plan
