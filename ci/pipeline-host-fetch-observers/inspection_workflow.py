"""Fixed prospective acquisition/inspection lane; real dispatch remains hard HOLD."""
import hashlib, re
import archive_fetcher as fetch
import batch_inspection as batch
import archive_inspection as obs
import package_admission as pkg
import admission_glue as a

ACTUAL_OWNER_SEAL="38871d693a00205aa1b095f28f7e480305ff6ca5ae6cd01e2dac5291278fe943"
ACTUAL_ADAPTERS="38871d693a00205aa1b095f28f7e480305ff6ca5ae6cd01e2dac5291278fe943"
PHASE_LIMITS={"PREFLIGHT":90,"IMAGE_PULL":420,"ACQUIRE":422,"OBSERVER_1":450,"OBSERVER_2":450,"FINAL":60}
OUTER_SECONDS=1980  # prospective: sum 1892s, remaining 88s startup/reconciliation
OWNER_WINDOW_MAX=2100
OWNER_MIN_RESERVE=2010
ARCHIVE_ROOT="/archive"
ARCHIVE_CAP=335544320
ARCHIVE_INODES=4096
PUBLIC_CAP=90*1024
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def h(v):return pkg.h(v)
def d(v):return a.digest(v)
def checked_now(port,last,end):
    now=port.now_ns()
    need(type(now)is int and last<=now<end,"CLOCK_OR_DEADLINE")
    return now

def schedule_fixed(scope,port,run_sha,claim_sha,outer_end):
    """Fixed worker admission algorithm. Port is future owned supervisor:
    spawn(target,reservation,worker_end) returns exact handle; wait_any receives
    active handle tuple and deadline; finish returns one typed transport receipt
    after owned worker exit/EOF/reap, same retained file readback. A failed or
    unknown result latches HOLD; abort_owned may reconcile only known handles,
    never retry or delete a partial artifact. No actual port exists here."""
    need(type(outer_end)is int and h(run_sha) and h(claim_sha),"LANE_PIN")
    targets=fetch.scope_check(scope,fetch.EXACT_SCOPE_SHA)
    now=port.now_ns();need(type(now)is int and 0<now<outer_end,"CLOCK")
    end=min(outer_end,now+PHASE_LIMITS["ACQUIRE"]*10**9)
    active={};completed={};seen_handles=set();admitted=0;accepted=0
    while len(completed)<len(targets):
        while admitted<len(targets) and len(active)<4:
            now=checked_now(port,now,end)
            need(not active or now<min(q[2] for q in active.values()),"WORKER_DEADLINE")
            if accepted+sum(q[1] for q in active.values())>=fetch.TOTAL_CAP:
                need(bool(active),"AGGREGATE_EXHAUSTED");break
            # A last launch cannot overrun the phase deadline.
            worker_end=min(end,now+15*10**9)
            if worker_end-now<10**9:raise Hold("INSUFFICIENT_WORKER_WINDOW")
            reserved=fetch.reserve(accepted,[q[1] for q in active.values()])
            ordinal=admitted;admitted+=1  # intent consumed before dispatch
            need(port.record_intent(ordinal,reserved,worker_end) is True,"INTENT_UNBOUND")
            now=checked_now(port,now,end)
            need(now<worker_end and worker_end-now>=10**9 and (not active or now<min(q[2] for q in active.values())),"POST_INTENT_DEADLINE")
            handle=port.spawn(targets[ordinal],reserved,worker_end)
            need(type(handle)is int and handle>0 and handle not in seen_handles,"WORKER_ID");seen_handles.add(handle)
            active[handle]=(ordinal,reserved,worker_end)
        need(active,"NO_WORKER")
        now=checked_now(port,now,end)
        deadline=min(q[2] for q in active.values())
        need(now<deadline,"WORKER_DEADLINE")
        handle=port.wait_any(tuple(active),deadline)
        now=checked_now(port,now,end)
        need(type(handle)is int and handle in active,"UNKNOWN_WORKER")
        ordinal,reserved,worker_end=active[handle]
        need(now<worker_end,"WORKER_DEADLINE")
        row=port.finish(handle,ordinal)
        now=checked_now(port,now,end)
        need(now<worker_end,"WORKER_DEADLINE")
        need(type(row)is dict and row.get("record")==targets[ordinal] and row.get("run_sha256")==run_sha and row.get("claim_sha256")==claim_sha,"WORKER_RECEIPT")
        source=row.get("source")
        need(type(source)is dict and source.get("reserved")==reserved,"RESERVATION_DRIFT")
        verified=fetch.receipt(targets[ordinal],source,source["bytes"],row["readback_sha256"],row["readback_sri"],run_sha,claim_sha,row["closure"])
        need(row==verified,"WORKER_RECEIPT")
        accepted+=source["bytes"];need(accepted<=fetch.TOTAL_CAP,"AGGREGATE")
        del active[handle];completed[ordinal]=row
    need(admitted==223 and not active and len(completed)==223,"ACQUIRE_COUNT")
    rows=[completed[i] for i in range(223)]
    aggregate=fetch.aggregate(scope,fetch.EXACT_SCOPE_SHA,rows,run_sha,claim_sha)
    return rows,aggregate

def transport_bridge(scope,package_raw,rows,readback,run_sha,claim_sha):
    """Exact source and current readback shape; caller does NOT certify custody."""
    expected=batch.scope_plan(package_raw,a.canonical(scope),fictional=False)[0]
    q=fetch.aggregate(scope,fetch.EXACT_SCOPE_SHA,rows,run_sha,claim_sha)
    need(type(readback)is dict and set(readback)=={"run_sha256","claim_sha256","scope_sha256","rows","host_backing_rw_noexec","no_other_writer","all_workers_closed","authority"},"READBACK")
    need((readback["run_sha256"],readback["claim_sha256"],readback["scope_sha256"])==(run_sha,claim_sha,fetch.EXACT_SCOPE_SHA) and readback["authority"] is False and all(readback[k] is True for k in ("host_backing_rw_noexec","no_other_writer","all_workers_closed")),"READBACK")
    rb=readback["rows"];need(type(rb)is list and len(rb)==223,"READBACK_COUNT")
    pins=[];file_ids=[];seen=set();mount=None
    for i,(target,row,c) in enumerate(zip(expected,rows,rb)):
        need(type(c)is dict and set(c)=={"ordinal","filename","size","sha256","integrity","device","inode","mount_id","uid","gid","mode","nlink"},"READBACK_ROW")
        need(type(c["ordinal"])is int and c["ordinal"]==i and c["filename"]==f"archive-{i:03d}.tgz" and type(c["size"])is int and c["size"]==row["source"]["bytes"] and c["sha256"]==row["readback_sha256"] and c["integrity"]==target[4],"READBACK_ROW")
        need(all(type(c[k])is int and c[k]>0 for k in ("device","inode","mount_id")) and type(c["uid"])is int and type(c["gid"])is int and c["uid"]==c["gid"]==65532 and type(c["mode"])is int and c["mode"]==0o600 and type(c["nlink"])is int and c["nlink"]==1,"FILE_ID")
        key=(c["device"],c["inode"]);need(key not in seen,"FILE_ALIAS");seen.add(key)
        if mount is None:mount=(c["device"],c["mount_id"])
        need(mount==(c["device"],c["mount_id"]),"MOUNT_DRIFT")
        pins.append((*target,c["size"],c["sha256"]));file_ids.append(key)
    return {"rows":tuple(pins),"transport_sha256":q["rows_sha256"],"custody_sha256":d(readback),"fixture_only":False,"authority":False},tuple(file_ids)

def compare_observations(first,second,term1,term2,source_sha,transport_sha,custody_sha):
    """Comparison only. Separate process terminal shape not authentication."""
    need(all(h(x) for x in (source_sha,transport_sha,custody_sha)),"COMPARE_PIN")
    for n,term,o in ((1,term1,first),(2,term2,second)):
        need(type(term)is dict and set(term)=={"role","source_sha256","transport_sha256","custody_sha256","batch_sha256","terminal_sha256","owned_invocation_sha256","root_readback_sha256","started_ns","finished_ns","exit","pid","owned_reaped","eof","network_none","readonly_source","scope_history"},"TERMINAL")
        need(type(term["role"])is int and term["role"]==n and term["source_sha256"]==source_sha and term["transport_sha256"]==transport_sha and term["custody_sha256"]==custody_sha and term["batch_sha256"]==d(o) and all(h(term[k]) for k in ("terminal_sha256","owned_invocation_sha256","root_readback_sha256")),"TERMINAL_BIND")
        need(type(term["started_ns"])is int and type(term["finished_ns"])is int and 0<=term["started_ns"]<term["finished_ns"] and term["finished_ns"]-term["started_ns"]<=450*10**9,"TERMINAL_TIMING")
        need(type(term["exit"])is int and term["exit"]==0 and type(term["pid"])is int and term["pid"]==0 and all(term[k] is True for k in ("owned_reaped","eof","network_none","readonly_source")) and term["scope_history"]=="UNKNOWN","TERMINAL_CLOSURE")
        need(type(o)is dict and o["schema"]=="BATCH_INSPECTION_R002" and o["status"]=="OBSERVED_NOT_ACCEPTED_HOLD" and o["transport_sha256"]==transport_sha and o["custody_sha256"]==custody_sha and o["authority"] is False,"OBSERVATION")
    need(term1["finished_ns"]<=term2["started_ns"] and term1["owned_invocation_sha256"]!=term2["owned_invocation_sha256"],"OBSERVER_ORDER")
    need(first is not second and term1["terminal_sha256"]!=term2["terminal_sha256"] and d(first)==d(second),"OBSERVATION_MISMATCH")
    return {"status":"TWO_OBSERVATIONS_MATCH_REVIEW_HOLD","batch_sha256":d(first),
            "terminal_hashes":(term1["terminal_sha256"],term2["terminal_sha256"]),"same_source":True,
            "independent_implementation":False,"independent_review_verified":False,"authority":False}

def public_row(ordinal,o,path,n,v,kinds,hold_codes):
    need(type(ordinal)is int and 0<=ordinal<225,"PUBLIC_ORDINAL")
    need((o["record"]["location"],o["record"]["name"],o["record"]["version"])==(path,n,v),"PUBLIC_PATH")
    counts=o["file_class_counts"];holds=o["holds"]
    need(type(counts)is dict and set(counts)<=set(kinds) and all(type(x)is int and 0<x<=4096 for x in counts.values()) and type(holds)is list and set(holds)<=set(hold_codes),"PUBLIC_ENUM")
    need(h(o["receipt"]["archive_sha256"]),"PUBLIC_ARCHIVE")
    return [ordinal,d(o),o["receipt"]["archive_sha256"],[counts.get(k,0) for k in kinds],sum(1<<hold_codes.index(k) for k in set(holds))]

def validate_public_binding(o,c):
    keys={"schema","fixture_only","scope_sha256","fetch_scope_sha256","transport_sha256","custody_sha256",
          "transport_rows_sha256","observations","unique_archives","physical_locations","unique_compressed_bytes",
          "physical_bytes","files","path_nodes","path_chars","receipt_projection_bytes","class_counts",
          "classes_requiring_review","class_dispositions","locations_with_review_holds","status",
          "independent_review_verified","custody_verified","optional_qualified","placement_qualified",
          "abi_qualified","materialized","authority"}
    need(type(o)is dict and set(o)==keys and o["schema"]=="BATCH_INSPECTION_R002" and o["status"]=="OBSERVED_NOT_ACCEPTED_HOLD" and o["fixture_only"] is False and all(o[k] is False for k in ("independent_review_verified","custody_verified","optional_qualified","placement_qualified","abi_qualified","materialized","authority")),"PUBLIC_BIND")
    need(o["scope_sha256"]==pkg.SCOPE_SHA and o["fetch_scope_sha256"]==batch.FETCH_SHA and all(h(o[k]) for k in ("transport_sha256","custody_sha256","transport_rows_sha256")),"PUBLIC_SCOPE")
    need(type(o["unique_archives"])is int and o["unique_archives"]==223 and type(o["physical_locations"])is int and o["physical_locations"]==225 and type(o["observations"])is tuple and len(o["observations"])==225,"PUBLIC_COUNTS")
    need(type(c)is dict and set(c)=={"status","batch_sha256","terminal_hashes","same_source","independent_implementation","independent_review_verified","authority"} and c["status"]=="TWO_OBSERVATIONS_MATCH_REVIEW_HOLD" and c["same_source"] is True and all(c[k] is False for k in ("independent_implementation","independent_review_verified","authority")),"PUBLIC_COMPARISON")
    t=c["terminal_hashes"];need(type(t)is tuple and len(t)==2 and all(h(x) for x in t) and t[0]!=t[1] and h(c["batch_sha256"]) and c["batch_sha256"]==d(o),"PUBLIC_TERMINALS")

def public_projection(scope_raw,fetch_raw,observation,comparison):
    """No raw archive, manifest, names, declaration relationships or file paths
    are emitted. Fixed ordinal hashes/finite dispositions only, bounded ASCII.
    This is not the full private record/receipt and cannot prove acceptance."""
    _,paths=batch.scope_plan(scope_raw,fetch_raw,fictional=False)
    validate_public_binding(observation,comparison)
    items=observation["observations"];need(type(items)is tuple and len(items)==225,"PUBLIC_COUNT")
    kinds=tuple(sorted(obs.CLASS_DISPOSITIONS))
    hold_codes=("ACCEPT_DEPENDENCIES_REVIEW","BIN_DRIFT","BIN_UNPROJECTED_REVIEW","DECLARATION_DRIFT","EXACT_SOURCE_EXCEPTION_REVIEW","INSTALL_BEHAVIOR_REVIEW","OPTIONAL_OVERRIDE_REVIEW","SCRIPT_DIGEST_DRIFT","SCRIPT_PRESENCE_DRIFT","UNEXPECTED_PAYLOAD","UNPROJECTED_METADATA")
    rows=[public_row(ordinal,o,path,n,v,kinds,hold_codes) for ordinal,(o,(path,n,v)) in enumerate(zip(items,paths))]
    out={"schema":"PUBLIC_ARCHIVE_INSPECTION_DIGESTS_R001","status":"REVIEW_HOLD","scope_sha256":pkg.SCOPE_SHA,
         "fetch_sha256":batch.FETCH_SHA,"batch_sha256":comparison["batch_sha256"],"transport_sha256":observation["transport_sha256"],
         "terminal_hashes":comparison["terminal_hashes"],"class_order":kinds,"hold_order":hold_codes,"rows":rows,
         "authority":False,"raw_emitted":False,"independent_review_verified":False}
    body=a.canonical(out);need(len(body)<=PUBLIC_CAP,"PUBLIC_CAP")
    return body

def review_facts_role(role,scope_raw,fetch_raw,transport,root_key,file_keys,guard):
    need(ACTUAL_OWNER_SEAL is not None and ACTUAL_ADAPTERS is not None and type(role)is int and role==1,"ACTUAL_OBSERVER_UNBOUND")
    import held_archive_reader
    guard();reader=held_archive_reader.HeldArchiveReader(root_key,file_keys,transport)
    try:
        out=batch.review_facts(scope_raw,fetch_raw,transport,reader,guard);guard();reader.check_root()
    finally:reader.close()
    guard();return out

def observer_role(role,scope_raw,fetch_raw,transport,root_key,file_keys):
    """Future same-source read-only role. No argv-provided arbitrary path,
    no writes, no package code, and no public output. The externally owned
    private bounded result channel/role process remains unqualified."""
    need(ACTUAL_OWNER_SEAL is not None and ACTUAL_ADAPTERS is not None,"ACTUAL_OBSERVER_UNBOUND")
    need(type(role)is int and role in (1,2),"ROLE")
    import held_archive_reader
    reader=held_archive_reader.HeldArchiveReader(root_key,file_keys,transport)
    try:
        result=batch._batch(scope_raw,fetch_raw,transport,reader,fictional=False)
        reader.check_root()
    finally:reader.close()
    return result

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_OWNER_STORAGE_TRANSPORT_OBSERVER_ADAPTERS_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
