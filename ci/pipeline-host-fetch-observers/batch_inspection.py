"""Inert bounded batch inspection. No source filesystem, writer or live route."""
import archive_inspection as obs
import admission_glue as a
import materialization as m
import package_admission as pkg

ACTUAL_BATCH_SEAL=None
BATCH_OCTAL_HOLD=None
BATCH_NATIVE_HOLD=None
BATCH_TEXT_HOLD=None
BATCH_PREFIX_HOLD=None
BATCH_JSON_ORDINAL=None
BATCH_JSON_PREFIX=""
BATCH_RESOLVE_QUARANTINE=None
ACTUAL_OBSERVER_SEAL=None
FETCH_SHA="d5f08a8265b779c4f9eb8592747d6c300c9cf70e3ab1e4b77fde234c4af8f994"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def h(v):return pkg.h(v)
def digest(v):return a.digest(v)

def scope_plan(scope_raw,fetch_raw=None,*,fictional=False):
    """Pure exact location and archive identity bridge; not a transport receipt."""
    need(type(fictional)is bool,"FIXTURE")
    if fictional:
        need(fetch_raw is None,"FIXTURE_FETCH")
        entries=a.fixture_scope(scope_raw)
        paths=tuple(sorted(entries))
        targets={}
        for p in paths:
            e=entries[p];k=(e["name"],e["version"])
            pair=(e["resolved"],e["integrity"])
            need(k not in targets or targets[k]==pair,"DUPLICATE_COORDINATE")
            targets[k]=pair
        return tuple((i,*k,*targets[k]) for i,k in enumerate(sorted(targets))),tuple((p,entries[p]["name"],entries[p]["version"]) for p in paths)
    need(type(scope_raw)is bytes and len(scope_raw)==pkg.SCOPE_BYTES and pkg.sha(scope_raw)==pkg.SCOPE_SHA,"SCOPE_PIN")
    need(type(fetch_raw)is bytes and len(fetch_raw)==53810 and pkg.sha(fetch_raw)==FETCH_SHA,"FETCH_PIN")
    q=pkg.strict_json(scope_raw,262144);f=pkg.strict_json(fetch_raw,65536)
    need(q["actual_authority"] is False and f["authority"] is False and f["count"]==223 and f["per_cap"]==m.Limits().compressed,"SCOPE")
    targets=tuple((r["ordinal"],r["name"],r["version"],r["url"],r["integrity"]) for r in f["targets"])
    coords={(n,v):(u,s) for _,n,v,u,s in targets}
    selected={(r["name"],r["version"]):(r["resolved"],r["integrity"]) for r in q["identities"]}
    paths=tuple((r["path"],r["name"],r["version"]) for r in q["locations"])
    need(len(targets)==len(coords)==len(selected)==223 and selected==coords and tuple(r[0] for r in targets)==tuple(range(223)),"COORDINATES")
    need(len(paths)==len({p for p,_,_ in paths})==225 and {(n,v) for _,n,v in paths}==set(coords),"LOCATIONS")
    return targets,paths

# Diagnostic only: fixed bit positions, no strings/paths/values from archives.
# TOP flags 0 missing, 1 exec, 2 pkg strict JSON refused, 3 replay strict
# JSON refused, 4 name/version mismatch. Native classifier bits 5..13:
# UTF8, SYNTAX, OTHER, NON_OBJECT, DUPLICATE, NUMBER, SIZE, SCRIPTS, BIN.
# Nested mask admits only the latter bits. A zero is NOT package acceptance.
JSON_CLASS_BITS={"UTF8":5,"SYNTAX":6,"OTHER":7,"NON_OBJECT":8,
                 "PACKAGE_JSON_DUPLICATE":9,"PACKAGE_JSON_NUMBER":10,
                 "PACKAGE_JSON_SIZE":11,"PACKAGE_SCRIPTS":12,"PACKAGE_BIN":13}
def json_masks(files,location,name,version,lim,guard):
    top=0;nested=0
    if "package.json" not in files:top|=1
    else:
        body,x=files["package.json"]
        if x:top|=2
        if len(body)>lim.json:top|=4|8
        else:
            for parser,bit,kind in ((pkg.strict_json,4,pkg.Hold),(m.strict_json,8,m.Hold)):
                guard()
                try:o=parser(bytes(body),lim.json)
                except kind:top|=bit
                else:
                    if o.get("name")!=name or o.get("version")!=version:top|=16
    for leaf,(body,x) in files.items():
        guard()
        if leaf.rsplit("/",1)[-1].lower()!="package.json":continue
        try:obs.elf.file_class(location+"/"+leaf,bytes(body),0o500 if x else 0o400)
        except obs.elf.Hold as exc:
            code=exc.args[0] if len(exc.args)==1 else None
            kind=getattr(exc,"json_kind",None) if code=="PACKAGE_JSON" else code
            if kind not in JSON_CLASS_BITS:raise
            bit=1<<JSON_CLASS_BITS[kind]
            if "/" in leaf:nested|=bit
            else:top|=bit
    return top,nested

HISTORICAL_MASKS_SHA="aa38060b443d117ba38ae5b6f30e0acf5db1d056a1e6b89d7750c8fd4c6ece17"
HISTORICAL_RUN=53225338236
BATCH_REMAINING=None

def json_survey(scope_raw,fetch_raw,transport,read,guard):
    # Historical 0..180 masks are evidence from earlier exact run, not claimed
    # newly scanned. Only 96/102 and 181..222 are now parsed; all transport
    # rows still pinned. Fresh subset caps do not prove global historical sums.
    global BATCH_OCTAL_HOLD,BATCH_TEXT_HOLD,BATCH_PREFIX_HOLD,BATCH_JSON_ORDINAL,BATCH_JSON_PREFIX,BATCH_RESOLVE_QUARANTINE,BATCH_REMAINING
    BATCH_OCTAL_HOLD=None;BATCH_TEXT_HOLD=None;BATCH_PREFIX_HOLD=None;BATCH_JSON_ORDINAL=None;BATCH_JSON_PREFIX="";BATCH_RESOLVE_QUARANTINE=None
    fresh={"historical_run":HISTORICAL_RUN,"historical_masks_sha256":HISTORICAL_MASKS_SHA,"historical_masks":"".join("00020000" if i in (96,102) else "00000000" for i in range(181)),"manifest_rows":[],"suffix_masks":"","resolve":None,"active_ordinal":None,"complete":False,"authority":False}
    BATCH_REMAINING=fresh
    targets,paths=scope_plan(scope_raw,fetch_raw,fictional=False)
    need(type(transport)is dict and set(transport)=={"rows","transport_sha256","custody_sha256","fixture_only","authority"} and h(transport["transport_sha256"]) and h(transport["custody_sha256"]) and transport["fixture_only"] is False and transport["authority"] is False,"TRANSPORT")
    rows=transport["rows"];need(type(rows)is tuple and len(rows)==len(targets)==223,"TRANSPORT_ROWS")
    cap=m.BatchLimits();lim=m.Limits();total=0;physical=0;count=0;chars=0;seen=set();spell={}
    locset={p.lower():p for p,_,_ in paths};need(len(locset)==len(paths),"LOCATION_ALIAS")
    for target,row in zip(targets,rows):
        guard();need(type(row)is tuple and len(row)==7 and type(row[0])is int and row[:5]==target and type(row[5])is int and 18<=row[5]<=lim.compressed and h(row[6]),"TRANSPORT_ROW")
        total+=row[5];need(total<=cap.unique_compressed,"COMPRESSED_CAP")
    for ordinal in (96,102,*range(181,223)):
        guard();fresh["active_ordinal"]=ordinal;BATCH_JSON_ORDINAL=ordinal
        row=rows[ordinal];i,n,v,url,sri,size,digest0=row;need(i==ordinal,"TRANSPORT_ROW")
        locations=[p for p,pn,pv in paths if (pn,pv)==(n,v)];need(locations,"LOCATION")
        raw=read(ordinal);guard();need(type(raw)is bytes and len(raw)==size and pkg.sha(raw)==digest0,"HELD_ARCHIVE_PIN")
        top=nested=0;manifest_report=None;resolve_report=None
        for p in locations:
            guard();parts,names=m.location(p);need(names[-1]==n,"LOCATION_IDENTITY")
            for i in range(1,len(parts)):
                if parts[i]=="node_modules":
                    ancestor="/".join(parts[:i]);need(locset.get(ancestor.lower())==ancestor,"MISSING_PARENT")
            def evaluate(files,omitted):
                nonlocal physical,count,chars
                # Account the entire original view, including omitted fixture
                # leaves, before deriving private JSON-only view.
                need(omitted==() or ordinal==181 and omitted==m.RESOLVE_EXACT_PAIR,"QUARANTINE_PIN")
                for leaf,(body,x) in files.items():
                    guard();physical+=len(body);count+=1;need(physical<=cap.physical and count<=cap.files,"PHYSICAL_CAP")
                    path=p+"/"+leaf;key=path.lower();need(key not in seen,"FILE_COLLISION");seen.add(key)
                    x=path.split("/")
                    for j in range(1,len(x)+1):
                        q="/".join(x[:j]);key=q.lower()
                        if key not in spell:
                            spell[key]=q;chars+=len(q);need(len(spell)<=cap.path_nodes and chars<=cap.path_chars,"PATH_CAP")
                        else:need(spell[key]==q,"CASE_COLLISION")
                view={k:v for k,v in files.items() if k not in omitted}
                return json_masks(view,p,n,v,lim,guard)
            try:
                if ordinal in (96,102):
                    need(len(locations)==1,"QUARANTINE_PIN")
                    report=m.exec_manifest_diagnostic(raw,lim,ordinal,p,n,v,url,sri,evaluate)
                    guard();manifest_report=report
                elif ordinal==181:
                    need(len(locations)==1 and (p,n,v,url,sri)==m.RESOLVE_PIN and not any(other.startswith(p+"/") for other in locset.values()),"QUARANTINE_PIN")
                    budget=(cap.physical-physical,cap.files-count,cap.path_nodes-len(spell),cap.path_chars-chars)
                    (t,k),report=m.resolve_json_diagnostic(raw,lim,p,n,v,url,sri,guard,budget,evaluate)
                    guard();resolve_report=report;top|=t;nested|=k
                else:
                    files=m.tar_selected(raw,lim,p,n,v,url,sri)
                    t,k=evaluate(files,());top|=t;nested|=k;del files
            except m.Hold as exc:
                if ordinal==181 and type(getattr(exc,"resolve_quarantine",None))is dict:BATCH_RESOLVE_QUARANTINE=exc.resolve_quarantine;fresh["resolve"]=exc.resolve_quarantine
                if exc.args==("OCTAL",) and type(getattr(exc,"octal_failure",None))is dict:BATCH_OCTAL_HOLD={"ordinal":ordinal,**exc.octal_failure}
                if exc.args in (("TEXT_PADDING",),("TEXT_FIELD",)) and type(getattr(exc,"text_failure",None))is dict:BATCH_TEXT_HOLD={"ordinal":ordinal,**exc.text_failure}
                if exc.args==("PACKAGE_PREFIX",) and type(getattr(exc,"prefix_failure",None))is dict:BATCH_PREFIX_HOLD={"ordinal":ordinal,**exc.prefix_failure}
                raise
        del raw;guard()
        if manifest_report is not None:fresh["manifest_rows"].append(manifest_report)
        if resolve_report is not None:fresh["resolve"]=resolve_report
        if ordinal>=181:fresh["suffix_masks"]+=f"{top:04x}{nested:04x}"
        fresh["active_ordinal"]=None;BATCH_JSON_ORDINAL=None;guard()
    for key in seen:
        guard();x=key.split("/");need(not any("/".join(x[:j]) in seen for j in range(1,len(x))),"FILE_PARENT_ALIAS")
    need(len(fresh["suffix_masks"])==42*8 and len(fresh["manifest_rows"])==2,"SURVEY_INPUT")
    guard();fresh["complete"]=True
    return fresh

def _batch(scope_raw,fetch_raw,transport,read,*,fictional):
    """Private pure candidate seam; future real adapter unbound. read(ordinal)
    must supply one immutable held byte object, never a network callback."""
    global BATCH_OCTAL_HOLD,BATCH_NATIVE_HOLD,BATCH_TEXT_HOLD,BATCH_PREFIX_HOLD
    BATCH_OCTAL_HOLD=None;BATCH_NATIVE_HOLD=None;BATCH_TEXT_HOLD=None;BATCH_PREFIX_HOLD=None
    targets,paths=scope_plan(scope_raw,fetch_raw,fictional=fictional)
    need(type(transport)is dict and set(transport)=={"rows","transport_sha256","custody_sha256","fixture_only","authority"},"TRANSPORT")
    need(h(transport["transport_sha256"]) and h(transport["custody_sha256"]) and transport["fixture_only"] is fictional and transport["authority"] is False,"TRANSPORT")
    rows=transport["rows"];need(type(rows)is tuple and len(rows)==len(targets),"TRANSPORT_ROWS")
    pins={};compressed=0;lim=m.Limits();cap=m.BatchLimits()
    for target,row in zip(targets,rows):
        need(type(row)is tuple and len(row)==7 and type(row[0])is int and row[:5]==target and type(row[5])is int and 18<=row[5]<=lim.compressed and h(row[6]),"TRANSPORT_ROW")
        compressed+=row[5];need(compressed<=cap.unique_compressed,"COMPRESSED_CAP")
        pins[row[1:3]]=row
    observations=[];physical=0;file_count=0;chars=0;receipt_bytes=4096;seen={};spelling={};dups={};class_counts={};review=set();hold_count=0
    locset={p.lower():p for p,_,_ in paths}
    need(len(locset)==len(paths),"LOCATION_ALIAS")
    for p,n,v in paths:
        parts,names=m.location(p);need(names[-1]==n,"LOCATION_IDENTITY")
        for i in range(1,len(parts)):
            if parts[i]=="node_modules":
                ancestor="/".join(parts[:i]);need(locset.get(ancestor.lower())==ancestor,"MISSING_PARENT")
        pin=pins[(n,v)]
        raw=read(pin[0]);need(type(raw)is bytes and len(raw)==pin[5] and pkg.sha(raw)==pin[6],"HELD_ARCHIVE_PIN")
        try:o=obs._observe(raw,scope_raw,p,fictional)
        except m.Hold as exc:
            if exc.args==("OCTAL",) and type(getattr(exc,"octal_failure",None)) is dict:
                BATCH_OCTAL_HOLD={"ordinal":pin[0],**exc.octal_failure}
            if exc.args in (("TEXT_PADDING",),("TEXT_FIELD",)) and type(getattr(exc,"text_failure",None)) is dict:
                BATCH_TEXT_HOLD={"ordinal":pin[0],**exc.text_failure}
            if exc.args==("PACKAGE_PREFIX",) and type(getattr(exc,"prefix_failure",None)) is dict:
                BATCH_PREFIX_HOLD={"ordinal":pin[0],**exc.prefix_failure}
            raise
        except obs.elf.Hold as exc:
            if type(getattr(exc,"native_failure",None))is dict:
                BATCH_NATIVE_HOLD={"ordinal":pin[0],**exc.native_failure}
            raise
        del raw
        r=o["record"];z=o["receipt"]
        need((r["name"],r["version"],r["resolved"],r["integrity"],r["compressed_bytes"],z["archive_sha256"])==pin[1:],"RECORD_PIN")
        # Repeated coordinates must have identical complete record and receipt
        # content except the explicitly modeled physical location.
        k=(n,v);same=digest([{k:v for k,v in x.items() if k!="location"} for x in (r,z)])
        need(k not in dups or dups[k]==same,"DUPLICATE_ARCHIVE_DRIFT");dups[k]=same
        m.validate_receipt_shape(z,lim)
        for leaf,size,sha,orig_exec in z["files"]:
            physical+=size;file_count+=1;need(physical<=cap.physical and file_count<=cap.files,"PHYSICAL_CAP")
            path=p+"/"+leaf;key=path.lower()
            need(key not in seen,"FILE_COLLISION");seen[key]=path
            x=path.split("/")
            for j in range(1,len(x)+1):
                q="/".join(x[:j]);key=q.lower()
                if key not in spelling:
                    spelling[key]=q;chars+=len(q);need(len(spelling)<=cap.path_nodes and chars<=cap.path_chars,"PATH_CAP")
                else:need(spelling[key]==q,"CASE_COLLISION")
        for kind,count in o["file_class_counts"].items():class_counts[kind]=class_counts.get(kind,0)+count
        review.update(o["file_class_review_required"])
        hold_count+=bool(o["holds"] or o["file_class_review_required"])
        receipt_bytes+=len(a.canonical(o))+1;need(receipt_bytes<=cap.receipt_chars,"RECEIPT_CAP")
        observations.append(o)
    for key in seen:
        x=key.split("/");need(not any("/".join(x[:j]) in seen for j in range(1,len(x))),"FILE_PARENT_ALIAS")
    need(len(dups)==len(targets) and sum(class_counts.values())==file_count,"CLOSURE_COUNTS")
    return {"schema":"BATCH_INSPECTION_R002","fixture_only":fictional,"scope_sha256":pkg.sha(scope_raw),
            "fetch_scope_sha256":None if fictional else FETCH_SHA,
            "transport_sha256":transport["transport_sha256"],"custody_sha256":transport["custody_sha256"],
            "transport_rows_sha256":digest(rows),"observations":tuple(observations),
            "unique_archives":len(targets),"physical_locations":len(paths),"unique_compressed_bytes":compressed,
            "physical_bytes":physical,"files":file_count,"path_nodes":len(spelling),"path_chars":chars,
            "receipt_projection_bytes":receipt_bytes,"class_counts":class_counts,"classes_requiring_review":sorted(review),
            "class_dispositions":{k:obs.CLASS_DISPOSITIONS[k] for k in class_counts},
            "locations_with_review_holds":hold_count,"status":"OBSERVED_NOT_ACCEPTED_HOLD",
            "independent_review_verified":False,"custody_verified":False,"optional_qualified":False,
            "placement_qualified":False,"abi_qualified":False,"materialized":False,"authority":False}

def inspect_batch(scope_raw,transport,read,*,fictional=False):
    need(fictional is True,"ACTUAL_BATCH_UNBOUND")
    return _batch(scope_raw,None,transport,read,fictional=True)

def compare_fixture_observers(first,second,first_terminal,second_terminal):
    """Compare two already-produced fictional observations, no origin/auth proof."""
    need(type(first)is dict and type(second)is dict and first is not second,"DISTINCT_FIXTURE")
    need(first.get("schema")==second.get("schema")=="BATCH_INSPECTION_R002" and
         first.get("status")==second.get("status")=="OBSERVED_NOT_ACCEPTED_HOLD" and
         type(first.get("observations")) is tuple and type(second.get("observations")) is tuple and
         first.get("fixture_only") is True and second.get("fixture_only") is True and
         first.get("authority") is False and second.get("authority") is False,"FIXTURE")
    need(h(first_terminal) and h(second_terminal) and first_terminal!=second_terminal,"FIXTURE_TERMINALS")
    need(digest(first)==digest(second),"OBSERVATION_MISMATCH")
    return {"status":"FIXTURE_COMPARISON_ONLY_HOLD","batch_sha256":digest(first),
            "terminal_hashes":(first_terminal,second_terminal),"independent_review_verified":False,"authority":False}

def actual_admission(*args,**kwargs):raise Hold("ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
