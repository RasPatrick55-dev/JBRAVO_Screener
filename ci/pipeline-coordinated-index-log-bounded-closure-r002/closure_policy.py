"""Deterministic finite required-edge closure policy. No authority or network."""
from urllib.parse import quote
import re
NAME=re.compile(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z")
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def compatible(v,r,idx):
    try:return idx["matches"](v,r)
    except idx["Hold"]:raise Hold("RANGE_UNQUALIFIED") from None
def verify_scope(s,idx):
    need(s["schema"]=="BOUNDED_ROOTED_CLOSURE_VITE_PATCH_R002" and s["max_new_indexes"]==12 and s["max_total_requests"]==13 and s["historical_observations"]==203 and s["advisory_hold"] is True and s["resolver_authority"] is False,"SCOPE")
    need([x["name"] for x in s["seeds"]]==["is-number","queue-microtask","thenify"] and [x["range"] for x in s["seeds"]]==["^7.0.0","^1.2.2",">=3.1.0 <4"],"SEEDS")
    need(s["vite_exact"]["name"]=="vite" and s["vite_exact"]["version"]=="7.3.8" and s["vite_exact"]["kind"]=="EXACT_VERSION_METADATA" and s["vite_exact"]["endpoint"]=="/vite/7.3.8" and s["vite_exact"]["accept"]=="application/json" and s["vite_exact"]["incoming"]==[{"from":"<ROOT>","from_version":"","kind":"root","range":"7.3.8"}],"VITE_SCOPE")
    known=s["known_provisional_identities"];allow=s["allowed_historical_names"];past=s["previously_observed_names"]
    need(type(known) is dict and len(known)==216 and sum(map(len,known.values()))==220 and type(allow) is dict and len(allow)==31 and type(past) is list and len(set(past))==len(past),"COUNTS")
    need(not (set(allow)&(set(known)|set(past))) and all(x["name"] in allow for x in s["seeds"]),"DISJOINT")
    for n,vs in list(known.items())+list(allow.items()):
        need(type(n) is str and len(n)<=214 and NAME.fullmatch(n) and type(vs) is list and len(vs)>0 and len(set(vs))==len(vs),"IDENTITIES")
        for v in vs:idx["Version"](v)
def request(n,edges,scope,idx):
    need(n in scope["allowed_historical_names"],"NAME_NOT_ALLOWED")
    ranges=sorted({x["range"] for x in edges});need(1<=len(ranges)<=3,"RANGE_CAP")
    for r in ranges:compatible("0.0.0",r,idx)
    incoming=[{"from":e["parent_name"],"from_version":e["parent_version"],"kind":e["relation"],"range":e["range"]} for e in edges]
    return {"name":n,"kind":"ABBREVIATED_PACKAGE_INDEX","endpoint":"/"+quote(n,safe=""),"accept":"application/vnd.npm.install-v1+json","incoming":incoming,"old_selected_versions":scope["allowed_historical_names"][n],"version_selection":"UNSET","bindings":edges}
def selection(req,row,details,idx):
    need(type(row) is dict and type(row.get("s")) is list and type(details) is dict,"ROW")
    ranges={e["range"] for e in req["incoming"]};choices=[]
    for c in row["s"]:
        need(type(c) is list and len(c)==11 and type(c[0]) is str and type(c[4]) is list,"CANDIDATE")
        v=idx["Version"](c[0])
        if c[1] is None or c[2] is not True or c[3] is not True or c[8] is True:continue
        if all(compatible(c[0],r,idx) for r in ranges):choices.append((v,c[0],c))
    need(choices,"NO_OBSERVED_COMPATIBLE")
    stable=[x for x in choices if not x[0].pre]
    _,v,c=max(stable or choices,key=lambda x:(x[0],x[1]))
    need(v in details and type(details[v]) is dict,"DETAIL_REQUIRED")
    d=details[v]
    need(not d.get("acceptDependencies") and "ORPHAN_OPTIONAL_PEER_METADATA_REVIEW" not in c[4],"RELATION_REVIEW")
    return v,d
def plan(scope,records,idx):
    # Exact Vite first; then three fixed seeds, then conditional distinct indexes.
    # Earlier vulnerable identity is historical only; no selection or fallback.
    need(type(records) is list and len(records)<=scope["max_total_requests"],"COUNT")
    pending={};chosen={};queries=[]
    def enqueue(e):
        n=e["name"];r=e["range"]
        need(type(n) is str and len(n)<=214 and NAME.fullmatch(n) and type(r) is str,"EDGE_TYPE")
        compatible("0.0.0",r,idx)
        if n in chosen:
            need(compatible(chosen[n],r,idx),"CONSUMED_CONSTRAINT_CONFLICT");return
        if n in scope["known_provisional_identities"]:
            need(n!="vite" and any(compatible(v,r,idx) for v in scope["known_provisional_identities"][n]),"KNOWN_CONSTRAINT_CONFLICT");return
        need(n in scope["allowed_historical_names"],"NAME_NOT_ALLOWED")
        if n not in pending:pending[n]=[]
        if e not in pending[n]:pending[n].append(e)
    for t in scope["seeds"]:enqueue(dict(t,parent_ordinal=None,parent_body_sha256=None))
    for i in range(len(records)+1):
        if i==0:req=scope["vite_exact"];n="vite"
        else:
            if not pending:
                need(i==len(records),"EXTRA_RECORD")
                return {"next":None,"chosen":chosen,"queries":queries,"status":"REQUIRED_PROJECTION_FRONTIER_CLOSED_REVIEW_ONLY"}
            n=next((x["name"] for x in scope["seeds"] if x["name"] in pending),sorted(pending)[0]);req=request(n,pending.pop(n),scope,idx)
        if i==len(records):
            need(i<scope["max_total_requests"],"REQUEST_CAP")
            return {"next":req,"chosen":chosen,"queries":queries,"status":"NEXT_REQUIRED_METADATA"}
        rec=records[i]
        need(type(rec) is dict and set(rec)=={"ordinal","request","summary","details"} and type(rec["ordinal"]) is int and rec["ordinal"]==i and rec["request"]==req,"PREFIX_BIND")
        row=rec["summary"];need(row.get("name")==req["name"] and row.get("bindings")==req["bindings"],"PREFIX_BIND");need(type(row.get("h")) is str and re.fullmatch("[0-9a-f]{64}",row["h"]) and type(row.get("b")) is int and row["b"]>0,"BODY_BIND")
        v,d=selection(req,row,rec["details"],idx)
        if i==0:need(v=="7.3.8" and row.get("m")==1 and len(row["s"])==1,"VITE_SCOPE")
        else:need(row.get("m")==0,"PREFIX_BIND")
        # npm optionalDependencies override same-name normal dependencies.
        # Conservative STOP rather than dynamically admitting an optional edge.
        dep=d.get("dependencies");opt=d.get("optionalDependencies")
        need((dep is None or type(dep) is dict) and (opt is None or type(opt) is dict),"EDGE_TYPE")
        need(not(set(dep or {}) & set(opt or {})),"OPTIONAL_OVERRIDE_REVIEW")
        chosen[n]=v;queries.append(n)
        for relation in ("dependencies","peerDependencies"):
            m=d.get(relation)
            if m is None:continue
            need(type(m) is dict and len(m)<=512,"EDGE_TYPE")
            for child,r in sorted(m.items()):
                if relation=="peerDependencies" and (d.get("peerDependenciesMeta") or {}).get(child,{}).get("optional") is True:continue
                enqueue({"name":child,"range":r,"parent_name":n,"parent_version":v,"relation":relation,"parent_ordinal":i,"parent_body_sha256":row["h"]})
    raise Hold("PREFIX_BIND")
