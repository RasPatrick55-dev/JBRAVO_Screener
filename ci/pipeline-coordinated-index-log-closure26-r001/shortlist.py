"""Bounded deterministic per-range shortlist; not a selector or complete graph."""
import copy,re
LINE_CAP=4096
TOTAL_CAP=92160
BODY_LOG_CAP=90112
def shortlist_index(raw,req,idx,g,proj):
    if req["name"]=="debug":
        idx["need"](len(raw)==75577 and idx["sha"](raw)=="ea8d5e77e2686a294cf488931647688d970cd3e60e1864c66a3f7b5d3c34bf05","DEBUG_BODY_PIN")
    o=idx["parse_index"](raw)
    ranges,eligible=idx["compatible_versions"](o,req)
    Version=idx["Version"];canon=idx["canonical"];sha=idx["sha"];need=idx["need"]
    candidates={}
    def rank(x):return (Version(x[0]),x[0])
    def choose(item,index,kind):
        v,hits,obj=item
        if v not in candidates:candidates[v]={"obj":obj,"reasons":{"stable":[],"prerelease":[],"old":[]}}
        candidates[v]["reasons"][kind].append(index)
    stats=[]
    old=set(req["old_selected_versions"])
    for k,r in enumerate(ranges):
        matches=[x for x in eligible if k in x[1]]
        stable=[x for x in matches if not Version(x[0]).pre]
        pre=[x for x in matches if Version(x[0]).pre] # already same-core explicit opt-in
        historic=[x for x in matches if x[0] in old]
        if stable:choose(max(stable,key=rank),k,"stable")
        if pre:choose(max(pre,key=rank),k,"prerelease")
        if historic:choose(max(historic,key=rank),k,"old")
        stats.append([len(matches),len(historic)])
    need(len(ranges)<=3 and len(candidates)<=9,"SHORTLIST_CAP")
    # Raw body and complete valid catalog key hashes; no full catalog in public logs.
    row={"b":len(raw),"h":sha(raw),"c":len(o["versions"]),"ch":sha(canon(sorted(o["versions"]))),"r":stats,"u":len(eligible),"uh":sha(canon(sorted(x[0] for x in eligible))),"s":[],"o":len(eligible)-len(candidates),"m":0}
    details={};typed=[]
    for v in sorted(candidates):
        x=candidates[v];z=proj["project"](req["name"],v,x["obj"],g,idx)
        row["s"].append(essential(z,x["reasons"],idx))
        details[v]=detail(z);typed.append(z)
    row["th"]=sha(canon(typed))
    return row,details
def essential(z,reasons,idx):
    # Projected metadata digest, not raw version-document digest.
    return [z["version"],z["dist_integrity"],z["dist_tarball"] is not None,z["platform_eligible_observed"],z["flags"],z["bundle_or_shrinkwrap_review"],z["has_install_script"],z["native_or_config_review"],z["deprecated"],[reasons.get("stable",[]),reasons.get("prerelease",[]),reasons.get("old",[]),bool(reasons.get("exact_anchor"))],None]
def detail(z):
    return {k:z[k] for k in ("dependencies","optionalDependencies","peerDependencies","peerDependenciesMeta","acceptDependencies","engines","os","cpu","libc","has_shrinkwrap","scripts_present")}
def exact_target_projection(raw,req,g,idx,proj):
    # Exact version endpoint, strict bounded JSON parser, fixed identity and canonical distribution.
    obj=g["parse"](raw);n=req["name"];v=req["version"]
    need=idx["need"];need((n,v) in {("update-browserslist-db","1.4.1"),("@esbuild/linux-x64","0.28.2")},"EXACT_TARGET")
    z=proj["project"](n,v,obj,g,idx)
    need(z["dist_tarball"]==g["expected_tarball"](n,v) and z["dist_integrity"] is not None,"EXACT_DIST_IDENTITY")
    if n=="update-browserslist-db":
        need(z["dist_integrity"]==req["expected_integrity"] and z["dist_integrity"]=="sha512-6wmRjs6dnDMdO/Lez70VsBVHFnnKnhH2klppmVds65i3Pf4U93jaxLp789FgG0lJcAdED7bvxPSK5HFDvbMlzQ==","EXACT_PARENT_INTEGRITY")
        need(z["dependencies"]=={"escalade":"^3.2.0","picocolors":"^1.1.1"},"EXACT_PARENT_DEPENDENCY_DRIFT")
        need(type(obj.get("peerDependencies")) is dict and set(obj["peerDependencies"])=={"browserslist"} and type(obj["peerDependencies"]["browserslist"]) is str,"EXACT_PEER_REQUIRED")
        raw_range=obj["peerDependencies"]["browserslist"]
        # Only one narrowly recognized semantic-preserving spacing form. Never guess a missing value.
        canonical=re.sub(r"(?<!\S)(>=) +(?=[0-9])",r">=",raw_range)
        need(proj["public_range"](canonical),"EXACT_PEER_RANGE")
        try:idx["compile_range"](canonical)
        except idx["Hold"]:raise idx["Hold"]("EXACT_PEER_RANGE") from None
        z["peerDependencies"]["browserslist"]=canonical
        z["flags"].append("EXACT_PEER_RANGE_TYPED_REVIEW")
        if canonical!=raw_range:z["flags"].append("PEER_RANGE_SPACING_CANONICALIZED_REVIEW")
        # Metadata absence remains null; no optional peer inferred.
    else:
        need(obj.get("os")==["linux"] and obj.get("cpu")==["x64"],"EXACT_NATIVE_PLATFORM")
        need(z["platform_eligible_observed"] is True,"EXACT_NATIVE_PLATFORM")
        z["flags"].append("NATIVE_PLATFORM_DECLARATION_REVIEW")
        if "libc" not in obj:z["flags"].append("LIBC_UNDECLARED_REVIEW")
        else:need(type(obj["libc"]) is list and obj["libc"]==["glibc"],"EXACT_NATIVE_LIBC")
        # Missing libc remains null, not a glibc or payload proof.
    z["flags"]=sorted(set(z["flags"]))
    return z
def shortlist_exact(raw,req,g,idx,proj):
    z=exact_target_projection(raw,req,g,idx,proj)
    entry=essential(z,{"exact_anchor":True},idx)
    row={"b":len(raw),"h":idx["sha"](raw),"m":1,"s":[entry],"th":idx["sha"](idx["canonical"]([z]))}
    return row,{z["version"]:detail(z)}
def assemble(rows,idx,line_cap=LINE_CAP,budget=BODY_LOG_CAP):
    # Complete essential record set first. If impossible, explicit cap HOLD.
    # Only then add complete optional typed detail records deterministically.
    canon=idx["canonical"];need=idx["need"]
    work=[(i,copy.deepcopy(row),details) for i,row,details in sorted(rows,key=lambda x:x[0])]
    for i,r,details in work:r["i"]=i
    def line(row):return canon(row)+b"\n"
    sizes={i:len(line(r)) for i,r,d in work}
    total=sum(sizes.values())
    if total>budget or any(x>line_cap for x in sizes.values()):
        return [],{"status":"ESSENTIAL_LOG_CAP_HOLD","essential_bytes":total,"essential_rows":len(work),"omitted_rows":len(work),"essential_digest":idx["sha"](canon([r for _,r,_ in work]))}
    # Primary exact/stable details across all indices first, then prerelease/old.
    tasks=[]
    for i,r,d in work:
        for c in r["s"]:
            why=c[9];rank=0 if why[3] or why[0] else 1 if why[1] else 2
            tasks.append((rank,i,c[0],r,c,d[c[0]]))
    for rank,i,v,r,c,d in sorted(tasks,key=lambda x:(x[0],x[1],x[2])):
        c[10]=d;n=len(line(r));diff=n-sizes[i]
        if n<=line_cap and total+diff<=budget:
            sizes[i]=n;total+=diff
        else:c[10]=None
    lines=[line(r) for _,r,_ in work]
    need(sum(map(len,lines))==total and total<=budget and all(len(x)<=line_cap for x in lines),"LOG_CAP")
    allc=[c for _,r,_ in work for c in r["s"]]
    return lines,{"status":"BOUNDED_SHORTLIST_ONLY","rows":len(lines),"bytes":total,"shortlisted":len(allc),"detail_records":sum(type(c[10]) is dict for c in allc),"omitted_details":sum(c[10] is None for c in allc),"omitted_rows":0,"rows_sha256":idx["sha"](b"".join(lines))}
