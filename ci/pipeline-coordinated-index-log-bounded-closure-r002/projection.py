"""Allowlisted typed public projection, no code or raw publisher text."""
import re
NAME=re.compile(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z")
PLATFORM=re.compile(r"!?[a-z0-9][a-z0-9_-]{0,31}\Z")
TOKEN=re.compile(r"(?:[<>]=?|=|~|\^)?(?:[xX*]|[0-9]+(?:\.(?:[0-9]+|[xX*])){0,2}(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)\Z")
def public_range(v):
    if type(v) is not str or not 0<len(v)<=256 or v.strip()!=v:return False
    for clause in v.split("||"):
        ts=clause.strip().split()
        if not ts:return False
        if "-" in ts:
            if len(ts)!=3 or ts[1]!="-" or not TOKEN.fullmatch(ts[0]) or not TOKEN.fullmatch(ts[2]):return False
        elif not all(TOKEN.fullmatch(t) for t in ts):return False
    return True
def project(n,v,o,g,idx):
    need=idx["need"];Valid=idx["Version"]
    g["name_version"](n,v);Valid(v);need(type(o) is dict and o.get("name")==n and o.get("version")==v,"IDENTITY")
    d=o.get("dist")
    need(type(d) is dict,"DIST")
    url=g["expected_tarball"](n,v)
    integrity=None
    if d.get("integrity") is not None:
        try:g["sri_check"](d.get("integrity"));integrity=d["integrity"]
        except g["Hold"]:pass
    flags=[]
    if d.get("tarball")!=url:flags.append("DIST_URL_UNVERIFIED")
    if integrity is None:flags.append("SHA512_UNAVAILABLE")
    out={"version":v,"dist_tarball":url if d.get("tarball")==url else None,"dist_integrity":integrity,"dist_payload_verified":False}
    for key in ("dependencies","optionalDependencies","peerDependencies","acceptDependencies"):
        if key not in o:out[key]=None;continue
        m=o[key];need(type(m) is dict and len(m)<=512,"MAP")
        z={}
        for k,r in m.items():
            need(type(k) is str and len(k)<=214 and NAME.fullmatch(k) and type(r) is str,"RELATIONSHIP_TYPE")
            z[k]=r if public_range(r) else None
            if z[k] is None:flags.append("UNSUPPORTED_RELATIONSHIP")
        out[key]=z
        if key=="acceptDependencies" and m:flags.append("ACCEPT_DEPENDENCIES_REVIEW")
    if "peerDependenciesMeta" in o:
        m=o["peerDependenciesMeta"];g["typed_map"]("peerDependenciesMeta",m)
        need(len(m)<=512,"PEER_META_COUNT")
        need(all(len(k)<=214 and NAME.fullmatch(k) for k in m),"PEER_META_NAME")
        orphan=[k for k in m if k not in (out["peerDependencies"] or {})]
        if orphan:
            need(n=="debug" and all(m[k]=={"optional":True} for k in orphan),"PEER_META_ORPHAN")
            # Preserve the exact typed metadata as a review-needed declaration.
            # Do not manufacture peerDependencies or assert npm's placement semantics.
            flags.append("ORPHAN_OPTIONAL_PEER_METADATA_REVIEW")
        out["peerDependenciesMeta"]=m
    else:out["peerDependenciesMeta"]=None
    if "engines" in o:
        m=o["engines"];need(type(m) is dict and len(m)<=64,"ENGINES")
        z={}
        for k,r in m.items():
            need(type(k) is str and type(r) is str,"ENGINE_TYPE")
            if k not in {"node","npm","yarn","pnpm","bun"}:flags.append("OTHER_ENGINE_REVIEW");continue
            z[k]=r if public_range(r) else None
            if z[k] is None:flags.append("UNSUPPORTED_ENGINE")
        out["engines"]=z
    else:out["engines"]=None
    for key in ("os","cpu","libc"):
        if key not in o:out[key]=None;continue
        x=o[key];need(type(x) is list and len(x)<=64 and all(type(t) is str and PLATFORM.fullmatch(t) for t in x) and len(set(x))==len(x),"PLATFORM")
        out[key]=x
    out["platform_eligible_observed"]=g["platform_eligible"](o)
    # Missing shrinkwrap or install flag remains unknown, not clean.
    if "_hasShrinkwrap" in o:need(type(o["_hasShrinkwrap"]) is bool,"SHRINKWRAP_TYPE")
    out["has_shrinkwrap"]=o.get("_hasShrinkwrap")
    if "hasInstallScript" in o:need(type(o["hasInstallScript"]) is bool,"INSTALL_SCRIPT_TYPE")
    out["has_install_script"]=o.get("hasInstallScript")
    bundle=False
    for key in g["BUNDLE"]:
        if key in o:
            x=o[key];need(type(x) in (bool,list,dict,str),"BUNDLE_TYPE")
            bundle |= x is not False and x!=[]
    out["bundle_or_shrinkwrap_review"]=bundle or out["has_shrinkwrap"] is None
    if "scripts" in o:g["typed_map"]("scripts",o["scripts"])
    out["scripts_present"]=bool(o.get("scripts")) if "scripts" in o else None
    if "deprecated" in o:need(type(o["deprecated"]) is str,"DEPRECATED_TYPE")
    out["deprecated"]=bool(o.get("deprecated")) if "deprecated" in o else None
    out["native_or_config_review"]=any(k in o for k in ("gypfile","binary","installConfig","config","workspaces","directories","_hasInstallScript","hasInstallScript","bin"))
    out["flags"]=sorted(set(flags))
    out["advisory_hold"]=True
    need(len(idx["canonical"](out))<=16384,"VERSION_PROJECTION_CAP")
    return out
