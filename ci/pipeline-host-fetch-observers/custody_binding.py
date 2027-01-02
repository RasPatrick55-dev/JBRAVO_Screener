"""Pure bridge from sealed plan/snapshot plus separately validated source custody.
Actual launch and authenticated current role receipt verification remain external.
"""
import resolution_receipt as q
HISTORICAL_PLAN="433eef7e85839aa162b7d2b96a819b60116fb3c2cd243c282293c53909ebdbf6"
HISTORICAL_INVENTORY="be5b6ee5e17c4a69adbcb4074c09e58321c303c849ec2c3de23796c2f7a3dc21"
HISTORICAL_TERMINAL="d16d46db0b5a6e93d53b09b1bffa14d99ed669252546311dbf055bdc6afe4b7c"
ACTUAL_CUSTODY_SEAL="0e55f288c60a6ec111f5d87d5b1d7e705c55d0fb58b1924101cb1dbaa159eddb"
def build_shape(s,plan,snapshot,source_dirs,source_files,run,claim,tree,*,fixture_only):
    q.need(type(fixture_only)is bool and all(q.h(x) for x in (run,claim,tree)),"BRIDGE_CONTEXT")
    q.need(type(plan)is dict and plan["authority"] is False and plan["fixture_only"] is fixture_only,"BRIDGE_PLAN")
    if not fixture_only:
        q.need(ACTUAL_CUSTODY_SEAL is not None,"ACTUAL_CUSTODY_UNBOUND")
        wire={k:plan[k] for k in ("files","dirs","omitted","original","bytes","fixture_only","authority")}
        q.need(q.sha(q.canon(wire))==HISTORICAL_PLAN,"HISTORICAL_PLAN")
        q.need((len(plan["files"]),len(plan["dirs"])+1,plan["bytes"],plan["original"],len(plan["omitted"]))==(8084,931,102935050,8086,2),"HISTORICAL_COUNTS")
    ds={tuple(x) for x in plan["dirs"]}|{()}
    fs={tuple(p):(n,h,m) for p,n,h,m in plan["files"]}
    q.need(len(ds)==len(plan["dirs"])+1 and len(fs)==len(plan["files"]) and not(ds&fs.keys()),"BRIDGE_PATHS")
    q.need(all(len(p)>0 and p[:-1] in ds and p[0]=="node_modules" and q.rel("/".join(p)) for p in fs),"BRIDGE_FILE")
    q.need(all(not p or p[0]=="node_modules" and p[:-1] in ds for p in ds),"BRIDGE_DIR")
    q.need(sum(v[0] for v in fs.values())==plan["bytes"] and all(v[2]==0o400 and q.h(v[1]) for v in fs.values()),"BRIDGE_BYTES")
    inventory=q.sha(q.canon({"dirs":[[p,0o500] for p in sorted(ds)],"files":[[p,*v] for p,v in sorted(fs.items())],"omitted_absent":sorted(plan["omitted"]),"bytes":plan["bytes"]}))
    if not fixture_only:q.need(inventory==HISTORICAL_INVENTORY,"HISTORICAL_INVENTORY")
    q.need(type(snapshot) in (list,tuple) and len(snapshot)==6,"BRIDGE_SNAPSHOT")
    parent,leaf,mid,di,fi,sealed=snapshot
    q.need(type(mid)is int and mid>0 and type(parent[0])is int and parent[0]>0 and set(map(tuple,sealed))==ds,"BRIDGE_SEALED")
    def ids(rows,expected):
        out={tuple(p):tuple(i) for p,i in rows}
        q.need(len(out)==len(rows) and set(out)==set(expected) and len(set(out.values()))==len(out),"BRIDGE_IDS")
        q.need(all(len(v)==2 and type(v[0])is int and v[0]==parent[0] and type(v[1])is int and v[1]>0 for v in out.values()),"BRIDGE_IDS")
        return out
    d=ids(di,ds);f=ids(fi,fs)
    q.need(not(set(d.values())&set(f.values())) and not any(tuple(p.split("/")) in ds or tuple(p.split("/")) in fs for p in plan["omitted"]),"BRIDGE_OMITTED")
    # Existing sealed writer root is the private source of node_modules child,
    # not the /project/frontend root. Its root ID is intentionally not copied.
    dr=list(source_dirs);fr=list(source_files)
    for p,v in d.items():
        if p:dr.append(dict(path="/".join(p),device=str(v[0]),inode=str(v[1]),uid=65532,gid=65532,mode=0o500))
    for p,v in f.items():
        n,h,m=fs[p];fr.append(dict(path="/".join(p),device=str(v[0]),inode=str(v[1]),uid=65532,gid=65532,mode=m,size=n,sha256=h,nlink=1))
    q.need(all(type(r)is dict and not r["path"].startswith("node_modules") for r in [*source_dirs,*source_files]),"BRIDGE_SOURCE_OVERLAP")
    expected={x["path"].removeprefix("frontend/") for x in s["source_files"]}
    q.need({r["path"] for r in source_files}==expected and len(source_files)==len(expected),"BRIDGE_SOURCE_SET")
    output=dict(schema="NODE_RESOLUTION_CUSTODY_SHAPE_R001",scope_sha256=q.SCOPE_SHA,tree_receipt_sha256=tree,test_scope_sha256=s["test_scope_sha256"],run_sha256=run,claim_sha256=claim,dirs=sorted(dr,key=lambda r:r["path"]),files=sorted(fr,key=lambda r:r["path"]),authority=False)
    raw=q.canon(output);q.custody(raw,q.sha(raw),s,tree,run,claim)
    return raw
def actual_dispatch(*a,**k):raise q.Hold("ACTUAL_CUSTODY_UNBOUND")
