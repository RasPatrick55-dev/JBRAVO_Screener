"""Pure cgroup closure admission, current native resolver unbound."""
import re
from root_preflight import need,h
def identity(x):
    need(type(x)is tuple and len(x)==3 and all(type(v)is int and v>0 for v in x))
def events(raw):
    need(type(raw)is bytes and 0<len(raw)<=1024 and raw.endswith(b"\n"))
    out={}
    for row in raw.splitlines():
        m=re.fullmatch(rb"(populated|frozen) ([01])",row);need(m is not None and m[1] not in out)
        out[m[1]]=int(m[2])
    need(set(out)=={b"populated",b"frozen"})
    return out
def closure(pre,post,owned):
    """Tuple identity dev/ino/mount-id is host namespace only, externally observed."""
    fields={"role","cid","oci_cgroups_path_sha256","resolved_cgroup_path_sha256","host_namespace","identity","same_fd_name","cgroup2","source_mapping_review_sha256"}
    need(type(pre)is dict and set(pre)==fields|{"receipt_sha256"} and type(post)is dict and set(post)==fields|{"receipt_sha256","events","procs","observed_after_wait_inspect"})
    for k in fields:need(pre[k]==post[k])
    need(h(pre["receipt_sha256"]) and h(post["receipt_sha256"]) and pre["receipt_sha256"]!=post["receipt_sha256"])
    need(pre["role"] in ("WRITER","READER") and h(pre["cid"]) and all(h(pre[k]) for k in ("oci_cgroups_path_sha256","resolved_cgroup_path_sha256","source_mapping_review_sha256")))
    need(type(pre["host_namespace"])is tuple and len(pre["host_namespace"])==2 and all(type(v)is int and v>0 for v in pre["host_namespace"]))
    for x in (pre,post):
        need(type(x["host_namespace"])is tuple and len(x["host_namespace"])==2 and all(type(v)is int and v>0 for v in x["host_namespace"]))
        identity(x["identity"]);need(x["same_fd_name"] is True and x["cgroup2"] is True)
    need(post["observed_after_wait_inspect"] is True and events(post["events"])=={b"populated":0,b"frozen":0} and type(post["procs"])is bytes and post["procs"]==b"")
    need(type(owned)is dict and set(owned)=={"role","cid","wait_exit","inspect_exit","pid","owned_reaped","no_unknown_descendants","pre_cgroup_sha256","post_cgroup_sha256","terminal_sha256"})
    need(owned["role"]==pre["role"] and owned["cid"]==pre["cid"] and all(type(owned[k])is int and owned[k]==0 for k in ("wait_exit","inspect_exit","pid")) and owned["owned_reaped"] is True and owned["no_unknown_descendants"] is True and owned["pre_cgroup_sha256"]==pre["receipt_sha256"] and owned["post_cgroup_sha256"]==post["receipt_sha256"] and h(owned["terminal_sha256"]))
    return dict(exit=0,pid=0,reaped=True,unknown_descendants=False,terminal_sha256=owned["terminal_sha256"])

def retained_parent_closure(pre,post,owned):
    # Child cgroup may vanish, but exact retained parent recursively empty.
    # Separate prestart child identity and PID/start membership proof is
    # authenticated by independent pre/post receipt; no escaped actors inferred.
    for x in (pre,post):
        need(type(x)is dict and "child_identity" in x and "init_identity_sha256" in x)
        identity(x["child_identity"]);need(h(x["init_identity_sha256"]))
        need(x["child_identity"][0]==x["identity"][0] and x["child_identity"][2]==x["identity"][2] and x["child_identity"][1]!=x["identity"][1])
    need(pre["child_identity"]==post["child_identity"] and pre["init_identity_sha256"]==post["init_identity_sha256"])
    return closure({k:v for k,v in pre.items() if k not in ("child_identity","init_identity_sha256")},{k:v for k,v in post.items() if k not in ("child_identity","init_identity_sha256")},owned)
