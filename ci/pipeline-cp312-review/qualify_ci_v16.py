"""Inert one-use candidate local entrypoint. No accepted grant or execution now."""
import hashlib,importlib.util,json,os,pathlib,re,stat,subprocess,sys,tempfile,time
from urllib.parse import urlsplit
GATE_SHA256="9d7ea919fa1b6141de557063ba8cc900818e3d9fbc2917da070d61e752d374ce" # independently authenticated external grant; frozen successor required
SOURCE_SHA256="24c862f745dab05c0d537364fae64f3203c4f6836980fc1879ab2bf6a4df8a15"
LOCK_SHA256="35cb9a25efbf8e5fcccfa22d2a8ec67a8a516ee9cffeb7be798c82aba4c19841"
WHEEL_REVIEW_SHA256="66a3abf69af76d9b838682e01c0b44c0c7309e44e2566b4fbf0b567edce30c6f"
BRANCH="codex/pipeline-cp312-once-20270101-podman016"
REPO="RasPatrick55-dev/JBRAVO_Screener"
PARENT="eaedf6288272f62b6603131217e10923cc99739a"
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
IMAGE_CONFIG="sha256:979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
INSTALLER={
"name":"pip","version":"26.3.1","filename":"pip-26.3.1-py3-none-any.whl",
"wheel_bytes":1951159,"wheel_sha256":"5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb",
"wheel_url":"https://files.pythonhosted.org/packages/81/58/267b69da183283de67d6f1567dca30b7725f556a5a96451a096e426097e4/pip-26.3.1-py3-none-any.whl",
"core_metadata_sha256":"7cfe8627ed0649dc275e12fcfecd0fa3e8c2f30c80008b5b6f92827bf41115d6"}
TOTAL=41488436
SOURCE_COUNT=97
SOURCE_BYTES=2979810
TREE="ea722fd9de1be200c6fe8fde17cfce17152403ad"
TEST_PATH="tests/test_pipeline_pricing_reporting_r004.py"
TEST_COUNT=10
NODE_IDS=[
 TEST_PATH+"::test_native_r004_four_pricing_outcomes",
 TEST_PATH+"::test_native_r004_filtered_rows_do_not_change_total",
 TEST_PATH+"::test_native_r004_generation_mismatch_clears_bound_counts",
 TEST_PATH+"::test_native_r004_real_webull_receipt_is_not_iex_pricing",
 TEST_PATH+"::test_native_r004_actual_control_mismatch_fails_closed"]
RUN_STATE={"phase":"PRE_OPERATION","operation_started":False,"metadata":[],"metadata_attempted":0,"wheel_attempted":0,"static_wheels":[]}
class Hold(Exception):pass
def require(ok):
    if not ok:raise Hold("CI_QUALIFICATION_HOLD")
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def file_bytes(p,cap,expected):
    p=pathlib.Path(p)
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd);require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap)
        with os.fdopen(fd,"rb",closefd=False) as f:b=f.read(cap+1)
        t=os.fstat(fd)
        require(len(b)==s.st_size and s.st_ino==t.st_ino and s.st_size==t.st_size and s.st_mtime_ns==t.st_mtime_ns and sha(b)==expected)
        return b
    finally:os.close(fd)
def mark_gate(step):
    RUN_STATE["gate_predicate"]=step
def gcheck(step,ok):
    mark_gate(step);require(ok)
def observe_runner():
    # Only fixed public OS names and a bounded date/version grammar; no arbitrary env.
    o=os.environ.get("ImageOS");v=os.environ.get("ImageVersion")
    RUN_STATE["runner_image_observation"]={
        "ImageOS":o if o in ("ubuntu24","ubuntu-24.04") else ("MISSING" if not o else "UNEXPECTED"),
        "ImageVersion":v if type(v)is str and re.fullmatch(r"[0-9]{8}\.[0-9]{1,4}(?:\.[0-9]{1,4})?",v) else ("MISSING" if not v else "UNEXPECTED")}
def entry():
    # No operation, even file reads, until a newly independently reviewed immutable
    # gate digest is installed in a versioned successor. Typed last attempted step
    # survives mismatch or exception; it does not assert a sole prior cause.
    observe_runner()
    gcheck("GATE_DIGEST_PRESENT",GATE_SHA256 is not None)
    gcheck("ARGUMENT_COUNT",len(sys.argv)==3)
    mark_gate("SCOPE_PATH_RESOLUTION")
    base=pathlib.Path(sys.argv[1]).resolve(strict=True)
    root=pathlib.Path(sys.argv[2]).resolve(strict=True)
    mark_gate("GATE_FILE_HASH_SCHEMA")
    gate=json.loads(file_bytes(base/"APPROVED_SCOPE.json",16384,GATE_SHA256))
    gcheck("GATE_FILE_OBJECT",type(gate)is dict)
    gcheck("GATE_REPOSITORY_BRANCH_PARENT",gate.get("repository")==REPO and gate.get("branch")==BRANCH and gate.get("parent")==PARENT)
    gcheck("GATE_SOURCE_AND_LOCK",gate.get("source_manifest_sha256")==SOURCE_SHA256 and gate.get("lock_sha256")==LOCK_SHA256)
    gcheck("DIRECT_REGRESSION_SCOPE",gate.get("qualification_suite")=="R004_DIRECT_10" and type(gate.get("expected_source_files"))is int and gate["expected_source_files"]==SOURCE_COUNT and type(gate.get("expected_test_items"))is int and gate["expected_test_items"]==TEST_COUNT and gate.get("test_node_ids")==NODE_IDS)
    gcheck("GATE_IMAGE_IDENTITY",gate.get("image_manifest")==IMAGE and gate.get("image_config")==IMAGE_CONFIG)
    gcheck("GATE_INSTALLER_AND_BYTES",gate.get("installer_sha256")==INSTALLER["wheel_sha256"] and type(gate.get("total_wheel_bytes")) is int and gate["total_wheel_bytes"]==TOTAL)
    gcheck("GATE_EXPIRY",type(gate.get("expires_unix")) in (int,float) and gate["expires_unix"]>time.time())
    gcheck("GATE_EXTERNAL_RECEIPTS",all(gate.get(k) for k in ("one_use_external_claim_sha256","independent_security_review_sha256","native_projection_expected_sha256","runner_isolation_review_sha256")))
    gcheck("EVENT_REPOSITORY_BRANCH",os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")==("refs/heads/"+BRANCH))
    gcheck("EVENT_PUSH_FIRST_ATTEMPT",os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1")
    gcheck("BASE_RISK_ADOPTION",gate.get("pinned_official_base_risk_adopted_for_secretless_dev_only") is True)
    gcheck("TWO_CONTAINER_SCOPE",gate.get("neutral_before_wheels") is True and type(gate.get("max_containers")) is int and gate["max_containers"]==2)
    gcheck("SUDO_VERIFY_READ_ONLY_ADOPTION",gate.get("privileged_sudo_verify_read_only_adopted") is True)
    gcheck("EXPLICIT_UPSTREAM_SECCOMP_ADOPTION",gate.get("explicit_upstream_seccomp_profile_adopted") is True and gate.get("seccomp_profile_sha256")=="cc374cf23846ce1f62f4dc807a8e2b8673c783c6f56cb475467621035d281e6c" and gate.get("seccomp_expected_oci_policy_sha256")=="0a305e976b9acee07c9c3e9035da9cde358ab28583f7900f4871b0f97223747a")
    gcheck("PODMAN_TRUST_ADOPTION",gate.get("rootful_podman_stock_runner_trust_adopted") is True and gate.get("engine")=="podman4.9.3-crun-conmon")
    gcheck("GITHUB_RUNNER_IDENTITY",os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux")
    gcheck("RUNNER_IMAGE_OS",os.environ.get("ImageOS")=="ubuntu24")
    # Setup log reported Version 20261129.29.1, release tag ubuntu24/20261129.29.
    # The actual prior env value was not printed; strict new expected version
    # is grounded in observed setup display, not a claimed proven sole failure.
    gcheck("RUNNER_IMAGE_VERSION",os.environ.get("ImageVersion")==gate.get("runner_image_version")=="20261129.29.1")
    gcheck("RUNNER_RELEASE_PROVENANCE",gate.get("runner_image_release_tag")=="ubuntu24/20261129.29")
    gcheck("GATE_FORWARD_EXPIRY",gate["expires_unix"]>time.time()+570)
    RUN_STATE["gate_predicate"]=None
    RUN_STATE.update(phase="SOURCE_RECONSTRUCTION",operation_started=True)
    execute(base,root,gate)
def module(base,name,expected):
    raw=file_bytes(base/(name+".py"),50000,expected)
    spec=importlib.util.spec_from_loader(name,loader=None)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m
    exec(compile(raw,name+".py","exec"),m.__dict__)
    return m
def execute(base,checkout,gate):
    require(checkout.is_dir() and base==checkout/"ci"/"pipeline-cp312-review")
    commit=os.environ.get("GITHUB_SHA","");require(re.fullmatch(r"[0-9a-f]{40}",commit) is not None)
    # Exact parent and new creation-push event checked by workflow + independently
    # authenticated event evidence. No untrusted branch checkout.
    require(subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],timeout=5).decode().strip()==commit)
    require(subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD^"],timeout=5).decode().strip()==PARENT)
    review=module(base,"wheel_review_cp312",WHEEL_REVIEW_SHA256)
    seam=module(base,"ci_execution_seam_v3","5c9116e7456b60b1e9a4824b040ca9cde06e34538a5d1764682d9c52ad83441e")
    startdiag=module(base,"podman_start_diag_v007","714f57a52205fe2e61257cb49b33ddef146e53a0865755c6c42d4f587d5f0ca8")
    sudo_verifier=module(base,"sudo_verify_v010","2c591016006970f3f0ce0e91270324ef1b126debddeebb2c69a0649b7858ff3e")
    seccomp_profile=module(base,"seccomp_upstream_v015","8c30199c6b61d7583ef558dfa4ae71c137784b57e50a407d22e3e9dad7133a48")
    podman=module(base,"podman_route_v015","1e3ed50101a591776e9e32f513b2086c4e2b3b455c6712d8b0bd189483d97af5")
    operator=module(base,"podman_operator_v016","c2781a4b7934586c3c329227b6ed51c7a89ac43c0d446f567029e1497ac06fb1")
    lockraw=file_bytes(base/"CONSOLIDATED_DOCUMENTARY_26_WHEEL_LOCK_R001.json",44553,LOCK_SHA256)
    rows=review.load_lock(lockraw)
    pack=json.loads(file_bytes(base/"SOURCE_MANIFEST.json",36094,SOURCE_SHA256));entries=pack["rows"]
    require(pack["schema"]=="jbravo-pricing-r004-direct-ci-source.v1" and pack["parent"]==PARENT and pack["tree"]==TREE and pack["parent_count"]==96 and pack["addition_count"]==1 and pack["count"]==SOURCE_COUNT and pack["total_final_bytes"]==SOURCE_BYTES and len(entries)==SOURCE_COUNT and len({r["path"] for r in entries})==SOURCE_COUNT and sum(r["final_bytes"] for r in entries)==SOURCE_BYTES)
    require(subprocess.check_output(["git","-C",str(checkout),"rev-parse",PARENT+"^{tree}"],timeout=5).decode().strip()==TREE)
    require(sum(r["kind"]=="PARENT_BLOB" for r in entries)==96 and sum(r["kind"]=="ABSENT_PARENT_ADDITION" for r in entries)==1)
    require(subprocess.check_output(["git","-C",str(checkout),"ls-tree","-z",PARENT,"--",TEST_PATH],timeout=5)==b"")
    gcheck("GATE_FORWARD_EXPIRY_BEFORE_ENGINE",gate["expires_unix"]>time.time()+570)
    RUN_STATE["gate_predicate"]=None
    deadline=time.monotonic()+540
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-"))
    state=RUN_STATE
    nonce=gate["nonce"];require(type(nonce)is str and re.fullmatch(r"[0-9a-f]{32,64}",nonce) is not None)
    def name(role):return "jbravo-cp312-"+sha((nonce+":"+role).encode("ascii"))[:32]
    # Actual runner capability pin before any image/payload. This is the sole
    # alternate engine route, no Docker fallback or local PC privilege.
    state["phase"]="PODMAN_PREFLIGHT"
    profile_raw=file_bytes(base/"seccomp-upstream-v0.57.4.json",16401,"cc374cf23846ce1f62f4dc807a8e2b8673c783c6f56cb475467621035d281e6c")
    route=podman.Route(wd,deadline-505,state,profile_raw)
    # Before any external PyPI metadata or application payload: one pinned image,
    # one neutral same-topology daemonless crun container.
    state["phase"]="IMAGE_PULL_VERIFY"
    require(gate.get("registry_internal_transport_limit_adopted") is True)
    route.pull(deadline-505);route.verify_image(deadline-505)
    ns=wd/"neutral-source";nw=wd/"neutral-wheels";nd=wd/"neutral-review"
    for p in (ns,nw,nd):p.mkdir(mode=0o755);p.chmod(0o755)
    for n,b in (("APPROVED_SCOPE.json",file_bytes(base/"APPROVED_SCOPE.json",16384,GATE_SHA256)),
                ("container_entry.py",file_bytes(base/"neutral_entry_v006.py",2225,"5db50760a5673c61cc26bdf84b4fbc1af05c0e4865eed57303735c80a08daaaa"))):
        p=nd/n;p.write_bytes(b);p.chmod(0o444)
    require(not list(ns.iterdir()) and not list(nw.iterdir()))
    state["phase"]="NEUTRAL_START_TERMINAL"
    neutral=operator.run_one(route,name("neutral"),str(ns),str(nw),str(nd),GATE_SHA256,min(deadline-490,time.monotonic()+20),state,"NEUTRAL")
    require(neutral=={"status":"NEUTRAL_START_PASS","podman_observed_exit":0,"podman_observed_pid_zero":True})
    state["phase"]="FORWARD_RESERVE"
    require(deadline-time.monotonic()>=490)
    state["phase"]="SOURCE_RECONSTRUCTION"
    source=wd/"source";source.mkdir(mode=0o755)
    wheels=wd/"wheels";wheels.mkdir(mode=0o755)
    rd=wd/"review";rd.mkdir(mode=0o755)
    for p in (source,wheels,rd):p.chmod(0o755)
    # Temp parent readable/traversable by non-root container bind mounts; no other
    # runner user input/credential or workspace root is mounted.
    def blob_sha(raw):
        return hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw,usedforsecurity=False).hexdigest()
    for r in entries:
        p=pathlib.PurePosixPath(r["path"]);require(not p.is_absolute() and ".." not in p.parts)
        if r["kind"]=="PARENT_BLOB":
            old=subprocess.check_output(["git","-C",str(checkout),"cat-file","blob",PARENT+":"+str(p)],timeout=5)
            require(len(old)==r["bytes"] and sha(old)==r["sha256"] and blob_sha(old)==r["git_blob"])
            data=file_bytes(base/"strategy_dashboard.py",22143,r["final_sha256"]) if str(p)=="scripts/strategy_dashboard.py" else old
        else:
            require(r["kind"]=="ABSENT_PARENT_ADDITION" and r["parent_absent"] is True and str(p)==TEST_PATH)
            data=file_bytes(base/"direct_regression_test.py",19014,r["final_sha256"])
        require(len(data)==r["final_bytes"] and sha(data)==r["final_sha256"] and blob_sha(data)==r["final_git_blob"])
        dest=source/p;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f:f.write(data)
        dest.chmod(0o444)
        for parent in dest.parents:
            if parent==source:break
            parent.chmod(0o755)
    # Copy exact isolated container input only (no full checkout, .git, host
    # home, credentials, arbitrary private artifact).
    for n,b in (("SOURCE_MANIFEST.json",file_bytes(base/"SOURCE_MANIFEST.json",36094,SOURCE_SHA256)),
                ("CONSOLIDATED_DOCUMENTARY_26_WHEEL_LOCK_R001.json",lockraw),
                ("APPROVED_SCOPE.json",file_bytes(base/"APPROVED_SCOPE.json",16384,GATE_SHA256)),
                ("container_entry.py",file_bytes(base/"container_entry_v16.py",20000,"8532d5603b1de56decdea905b8801a3cdbdc564ff82827fbc7fcbe39792253e6"))):
        p=rd/n;p.write_bytes(b);p.chmod(0o444)
    def native_gate(observations):
        # In the explicitly adopted isolated development boundary, static ELF
        # architecture/GLIBC ceiling + pinned image and actual contained import
        # qualify only the test, not full DT_NEEDED/load/production compatibility.
        for w in observations:
            for e in w["native_elf"]:
                require(e["arch"]=="ELF64_LE_X86_64_ET_DYN")
                for v in e["glibc_required_versions"]:
                    require(re.fullmatch(r"GLIBC_[0-9]+(?:\.[0-9]+)+",v) is not None)
                    require(tuple(map(int,v[6:].split(".")))<=(2,36))
        return True
    # All27 current release metadata before any wheel payload. Separately
    # reviewed upstream advisory reconciliation and official-image risk adoption
    # are already gate-bound; no external package resolver.
    state["phase"]="FORWARD_RESERVE"
    require(deadline-time.monotonic()>=490)
    seam.staged_acquisition(review,rows,INSTALLER,str(wheels),deadline-440,native_gate,state)
    for p in wheels.iterdir():p.chmod(0o444)
    # No second pull. Reverify the exact retained image/config before actual app.
    state["phase"]="IMAGE_VERIFY_RETAINED"
    route.verify_image(deadline-435)
    state["phase"]="CONTAINER_START_TERMINAL"
    result=operator.run_one(route,name("application"),str(source),str(wheels),str(rd),GATE_SHA256,deadline,state,"APPLICATION")
    # No raw stdout, artifact export, secret or operational result.
    state["phase"]="TERMINAL_PASS"
    print(canonical({**result,**terminal_evidence(None)}).decode("ascii"))
def terminal_evidence(exc):
    states={"PRE_OPERATION","SOURCE_RECONSTRUCTION","RELEASE_METADATA","WHEEL_ACQUISITION_STATIC",
            "PODMAN_PREFLIGHT","IMAGE_PULL_VERIFY","NEUTRAL_START_TERMINAL","FORWARD_RESERVE","IMAGE_VERIFY_RETAINED","CONTAINER_START_TERMINAL","TERMINAL_PASS"}
    statuses={"RELEASE_METADATA_UNKNOWN","RELEASE_TRANSPORT_OR_FRAMING_UNKNOWN",
              "RELEASE_SELECTED_IDENTITY_MISMATCH","RELEASE_YANK_STATUS_UNKNOWN","RELEASE_YANKED",
              "RELEASE_ADVISORY_REPORTED","RELEASE_MATCHED_NO_REPORTED_ADVISORY"}
    phase=RUN_STATE.get("phase")
    if phase not in states:phase="UNKNOWN"
    metadata=[]
    for x in RUN_STATE.get("metadata",[])[:27]:
        # Only known exact public package/version and bounded identifier/status facts.
        name=x.get("name");version=x.get("version")
        if not (type(name)is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}",name)
                and type(version)is str and re.fullmatch(r"[A-Za-z0-9_.+-]{1,100}",version)):continue
        ids=x.get("vulnerability_ids_observed")
        if not (type(ids)is list and len(ids)<=100 and all(type(v)is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",v) for v in ids)):ids=None
        status=x.get("status")
        metadata.append({"name":name,"version":version,"status":status if status in statuses else "RELEASE_METADATA_UNKNOWN",
                         "release_json_sha256":x.get("release_json_sha256") if type(x.get("release_json_sha256")) is str and re.fullmatch(r"[a-f0-9]{64}",x["release_json_sha256"]) else None,
                         "release_json_bytes":x.get("bytes") if type(x.get("bytes")) is int and 0<x["bytes"]<=2*1024*1024 else None,
                         "selected_identity_matched":x.get("selected_identity_matched") is True,
                         "not_yanked_observed":x.get("not_yanked_observed") if type(x.get("not_yanked_observed"))is bool else None,
                         "vulnerability_ids_observed":ids})
    bad=[x["status"] for x in metadata if x["status"]!="RELEASE_MATCHED_NO_REPORTED_ADVISORY"]
    if exc is None:stop=None
    elif bad:stop=bad[0]
    elif phase in ("CONTAINER_START_TERMINAL","NEUTRAL_START_TERMINAL"):
        # Only exact known internal closed-enum outcome, never raw exception.
        stop=str(exc) if str(exc) in ("CONTAINER_TERMINAL_HOLD","CONTAINER_CLOSURE_UNKNOWN") else "CONTAINER_ADMISSION_OR_TERMINAL_UNKNOWN"
    else:stop={"PRE_OPERATION":"GATE_OR_SCOPE_REFUSED","SOURCE_RECONSTRUCTION":"SOURCE_OR_CUSTODY_UNKNOWN",
               "RELEASE_METADATA":"RELEASE_PARTIAL_OR_UNKNOWN","WHEEL_ACQUISITION_STATIC":"WHEEL_OR_ABI_UNKNOWN",
               "PODMAN_PREFLIGHT":"PODMAN_TOOLCHAIN_OR_RUNTIME_UNQUALIFIED","IMAGE_PULL_VERIFY":"IMAGE_PROVENANCE_OR_TRANSPORT_UNKNOWN","IMAGE_VERIFY_RETAINED":"RETAINED_IMAGE_MISMATCH_OR_UNKNOWN","FORWARD_RESERVE":"INSUFFICIENT_FORWARD_RESERVE_NO_WHEEL_GET"}.get(phase,"QUALIFICATION_UNKNOWN")
    result={"scope":"controller_after_workflow_public_source_fetch","phase":phase,"stop_category":stop,"operation_started":RUN_STATE.get("operation_started") is True,
            "retry":False,"metadata_attempted":min(27,RUN_STATE.get("metadata_attempted",0)),
            "metadata_completed":len(metadata),"metadata_observations":metadata,
            "wheel_attempted":min(27,RUN_STATE.get("wheel_attempted",0)),
            "wheel_static_completed":min(27,len(RUN_STATE.get("static_wheels",[]))),
            "gate_predicate":RUN_STATE.get("gate_predicate"),"runner_image_observation":RUN_STATE.get("runner_image_observation"),
            "sudo_verify":RUN_STATE.get("sudo_verify"),"podman_preflight_step":RUN_STATE.get("podman_preflight_step"),"podman_preflight":RUN_STATE.get("podman_preflight"),"podman_toolchain":RUN_STATE.get("podman_toolchain"),"podman_info_observations":RUN_STATE.get("podman_info_observations"),
            "neutral_container":RUN_STATE.get("neutral_container"),"container":RUN_STATE.get("container")}
    # At most 27*100 bounded public advisory IDs; output bounded by declared cap.
    if len(canonical(result))>512*1024:raise Hold("TERMINAL_RECEIPT_BOUNDS")
    return result
if __name__=="__main__":
    try:entry()
    except Exception as exc:
        out=terminal_evidence(exc)
        out["status"]="HOLD_POST_OPERATION" if out["operation_started"] else "HOLD_PRE_OPERATION"
        print(canonical(out).decode("ascii"));raise SystemExit(2)