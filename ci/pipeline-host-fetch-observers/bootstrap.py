"""External reviewed bootstrap; inactive seals until genuine owner gate/final review."""
import os,sys,stat,time,pathlib,re,json,hashlib,types,subprocess,tempfile
ACTUAL_BOOTSTRAP_POLICY="b208b34348b64726710f881cfc06bee1f517c03efa4ac2d1e329bcfe20568ceb"
ACTUAL_OUTER_MANIFEST="14aef8fdee26b5a9fe21577eb681dbd8d692350c0d2682670a20cd32cd886d66"
ACTUAL_PUBLICATION_CONTRACT="d9807daf067f2120ab6812e65a32df462eec1c869b3a422ff3901a98e0d7ac87"
REPO="RasPatrick55-dev/JBRAVO_Screener"
PREFIX="ci/pipeline-host-fetch-observers/"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
MODULES=("watchdog_anchor","handoff_contract","sudo_verify_v010","podman_start_diag_v007","seccomp_upstream_v015","podman_route_npm","podman_operator_npm","managed_closure","observer_oci","materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters","source_loader","stage_bundle","host_readback","outer_controller","root_port")
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def decode_json(raw,cap,canonical_required=False):
    need(type(raw)is bytes and 0<len(raw)<=cap,"JSON_CAP")
    def pairs(seq):
        d={}
        for k,v in seq:need(k not in d,"JSON_DUP");d[k]=v
        return d
    def bad(_):raise Hold("JSON_NUMBER")
    try:x=json.loads(raw.decode("utf-8","strict"),object_pairs_hook=pairs,parse_constant=bad)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON") from None
    need(type(x)is dict and (not canonical_required or canonical(x)==raw),"JSON");return x
def event_identity(e,env,branch,commit):
    need(env["GITHUB_REPOSITORY"]==REPO and env["GITHUB_EVENT_NAME"]=="push" and env["GITHUB_REF"]==branch and env["GITHUB_RUN_ATTEMPT"]=="1" and env["GITHUB_SHA"]==commit and re.fullmatch("[1-9][0-9]*",env["GITHUB_RUN_ID"]),"EVENT_ENV")
    need(e.get("ref")==branch and e.get("after")==commit and e.get("before")=="0"*40 and e.get("created") is True and e.get("deleted") is False and e.get("forced") is False and type(e.get("repository"))is dict and e["repository"].get("full_name")==REPO,"EVENT_BODY")
    return int(env["GITHUB_RUN_ID"])
def publication_contract(raw,pin):
    need(h(pin) and sha(raw)==pin,"PUBLICATION_PIN");q=decode_json(raw,32768,True)
    need(set(q)=={"schema","repository","branch","parent","paths","outer_manifest_sha256","bootstrap_policy_sha256"} and q["schema"]=="HOST_FETCH_PUBLICATION_CONTRACT_R001" and q["repository"]==REPO and q["parent"]==PARENT and type(q["branch"])is str and q["branch"].startswith("refs/heads/codex/") and all(h(q[k]) for k in ("outer_manifest_sha256","bootstrap_policy_sha256")),"PUBLICATION_CONTRACT")
    paths=q["paths"];need(type(paths)is list and paths==sorted(set(paths)) and 1<=len(paths)<=64 and all(type(p)is str and (p==".github/workflows/pipeline-host-fetch-observers-once.yml" or (p.startswith(PREFIX) and re.fullmatch("[A-Za-z0-9_.-]+",p[len(PREFIX):]))) for p in paths),"PUBLICATION_PATHS")
    return q
def git_call(root,args,cap=512*1024):
    p=subprocess.run(["/usr/bin/git","-C",root,*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,stdin=subprocess.DEVNULL,timeout=10,check=False,env={"PATH":"/usr/bin:/bin","HOME":"/nonexistent","GIT_CONFIG_GLOBAL":"/dev/null","GIT_CONFIG_SYSTEM":"/dev/null","GIT_TERMINAL_PROMPT":"0"})
    need(p.returncode==0 and not p.stderr and len(p.stdout)<=cap,"GIT_READ");return p.stdout
def verify_publication(root,contract,commit):
    need(git_call(root,["rev-list","--parents","-n1",commit],1024).decode().strip().split()==[commit,PARENT],"SOLE_PARENT")
    tree=git_call(root,["rev-parse",commit+"^{tree}"],1024).decode().strip();need(re.fullmatch("[a-f0-9]{40}",tree),"TREE")
    raw=git_call(root,["diff-tree","-r","--no-commit-id","--name-status","-z",PARENT,commit],32768).split(b"\0")
    need(raw[-1]==b"" and len(raw)==2*len(contract["paths"])+1 and all(raw[i]==b"A" for i in range(0,len(raw)-1,2)) and sorted(raw[i].decode("ascii") for i in range(1,len(raw)-1,2))==contract["paths"],"PUBLICATION_DIFF")
    files={};records=[]
    for path in contract["paths"]:
        line=git_call(root,["ls-tree",commit,"--",path],1024).decode().strip()
        m=re.fullmatch(r"100644 blob ([a-f0-9]{40})\t"+re.escape(path),line);need(m is not None,"PUBLICATION_BLOB")
        b=git_call(root,["show",commit+":"+path],512*1024)
        need(hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==m[1],"GIT_BLOB")
        files[path]=b;records.append([path,len(b),sha(b),m[1]])
    return tree,files,sha(canonical({"commit":commit,"tree":tree,"parent":PARENT,"records":records}))
def validate_outer_manifest(raw,pin,files):
    need(sha(raw)==pin,"OUTER_MANIFEST_PIN");m=decode_json(raw,32768,True)
    need(set(m)=={"schema","files"} and m["schema"]=="HOST_FETCH_OUTER_SOURCE_R001" and type(m["files"])is dict,"OUTER_MANIFEST")
    need(all(PREFIX+k in files and type(v)is list and len(v)==2 and [len(files[PREFIX+k]),sha(files[PREFIX+k])]==v for k,v in m["files"].items()),"OUTER_SOURCE")
    return {k:files[PREFIX+k] for k in m["files"]}
def activate(bundle):
    need(ACTUAL_BOOTSTRAP_POLICY is not None,"BOOTSTRAP_UNBOUND")
    for n in MODULES:
        need(n not in sys.modules and n+".py" in bundle,"MODULE")
        m=types.ModuleType(n);m.__file__="<verified-outer>/"+n+".py";m.__package__=""
        sys.modules[n]=m;exec(compile(bundle[n+".py"],m.__file__,"exec"),m.__dict__)
def main():
    need(all(h(x) for x in (ACTUAL_BOOTSTRAP_POLICY,ACTUAL_OUTER_MANIFEST,ACTUAL_PUBLICATION_CONTRACT)) and len(sys.argv)==3,"BOOTSTRAP_UNBOUND")
    gitroot,gate_pin=sys.argv[1:];need(h(gate_pin) and re.fullmatch(r"/tmp/jbravo-hostfetch-public-[A-Za-z0-9]{8}",gitroot),"BOOTSTRAP_ROOT")
    commit=os.environ["GITHUB_SHA"];need(re.fullmatch("[a-f0-9]{40}",commit),"COMMIT")
    raw=git_call(gitroot,["show",commit+":"+PREFIX+"PUBLICATION_CONTRACT.json"],32768)
    contract=publication_contract(raw,ACTUAL_PUBLICATION_CONTRACT)
    need(contract["outer_manifest_sha256"]==ACTUAL_OUTER_MANIFEST and contract["bootstrap_policy_sha256"]==ACTUAL_BOOTSTRAP_POLICY,"BOOTSTRAP_POLICY")
    tree,files,pub=verify_publication(gitroot,contract,commit)
    gate_raw=files[PREFIX+"APPROVED_SCOPE.json"];need(sha(gate_raw)==gate_pin,"OWNER_PIN")
    bundle=validate_outer_manifest(files[PREFIX+"OUTER_MANIFEST.json"],ACTUAL_OUTER_MANIFEST,files)
    need(set(contract["paths"])=={".github/workflows/pipeline-host-fetch-observers-once.yml"}|{PREFIX+n for n in set(bundle)|{"bootstrap.py","OUTER_MANIFEST.json","PUBLICATION_CONTRACT.json","APPROVED_SCOPE.json"}},"PUBLICATION_MANIFEST_SET")
    env={k:os.environ[k] for k in ("GITHUB_REPOSITORY","GITHUB_EVENT_NAME","GITHUB_REF","GITHUB_RUN_ATTEMPT","GITHUB_SHA","GITHUB_RUN_ID")}
    with open(os.environ["GITHUB_EVENT_PATH"],"rb") as f:e=decode_json(f.read(1024*1024+1),1024*1024)
    run_id=event_identity(e,env,contract["branch"],commit)
    # Current hosted provider context + immutable public commit diff, not
    # signatures against a malicious runner/admin. Owner adopts trusted runner.
    need(os.environ["ImageOS"]=="ubuntu24" and os.environ["ImageVersion"]=="20261129.29.1" and os.environ["GITHUB_ACTIONS"]=="true" and os.environ["RUNNER_OS"]=="Linux","RUNNER")
    activate(bundle);outer=sys.modules["outer_controller"];rp=sys.modules["root_port"]
    g=outer.outer_gate(gate_raw,gate_pin,int(time.time()));g["scope_sha256"]=gate_pin
    need(g["outer_manifest_sha256"]==ACTUAL_OUTER_MANIFEST and g["publication_contract_sha256"]==ACTUAL_PUBLICATION_CONTRACT and g["bootstrap_policy_sha256"]==ACTUAL_BOOTSTRAP_POLICY and g["branch"]==contract["branch"],"GATE_PUBLICATION")
    ident={"schema":"CURRENT_HOST_FETCH_RUN_R001","run_id":run_id,"attempt":1,"ref":contract["branch"],"commit_sha":commit,"tree_sha":tree,"parent_sha":PARENT,
           **{k:g[k] for k in ("source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","scope_sha256","claim_sha256","nonce")},"event":"push","created":True,"deleted":False,"authority":False}
    run_sha=outer.w.d(ident)
    boot={"schema":"EXTERNAL_BOOTSTRAP_BINDING_R001","owner_gate_sha256":gate_pin,"run_sha256":run_sha,
          **{k:g[k] for k in ("bootstrap_policy_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","nonce")},
          "bootstrap_invocation_sha256":sha(canonical({"pid":os.getpid(),"run":run_sha,"time":time.monotonic_ns()})),"verification_receipt_sha256":pub,"publication_readback_sha256":pub,"commit_sha":commit,"tree_sha":tree,"authority":False}
    g["run_sha256"]=outer.bind_current_run(g,gate_pin,ident,boot)
    # GNU timeout began before source verification. Conservative current
    # parent start-tick anchor, not a restarted 1980s clock.
    anchor=sys.modules["watchdog_anchor"].capture()
    clock=outer.Clock(g["expiry_unix"]*10**9,anchor["deadline_ns"],anchor)
    # Exact one fresh runner-owned scratch root, mode0711 for nonroot fetch
    # role traversal. Trusted runner parent rename limitation explicitly adopted.
    base=tempfile.mkdtemp(prefix="jbravo-cp312-",dir="/tmp");os.chmod(base,0o711)
    watchdog={"pid":os.getppid(),"bootstrap_pid":os.getpid(),"argv":["/usr/bin/timeout","--signal=TERM","--kill-after=10s","1980s","/usr/bin/python3.12","-I","-B","-S",sys.argv[0],gitroot,gate_pin],
              "clock_t0_ns":clock.t0,"wall_t0_ns":clock.w0,"mono_end_ns":clock.mono_end,"wall_end_ns":clock.wall_end,"anchor":anchor}
    port=rp.RootPort(bundle,g,clock,base,watchdog)
    public=outer.run_fixed_lane(gate_raw,gate_pin,bundle,port,clock,ident,boot)
    outer.validate_final_public(public);sys.stdout.buffer.write(public+b"\n")
if __name__=="__main__":
    try:main()
    except BaseException:sys.stdout.buffer.write(b'{"status":"HOLD_NO_RETRY","termination":"UNKNOWN","authority":false}\n');raise SystemExit(2)
