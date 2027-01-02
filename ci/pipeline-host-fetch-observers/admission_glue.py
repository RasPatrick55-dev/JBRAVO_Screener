"""Integrated sequential declaration/native inventory gate; real route hard unbound."""
import hashlib,json,re
from types import MappingProxyType
import native_elf as elf
import package_admission as pkg
ACTUAL_ADMISSION_SEAL=None
class Hold(ValueError):pass
def need(x,why):
    if not x:raise Hold(why)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(canonical(x))
FIXTURE_NAMES={"fixture-parent","fixture-child","fixture-esbuild","fixture-rollup"}
FIXTURE_NATIVE={"node_modules/fixture-esbuild/bin/esbuild":"EXECUTABLE",
                "node_modules/fixture-rollup/addon.node":"ADDON"}
def fixture_scope(raw):
    o=pkg.strict_json(raw,65536)
    need(set(o)=={"schema","entries"} and o["schema"]=="FICTIONAL_ADMISSION_ONLY" and type(o["entries"])is list and 1<=len(o["entries"])<=5,"FIXTURE_SCOPE")
    entries={}
    for e in o["entries"]:
        need(type(e)is dict and set(e)=={"location","expected"},"FIXTURE_ENTRY")
        p=e["location"];x=e["expected"]
        need(type(x)is dict and set(x)=={"name","version","integrity","resolved","fields","scripts_present","scripts_sha256","bin_observed","bin_value","shrinkwrap_observed","install_script","bundle_review","flags","source"},"FIXTURE_EXPECTED")
        n=x["name"]
        need(type(n)is str and n in FIXTURE_NAMES and x["version"]=="1.0.0" and
             p in ("node_modules/"+n,"node_modules/fixture-parent/node_modules/"+n) and p not in entries and
             ("/node_modules/" not in p or n=="fixture-child") and
             x["source"]=="FICTIONAL_ONLY" and x["resolved"]=="https://registry.npmjs.org/"+n+"/-/"+n+"-1.0.0.tgz" and
             type(x["integrity"])is str and re.fullmatch(r"sha512-[A-Za-z0-9+/]{86}==",x["integrity"]) is not None,
             "FIXTURE_ENTRY")
        need(type(x["fields"])is dict and set(x["fields"])==set(pkg.FIELDS),"FIXTURE_FIELDS")
        entries[p]=x
    return entries

def package_shape(record,receipt,files,scope_raw,fictional):
    """Observe one existing R006 replay buffer; retain no raw bytes or views."""
    need(type(fictional)is bool,"FIXTURE_MODE")
    need(type(files)is MappingProxyType and "package.json" in files,"PACKAGE_BUFFER")
    loc=record["location"]
    entry=files["package.json"]
    need(type(entry)is tuple and len(entry)==2 and type(entry[0])is memoryview and entry[0].readonly and entry[1] is False,"PACKAGE_BUFFER")
    if fictional:
        scope=fixture_scope(scope_raw);need(loc in scope,"FIXTURE_LOCATION")
        declaration=pkg.project_entry(bytes(entry[0]),scope[loc],loc,record,receipt,sha(scope_raw))
        native_roles={p:r for p,r in FIXTURE_NATIVE.items() if p.startswith(loc+"/")}
    else:
        declaration=pkg.project(bytes(entry[0]),scope_raw,loc,record,receipt)
        native_roles={p:elf.NATIVE[p][3] for p in elf.NATIVE if p.startswith(loc+"/")}
    expected={p:(n,h,x) for p,n,h,x in receipt["files"]}
    need(len(expected)==len(receipt["files"]) and expected.keys()==files.keys(),"REPLAY_FILE_SET")
    recs=[];natives={};counts={};total=0
    for leaf in sorted(files):
        pair=files[leaf]
        need(type(pair)is tuple and len(pair)==2 and type(pair[0])is memoryview and pair[0].readonly and type(pair[1])is bool,"REPLAY_VIEW")
        view,execbit=pair;length=len(view)
        need(length<=32*1024*1024 and exact_triplet(expected[leaf],length,sha(view),execbit),"REPLAY_FILE_PIN")
        total+=length;need(total<=64*1024*1024,"PACKAGE_TOTAL")
        path=loc+"/"+leaf
        # One bounded file copy, released before next leaf. No all-tree buffers.
        body=bytes(view)
        if path in native_roles:
            need(record["native"].get(leaf)==sha(body) and receipt["native"].get(leaf)==sha(body),"NATIVE_REPLAY_PIN")
            shape=elf.elf_projection(body,native_roles[path]) if fictional else elf.native_file(path,body,record["name"],record["version"],record["integrity"])
            natives[path]=shape;kind="EXPECTED_NATIVE"
        else:
            kind=elf.file_class(path,body,0o500 if execbit else 0o400)
            # A native outside exact role paths (or a hidden archive) is never
            # admitted as a benign review-only declaration.
            need(kind not in ("EXPECTED_NATIVE","UNEXPECTED_NATIVE_OR_LOADABLE_HOLD","ARCHIVE_OR_COMPRESSED_REVIEW_HOLD"),"UNEXPECTED_PAYLOAD")
        del body,view,pair
        counts[kind]=counts.get(kind,0)+1
        recs.append([leaf,length,expected[leaf][1],execbit,kind])
    need(natives.keys()==native_roles.keys(),"NATIVE_SET")
    # Hard hold rather than allowlist drift; reviewed actual unknown declarations
    # need a distinct accepted source successor, not caller-supplied exceptions.
    need(not declaration["holds"],"DECLARATION_HOLD")
    return {"schema":"SEQUENTIAL_PACKAGE_SHAPE_R001","location":loc,"fixture_only":fictional,
            "declaration":declaration,"file_class_sha256":digest(recs),"file_counts":counts,
            "native_shapes":natives,"files":len(recs),"bytes":total,
            "operational_authority":False,"actual_abi":False,"actual_materialization":False}
def exact_triplet(expected,n,h,x):
    return (type(expected)is tuple and len(expected)==3 and type(expected[0])is int and
            expected[0]==n and expected[1]==h and expected[2] is x)

class FixtureAdmission:
    """Strict fictional scope only; reviewed digest fixtures pre-exist preflight."""
    def __init__(self,scope_raw,reviewed):
        need(type(scope_raw)is bytes,"FIXTURE_SCOPE")
        entries=fixture_scope(scope_raw)
        need(type(reviewed)is dict and reviewed.keys()==entries.keys() and all(pkg.h(v) for v in reviewed.values()),"REVIEWED_DIGESTS")
        self._scope=scope_raw;self._reviewed=tuple(sorted(reviewed.items()));self._entries=tuple(sorted(entries))
        self._state="NEW";self._pre={};self._replay=set();self._ordered=()
    def begin_preflight(self,records,receipts,exact_exec):
        need(self._state=="NEW" and type(exact_exec)is dict and not exact_exec,"ADMISSION_BEGIN")
        need(type(records) in (tuple,list) and len(records)==len(self._entries)==len(receipts),"ADMISSION_SCOPE")
        paths=tuple(r["location"] for r in records)
        need(tuple(sorted(paths))==self._entries and all(type(r["compressed_bytes"])is int and r["compressed_bytes"]<=65536 for r in records),"ADMISSION_SCOPE")
        self._ordered=paths;self._state="PREFLIGHT"
    def observe_preflight(self,record,receipt,files):
        loc=record["location"]
        need(self._state=="PREFLIGHT" and len(self._pre)<len(self._ordered) and loc==self._ordered[len(self._pre)] and loc not in self._pre,"PREFLIGHT_ORDER")
        x=package_shape(record,receipt,files,self._scope,True);h=digest(x)
        need(dict(self._reviewed).get(loc)==h,"REVIEWED_RECEIPT_MISMATCH")
        self._pre[loc]=h
    def finish_preflight(self):
        need(self._state=="PREFLIGHT" and set(self._pre)==set(self._entries),"PREFLIGHT_COMPLETE")
        self._frozen=tuple(sorted(self._pre.items()));self._state="REPLAY"
        return digest({"scope_sha256":sha(self._scope),"records":self._frozen,"fixture_only":True})
    def observe_replay(self,record,receipt,files):
        loc=record["location"]
        need(self._state=="REPLAY" and len(self._replay)<len(self._ordered) and loc==self._ordered[len(self._replay)] and loc not in self._replay,"REPLAY_ORDER")
        x=package_shape(record,receipt,files,self._scope,True);h=digest(x)
        need(dict(self._frozen).get(loc)==h and dict(self._reviewed).get(loc)==h,"REPLAY_ADMISSION_MISMATCH")
        self._replay.add(loc)
    def finish_replay(self):
        need(self._state=="REPLAY" and self._replay==set(self._entries),"REPLAY_COMPLETE")
        self._state="CONSUMED"

def actual_dispatch(*a,**kw):raise Hold("ACTUAL_ADMISSION_UNBOUND")
