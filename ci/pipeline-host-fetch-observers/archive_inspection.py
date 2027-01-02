"""Inspection-only candidate; no authority, transport, output filesystem or execution."""
import base64, hashlib
import materialization as m
import native_elf as elf
import package_admission as pkg
import admission_glue as a

CLASS_DISPOSITIONS = {
    "EXPECTED_NATIVE":"ABI_AND_EXECUTION_POLICY_UNQUALIFIED",
    "EXACT_EMPTY_FIXTURE_OMITTED_REVIEW_HOLD":"ORIGINAL_EMPTY_FIXTURE_NONEMISSION_REVIEW_REQUIRED",
    "UNEXPECTED_NATIVE_OR_LOADABLE_HOLD":"HARD_HOLD",
    "ARCHIVE_OR_COMPRESSED_REVIEW_HOLD":"HARD_HOLD",
    "PACKAGE_DECLARATION_REVIEW_HOLD":"DECLARATION_REVIEW_REQUIRED",
    "DIRECT_SCRIPT_OR_EXEC_MODE_REVIEW_HOLD":"SCRIPT_OR_MODE_REVIEW_REQUIRED",
    "DATA_OR_NODE_SOURCE_NO_NATIVE_SIGNATURE":"NO_MATCHING_SIGNATURE_NOT_SAFETY_PROOF",
}
ACTUAL_INSPECTION_SEAL = None
ACTUAL_INDEPENDENT_REVIEW = None
class Hold(ValueError): pass
def need(ok, code):
    if not ok: raise Hold(code)
def hash_record(x): return a.digest(x)

def inspect(raw, scope_raw, location, *, fictional=False):
    """Derive an unaccepted record from immutable held bytes; no writer seam."""
    need(type(fictional) is bool and type(raw) is bytes, "INPUT")
    if not fictional:
        # No actual payload observation until separate reviewed route binds custody.
        raise Hold("ACTUAL_INSPECTION_UNBOUND")
    return _observe(raw, scope_raw, location, fictional)

def _observe(raw, scope_raw, location, fictional):
    # Internal pure byte projection, never an authority result. Even this
    # prospective seam derives expected metadata from the exact retained scope.
    need(type(fictional) is bool, "INPUT")
    if fictional:
        scope = a.fixture_scope(scope_raw)
        need(location in scope, "FIXTURE_LOCATION")
        expected = scope[location]
    else:
        expected = pkg.scope_entry(scope_raw,location)
    lim=m.Limits()
    need(type(raw) is bytes and 18 <= len(raw) <= lim.compressed, "ARCHIVE_CAP")
    need("sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==expected["integrity"],"ARCHIVE_SRI")
    n,v=expected["name"],expected["version"]
    need(m.location(location)[1][-1]==n,"LOCATION")
    pin=(location,n,v,expected["resolved"],expected["integrity"])
    if fictional:files=m.tar_selected(raw,lim,*pin);evidence=None
    else:files,evidence=m.tar_selected_inspection(raw,lim,*pin)
    need("package.json" in files and files["package.json"][1] is False,"PACKAGE_JSON")
    need(len(files["package.json"][0])<=lim.json,"JSON_CAP")
    manifest=bytes(files["package.json"][0])
    obj=pkg.strict_json(manifest)
    need(obj.get("name")==n and obj.get("version")==v,"IDENTITY")
    relations={k:obj.get(k) for k in pkg.RELATIONS}
    bins=pkg.bins(obj,n)
    # Exact established native detection, no arbitrary native allowlist.
    native={k:m.sha(b) for k,(b,x) in files.items()
            if b[:4]==b"\x7fELF" or k.endswith((".node",".so",".dll",".exe"))}
    record={"location":location,"name":n,"version":v,"resolved":expected["resolved"],
            "integrity":expected["integrity"],"compressed_bytes":len(raw),
            "relations":relations,"bin":bins,"native":native}
    # One expanded buffer at a time. Strict existing independent-expectation
    # parser checks its shape; this local replay is NOT independent acceptance.
    del files
    if fictional:files,receipt=m.package_review(raw,record,lim);replay_evidence=None
    else:files,receipt,replay_evidence=m.package_review_inspection(raw,record,lim)
    need(evidence==replay_evidence,"INSPECTION_CORRECTION_PIN")
    omitted=m.validate_inspection_evidence(record,receipt,evidence)
    declaration=pkg.project_entry(manifest,expected,location,record,receipt,pkg.sha(scope_raw))
    roles=(a.FIXTURE_NATIVE if fictional else {p:r[3] for p,r in elf.NATIVE.items()})
    roles={p:r for p,r in roles.items() if p.startswith(location+"/")}
    native_shapes={};classes=[];mode_candidates={};holds=set(declaration["holds"])
    for leaf,(view,orig_exec) in sorted(files.items()):
        path=location+"/"+leaf; body=bytes(view)
        if path in roles:
            need(leaf in native,"NATIVE_EXPECTED")
            shape=elf.elf_projection(body,roles[path]) if fictional else elf.native_inspection_file(path,body,n,v,record["integrity"])
            native_shapes[path]=shape
            mode_candidates[path]={"sha256":m.sha(body),"mode":0o500 if roles[path]=="EXECUTABLE" else 0o400}
            kind="EXPECTED_NATIVE"
        else:
            kind=elf.file_class(path,body,0o500 if orig_exec else 0o400)
            if kind in ("EXPECTED_NATIVE","UNEXPECTED_NATIVE_OR_LOADABLE_HOLD","ARCHIVE_OR_COMPRESSED_REVIEW_HOLD"):
                holds.add("UNEXPECTED_PAYLOAD")
        classes.append([leaf,len(body),m.sha(body),orig_exec,kind])
        del body
    need(native_shapes.keys()==roles.keys(),"NATIVE_SET")
    for leaf,size,digest,orig_exec in omitted:classes.append([leaf,size,digest,orig_exec,"EXACT_EMPTY_FIXTURE_OMITTED_REVIEW_HOLD"])
    classes.sort(key=lambda row:row[0])
    if evidence is not None:holds.add("EXACT_SOURCE_EXCEPTION_REVIEW")
    del files,view
    # No raw manifest or script source leaves in observation; record contains
    # normalized relationship and bin declarations for private review.
    class_counts={k:sum(row[4]==k for row in classes) for k in sorted({row[4] for row in classes})}
    need(set(class_counts)<=CLASS_DISPOSITIONS.keys(),"CLASS_UNKNOWN")
    review_classes=sorted(k for k in class_counts if k.endswith("_REVIEW_HOLD"))
    return {"schema":"ARCHIVE_INSPECTION_R002","scope_sha256":pkg.sha(scope_raw),
            "fixture_only":fictional,"record":record,"receipt":receipt,
            "manifest_sha256":pkg.sha(manifest),"declaration":declaration,"source_exception_evidence":evidence,
            "file_class_sha256":hash_record(classes),"file_class_counts":class_counts,
            "file_class_review_required":review_classes,
            "file_class_dispositions":{k:CLASS_DISPOSITIONS[k] for k in class_counts},"native_shapes":native_shapes,
            "prospective_native_modes":mode_candidates,"holds":sorted(holds),
            "status":"OBSERVED_NOT_ACCEPTED_HOLD","independent_review_verified":False,
            "placement_qualified":False,"optional_qualified":False,"abi_qualified":False,
            "materialized":False,"authority":False}

def compare_reviewed_fixture(raw,scope_raw,location,observation,external_digest):
    """Fictional comparison only; a digest is NOT proof of independent origin."""
    need(type(external_digest) is str and pkg.h(external_digest),"EXTERNAL_PIN")
    fresh=inspect(raw,scope_raw,location,fictional=True)
    need(type(observation) is dict and hash_record(fresh)==hash_record(observation)==external_digest,"OBSERVATION_MISMATCH")
    need(not fresh["holds"] and not fresh["file_class_review_required"],"OBSERVATION_HOLD")
    return {"status":"FIXTURE_MATCH_NOT_ACCEPTANCE","observation_sha256":external_digest,
            "independent_review_verified":False,"authority":False}

def actual_admission(*args, **kwargs):
    # No caller-supplied assertion, hash, receipt or reviewer label can enable it.
    raise Hold("ACTUAL_INDEPENDENT_REVIEW_UNBOUND")
if __name__ == "__main__": raise SystemExit("HOLD_SOURCE_ONLY")
