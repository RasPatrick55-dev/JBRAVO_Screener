"""Independent static-linkage receipt shape, not an actual loader or ABI proof."""
import resolution_receipt as rr
ACTUAL_NATIVE_STATIC_RECEIPT=None
SCOPE_SHA="8b00245fb6fef45e61733e993a71dd7cb6cb0d547dec6fcc2c3b53bb9e3ca45e"
MAX_OUT=262144
NODE="NODE_EXECUTABLE"
def need(x,k):rr.need(x,k)
def scope(raw):
    need(type(raw)is bytes and len(raw)==2192 and rr.sha(raw)==SCOPE_SHA,"NATIVE_STATIC_SCOPE")
    q=rr.parse(raw,32768,5000)
    need(q["schema"]=="EXACT_NATIVE_STATIC_LINKAGE_SCOPE_R001" and q["authority"] is False and q["actual_abi"] is False and q["no_native_loading"] is True and len(q["native"])==2 and len(q["provider_paths"])==12,"NATIVE_STATIC_SCOPE")
    return q
def version(v):
    return type(v)is str and rr.re.fullmatch(r"[A-Za-z0-9_+.:-]{1,127}",v) is not None
def symbol(v):
    return type(v)is str and 0<len(v)<=1024 and all(0x21<=ord(c)<=0x7e for c in v)
def integer(v,a,b):return rr.integer(v,a,b)
def pairs(v,allowed):
    need(type(v)is list and len(v)<=32768,"NATIVE_STATIC_VERSION")
    seen=set()
    for x in v:
        need(type(x)is list and len(x)==2 and type(x[0])is str and x[0] in allowed and version(x[1]),"NATIVE_STATIC_VERSION")
        need(tuple(x) not in seen,"NATIVE_STATIC_VERSION");seen.add(tuple(x))
    return seen
def same_types(a,b):return a==0 or a==b or (a==2 and b==10)
def project(raw,native_scope_raw,scope_raw,custody_raw,custody_sha,tree,run,claim):
    n=scope(native_scope_raw);s=rr.scope(scope_raw);ordered,files,packages=rr.custody(custody_raw,custody_sha,s,tree,run,claim)
    need(type(raw)is bytes and 2<=len(raw)<=MAX_OUT+1 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_WIRE")
    o=rr.parse(raw[:-1],MAX_OUT,200000)
    rr.shape(o,("schema","scope_sha256","native_static_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","node_version","node_napi","node_modules_abi","mount_proof","native","provider_rows","provider_version_matches","requirements","version_matches","strong_unmatched","weak_unmatched","napi_register_export","static_candidate_matches","unknown_mapped_so_count","image_bytes_read","ld_cache_sha256","ld_cache_bytes","node_maps_sha256","actual_loader_selection","actual_abi","package_execution","authority"),"NATIVE_STATIC_SCHEMA")
    need(o["schema"]=="NODE_NATIVE_STATIC_LINKAGE_OBSERVATION_R001" and o["scope_sha256"]==rr.SCOPE_SHA and o["native_static_scope_sha256"]==SCOPE_SHA and o["custody_sha256"]==custody_sha and o["tree_receipt_sha256"]==tree and o["test_scope_sha256"]==s["test_scope_sha256"] and o["run_sha256"]==run and o["claim_sha256"]==claim and o["node_version"]=="26.15.1" and all(o[k] is False for k in ("actual_loader_selection","actual_abi","package_execution","authority")),"NATIVE_STATIC_BIND")
    need(all(type(o[k])is str and rr.re.fullmatch("[1-9][0-9]{0,5}",o[k]) for k in ("node_napi","node_modules_abi")),"NATIVE_STATIC_NAPI")
    m=o["mount_proof"];rr.shape(m,("sha256","source_mount","package_mount","review_mount","all_readonly_noexec"),"NATIVE_STATIC_MOUNT")
    ids=[m[k] for k in ("source_mount","package_mount","review_mount")]
    need(rr.h(m["sha256"]) and m["all_readonly_noexec"] is True and all(type(x)is str and rr.re.fullmatch("[1-9][0-9]{0,19}",x) for x in ids) and len(set(ids))==3,"NATIVE_STATIC_MOUNT")
    allowed=set(n["provider_paths"]);need(type(o["native"])is list and len(o["native"])==2,"NATIVE_STATIC_FILES")
    for i,(x,f) in enumerate(zip(o["native"],n["native"])):
        rr.shape(x,("path","sha256","bytes","type","entry_positive","needed","version_needs","stack_noexec","redirect_absent","dynamic"),"NATIVE_STATIC_FILE")
        need(x["path"]==f["path"] and x["sha256"]==f["sha256"] and integer(x["bytes"],f["bytes"],f["bytes"]) and integer(x["type"],f["type"],f["type"]) and x["needed"]==f["needed"] and pairs(x["version_needs"],allowed)==pairs(f["version_needs"],allowed) and x["entry_positive"] is True and x["stack_noexec"] is True and x["redirect_absent"] is True and x["dynamic"] is bool(i),"NATIVE_STATIC_FILE_BIND")
        need(f["path"] in files,"NATIVE_STATIC_CUSTODY");row=ordered[files[f["path"]]]
        need(row["sha256"]==f["sha256"] and row["size"]==f["bytes"] and row["mode"]==f["mode"],"NATIVE_STATIC_CUSTODY")
    by={};p=o["provider_rows"]
    need(type(p)is list and 1<len(p)<=len(allowed)+1,"NATIVE_STATIC_PROVIDER_COUNT")
    for j,x in enumerate(p):
        rr.shape(x,("name","sha256","bytes","type","soname","needed","version_defs","version_needs","symbol_count","mapped_in_node"),"NATIVE_STATIC_PROVIDER")
        name=x["name"];need(type(name)is str and name not in by and ((j==0 and name==NODE) or (j>0 and name in allowed)) and rr.h(x["sha256"]) and integer(x["bytes"],1,n["image_file_cap"] if j==0 else 64*1024*1024) and integer(x["type"],2,3) and (x["soname"]==name if j else x["soname"] is None) and integer(x["symbol_count"],1,250000) and type(x["mapped_in_node"])is bool,"NATIVE_STATIC_PROVIDER")
        need(type(x["needed"])is list and all(type(v)is str and v in allowed for v in x["needed"]) and len(x["needed"])==len(set(x["needed"]))<=64 and type(x["version_defs"])is list and all(version(v) for v in x["version_defs"]) and len(x["version_defs"])==len(set(x["version_defs"]))<=1024,"NATIVE_STATIC_PROVIDER")
        pairs(x["version_needs"],allowed);by[name]=x
    closure=set();todo=[*by[NODE]["needed"],*n["native"][1]["needed"]]
    while todo:
        x=todo.pop(0)
        if x in closure:continue
        need(x in by and x in allowed,"NATIVE_STATIC_CLOSURE");closure.add(x);todo+=by[x]["needed"]
    need(closure==set(by)-{NODE} and by[NODE]["mapped_in_node"] is True and by["ld-linux-x86-64.so.2"]["mapped_in_node"] is True and all(by[x]["mapped_in_node"] is True for x in by[NODE]["needed"]),"NATIVE_STATIC_CLOSURE")
    prov_versions=all(lib in by and ver in by[lib]["version_defs"] for x in p for lib,ver in x["version_needs"])
    need(o["provider_version_matches"] is prov_versions,"NATIVE_STATIC_PROVIDER_VERSION")
    v=o["version_matches"];need(type(v)is list and len(v)==len(n["native"][1]["version_needs"]),"NATIVE_STATIC_VERSION")
    matches=set()
    for x in v:
        rr.shape(x,("library","version","defined"),"NATIVE_STATIC_VERSION");lib=x["library"];ver=x["version"]
        need(type(lib)is str and lib in allowed and version(ver) and (lib,ver) not in matches and x["defined"] is (lib in by and ver in by[lib]["version_defs"]),"NATIVE_STATIC_VERSION")
        matches.add((lib,ver))
    need(matches==pairs(n["native"][1]["version_needs"],allowed),"NATIVE_STATIC_VERSION")
    req=o["requirements"];need(type(req)is list and 1<=len(req)<=2048,"NATIVE_STATIC_SYMBOL_COUNT")
    strong=weak=0;unmatched=[];matched_count=0
    for i,x in enumerate(req):
        rr.shape(x,("name","version","version_provider","bind","type","matches"),"NATIVE_STATIC_SYMBOL")
        need(symbol(x["name"]) and integer(x["bind"],1,10) and x["bind"] in (1,2,10) and integer(x["type"],0,10) and x["type"] in (0,1,2,3,4,5,6,10),"NATIVE_STATIC_SYMBOL")
        if x["version"] is None:need(x["version_provider"] is None,"NATIVE_STATIC_SYMBOL_VERSION")
        else:need(version(x["version"]) and (x["version_provider"],x["version"]) in matches,"NATIVE_STATIC_SYMBOL_VERSION")
        need(type(x["matches"])is list and len(x["matches"])<=64,"NATIVE_STATIC_SYMBOL_MATCH")
        seen=set()
        for y in x["matches"]:
            rr.shape(y,("provider","version","type","bind","hidden"),"NATIVE_STATIC_SYMBOL_MATCH")
            provider=y["provider"];need(type(provider)is str and provider in by and integer(y["bind"],1,10) and y["bind"] in (1,2,10) and integer(y["type"],0,10) and y["type"] in (0,1,2,3,4,5,6,10) and same_types(x["type"],y["type"]) and type(y["hidden"])is bool,"NATIVE_STATIC_SYMBOL_MATCH")
            if y["version"] is not None:need(version(y["version"]) and y["version"] in by[provider]["version_defs"],"NATIVE_STATIC_SYMBOL_MATCH")
            need((y["version"]==x["version"]) if x["version"] is not None else (y["version"] is None or not y["hidden"]),"NATIVE_STATIC_SYMBOL_MATCH")
            key=tuple(y[k] for k in ("provider","version","type","bind","hidden"));need(key not in seen,"NATIVE_STATIC_SYMBOL_MATCH");seen.add(key)
        if x["matches"]:matched_count+=1
        else:
            if x["bind"]==2:weak+=1
            else:strong+=1
            unmatched.append({"ordinal":i,"symbol_sha256":rr.sha(x["name"].encode("ascii")),"version_sha256":None if x["version"] is None else rr.sha(x["version"].encode("ascii")),"weak":x["bind"]==2,"api_prefix":x["name"].startswith(("napi_","node_api_"))})
    need(integer(o["strong_unmatched"],strong,strong) and integer(o["weak_unmatched"],weak,weak) and type(o["napi_register_export"])is bool and integer(o["unknown_mapped_so_count"],0,32768),"NATIVE_STATIC_SYMBOL_COUNTS")
    complete=all(x["defined"] for x in v) and strong==0 and o["napi_register_export"] and prov_versions and o["unknown_mapped_so_count"]==0
    need(o["static_candidate_matches"] is complete and rr.h(o["ld_cache_sha256"]) and integer(o["ld_cache_bytes"],1,8*1024*1024) and rr.h(o["node_maps_sha256"]) and integer(o["image_bytes_read"],sum(x["bytes"] for x in p)+o["ld_cache_bytes"],sum(x["bytes"] for x in p)+o["ld_cache_bytes"]) and o["image_bytes_read"]<=n["image_total_cap"],"NATIVE_STATIC_RESULT")
    # Names here only fixed library allowlist. All symbol names remain private
    # raw observations; independent parser checks reported match relation,
    # not a second raw ELF parser or actual ld.so binding/relocation proof.
    pub=[{"name":x["name"],"sha256":x["sha256"],"bytes":x["bytes"],"type":x["type"],"needed":x["needed"],"version_def_count":len(x["version_defs"]),"version_need_count":len(x["version_needs"]),"symbol_count":x["symbol_count"],"mapped_in_node":x["mapped_in_node"],"version_defs_sha256":rr.sha(rr.canon(x["version_defs"]))} for x in p]
    need(len(unmatched)<=256,"NATIVE_STATIC_PUBLIC_UNMATCHED_CAP")
    return {"schema":"NATIVE_STATIC_LINKAGE_PROJECTION_R001","status":"NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD","scope_sha256":rr.SCOPE_SHA,"native_static_scope_sha256":SCOPE_SHA,"custody_sha256":custody_sha,"tree_receipt_sha256":tree,"test_scope_sha256":s["test_scope_sha256"],"receipt_sha256":rr.sha(raw),"mount_proof_sha256":rr.sha(rr.canon(m)),"readonly_noexec_mount_roles":3,"node_napi":o["node_napi"],"node_modules_abi":o["node_modules_abi"],"providers":pub,"addon_version_matches":v,"provider_version_matches":prov_versions,"addon_required_symbols":len(req),"addon_matched_symbols":matched_count,"strong_unmatched":strong,"weak_unmatched":weak,"unmatched":unmatched,"requirements_sha256":rr.sha(rr.canon(req)),"napi_register_export":o["napi_register_export"],"static_candidate_matches":complete,"unknown_mapped_so_count":o["unknown_mapped_so_count"],"image_bytes_read":o["image_bytes_read"],"ld_cache_sha256":o["ld_cache_sha256"],"ld_cache_bytes":o["ld_cache_bytes"],"node_maps_sha256":o["node_maps_sha256"],"actual_loader_selection":False,"actual_abi":False,"package_execution":False,"authority":False}
def hold_projection(raw,ec):
    need(integer(ec,2,2) and type(raw)is bytes and 2<=len(raw)<=512 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_HOLD")
    o=rr.parse(raw[:-1],512,100)
    if o=={"status":"HOLD_RESOLUTION_UNBOUND","authority":False} and o["authority"] is False:return o
    rr.shape(o,("status","stage","ordinal","authority"),"NATIVE_STATIC_HOLD")
    need(o["status"]=="HOLD_RESOLUTION_NO_RETRY" and o["authority"] is False,"NATIVE_STATIC_HOLD")
    if o["stage"] in ("CONTEXT","SCOPE_CUSTODY","SOURCE_FILES","IMAGE_CONTEXT","NODE_ELF","IMAGE_MAPS","SYMBOL_MATCH","OUTPUT"):need(o["ordinal"] is None,"NATIVE_STATIC_HOLD")
    elif o["stage"] in ("NATIVE_FILE","NATIVE_ELF"):need(integer(o["ordinal"],0,1),"NATIVE_STATIC_HOLD")
    elif o["stage"]=="IMAGE_PROVIDER":need(integer(o["ordinal"],-1,11),"NATIVE_STATIC_HOLD")
    else:raise rr.Hold("NATIVE_STATIC_HOLD")
    return o
def actual_dispatch(*a,**k):raise rr.Hold("ACTUAL_NATIVE_STATIC_RECEIPT_UNBOUND")

PRIOR_TERMINAL="4fcdb600c3d0be61ab5524fd22673ec12bb279be8862770662dac4347af2cf32"
def project_exec(raw,g):
    need(type(raw)is bytes and 0<len(raw)<=4096 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_WIRE")
    v=rr.parse(raw[:-1],4096,100)
    expected=dict(schema="NATIVE_ONLY_PROFILE_OBSERVED_R001",run_sha256=g["run_sha256"],claim_sha256=g["claim_sha256"],static_sha256=PRIOR_TERMINAL,copy_sha256=g["copy_sha256"],tree_receipt_sha256=g["tree_receipt_sha256"],esbuild_version="0.28.2",rollup_initialization_returned=True,node_napi="10",node_modules_abi="147",actual_qa=False,actual_production_abi=False,authority=False)
    need(v==expected and all(v[k] is expected[k] for k in ("rollup_initialization_returned","actual_qa","actual_production_abi","authority")),"NATIVE_STATIC_BIND")
    return {**v,"receipt_sha256":rr.sha(raw),"native_static_scope_sha256":SCOPE_SHA}
def hold_exec(raw,ec):
    need(integer(ec,2,2) and type(raw)is bytes and 0<len(raw)<=512 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_HOLD")
    v=rr.parse(raw[:-1],512,100);rr.shape(v,("status","phase","authority"),"NATIVE_STATIC_HOLD")
    need(v["status"]=="NATIVE_ONLY_HOLD_NO_RETRY" and v["phase"] in ("ENTRY","IMAGE_RECHECK","MOUNTS","LEAF_PRECHECK","ESBUILD_VERSION","ROLLUP_PRECHECK","ROLLUP_INITIALIZATION","READBACK") and v["authority"] is False,"NATIVE_STATIC_HOLD")
    return v

import direct_qa as qa
import base64
import re
QA_CODES=('ASSERTION_SHAPE', 'ASSERTION_STATUS', 'COUNTS', 'DUPLICATE_KEY', 'DURATION', 'FILES', 'FILE_IDENTITY', 'FILE_SHAPE', 'FILE_STATUS', 'FILE_TIME', 'MALFORMED', 'NONFINITE', 'REPORT_SIZE', 'START', 'SUCCESS_SNAPSHOT', 'TEST_ANCESTRY', 'TEST_COUNT', 'TEST_IDENTITY', 'TOP')
PRIOR_NATIVE="0686c72a9d17136c5ab25db276d327bb8042b00023ba7221db809ec5029786dc"
def report_bytes(s):
    need(type(s)is str and 0<len(s)<=87384,"NATIVE_STATIC_WIRE")
    try:b=base64.b64decode(s,validate=True)
    except ValueError:raise rr.Hold("NATIVE_STATIC_WIRE") from None
    need(1<=len(b)<=65536 and base64.b64encode(b).decode("ascii")==s,"NATIVE_STATIC_WIRE");return b
def project_qa(raw,g):
    need(type(raw)is bytes and 0<len(raw)<=131072 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_WIRE")
    v=rr.parse(raw[:-1],131072,1000)
    rr.shape(v,("schema","run_sha256","claim_sha256","static_sha256","native_qualification_sha256","copy_sha256","tree_receipt_sha256","report_b64","esbuild_service_spawn_observed","rollup_loader_returned","vitest_exit","authority"),"NATIVE_STATIC_BIND")
    need(v["schema"]=="DIRECT_FRONTEND_QA_OBSERVATION_R001" and all(v[k]==g[k] for k in ("run_sha256","claim_sha256","copy_sha256","tree_receipt_sha256")) and v["static_sha256"]==PRIOR_TERMINAL and v["native_qualification_sha256"]==PRIOR_NATIVE and v["authority"] is False and v["esbuild_service_spawn_observed"] is True and v["rollup_loader_returned"] is True and integer(v["vitest_exit"],0,0),"NATIVE_STATIC_BIND")
    try:p=qa.project(report_bytes(v["report_b64"]))
    except qa.Hold as exc:
        code=str(exc);raise rr.Hold("QA_REPORT_"+code if code in QA_CODES else "QA_REPORT_MALFORMED") from None
    return {**{k:x for k,x in v.items() if k!="report_b64"},"report_sha256":p["report_sha256"],"report_bytes":p["report_bytes"],"files":2,"tests":10,"receipt_sha256":rr.sha(raw),"native_static_scope_sha256":SCOPE_SHA}
QA_STREAM_CATEGORIES=('PRELOAD_CONTEXT', 'PRELOAD_GATE_PIN', 'PRELOAD_GATE_READ', 'PRELOAD_GATE_ROWS', 'PRELOAD_ESBUILD_FILE', 'PRELOAD_ROLLUP_FILE', 'PRELOAD_MARKER_IO', 'PRELOAD_SPAWN_FORBIDDEN', 'PRELOAD_SPAWN_ARGS', 'PRELOAD_SPAWN_OPTIONS', 'PRELOAD_LOADER_HOOK', 'PRELOAD_ROLLUP_PATH', 'CACHE_CONTEXT', 'CACHE_CONFIG_SHAPE', 'CONFIG_LOAD', 'CLI_UNKNOWN_OPTION', 'MODULE_NOT_FOUND', 'PACKAGE_EXPORTS', 'MODULE_FORMAT', 'DEPENDENCY_INSTALL_REQUEST', 'PERMISSION', 'READONLY_FILESYSTEM', 'STORAGE_LIMIT', 'FILE_PATH', 'WORKER_IPC', 'LISTEN', 'NO_TEST_FILES', 'REPORTER', 'NATIVE_LOADER', 'SYNTAX_ERROR', 'TYPE_ERROR', 'REFERENCE_ERROR', 'VITEST_STARTUP_ERROR', 'TEST_FAILURE_TEXT')
QA_STARTUP_NAMES=('Error', 'TypeError', 'RangeError', 'ReferenceError', 'SyntaxError', 'AggregateError', 'EvalError', 'URIError', 'SystemError', 'OTHER_NATIVE_ERROR')
QA_STARTUP_CODES=('ABSENT', 'OTHER_CODE', 'ABORT_ERR', 'E2BIG', 'EACCES', 'EADDRINUSE', 'EADDRNOTAVAIL', 'EAFNOSUPPORT', 'EAGAIN', 'EAI_ADDRFAMILY', 'EAI_AGAIN', 'EAI_BADFLAGS', 'EAI_BADHINTS', 'EAI_CANCELED', 'EAI_FAIL', 'EAI_FAMILY', 'EAI_MEMORY', 'EAI_NODATA', 'EAI_NONAME', 'EAI_OVERFLOW', 'EAI_PROTOCOL', 'EAI_SERVICE', 'EAI_SOCKTYPE', 'EALREADY', 'EBADF', 'EBUSY', 'ECANCELED', 'ECHARSET', 'ECONNABORTED', 'ECONNREFUSED', 'ECONNRESET', 'EDESTADDRREQ', 'EEXIST', 'EFAULT', 'EFBIG', 'EFTYPE', 'EHOSTDOWN', 'EHOSTUNREACH', 'EILSEQ', 'EINTR', 'EINVAL', 'EIO', 'EISCONN', 'EISDIR', 'ELOOP', 'EMFILE', 'EMLINK', 'EMSGSIZE', 'ENAMETOOLONG', 'ENETDOWN', 'ENETUNREACH', 'ENFILE', 'ENOBUFS', 'ENODATA', 'ENODEV', 'ENOENT', 'ENOEXEC', 'ENOMEM', 'ENONET', 'ENOPROTOOPT', 'ENOSPC', 'ENOSYS', 'ENOTCONN', 'ENOTDIR', 'ENOTEMPTY', 'ENOTSOCK', 'ENOTSUP', 'ENOTTY', 'ENXIO', 'EOF', 'EOVERFLOW', 'EPERM', 'EPIPE', 'EPROTO', 'EPROTONOSUPPORT', 'EPROTOTYPE', 'ERANGE', 'EREMOTEIO', 'EROFS', 'ERR_ACCESS_DENIED', 'ERR_AMBIGUOUS_ARGUMENT', 'ERR_ARG_NOT_ITERABLE', 'ERR_ASSERTION', 'ERR_ASYNC_CALLBACK', 'ERR_ASYNC_LOADER_REQUEST_NEVER_SETTLED', 'ERR_ASYNC_TYPE', 'ERR_BROTLI_COMPRESSION_FAILED', 'ERR_BROTLI_INVALID_PARAM', 'ERR_BUFFER_CONTEXT_NOT_AVAILABLE', 'ERR_BUFFER_OUT_OF_BOUNDS', 'ERR_BUFFER_TOO_LARGE', 'ERR_CANNOT_TRANSFER_OBJECT', 'ERR_CANNOT_WATCH_SIGINT', 'ERR_CHILD_CLOSED_BEFORE_REPLY', 'ERR_CHILD_PROCESS_IPC_REQUIRED', 'ERR_CHILD_PROCESS_STDIO_MAXBUFFER', 'ERR_CLOSED_MESSAGE_PORT', 'ERR_CONSOLE_WRITABLE_STREAM', 'ERR_CONSTRUCT_CALL_INVALID', 'ERR_CONSTRUCT_CALL_REQUIRED', 'ERR_CONTEXT_NOT_INITIALIZED', 'ERR_CPU_PROFILE_ALREADY_STARTED', 'ERR_CPU_PROFILE_NOT_STARTED', 'ERR_CPU_PROFILE_TOO_MANY', 'ERR_CPU_USAGE', 'ERR_CRYPTO_ARGON2_NOT_SUPPORTED', 'ERR_CRYPTO_CUSTOM_ENGINE_NOT_SUPPORTED', 'ERR_CRYPTO_ECDH_INVALID_FORMAT', 'ERR_CRYPTO_ECDH_INVALID_PUBLIC_KEY', 'ERR_CRYPTO_ENGINE_UNKNOWN', 'ERR_CRYPTO_FIPS_FORCED', 'ERR_CRYPTO_FIPS_UNAVAILABLE', 'ERR_CRYPTO_HASH_DIGEST_NO_UTF16', 'ERR_CRYPTO_HASH_FINALIZED', 'ERR_CRYPTO_HASH_UPDATE_FAILED', 'ERR_CRYPTO_INCOMPATIBLE_KEY', 'ERR_CRYPTO_INCOMPATIBLE_KEY_OPTIONS', 'ERR_CRYPTO_INITIALIZATION_FAILED', 'ERR_CRYPTO_INVALID_AUTH_TAG', 'ERR_CRYPTO_INVALID_COUNTER', 'ERR_CRYPTO_INVALID_CURVE', 'ERR_CRYPTO_INVALID_DIGEST', 'ERR_CRYPTO_INVALID_IV', 'ERR_CRYPTO_INVALID_JWK', 'ERR_CRYPTO_INVALID_KEYLEN', 'ERR_CRYPTO_INVALID_KEYPAIR', 'ERR_CRYPTO_INVALID_KEYTYPE', 'ERR_CRYPTO_INVALID_KEY_OBJECT_TYPE', 'ERR_CRYPTO_INVALID_MAC', 'ERR_CRYPTO_INVALID_MESSAGELEN', 'ERR_CRYPTO_INVALID_SCRYPT_PARAMS', 'ERR_CRYPTO_INVALID_STATE', 'ERR_CRYPTO_INVALID_TAG_LENGTH', 'ERR_CRYPTO_INVALID_X509_CERTIFICATE', 'ERR_CRYPTO_JOB_INIT_FAILED', 'ERR_CRYPTO_JWK_UNSUPPORTED_CURVE', 'ERR_CRYPTO_JWK_UNSUPPORTED_KEY_TYPE', 'ERR_CRYPTO_KEM_NOT_SUPPORTED', 'ERR_CRYPTO_MAC_FINALIZED', 'ERR_CRYPTO_MAC_NOT_SUPPORTED', 'ERR_CRYPTO_MAC_UPDATE_FAILED', 'ERR_CRYPTO_OPERATION_FAILED', 'ERR_CRYPTO_PBKDF2_ERROR', 'ERR_CRYPTO_SCRYPT_INVALID_PARAMETER', 'ERR_CRYPTO_SCRYPT_NOT_SUPPORTED', 'ERR_CRYPTO_SIGN_KEY_REQUIRED', 'ERR_CRYPTO_TIMING_SAFE_EQUAL_LENGTH', 'ERR_CRYPTO_UNKNOWN_CIPHER', 'ERR_CRYPTO_UNKNOWN_DH_GROUP', 'ERR_CRYPTO_UNSUPPORTED_OPERATION', 'ERR_DEBUGGER_ERROR', 'ERR_DEBUGGER_STARTUP_ERROR', 'ERR_DIR_CLOSED', 'ERR_DIR_CONCURRENT_OPERATION', 'ERR_DLOPEN_DISABLED', 'ERR_DLOPEN_FAILED', 'ERR_DNS_SET_SERVERS_FAILED', 'ERR_DOMAIN_CALLBACK_NOT_AVAILABLE', 'ERR_DOMAIN_CANNOT_SET_UNCAUGHT_EXCEPTION_CAPTURE', 'ERR_DUPLICATE_STARTUP_SNAPSHOT_MAIN_FUNCTION', 'ERR_ENCODING_INVALID_ENCODED_DATA', 'ERR_ENCODING_NOT_SUPPORTED', 'ERR_EVAL_ESM_CANNOT_PRINT', 'ERR_EVENT_RECURSION', 'ERR_EXECUTION_ENVIRONMENT_NOT_AVAILABLE', 'ERR_FALSY_VALUE_REJECTION', 'ERR_FEATURE_UNAVAILABLE_ON_PLATFORM', 'ERR_FFI_CALL_FAILED', 'ERR_FFI_INVALID_POINTER', 'ERR_FFI_LIBRARY_CLOSED', 'ERR_FS_CP_DIR_TO_NON_DIR', 'ERR_FS_CP_EEXIST', 'ERR_FS_CP_EINVAL', 'ERR_FS_CP_FIFO_PIPE', 'ERR_FS_CP_NON_DIR_TO_DIR', 'ERR_FS_CP_SOCKET', 'ERR_FS_CP_SYMLINK_TO_SUBDIRECTORY', 'ERR_FS_CP_UNKNOWN', 'ERR_FS_EISDIR', 'ERR_FS_FILE_TOO_LARGE', 'ERR_FS_INVALID_SYMLINK_TYPE', 'ERR_FS_WATCH_QUEUE_OVERFLOW', 'ERR_HEAP_PROFILE_HAVE_BEEN_STARTED', 'ERR_HEAP_PROFILE_NOT_STARTED', 'ERR_HTTP2_ALTSVC_INVALID_ORIGIN', 'ERR_HTTP2_ALTSVC_LENGTH', 'ERR_HTTP2_CONNECT_AUTHORITY', 'ERR_HTTP2_CONNECT_PATH', 'ERR_HTTP2_CONNECT_SCHEME', 'ERR_HTTP2_ERROR', 'ERR_HTTP2_FRAME_ERROR', 'ERR_HTTP2_GOAWAY_SESSION', 'ERR_HTTP2_HEADERS_AFTER_RESPOND', 'ERR_HTTP2_HEADERS_OBJECT', 'ERR_HTTP2_HEADERS_SENT', 'ERR_HTTP2_HEADER_REQUIRED', 'ERR_HTTP2_HEADER_SINGLE_VALUE', 'ERR_HTTP2_INFO_HEADERS_AFTER_RESPOND', 'ERR_HTTP2_INFO_STATUS_NOT_ALLOWED', 'ERR_HTTP2_INVALID_CONNECTION_HEADERS', 'ERR_HTTP2_INVALID_HEADER_VALUE', 'ERR_HTTP2_INVALID_INFO_STATUS', 'ERR_HTTP2_INVALID_ORIGIN', 'ERR_HTTP2_INVALID_PACKED_SETTINGS_LENGTH', 'ERR_HTTP2_INVALID_PSEUDOHEADER', 'ERR_HTTP2_INVALID_SESSION', 'ERR_HTTP2_INVALID_SETTING_VALUE', 'ERR_HTTP2_INVALID_STREAM', 'ERR_HTTP2_MAX_PENDING_SETTINGS_ACK', 'ERR_HTTP2_NESTED_PUSH', 'ERR_HTTP2_NO_MEM', 'ERR_HTTP2_NO_SOCKET_MANIPULATION', 'ERR_HTTP2_ORIGIN_LENGTH', 'ERR_HTTP2_OUT_OF_STREAMS', 'ERR_HTTP2_PAYLOAD_FORBIDDEN', 'ERR_HTTP2_PING_CANCEL', 'ERR_HTTP2_PING_LENGTH', 'ERR_HTTP2_PSEUDOHEADER_NOT_ALLOWED', 'ERR_HTTP2_PUSH_DISABLED', 'ERR_HTTP2_SEND_FILE', 'ERR_HTTP2_SEND_FILE_NOSEEK', 'ERR_HTTP2_SESSION_ERROR', 'ERR_HTTP2_SETTINGS_CANCEL', 'ERR_HTTP2_SOCKET_BOUND', 'ERR_HTTP2_SOCKET_UNBOUND', 'ERR_HTTP2_STATUS_101', 'ERR_HTTP2_STATUS_INVALID', 'ERR_HTTP2_STREAM_CANCEL', 'ERR_HTTP2_STREAM_CLOSED', 'ERR_HTTP2_STREAM_ERROR', 'ERR_HTTP2_STREAM_SELF_DEPENDENCY', 'ERR_HTTP2_TOO_MANY_CUSTOM_SETTINGS', 'ERR_HTTP2_TOO_MANY_INVALID_FRAMES', 'ERR_HTTP2_TOO_MANY_ORIGINS', 'ERR_HTTP2_TRAILERS_ALREADY_SENT', 'ERR_HTTP2_TRAILERS_NOT_READY', 'ERR_HTTP2_UNSUPPORTED_PROTOCOL', 'ERR_HTTP_BODY_NOT_ALLOWED', 'ERR_HTTP_CONTENT_LENGTH_MISMATCH', 'ERR_HTTP_HEADERS_SENT', 'ERR_HTTP_INVALID_CHAR', 'ERR_HTTP_INVALID_HEADER_VALUE', 'ERR_HTTP_INVALID_STATUS_CODE', 'ERR_HTTP_REQUEST_TIMEOUT', 'ERR_HTTP_SOCKET_ASSIGNED', 'ERR_HTTP_SOCKET_ENCODING', 'ERR_HTTP_TRAILER_INVALID', 'ERR_ILLEGAL_CONSTRUCTOR', 'ERR_IMPORT_ASSERTION_TYPE_FAILED', 'ERR_IMPORT_ASSERTION_TYPE_MISSING', 'ERR_IMPORT_ASSERTION_TYPE_UNSUPPORTED', 'ERR_IMPORT_ATTRIBUTE_MISSING', 'ERR_IMPORT_ATTRIBUTE_TYPE_INCOMPATIBLE', 'ERR_IMPORT_ATTRIBUTE_UNSUPPORTED', 'ERR_INCOMPATIBLE_OPTION_PAIR', 'ERR_INDEX_OUT_OF_RANGE', 'ERR_INPUT_TYPE_NOT_ALLOWED', 'ERR_INSPECTOR_ALREADY_ACTIVATED', 'ERR_INSPECTOR_ALREADY_CONNECTED', 'ERR_INSPECTOR_CLOSED', 'ERR_INSPECTOR_COMMAND', 'ERR_INSPECTOR_NOT_ACTIVE', 'ERR_INSPECTOR_NOT_AVAILABLE', 'ERR_INSPECTOR_NOT_CONNECTED', 'ERR_INSPECTOR_NOT_WORKER', 'ERR_INTERNAL_ASSERTION', 'ERR_INVALID_ADDRESS', 'ERR_INVALID_ADDRESS_FAMILY', 'ERR_INVALID_ARG_TYPE', 'ERR_INVALID_ARG_VALUE', 'ERR_INVALID_ASYNC_ID', 'ERR_INVALID_BUFFER_SIZE', 'ERR_INVALID_CHAR', 'ERR_INVALID_CURSOR_POS', 'ERR_INVALID_FD', 'ERR_INVALID_FD_TYPE', 'ERR_INVALID_FILE_URL_HOST', 'ERR_INVALID_FILE_URL_PATH', 'ERR_INVALID_HANDLE_TYPE', 'ERR_INVALID_HTTP_TOKEN', 'ERR_INVALID_INVOCATION', 'ERR_INVALID_IP_ADDRESS', 'ERR_INVALID_MIME_SYNTAX', 'ERR_INVALID_MODULE', 'ERR_INVALID_MODULE_SPECIFIER', 'ERR_INVALID_OBJECT_DEFINE_PROPERTY', 'ERR_INVALID_OPT_VALUE', 'ERR_INVALID_OPT_VALUE_ENCODING', 'ERR_INVALID_PACKAGE_CONFIG', 'ERR_INVALID_PACKAGE_TARGET', 'ERR_INVALID_PERFORMANCE_MARK', 'ERR_INVALID_PROTOCOL', 'ERR_INVALID_REPL_EVAL_CONFIG', 'ERR_INVALID_REPL_INPUT', 'ERR_INVALID_RETURN_PROPERTY', 'ERR_INVALID_RETURN_PROPERTY_VALUE', 'ERR_INVALID_RETURN_VALUE', 'ERR_INVALID_STATE', 'ERR_INVALID_SYNC_FORK_INPUT', 'ERR_INVALID_THIS', 'ERR_INVALID_TRANSFER_OBJECT', 'ERR_INVALID_TUPLE', 'ERR_INVALID_TYPESCRIPT_SYNTAX', 'ERR_INVALID_URI', 'ERR_INVALID_URL', 'ERR_INVALID_URL_PATTERN', 'ERR_INVALID_URL_SCHEME', 'ERR_IPC_CHANNEL_CLOSED', 'ERR_IPC_DISCONNECTED', 'ERR_IPC_ONE_PIPE', 'ERR_IPC_SYNC_FORK', 'ERR_IP_BLOCKED', 'ERR_LOADER_CHAIN_INCOMPLETE', 'ERR_LOAD_SQLITE_EXTENSION', 'ERR_MANIFEST_ASSERT_INTEGRITY', 'ERR_MANIFEST_DEPENDENCY_MISSING', 'ERR_MANIFEST_INTEGRITY_MISMATCH', 'ERR_MANIFEST_INVALID_RESOURCE_FIELD', 'ERR_MANIFEST_INVALID_SPECIFIER', 'ERR_MANIFEST_PARSE_POLICY', 'ERR_MANIFEST_TDZ', 'ERR_MANIFEST_UNKNOWN_ONERROR', 'ERR_MEMORY_ALLOCATION_FAILED', 'ERR_MESSAGE_TARGET_CONTEXT_UNAVAILABLE', 'ERR_METHOD_NOT_IMPLEMENTED', 'ERR_MISSING_ARGS', 'ERR_MISSING_MESSAGE_PORT_IN_TRANSFER_LIST', 'ERR_MISSING_OPTION', 'ERR_MISSING_PASSPHRASE', 'ERR_MISSING_PLATFORM_FOR_WORKER', 'ERR_MISSING_TRANSFERABLE_IN_TRANSFER_LIST', 'ERR_MODULE_LINK_MISMATCH', 'ERR_MODULE_NOT_FOUND', 'ERR_MODULE_NOT_INSTANTIATED', 'ERR_MULTIPLE_CALLBACK', 'ERR_NAPI_CONS_FUNCTION', 'ERR_NAPI_CONS_PROTOTYPE_OBJECT', 'ERR_NAPI_INVALID_DATAVIEW_ARGS', 'ERR_NAPI_INVALID_TYPEDARRAY_ALIGNMENT', 'ERR_NAPI_INVALID_TYPEDARRAY_LENGTH', 'ERR_NAPI_TSFN_CALL_JS', 'ERR_NAPI_TSFN_GET_UNDEFINED', 'ERR_NAPI_TSFN_START_IDLE_LOOP', 'ERR_NAPI_TSFN_STOP_IDLE_LOOP', 'ERR_NON_CONTEXT_AWARE_DISABLED', 'ERR_NOT_BUILDING_SNAPSHOT', 'ERR_NOT_IN_SINGLE_EXECUTABLE_APPLICATION', 'ERR_NOT_SUPPORTED_IN_SNAPSHOT', 'ERR_NO_CRYPTO', 'ERR_NO_ICU', 'ERR_NO_LONGER_SUPPORTED', 'ERR_NO_TEMPORAL', 'ERR_NO_TYPESCRIPT', 'ERR_OPERATION_FAILED', 'ERR_OPTIONS_BEFORE_BOOTSTRAPPING', 'ERR_OSSL_EVP_INVALID_DIGEST', 'ERR_OUTOFMEMORY', 'ERR_OUT_OF_RANGE', 'ERR_PACKAGE_IMPORT_NOT_DEFINED', 'ERR_PACKAGE_MAP_EXTERNAL_FILE', 'ERR_PACKAGE_MAP_INVALID', 'ERR_PACKAGE_MAP_KEY_NOT_FOUND', 'ERR_PACKAGE_PATH_NOT_EXPORTED', 'ERR_PARSE_ARGS_INVALID_OPTION_VALUE', 'ERR_PARSE_ARGS_UNEXPECTED_POSITIONAL', 'ERR_PARSE_ARGS_UNKNOWN_OPTION', 'ERR_PARSE_HISTORY_DATA', 'ERR_PERFORMANCE_INVALID_TIMESTAMP', 'ERR_PERFORMANCE_MEASURE_INVALID_OPTIONS', 'ERR_PROTO_ACCESS', 'ERR_PROXY_INVALID_CONFIG', 'ERR_PROXY_TUNNEL', 'ERR_QUIC_APPLICATION_ERROR', 'ERR_QUIC_CONNECTION_FAILED', 'ERR_QUIC_ENDPOINT_CLOSED', 'ERR_QUIC_OPEN_STREAM_FAILED', 'ERR_QUIC_STREAM_ABORTED', 'ERR_QUIC_STREAM_RESET', 'ERR_QUIC_TRANSPORT_ERROR', 'ERR_QUIC_VERSION_NEGOTIATION_ERROR', 'ERR_REQUIRE_ASYNC_MODULE', 'ERR_REQUIRE_CYCLE_MODULE', 'ERR_REQUIRE_ESM', 'ERR_REQUIRE_ESM_RACE_CONDITION', 'ERR_RX_MEMORY_NOT_SUPPORTED', 'ERR_SCRIPT_EXECUTION_INTERRUPTED', 'ERR_SCRIPT_EXECUTION_TIMEOUT', 'ERR_SERVER_ALREADY_LISTEN', 'ERR_SERVER_NOT_RUNNING', 'ERR_SINGLE_EXECUTABLE_APPLICATION_ASSET_NOT_FOUND', 'ERR_SOCKET_ALREADY_BOUND', 'ERR_SOCKET_BAD_BUFFER_SIZE', 'ERR_SOCKET_BAD_PORT', 'ERR_SOCKET_BAD_TYPE', 'ERR_SOCKET_BUFFER_SIZE', 'ERR_SOCKET_CANNOT_SEND', 'ERR_SOCKET_CLOSED', 'ERR_SOCKET_CLOSED_BEFORE_CONNECTION', 'ERR_SOCKET_CONNECTION_TIMEOUT', 'ERR_SOCKET_DGRAM_IS_CONNECTED', 'ERR_SOCKET_DGRAM_NOT_CONNECTED', 'ERR_SOCKET_DGRAM_NOT_RUNNING', 'ERR_SOCKET_HANDLE_ADOPTED', 'ERR_SOURCE_MAP_CORRUPT', 'ERR_SOURCE_MAP_MISSING_SOURCE', 'ERR_SOURCE_PHASE_NOT_DEFINED', 'ERR_SQLITE_ERROR', 'ERR_SRI_PARSE', 'ERR_STDERR_CLOSE', 'ERR_STDOUT_CLOSE', 'ERR_STREAM_ALREADY_FINISHED', 'ERR_STREAM_CANNOT_PIPE', 'ERR_STREAM_DESTROYED', 'ERR_STREAM_ITER_MISSING_FLAG', 'ERR_STREAM_NULL_VALUES', 'ERR_STREAM_PREMATURE_CLOSE', 'ERR_STREAM_PUSH_AFTER_EOF', 'ERR_STREAM_READ_NOT_IMPLEMENTED', 'ERR_STREAM_UNABLE_TO_PIPE', 'ERR_STREAM_UNSHIFT_AFTER_END_EVENT', 'ERR_STREAM_WRAP', 'ERR_STREAM_WRITE_AFTER_END', 'ERR_STRING_TOO_LONG', 'ERR_SYNTHETIC', 'ERR_SYSTEM_ERROR', 'ERR_TAP_LEXER_ERROR', 'ERR_TAP_PARSER_ERROR', 'ERR_TAP_VALIDATION_ERROR', 'ERR_TEST_FAILURE', 'ERR_THROTTLED', 'ERR_TLS_ALPN_CALLBACK_INVALID_RESULT', 'ERR_TLS_ALPN_CALLBACK_WITH_PROTOCOLS', 'ERR_TLS_CERT_ALTNAME_FORMAT', 'ERR_TLS_CERT_ALTNAME_INVALID', 'ERR_TLS_DH_PARAM_SIZE', 'ERR_TLS_HANDSHAKE_TIMEOUT', 'ERR_TLS_INVALID_CONTEXT', 'ERR_TLS_INVALID_PROTOCOL_METHOD', 'ERR_TLS_INVALID_PROTOCOL_VERSION', 'ERR_TLS_INVALID_STATE', 'ERR_TLS_PROTOCOL_VERSION_CONFLICT', 'ERR_TLS_PSK_SET_IDENTITY_HINT_FAILED', 'ERR_TLS_RENEGOTIATION_DISABLED', 'ERR_TLS_RENEGOTIATION_FAILED', 'ERR_TLS_RENEGOTIATION_UNSUPPORTED', 'ERR_TLS_REQUIRED_SERVER_NAME', 'ERR_TLS_SESSION_ATTACK', 'ERR_TLS_SNI_FROM_SERVER', 'ERR_TRACE_EVENTS_CATEGORY_REQUIRED', 'ERR_TRACE_EVENTS_UNAVAILABLE', 'ERR_TRAILING_JUNK_AFTER_STREAM_END', 'ERR_TRANSFERRING_EXTERNALIZED_SHAREDARRAYBUFFER', 'ERR_TRANSFORM_ALREADY_TRANSFORMING', 'ERR_TRANSFORM_WITH_LENGTH_0', 'ERR_TTY_INIT_FAILED', 'ERR_UNAVAILABLE_DURING_EXIT', 'ERR_UNCAUGHT_EXCEPTION_CAPTURE_ALREADY_SET', 'ERR_UNESCAPED_CHARACTERS', 'ERR_UNHANDLED_ERROR', 'ERR_UNKNOWN_BUILTIN_MODULE', 'ERR_UNKNOWN_CREDENTIAL', 'ERR_UNKNOWN_ENCODING', 'ERR_UNKNOWN_FILE_EXTENSION', 'ERR_UNKNOWN_MODULE_FORMAT', 'ERR_UNKNOWN_SIGNAL', 'ERR_UNKNOWN_STDIN_TYPE', 'ERR_UNKNOWN_STREAM_TYPE', 'ERR_UNSUPPORTED_DIR_IMPORT', 'ERR_UNSUPPORTED_ESM_URL_SCHEME', 'ERR_UNSUPPORTED_NODE_MODULES_TYPE_STRIPPING', 'ERR_UNSUPPORTED_RESOLVE_REQUEST', 'ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX', 'ERR_USE_AFTER_CLOSE', 'ERR_V8BREAKITERATOR', 'ERR_VALID_PERFORMANCE_ENTRY_TYPE', 'ERR_VALUE_OUT_OF_RANGE', 'ERR_VFS_INVALID_TARGET', 'ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING', 'ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING_FLAG', 'ERR_VM_MODULE_ALREADY_LINKED', 'ERR_VM_MODULE_CACHED_DATA_REJECTED', 'ERR_VM_MODULE_CANNOT_CREATE_CACHED_DATA', 'ERR_VM_MODULE_DIFFERENT_CONTEXT', 'ERR_VM_MODULE_LINKING_ERRORED', 'ERR_VM_MODULE_LINK_FAILURE', 'ERR_VM_MODULE_NOT_LINKED', 'ERR_VM_MODULE_NOT_MODULE', 'ERR_VM_MODULE_STATUS', 'ERR_WASI_ALREADY_STARTED', 'ERR_WASI_NOT_STARTED', 'ERR_WEBASSEMBLY_NOT_SUPPORTED', 'ERR_WEBASSEMBLY_RESPONSE', 'ERR_WORKER_HANDLE_NOT_TRANSFERABLE', 'ERR_WORKER_INIT_FAILED', 'ERR_WORKER_INVALID_EXEC_ARGV', 'ERR_WORKER_MESSAGING_ERRORED', 'ERR_WORKER_MESSAGING_FAILED', 'ERR_WORKER_MESSAGING_SAME_THREAD', 'ERR_WORKER_MESSAGING_TIMEOUT', 'ERR_WORKER_NOT_RUNNING', 'ERR_WORKER_OUT_OF_MEMORY', 'ERR_WORKER_PATH', 'ERR_WORKER_UNSERIALIZABLE_ERROR', 'ERR_WORKER_UNSUPPORTED_EXTENSION', 'ERR_WORKER_UNSUPPORTED_OPERATION', 'ERR_ZIP_ARCHIVE_TOO_LARGE', 'ERR_ZIP_ENTRY_CORRUPT', 'ERR_ZIP_ENTRY_NOT_FOUND', 'ERR_ZIP_ENTRY_TOO_LARGE', 'ERR_ZIP_INVALID_ARCHIVE', 'ERR_ZIP_NOT_WRITABLE', 'ERR_ZIP_UNSUPPORTED_FEATURE', 'ERR_ZLIB_BINDING_CLOSED', 'ERR_ZLIB_INITIALIZATION_FAILED', 'ERR_ZSTD_INVALID_PARAM', 'ESHUTDOWN', 'ESOCKTNOSUPPORT', 'ESPIPE', 'ESRCH', 'ETIMEDOUT', 'ETXTBSY', 'EUNATCH', 'EXDEV', 'MODULE_NOT_FOUND', 'UNKNOWN')
QA_STARTUP_MESSAGES=('CONFIG_LOADER_VALUE', 'CONFIG_EXPORT_OBJECT', 'CONFIG_WRAPPER_CONTEXT', 'CONFIG_WRAPPER_SHAPE', 'CONFIG_FILE_LOAD', 'VITEST_ROOT_PROJECT', 'VITEST_NO_PROJECT', 'VITEST_BEFORE_SERVER', 'VITEST_WORKSPACE_REMOVED', 'VITEST_BROWSER_CONFIG', 'VITEST_CONFIG_CONSTRAINT', 'DEPENDENCY_MISSING', 'PACKAGE_EXPORTS', 'MODULE_FORMAT', 'WORKER_EXEC_ARGV', 'WORKER_IPC', 'VITE_CACHE', 'FILESYSTEM', 'NETWORK_LISTEN', 'NATIVE_LOADER', 'PRELOAD', 'REPORTER', 'NO_TEST_FILES')
QA_STACK_ORIGINS=('CONFIG_WRAPPER', 'PROJECT_CONFIG', 'VITEST', 'VITE', 'PLUGIN_REACT', 'ESBUILD', 'ROLLUP', 'OTHER_SELECTED_PACKAGE', 'NODE_INTERNAL', 'OTHER_FRAME')
def startup_shape(raw):
    need(type(raw)is bytes and 1<=len(raw)<=4096 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_HOLD")
    v=rr.parse(raw[:-1],4096,100);rr.shape(v,("status","name","code","message_state","message_categories"),"NATIVE_STATIC_HOLD")
    if v["status"] in ("NON_NATIVE_REFUSED","PROXY_REFUSED","ACCESSOR_REFUSED","SHAPE_REFUSED"):
        need(v["name"] is None and v["code"] is None and v["message_state"] is None and v["message_categories"]==[],"NATIVE_STATIC_HOLD");return v
    need(v["status"]=="NATIVE_ERROR_PROJECTED" and type(v["name"])is str and v["name"] in QA_STARTUP_NAMES and type(v["code"])is str and v["code"] in QA_STARTUP_CODES and v["message_state"] in ("ABSENT","MATCHED","UNMATCHED"),"NATIVE_STATIC_HOLD")
    c=v["message_categories"];need(type(c)is list and all(type(x)is str and x in QA_STARTUP_MESSAGES for x in c) and c==[x for x in QA_STARTUP_MESSAGES if x in c] and bool(c) is (v["message_state"]=="MATCHED"),"NATIVE_STATIC_HOLD")
    return v
QA_WORKER_SYSCALLS=('access', 'chmod', 'chown', 'close', 'copyfile', 'fchmod', 'fchown', 'fdatasync', 'fstat', 'fsync', 'ftruncate', 'futime', 'kill', 'lchown', 'link', 'lstat', 'lutime', 'mkdir', 'mkdtemp', 'mkstemp', 'open', 'read', 'readlink', 'realpath', 'rename', 'rmdir', 'scandir', 'sendfile', 'spawn', 'stat', 'statfs', 'symlink', 'unlink', 'utime', 'watch', 'write')
QA_WORKER_TYPES=('Unhandled Error', 'Test Run Error', 'Teardown Error', 'Unhandled Reporter Error')
QA_WORKER_PATHS=('NODE_EXE', 'VITEST_FORK_ENTRY', 'NATIVE_ESBUILD', 'NATIVE_ROLLUP', 'PROJECT_CONFIG', 'TEST_PRICING', 'TEST_LIFECYCLE', 'SCRATCH', 'TMP_OTHER', 'VITEST_PACKAGE', 'PACKAGE_TREE', 'PROJECT_SOURCE', 'REVIEW', 'DEV', 'PROC', 'SYS', 'ETC', 'ABSOLUTE_OTHER', 'RELATIVE_OR_NONCANONICAL')
def worker_shape(raw):
    k="NATIVE_STATIC_HOLD";need(type(raw)is bytes and 1<=len(raw)<=8192 and raw.endswith(b"\n") and raw.count(b"\n")==1,k)
    v=rr.parse(raw[:-1],8192,500);rr.shape(v,("schema","rows","observed_count","overflow","authority"),k)
    need(v["schema"]=="VITEST_UNHANDLED_ERROR_OBSERVATION_R001" and v["authority"] is False and type(v["overflow"])is bool and type(v["rows"])is list and integer(v["observed_count"],0,8) and v["observed_count"]==len(v["rows"]) and (not v["overflow"] or v["observed_count"]==8),k)
    missing=("ABSENT","ACCESSOR_REFUSED","SHAPE_REFUSED")
    for chain in v["rows"]:
        need(type(chain)is list and 1<=len(chain)<=3,k)
        for i,r in enumerate(chain):
            rr.shape(r,("kind","type","code","syscall","path","dest","cause"),k)
            need(all(type(x)is str for x in r.values()),k)
            if r["kind"] in ("PROXY_REFUSED","NONOBJECT_REFUSED","OTHER_OBJECT_REFUSED","PROJECTION_REFUSED"):
                need(i==len(chain)-1 and all(r[x]=="NOT_OBSERVED" for x in ("type","code","syscall","path","dest")) and r["cause"]=="UNAVAILABLE",k);continue
            need(r["kind"] in ("NATIVE_ERROR","PLAIN_DATA") and r["type"] in QA_WORKER_TYPES+missing+("OTHER_TYPE",) and r["code"] in QA_STARTUP_CODES+missing and r["syscall"] in QA_WORKER_SYSCALLS+missing+("SPAWN_PATH","SPAWN_SYNC_PATH","OTHER_SYSCALL") and all(r[x] in QA_WORKER_PATHS+missing for x in ("path","dest")),k)
            need((r["cause"]=="NEXT") is (i+1<len(chain)) and r["cause"] in ("NEXT","ABSENT","ACCESSOR_REFUSED","NULLISH","CYCLE","LIMIT") and (r["cause"]!="LIMIT" or i==2),k)
    return v
def qa_diagnostic(d,v):
    if d is None:
        need(v["phase"] in ("ENTRY","IMAGE_RECHECK","MOUNTS","LEAF_PRECHECK","SCRATCH","VITEST") and v["child_exit"] is None and v["report_b64"] is None,"NATIVE_STATIC_HOLD");return None
    need(v["phase"] in ("REPORT","SERVICE","READBACK"),"NATIVE_STATIC_HOLD")
    rr.shape(d,("stdout","stderr","spawn_error","signal","report_state","preload_marker","esbuild_marker","rollup_marker","rollup_error_marker","config_entry_marker","config_return_marker","startup_error_marker","startup_ambiguous_marker","startup_error_b64","worker_error_marker","worker_error_b64","stack_origins"),"NATIVE_STATIC_HOLD")
    for k in ("stdout","stderr"):
        x=d[k]
        if x is None:continue
        rr.shape(x,("bytes","sha256","categories"),"NATIVE_STATIC_HOLD")
        cats=x["categories"];need(integer(x["bytes"],0,65536) and rr.h(x["sha256"]) and type(cats)is list and all(type(c)is str and c in QA_STREAM_CATEGORIES for c in cats) and cats==[c for c in QA_STREAM_CATEGORIES if c in cats] and (x["bytes"]>0 or (cats==[] and x["sha256"]==rr.sha(b""))),"NATIVE_STATIC_HOLD")
    need(d["spawn_error"] in ("NONE","ETIMEDOUT","ENOBUFS","EACCES","EPERM","ENOENT","EINVAL","EAGAIN","ENOMEM","OTHER") and d["signal"] in ("NONE","SIGTERM","SIGKILL","SIGABRT","SIGSEGV","SIGILL","SIGBUS","OTHER"),"NATIVE_STATIC_HOLD")
    need(all(d[k] in ("NOT_OBSERVED","ABSENT","READ_REFUSED","EXACT_PRESENT") for k in ("report_state","preload_marker","esbuild_marker","rollup_marker","rollup_error_marker","config_entry_marker","config_return_marker","startup_error_marker","startup_ambiguous_marker","worker_error_marker")) and (d["report_state"]=="EXACT_PRESENT") is (v["report_b64"] is not None) and (d["rollup_error_marker"]=="EXACT_PRESENT") is (v["rollup_status"]!="NOT_OBSERVED"),"NATIVE_STATIC_HOLD")
    origins=d["stack_origins"]
    need(origins is None or (type(origins)is list and all(type(x)is str and x in QA_STACK_ORIGINS for x in origins) and origins==[x for x in QA_STACK_ORIGINS if x in origins]),"NATIVE_STATIC_HOLD")
    marker=d["startup_error_b64"];need((d["startup_error_marker"]=="EXACT_PRESENT") is (marker is not None),"NATIVE_STATIC_HOLD")
    projected=None
    if marker is not None:
        need(type(marker)is str and 0<len(marker)<=5464,"NATIVE_STATIC_HOLD")
        try:b=base64.b64decode(marker,validate=True)
        except ValueError:raise rr.Hold("NATIVE_STATIC_HOLD") from None
        need(base64.b64encode(b).decode("ascii")==marker,"NATIVE_STATIC_HOLD");projected=startup_shape(b)
    # Never publish private marker bytes. Ambiguous/malformed custody cannot
    # be interpreted as a specific Error or a cause.
    summary={k:x for k,x in d.items() if k not in ("startup_error_b64","worker_error_b64")}
    worker=d["worker_error_b64"];need((d["worker_error_marker"]=="EXACT_PRESENT") is (worker is not None),"NATIVE_STATIC_HOLD")
    summary["worker_errors"]={"status":"NOT_OBSERVED"}
    if worker is not None:
        need(type(worker)is str and 0<len(worker)<=10924,"NATIVE_STATIC_HOLD")
        try:
            b=base64.b64decode(worker,validate=True);need(base64.b64encode(b).decode("ascii")==worker,"NATIVE_STATIC_HOLD");summary["worker_errors"]={"status":"OBSERVED_FINALIZED","record":worker_shape(b)}
        except (ValueError,TypeError,rr.Hold):summary["worker_errors"]={"status":"MALFORMED_REFUSED"}
    if d["startup_ambiguous_marker"]=="EXACT_PRESENT":summary["startup_error"]={"status":"AMBIGUOUS_SEQUENCE"}
    elif d["startup_ambiguous_marker"]!="ABSENT":summary["startup_error"]={"status":"AMBIGUITY_UNRESOLVED"}
    elif projected is not None and d["stderr"] is not None and "VITEST_STARTUP_ERROR" in d["stderr"]["categories"]:summary["startup_error"]=projected
    elif projected is not None:summary["startup_error"]={"status":"BANNER_NOT_CORROBORATED"}
    else:summary["startup_error"]={"status":"NOT_OBSERVED"}
    return summary
# Report-only private text projection; exact source grammar, not an actual
# syscall, path identity, source of error, or test/collection execution proof.
REPORT_UV_MESSAGES={'E2BIG': 'argument list too long', 'EACCES': 'permission denied', 'EADDRINUSE': 'address already in use', 'EADDRNOTAVAIL': 'address not available', 'EAFNOSUPPORT': 'address family not supported', 'EAGAIN': 'resource temporarily unavailable', 'EAI_ADDRFAMILY': 'address family not supported', 'EAI_AGAIN': 'temporary failure', 'EAI_BADFLAGS': 'bad ai_flags value', 'EAI_BADHINTS': 'invalid value for hints', 'EAI_CANCELED': 'request canceled', 'EAI_FAIL': 'permanent failure', 'EAI_FAMILY': 'ai_family not supported', 'EAI_MEMORY': 'out of memory', 'EAI_NODATA': 'no address', 'EAI_NONAME': 'unknown node or service', 'EAI_OVERFLOW': 'argument buffer overflow', 'EAI_PROTOCOL': 'resolved protocol is unknown', 'EAI_SERVICE': 'service not available for socket type', 'EAI_SOCKTYPE': 'socket type not supported', 'EALREADY': 'connection already in progress', 'EBADF': 'bad file descriptor', 'EBUSY': 'resource busy or locked', 'ECANCELED': 'operation canceled', 'ECHARSET': 'invalid Unicode character', 'ECONNABORTED': 'software caused connection abort', 'ECONNREFUSED': 'connection refused', 'ECONNRESET': 'connection reset by peer', 'EDESTADDRREQ': 'destination address required', 'EEXIST': 'file already exists', 'EFAULT': 'bad address in system call argument', 'EFBIG': 'file too large', 'EFTYPE': 'inappropriate file type or format', 'EHOSTDOWN': 'host is down', 'EHOSTUNREACH': 'host is unreachable', 'EILSEQ': 'illegal byte sequence', 'EINTR': 'interrupted system call', 'EINVAL': 'invalid argument', 'EIO': 'i/o error', 'EISCONN': 'socket is already connected', 'EISDIR': 'illegal operation on a directory', 'ELOOP': 'too many symbolic links encountered', 'EMFILE': 'too many open files', 'EMLINK': 'too many links', 'EMSGSIZE': 'message too long', 'ENAMETOOLONG': 'name too long', 'ENETDOWN': 'network is down', 'ENETUNREACH': 'network is unreachable', 'ENFILE': 'file table overflow', 'ENOBUFS': 'no buffer space available', 'ENODATA': 'no data available', 'ENODEV': 'no such device', 'ENOENT': 'no such file or directory', 'ENOEXEC': 'exec format error', 'ENOMEM': 'not enough memory', 'ENONET': 'machine is not on the network', 'ENOPROTOOPT': 'protocol not available', 'ENOSPC': 'no space left on device', 'ENOSYS': 'function not implemented', 'ENOTCONN': 'socket is not connected', 'ENOTDIR': 'not a directory', 'ENOTEMPTY': 'directory not empty', 'ENOTSOCK': 'socket operation on non-socket', 'ENOTSUP': 'operation not supported on socket', 'ENOTTY': 'inappropriate ioctl for device', 'ENXIO': 'no such device or address', 'EOF': 'end of file', 'EOVERFLOW': 'value too large for defined data type', 'EPERM': 'operation not permitted', 'EPIPE': 'broken pipe', 'EPROTO': 'protocol error', 'EPROTONOSUPPORT': 'protocol not supported', 'EPROTOTYPE': 'protocol wrong type for socket', 'ERANGE': 'result too large', 'EREMOTEIO': 'remote I/O error', 'EROFS': 'read-only file system', 'ESHUTDOWN': 'cannot send after transport endpoint shutdown', 'ESOCKTNOSUPPORT': 'socket type not supported', 'ESPIPE': 'invalid seek', 'ESRCH': 'no such process', 'ETIMEDOUT': 'connection timed out', 'ETXTBSY': 'text file is busy', 'EUNATCH': 'protocol driver not attached', 'EXDEV': 'cross-device link not permitted', 'UNKNOWN': 'unknown error'}
REPORT_FILE_LABELS={next(iter(qa.FILES)):"PRICING",tuple(qa.FILES)[1]:"LIFECYCLE"}
def report_path_class(p):
    if p is None:return "ABSENT"
    if type(p)is not str or not 1<=len(p)<=2048:return "SHAPE_REFUSED"
    if not p.startswith("/") or "\\" in p or any(not x or x in (".","..") or any(ord(c)<32 or ord(c)==127 for c in x) for x in p.split("/")[1:]):return "RELATIVE_OR_NONCANONICAL"
    nm=qa.ROOT+"/node_modules"
    exact={"/usr/local/bin/node":"NODE_EXE",nm+"/vitest/dist/workers/forks.js":"VITEST_FORK_ENTRY",nm+"/@esbuild/linux-x64/bin/esbuild":"NATIVE_ESBUILD",nm+"/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node":"NATIVE_ROLLUP",qa.ROOT+"/vite.config.ts":"PROJECT_CONFIG",**{f:"TEST_"+label for f,label in REPORT_FILE_LABELS.items()}}
    if p in exact:return exact[p]
    def prefix(a):return p==a or p.startswith(a+"/")
    if prefix(nm+"/.vite-temp"):return "PACKAGE_VITE_TEMP"
    if prefix(nm+"/.vite"):return "PACKAGE_VITE_CACHE"
    scratch=re.fullmatch(r"/tmp/jbravo-qa-[0-9a-f]{64}(?:/(.*))?",p)
    if scratch:
        suffix=scratch[1]
        if suffix=="report.json":return "QA_REPORT_SHAPED"
        if suffix=="vite-cache" or (suffix is not None and suffix.startswith("vite-cache/")):return "QA_VITE_CACHE_SHAPED"
        return "QA_SCRATCH_SHAPED"
    for a,k in ((nm+"/vitest","VITEST_PACKAGE"),(nm+"/@vitest","VITEST_PACKAGE"),(nm,"PACKAGE_TREE"),(qa.ROOT,"PROJECT_SOURCE"),("/tmp","TMP_OTHER"),("/review","REVIEW"),("/dev","DEV"),("/proc","PROC"),("/sys","SYS"),("/etc","ETC")):
        if prefix(a):return k
    return "ABSOLUTE_OTHER"
def report_message_projection(text):
    # Never report message/line/length/hash/path text. Full exact documented
    # format and finite code/syscall membership required for any match.
    def result(state,code=None,syscall=None,path=None,dest=None):return dict(status=state,code=code,syscall=syscall,path_class=path,dest_class=dest)
    if type(text)is not str or len(text)>4096:return result("SHAPE_REFUSED")
    if not text:return result("EMPTY")
    if any(ord(c)<32 or ord(c)==127 for c in text):return result("UNMATCHED")
    # Node JS/C++ UVException with default libuv description only. Custom
    # descriptions, wrappers, stack text, partial and ambiguous quoting refuse.
    m=re.fullmatch(r"([A-Z][A-Z0-9_]{0,48}): ([^,]{1,256}), ([a-z]{1,32})(?: '([^']{1,2048})')?(?: -> '([^']{1,2048})')?",text)
    if m:
        code,msg,syscall,path,dest=m.groups()
        if REPORT_UV_MESSAGES.get(code)==msg and syscall in QA_WORKER_SYSCALLS and (dest is None or path is not None):
            return result("UV_MESSAGE_MATCH",code,syscall,report_path_class(path),report_path_class(dest))
    # Node ErrnoException's no-original string format, including exact spawn
    # or spawnSync filename-in-syscall style. Arbitrary trailing arguments,
    # unmatched code and additional text are not projected.
    m=re.fullmatch(r"([a-zA-Z]{1,32}) ([A-Z][A-Z0-9_]{0,48})",text)
    if m and m[1] in QA_WORKER_SYSCALLS and m[2] in REPORT_UV_MESSAGES:
        return result("ERRNO_MESSAGE_MATCH",m[2],m[1],"ABSENT","ABSENT")
    m=re.fullmatch(r"(spawn|spawnSync) (/[A-Za-z0-9_@.+/-]{1,2047}) ([A-Z][A-Z0-9_]{0,48})",text)
    if m and m[3] in REPORT_UV_MESSAGES:
        path=report_path_class(m[2])
        if path not in ("RELATIVE_OR_NONCANONICAL","SHAPE_REFUSED"):
            return result("ERRNO_MESSAGE_MATCH",m[3],"SPAWN_PATH" if m[1]=="spawn" else "SPAWN_SYNC_PATH",path,"ABSENT")
    return result("UNMATCHED")
def report_files_projection(z):
    """Already held private JSON only. Shapes are diagnostic, not admission."""
    k="NATIVE_STATIC_HOLD"
    # Bound structure/strings before inspecting any report rows. Raw bytes
    # were already capped at 65536. No separate read and no raw export.
    todo=[(z,0)];nodes=0
    while todo:
        value,depth=todo.pop();nodes+=1;need(nodes<=4096 and depth<=32,k)
        if type(value)is dict:
            need(all(type(x)is str and len(x)<=8192 and not any(0xD800<=ord(c)<=0xDFFF for c in x) for x in value),k)
            todo.extend((x,depth+1) for x in value.values())
        elif type(value)is list:todo.extend((x,depth+1) for x in value)
        elif type(value)is str:need(len(value)<=8192 and not any(0xD800<=ord(c)<=0xDFFF for c in value),k)
        elif type(value) in (float,int):need(abs(value)<=2**53-1,k)
        else:need(value is None or type(value)is bool,k)
    rr.shape(z,(*qa.COUNTS,"snapshot","startTime","success","testResults"),k)
    need(type(z["snapshot"])is dict and type(z["success"])is bool,k);start=qa.num(z["startTime"],k);need(start>0,k)
    suites=("numTotalTestSuites","numPassedTestSuites","numFailedTestSuites","numPendingTestSuites")
    tests=("numTotalTests","numPassedTests","numFailedTests","numPendingTests","numTodoTests")
    need(all(integer(z[x],0,4) for x in suites) and z[suites[0]]==sum(z[x] for x in suites[1:]),k)
    need(all(integer(z[x],0,10) for x in tests) and z[tests[0]]==sum(z[x] for x in tests[1:]),k)
    rows=z["testResults"];need(type(rows)is list and len(rows)<=2 and len(rows)<=z["numTotalTestSuites"] and (rows or z["numTotalTestSuites"]==0),k)
    if rows:need(z["success"] is (z["numFailedTestSuites"]==0 and z["numFailedTests"]==0),k)
    seen=set();out=[];total=0;zero_case_failed=0
    for r in rows:
        rr.shape(r,("name","status","message","startTime","endTime","assertionResults"),k)
        name=r["name"];need(type(name)is str and name in REPORT_FILE_LABELS and name not in seen,k);seen.add(name)
        need(r["status"] in ("passed","failed") and type(r["status"])is str and type(r["message"])is str,k)
        need(start<=qa.num(r["startTime"],k)<=qa.num(r["endTime"],k),k)
        ar=r["assertionResults"];suite,titles=qa.FILES[name];need(type(ar)is list and len(ar)<=len(titles),k);done=set()
        for x in ar:
            need(type(x)is dict and {"ancestorTitles","fullName","status","title","failureMessages","meta","tags"}<=x.keys() and x.keys()<={"ancestorTitles","fullName","status","title","failureMessages","meta","tags","duration","location"},k)
            t=x["title"];need(type(t)is str and t in titles and t not in done,k);done.add(t)
            need(qa.exact(x["ancestorTitles"],[suite]) and x["fullName"]==suite+" "+t and type(x["status"])is str and x["status"] in ("passed","failed","pending","skipped","todo"),k)
            need(x["failureMessages"] is None or (type(x["failureMessages"])is list and all(type(v)is str for v in x["failureMessages"])),k)
            need(type(x["meta"])is dict and type(x["tags"])is list,k)
            if "duration" in x and x["duration"] is not None:qa.num(x["duration"],k)
            if "location" in x and x["location"] is not None:
                rr.shape(x["location"],("line","column"),k);need(all(integer(v,0,2**53-1) for v in x["location"].values()),k)
        total+=len(ar)
        if not ar and r["status"]=="failed":zero_case_failed+=1
        out.append(dict(file=REPORT_FILE_LABELS[name],status=r["status"].upper(),assertions=len(ar),file_message=report_message_projection(r["message"])))
    need(total==z["numTotalTests"] and zero_case_failed<=z["numFailedTestSuites"],k)
    ordered=[next(r for r in out if r["file"]==label) for name,label in REPORT_FILE_LABELS.items() if name in seen]
    return dict(status="OBSERVED_REPORT_FILE_PROJECTION",report_success=z["success"],suite_counts={x:z[x] for x in suites},rows=ordered,missing_expected_files=[label for name,label in REPORT_FILE_LABELS.items() if name not in seen],no_actual_cause_claim=True)
def hold_qa(raw,ec):
    need(integer(ec,2,2) and type(raw)is bytes and 0<len(raw)<=131072 and raw.endswith(b"\n") and raw.count(b"\n")==1,"NATIVE_STATIC_HOLD")
    v=rr.parse(raw[:-1],131072,1000);rr.shape(v,("status","phase","child_exit","rollup_status","report_b64","diagnostic","authority"),"NATIVE_STATIC_HOLD")
    need(v["status"]=="QA_HOLD_NO_RETRY" and v["phase"] in ("ENTRY","IMAGE_RECHECK","MOUNTS","LEAF_PRECHECK","SCRATCH","VITEST","REPORT","SERVICE","READBACK") and (v["child_exit"] is None or integer(v["child_exit"],0,255)) and v["rollup_status"] in ("NOT_OBSERVED","DLOPEN_FAILED","MODULE_NOT_FOUND","OTHER") and v["authority"] is False,"NATIVE_STATIC_HOLD")
    typed_diag=qa_diagnostic(v["diagnostic"],v);result={k:x for k,x in v.items() if k not in ("report_b64","diagnostic")};result["diagnostic"]=typed_diag;result["report_sha256"]=None;result["report_bytes"]=None;result["report_counts"]=None;result["report_files"]={"status":"NOT_OBSERVED"}
    if v["report_b64"] is not None:
        b=report_bytes(v["report_b64"]);result["report_sha256"]=rr.sha(b);result["report_bytes"]=len(b)
        try:
            import json
            z=json.loads(b.decode("utf-8","strict"),object_pairs_hook=qa.unique,parse_float=qa.finite,parse_constant=qa.bad_constant)
            keys=("numTotalTests","numPassedTests","numFailedTests","numPendingTests","numTodoTests")
            vals=[z[k] for k in keys]
            if all(integer(x,0,10) for x in vals) and vals[0]==sum(vals[1:]):result["report_counts"]=dict(zip(keys,vals))
            try:result["report_files"]=report_files_projection(z)
            except (ValueError,TypeError,KeyError,RecursionError,OverflowError):result["report_files"]={"status":"MALFORMED_REFUSED"}
        except (ValueError,TypeError,KeyError,RecursionError,OverflowError):result["report_files"]={"status":"MALFORMED_REFUSED"}
    return result
