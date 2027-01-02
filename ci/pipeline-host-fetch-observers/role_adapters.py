"""Exact acquisition/observer roles and private-frame comparison. Inert."""
import os, time, sys, re, socket
import owned_fetch_port as port
import private_result_lane as result
import inspection_workflow as w
import package_admission as pkg
import archive_fetcher as fetch
import admission_glue as a
ACTUAL_ROLE_SEAL="38871d693a00205aa1b095f28f7e480305ff6ca5ae6cd01e2dac5291278fe943"
JSON_SURVEY_ONLY=True
ROLE_JSON_SURVEY=None
class Hold(ValueError):pass
ROLE_PHASE="ENTRY"
ROLE_CHECK=None
ROLE_INTENT_COUNT=None
ROLE_WORKER_HOLD=None
ROLE_CODES=frozenset(('ACQUIRE_COUNT', 'ACQUIRE_GATE', 'ACQUISITION_ROLE_HOLD_NO_RETRY', 'ACQUISITION_ROLE_UNBOUND', 'ACTUAL_ABI_ADMISSION_UNBOUND', 'ACTUAL_ADMISSION_UNBOUND', 'ACTUAL_BATCH_UNBOUND', 'ACTUAL_FETCH_PORT_UNBOUND', 'ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND', 'ACTUAL_INDEPENDENT_REVIEW_UNBOUND', 'ACTUAL_INSPECTION_UNBOUND', 'ACTUAL_LOADER_UNBOUND', 'ACTUAL_MATERIALIZATION_ADMISSION_UNBOUND', 'ACTUAL_OBSERVER_UNBOUND', 'ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_STORAGE_TRANSPORT_OBSERVER_ADAPTERS_UNBOUND', 'ACTUAL_PORT_UNBOUND', 'ACTUAL_READER_UNBOUND', 'ACTUAL_RESULT_UNBOUND', 'ACTUAL_WORKER_UNBOUND', 'ADDON_DYNAMIC', 'ADMISSION_BEGIN', 'ADMISSION_SCOPE', 'AGGREGATE', 'AGGREGATE_EXHAUSTED', 'ALIGN', 'ARCHIVE_CAP', 'ARCHIVE_DRIFT', 'ARCHIVE_IDENTITY', 'ARCHIVE_IDENTITY_DRIFT', 'ARCHIVE_INVENTORY', 'ARCHIVE_PIN', 'ARCHIVE_QUOTA', 'ARCHIVE_ROOT', 'ARCHIVE_SCOPE', 'ARCHIVE_SRI', 'ARCHIVE_TYPE', 'BATCH_BIND', 'BATCH_COUNT', 'BATCH_ID', 'BIN', 'BIN_TARGET', 'BIN_TYPE', 'BODY_CAP', 'BODY_PIN', 'BUDGET', 'BUNDLE_DECLARATION', 'BUNDLE_OR_WORKSPACE', 'CAPS', 'CASE_COLLISION', 'CA_DRIFT', 'CA_EMPTY', 'CA_FILE', 'CA_OPEN', 'CA_PARENT', 'CA_PIN', 'CA_SHORT', 'CHECKSUM', 'CHUNK_COUNT', 'CHUNK_HEADER', 'CHUNK_TERMINAL', 'CHUNK_TRAILER', 'CLASS_UNKNOWN', 'CLOCK', 'CLOCK_OR_DEADLINE', 'CLOSED', 'CLOSURE', 'CLOSURE_COUNTS', 'COMPARE_PIN', 'COMPRESSED_CAP', 'CONNECTION', 'CONTENT_ENCODING', 'CONTENT_TYPE', 'COORDINATES', 'COUNT', 'CREATE_FILE', 'CREATE_NAME', 'CUSTODY_INPUT', 'DEADLINE', 'DEADLINE_BIND', 'DECLARATION_HOLD', 'DECLARATION_KEY', 'DECLARATION_MAP', 'DECLARATION_VALUE', 'DEVICE', 'DISTINCT_FIXTURE', 'DNS', 'DUPLICATE', 'DUPLICATE_ARCHIVE_DRIFT', 'DUPLICATE_COORDINATE', 'DUPLICATE_PATH', 'DUPLICATE_TARGET', 'DUP_HEADER', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'ELF_SIZE', 'ELF_TYPE', 'EMBEDDED_NODE_MODULES', 'ENTRY', 'ENTRY_FRAMING', 'ENTRY_TYPE', 'ENV', 'EXTERNAL_PIN', 'FD_CLOSE', 'FD_INVENTORY', 'FETCH_PIN', 'FILE', 'FILE_ALIAS', 'FILE_CAP', 'FILE_COLLISION', 'FILE_DRIFT', 'FILE_ID', 'FILE_KEYS', 'FILE_PARENT_ALIAS', 'FILE_SHORT', 'FILE_TRAILING', 'FILE_VFS', 'FIXED_SCOPE_PIN', 'FIXTURE', 'FIXTURE_ENTRY', 'FIXTURE_EXPECTED', 'FIXTURE_FETCH', 'FIXTURE_FIELDS', 'FIXTURE_LOCATION', 'FIXTURE_MODE', 'FIXTURE_SCOPE', 'FIXTURE_TERMINALS', 'FORK_PID', 'FRAMING', 'GATE', 'GATE_PIN', 'GYPFILE_TYPE', 'GZIP_CAP', 'GZIP_EXPANDED', 'GZIP_FORMAT', 'GZIP_HEADER', 'GZIP_TERMINAL', 'HEADER', 'HEADERS_CAP', 'HEADER_SYNTAX', 'HELD_ARCHIVE_PIN', 'HELD_FILE', 'HIDDEN_BUNDLE', 'HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND', 'HOST_CWD_GROUP', 'HOST_GROUP', 'HOST_NONCE', 'HOST_REVIEW', 'HOST_SOURCE', 'HTTP_STATUS', 'IDENT', 'IDENTITY', 'INPUT', 'INSTALL_FLAG_TYPE', 'INSUFFICIENT_WORKER_WINDOW', 'INTENT', 'INTENT_JOURNAL', 'INTENT_READBACK', 'INTENT_UNBOUND', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'INVENTORY', 'INVENTORY_COUNT', 'INVENTORY_SIZE', 'IP_SCOPE', 'JOURNAL', 'JOURNAL_EMPTY', 'JOURNAL_ID', 'JSON', 'JSON_CANONICAL', 'JSON_CAP', 'JSON_COMPLEXITY', 'JSON_DUP', 'JSON_DUPLICATE', 'JSON_INVALID', 'JSON_NUMBER', 'JSON_OBJECT', 'JSON_PARSE', 'JSON_SURROGATE', 'LANE_PIN', 'LAUNCHER_RUN_CLAIM', 'LAYOUT_CAP', 'LAYOUT_CASE_COLLISION', 'LAYOUT_COLLISION', 'LAYOUT_COMPRESSED_CAP', 'LAYOUT_COUNT', 'LAYOUT_DUPLICATE', 'LAYOUT_IDENTITY', 'LAYOUT_MISSING_PARENT', 'LAYOUT_OVERLAP', 'LAYOUT_PACKAGE', 'LAYOUT_PATH', 'LAYOUT_PATH_CAP', 'LAYOUT_RECEIPT_CAP', 'LENGTH', 'LINE_CAP', 'LINE_EOF_OR_CAP', 'LOADER_CONTEXT', 'LOADER_DEADLINE', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'LOCATION', 'LOCATIONS', 'LOCATION_ALIAS', 'LOCATION_IDENTITY', 'MANIFEST_PIN', 'MANIFEST_SCHEMA', 'MEMBER_CAP', 'METADATA', 'MISSING_PARENT', 'MODULE_PRELOADED', 'MOUNTINFO', 'MOUNT_ALIAS', 'MOUNT_COUNT', 'MOUNT_DESTINATION', 'MOUNT_DEVICE', 'MOUNT_DEVICE_ALIAS', 'MOUNT_DRIFT', 'MOUNT_ID', 'MOUNT_NESTED', 'MOUNT_OPPOSITE', 'MOUNT_OPTIONS', 'MOUNT_POLICY', 'MOUNT_SHAPE', 'NAMED_FILE', 'NATIVE_ELF_X64', 'NATIVE_EXPECTATION', 'NATIVE_EXPECTED', 'NATIVE_IDENTITY', 'NATIVE_PATH', 'NATIVE_REPLAY_PIN', 'NATIVE_SET', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NO_WORKER', 'OBSERVATION', 'OBSERVATION_HOLD', 'OBSERVATION_MISMATCH', 'OBSERVATION_ROLE_HOLD_NO_RETRY', 'OBSERVATION_ROLE_UNBOUND', 'OBSERVATION_SCHEMA', 'OBSERVER_GATE', 'OBSERVER_NETWORK', 'OBSERVER_NONCE', 'OBSERVER_ORDER', 'OBSERVER_REVIEW', 'OCTAL', 'ORDINAL', 'PACKAGE_BIN', 'PACKAGE_BUFFER', 'PACKAGE_JSON', 'PACKAGE_JSON_DUPLICATE', 'PACKAGE_JSON_IDENTITY', 'PACKAGE_JSON_NUMBER', 'PACKAGE_JSON_RECEIPT_BIND', 'PACKAGE_JSON_SIZE', 'PACKAGE_PIN', 'PACKAGE_PREFIX', 'PACKAGE_SCRIPTS', 'PACKAGE_TOTAL', 'PAGE_WX', 'PATH', 'PATH_CAP', 'PATH_OVERLAP', 'PATH_TABLE_CAP', 'PEER_META_DECLARATION', 'PHASE_CLOCK', 'PHDR', 'PHDR_MAPPING', 'PHYSICAL_CAP', 'PH_OFFSET', 'PH_SIZE', 'PH_TYPE', 'PIPE_CANONICAL', 'PIPE_CAP', 'PIPE_FRAMING', 'PLATFORM_DECLARATION', 'PORT_PIN', 'POST_INTENT_DEADLINE', 'PREFLIGHT_COMPLETE', 'PREFLIGHT_ORDER', 'PRE_CREATE_WINDOW', 'PRE_FORK_WINDOW', 'PRIOR_DEVICE', 'PRIOR_FILES', 'PRIOR_PIN', 'PRIVATE_OBSERVATION_MISMATCH', 'PROC_CAP', 'PROC_POLICY', 'PROC_SHAPE', 'PROC_STATUS', 'PUBLIC_ARCHIVE', 'PUBLIC_BIND', 'PUBLIC_CAP', 'PUBLIC_COMPARISON', 'PUBLIC_COUNT', 'PUBLIC_COUNTS', 'PUBLIC_ENUM', 'PUBLIC_ORDINAL', 'PUBLIC_PATH', 'PUBLIC_SCOPE', 'PUBLIC_TERMINALS', 'R006_BIN_BIND', 'R006_NATIVE_BIND', 'R006_RECEIPT', 'R006_RECORD', 'R006_RELATION_BIND', 'READBACK', 'READBACK_CAP', 'READBACK_COUNT', 'READBACK_ROW', 'READBACK_SHORT', 'READBACK_TRAILING', 'READER_ID', 'READ_CAP', 'RECEIPT_AUTHORITY', 'RECEIPT_BIND', 'RECEIPT_CAP', 'RECEIPT_FILE', 'RECEIPT_FILES', 'RECEIPT_HASH', 'RECEIPT_SCHEMA', 'RECEIPT_TYPE', 'RECONCILE_WINDOW', 'RECORD', 'RECORD_PIN', 'RELATIONS', 'RELATION_DRIFT', 'RELATION_TYPE', 'REPLAY_ADMISSION_MISMATCH', 'REPLAY_COMPLETE', 'REPLAY_FILE_PIN', 'REPLAY_FILE_SET', 'REPLAY_ORDER', 'REPLAY_VIEW', 'RESERVATION', 'RESERVATION_DRIFT', 'RESOLVED', 'RESULT_CANONICAL', 'RESULT_CAP', 'RESULT_COMPLEXITY', 'RESULT_CREATE', 'RESULT_DRIFT', 'RESULT_DUP', 'RESULT_FILE', 'RESULT_FRAME', 'RESULT_FRAME_NAME', 'RESULT_INVENTORY', 'RESULT_JSON', 'RESULT_NAME', 'RESULT_NUMBER', 'RESULT_OBJECT', 'RESULT_QUOTA', 'RESULT_READ_DRIFT', 'RESULT_READ_FD', 'RESULT_READ_HASH', 'RESULT_READ_NAME', 'RESULT_READ_PIN', 'RESULT_ROOT', 'RESULT_SHORT', 'RESULT_SURROGATE', 'RESULT_UID', 'REVIEWED_DIGESTS', 'REVIEWED_RECEIPT_MISMATCH', 'ROLE', 'ROLE_CWD', 'ROLE_DEADLINE', 'ROLE_ID', 'ROLE_INCOMPLETE', 'ROLE_RECEIPT', 'ROOT_DEVICE', 'ROOT_ID', 'ROOT_KEY', 'ROOT_MOUNT', 'ROOT_POLICY', 'ROW', 'RUNTIME', 'RUNTIME_FLAGS', 'SCOPE', 'SCOPE_COUNT', 'SCOPE_DIGEST', 'SCOPE_IDENTITY', 'SCOPE_LOCATION', 'SCOPE_PIN', 'SCOPE_SCHEMA', 'SCRIPTS_TYPE', 'SHORT_BODY', 'SH_ABSENCE', 'SH_HEADER', 'SOURCE_BYTES', 'SOURCE_DRIFT', 'SOURCE_FILE', 'SOURCE_INVENTORY', 'SOURCE_NAME', 'SOURCE_OPEN', 'SOURCE_PIN', 'SOURCE_RECORD', 'SOURCE_ROOT', 'SOURCE_ROOT_DRIFT', 'SOURCE_SHORT', 'SPAWN_SCOPE', 'SPAWN_WINDOW', 'SRI', 'STACK', 'STACK_REQUIRED', 'STRTAB', 'SUPERBLOCK_POLICY', 'TARGET', 'TARGET_ID', 'TARGET_URL', 'TAR_BLOCK', 'TAR_EMPTY', 'TAR_EOF', 'TERMINAL', 'TERMINAL_BIND', 'TERMINAL_CLOSURE', 'TERMINAL_TIMING', 'TERMINATION_AUTHORITY_UNBOUND', 'TERMINATION_CONSENT', 'TEXT_FIELD', 'TEXT_PADDING', 'TLS_ALPN', 'TLS_CONTEXT', 'TOTAL_CAP', 'TRAILING_BYTES', 'TRANSPORT', 'TRANSPORT_ROW', 'TRANSPORT_ROWS', 'UID', 'UNEXPECTED_HEADER', 'UNEXPECTED_PAYLOAD', 'UNKNOWN_WORKER', 'USTAR_ONLY', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NEXT', 'VERNEED_PAIR', 'VFS_DRIFT', 'VFS_FLAGS', 'VFS_QUOTA', 'WAIT_FD', 'WAIT_ID', 'WAIT_SCOPE', 'WIRE_CAP', 'WIRE_RECV', 'WIRE_REQUEST', 'WORKER_DEADLINE', 'WORKER_GROUP', 'WORKER_ID', 'WORKER_RECEIPT', 'WORKER_TERMINAL', 'WRITE_BYTES', 'WRITE_SHORT', 'WX'))|frozenset(("DNS_RESOLVER_ERROR","DNS_RESULT_SHAPE","DNS_EMPTY","DNS_EXCESS_64","DNS_NON_IPV4","DNS_NON_GLOBAL"))|frozenset(("HEADER_LOCATION","HEADER_WWW_AUTHENTICATE","HEADER_PROXY_AUTHENTICATE","HEADER_TRAILER"))
ROLE_CODES=ROLE_CODES|frozenset(('ADDON_ENTRY_MAPPING', 'ADDON_EXEC_INTENT', 'ADDON_DYNAMIC', 'ALIGN', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_ENTRY', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'ELF_SIZE', 'ELF_TYPE', 'ENTRY', 'HEADER', 'IDENT', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEEDED_NAME', 'PAGE_WX', 'PH', 'PHDR', 'PHDR_MAPPING', 'PH_FILE', 'PH_OFFSET', 'PH_SIZE', 'PH_TABLE', 'PH_TYPE', 'ROLE', 'SH_ABSENCE', 'SH_HEADER', 'SH_TABLE', 'SONAME', 'STACK', 'STACK_REQUIRED', 'STRTAB', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_FILE', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NAME', 'VERNEED_NEXT', 'VERNEED_PAIR', 'WX'))
ROLE_CODES=ROLE_CODES|frozenset(("JSON_SURVEY_COMPLETE_NO_ACCEPTANCE","SURVEY_INPUT","REMAINING_JSON_DIAGNOSTIC_COMPLETE_NO_ACCEPTANCE","QUARANTINE_PIN"))
ERROR_KINDS=frozenset(("TIMEOUT_EXCEPTION","OS_EXCEPTION","KEY_EXCEPTION","TYPE_EXCEPTION","IMPORT_EXCEPTION","ASSERTION_EXCEPTION","UNCLASSIFIED_HOLD"))
def safe_role_check(exc):
    if type(exc) in (Hold,RuntimeError,ValueError) or (isinstance(exc,ValueError) and type(exc).__name__=="Hold"):
        if len(exc.args)==1 and type(exc.args[0])is str and exc.args[0] in ROLE_CODES:return exc.args[0]
    if isinstance(exc,TimeoutError):return "TIMEOUT_EXCEPTION"
    if isinstance(exc,OSError):return "OS_EXCEPTION"
    if isinstance(exc,KeyError):return "KEY_EXCEPTION"
    if isinstance(exc,TypeError):return "TYPE_EXCEPTION"
    if isinstance(exc,ImportError):return "IMPORT_EXCEPTION"
    if isinstance(exc,AssertionError):return "ASSERTION_EXCEPTION"
    return "UNCLASSIFIED_HOLD"

def need(ok,code):
    if not ok:raise Hold(code)

def role_context(observer,host_review=None,watchdog_group=None):
    # Kernel proc provenance, source custody and actual full OCI role proof
    # remain external prerequisites, not inferred from these local checks.
    need(type(observer)is bool and sys.version_info[:3]==((3,12,16) if observer else (3,12,3)) and sys.platform=="linux" and os.uname().machine=="x86_64","RUNTIME")
    need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==65532 and set(os.getgroups())<={65532},"UID")
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"RUNTIME_FLAGS")
    if observer:need(host_review is None and watchdog_group is None and os.getcwd()=="/review","ROLE_CWD")
    else:need(type(host_review)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-acquire",host_review) and os.getcwd()==host_review and type(watchdog_group)is int and watchdog_group>0 and os.getpgrp()==watchdog_group,"HOST_CWD_GROUP")
    need(dict(os.environ)==({"HOME":"/tmp","TMPDIR":"/tmp","PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8"} if observer else {"HOME":"/nonexistent","TMPDIR":"/nonexistent","PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}),"ENV")
    if observer:need(not os.path.lexists("/var/run/docker.sock") and not os.path.lexists("/run/podman/podman.sock") and all(os.statvfs(x).f_flag&os.ST_RDONLY for x in ("/","/review")),"ROOT_POLICY")
    else:
        # Host root not RO; only approved protected source and finite quota roots.
        s=os.stat(host_review,follow_symlinks=False);need(s.st_uid==s.st_gid==0 and not s.st_mode&0o022,"HOST_SOURCE")
    raw=port.custody.read_proc("/proc/self/status",16384);fields={}
    for line in raw.splitlines():
        if b":" in line:
            k,v=line.split(b":",1);need(k not in fields,"PROC_STATUS");fields[k]=v.strip()
    need(fields.get(b"NoNewPrivs")==b"1" and (not observer or fields.get(b"Seccomp")==b"2"),"PROC_POLICY")
    for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb"):
        v=fields.get(k,b"");need(re.fullmatch(rb"[0-9a-fA-F]+",v) and int(v,16)==0,"CAPS")
    if observer:need({n for _,n in socket.if_nameindex()}=={"lo"},"OBSERVER_NETWORK")
    # Acquisition network admission/egress remains independently unqualified.

def acquisition_role(scope,ca,ca_sha,archive_key,result_key,run_sha,claim_sha,phase_end_ns,reconcile_end_ns,termination_consent=None,nonce=None,host_review=None,watchdog_group=None):
    global ROLE_PHASE,ROLE_CHECK,ROLE_INTENT_COUNT,ROLE_WORKER_HOLD
    ROLE_PHASE="ADMISSION";ROLE_CHECK=None;ROLE_INTENT_COUNT=None;ROLE_WORKER_HOLD=None
    need(ACTUAL_ROLE_SEAL is not None,"ACQUISITION_ROLE_UNBOUND")
    now=time.monotonic_ns();need(type(phase_end_ns)is int and type(reconcile_end_ns)is int and 0<phase_end_ns-now<=422*10**9 and 0<reconcile_end_ns-phase_end_ns<=60*10**9,"ROLE_DEADLINE")
    ROLE_PHASE="CONTEXT";role_context(False,host_review,watchdog_group)
    ROLE_PHASE="RESULT_ROOT"
    lane=result.ResultLane("ACQUIRE",result_key,archive_key,{},phase_end_ns,nonce)
    journal=None;p=None
    try:
        ROLE_PHASE="JOURNAL_CREATE";journal,jkey=lane.open_new("acquire.intent")
        ROLE_PHASE="ARCHIVE_PORT"
        p=port.OwnedPort(scope,ca,ca_sha,archive_key,journal,jkey,run_sha,claim_sha,phase_end_ns,nonce,watchdog_group)
        ROLE_PHASE="ACQUIRE_SCHEDULE"
        rows,aggregate=w.schedule_fixed(scope,p,run_sha,claim_sha,phase_end_ns)
        ROLE_PHASE="OWNED_READBACK";owned_readback=p.finish_role()
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        # No host/other-role custody inferred from writer-owned readback.
        data={"schema":"ACQUIRE_OWNED_READBACK_ONLY_R001","rows":rows,"aggregate":aggregate,
              "owned_readback":owned_readback,"intent_bytes":p.journal_bytes,"intent_sha256":p.journal_hash.hexdigest(),"intent_count":len(p.intents),"authority":False,"independent_readback":False}
        ROLE_PHASE="TRANSPORT_EMIT";x=lane.emit("acquire.transport",data)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        ROLE_PHASE="CLOSE";os.close(journal);journal=None;lane.close();ROLE_PHASE="RETURNED";return x
    except BaseException as exc:
        ROLE_CHECK=safe_role_check(exc)
        if p is not None and type(p.intents)is dict and 0<=len(p.intents)<=223:ROLE_INTENT_COUNT=len(p.intents)
        if p is not None:ROLE_WORKER_HOLD=getattr(p,"worker_hold",None)
        if p is not None and p.active and termination_consent is not None and port.ACTUAL_TERMINATION_SEAL is not None and time.monotonic_ns()<reconcile_end_ns:
            try:p.reconcile_owned(reconcile_end_ns,termination_consent)
            except BaseException:pass
        # Known FD closure only. Never unlink partial archive or receipt; actual
        # controller must reconcile externally and mark unknown HOLD.
        if journal is not None:os.close(journal)
        if lane.fd is not None:os.close(lane.fd)
        if p is not None and p.fd is not None:os.close(p.fd)
        raise Hold("ACQUISITION_ROLE_HOLD_NO_RETRY") from None

def observation_role(role,scope_raw,fetch_raw,transport,archive_key,file_keys,result_key,prior,phase_end_ns):
    global ROLE_PHASE,ROLE_CHECK,ROLE_INTENT_COUNT,ROLE_WORKER_HOLD,ROLE_JSON_SURVEY
    ROLE_PHASE="ADMISSION";ROLE_CHECK=None;ROLE_INTENT_COUNT=None;ROLE_WORKER_HOLD=None;ROLE_JSON_SURVEY=None
    need(ACTUAL_ROLE_SEAL is not None,"OBSERVATION_ROLE_UNBOUND")
    now=time.monotonic_ns();need(type(role)is int and role in (1,2) and type(phase_end_ns)is int and 0<phase_end_ns-now<=450*10**9,"ROLE")
    ROLE_PHASE="CONTEXT";role_context(True)
    if JSON_SURVEY_ONLY:
        # No result frame or second observer. Emit diagnostic only via existing
        # typed HOLD wire following exact first-role owned closure.
        need(role==1,"SURVEY_INPUT");ROLE_PHASE="OBSERVE"
        last=now
        def guard():
            nonlocal last
            t=time.monotonic_ns();need(last<=t<phase_end_ns,"ROLE_DEADLINE");last=t
        ROLE_JSON_SURVEY=w.survey_role(role,scope_raw,fetch_raw,transport,archive_key,file_keys,guard)
        ROLE_CHECK="REMAINING_JSON_DIAGNOSTIC_COMPLETE_NO_ACCEPTANCE"
        raise Hold("REMAINING_JSON_DIAGNOSTIC_COMPLETE_NO_ACCEPTANCE")
    ROLE_PHASE="RESULT_ROOT"
    lane=result.ResultLane(f"OBSERVER_{role}",result_key,archive_key,prior,phase_end_ns)
    try:
        # Strict R002 reader checks same archive root/inodes/size/SRI/SHA and
        # read-only/noexec mount. Own role receipt file only is writable.
        ROLE_PHASE="OBSERVE"
        observation=w.observer_role(role,scope_raw,fetch_raw,transport,archive_key,file_keys)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        ROLE_PHASE="OBSERVATION_EMIT";x=lane.emit(f"observer-{role}.json",observation)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        ROLE_PHASE="CLOSE";lane.close();ROLE_PHASE="RETURNED";return x
    except BaseException as exc:
        ROLE_CHECK=safe_role_check(exc)
        if lane.fd is not None:os.close(lane.fd)
        raise Hold("OBSERVATION_ROLE_HOLD_NO_RETRY") from None

def parse_observation(raw):
    body=result.split_frame(raw);o=result.strict_private_json(body)
    need(o.get("schema")=="BATCH_INSPECTION_R002" and o.get("status")=="OBSERVED_NOT_ACCEPTED_HOLD" and type(o.get("observations"))is list and len(o["observations"])==225,"OBSERVATION_SCHEMA")
    o["observations"]=tuple(o["observations"])
    return o

def compare_private_frames(raw1,raw2,term1,term2,source_sha,transport_sha,custody_sha,scope_raw,fetch_raw):
    """Actual host readback and owned terminal origin unbound. Never emit raw."""
    need(type(raw1)is bytes and type(raw2)is bytes and raw1==raw2,"PRIVATE_OBSERVATION_MISMATCH")
    first=parse_observation(raw1);second=parse_observation(raw2)
    compare=w.compare_observations(first,second,term1,term2,source_sha,transport_sha,custody_sha)
    return w.public_projection(scope_raw,fetch_raw,first,compare)

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
