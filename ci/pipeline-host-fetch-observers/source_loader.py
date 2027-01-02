"""Protected exact source loader. Actual dispatch is deliberately unbound."""
import os,sys,stat,hashlib,json,types,re,time,base64
ACTUAL_LOADER_SEAL="52b8d1a7b1f1f9f67db7e885ba3b141c53b2dd97c6ebda234322509b2d8905f3"
MODULES=("materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters")
DATA=("SCOPE.json","FIXED_FETCH_SCOPE.json")
FILES=tuple(x+".py" for x in MODULES)+DATA
CAP=512*1024
class Hold(ValueError):pass
LOADER_PHASE="ARGS"
MODULE_ORDINAL=None
BINDING=None
ROLE_PHASES=("ENTRY","ADMISSION","CONTEXT","RESULT_ROOT","JOURNAL_CREATE","ARCHIVE_PORT","ACQUIRE_SCHEDULE","OWNED_READBACK","TRANSPORT_EMIT","OBSERVE","OBSERVATION_EMIT","CLOSE","RETURNED")
LOADER_PHASES=("ARGS","ADMISSION","CONTEXT","DEADLINE","SOURCE_ROOT_OPEN","SOURCE_ROOT","MANIFEST","GATE","SOURCE_CAPTURE","SOURCE_ROOT_RECHECK","MODULES","CA_CAPTURE","FETCH_SCOPE","ROLE","RECEIPT")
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

def valid_octal_failure(q):
    return (type(q)is dict and set(q)=={"ordinal","member","field","shape"}
            and type(q["ordinal"])is int and 0<=q["ordinal"]<223
            and type(q["member"])is int and 1<=q["member"]<=4096
            and type(q["field"])is str and q["field"] in ("CHECKSUM","MODE","UID","GID","SIZE","MTIME","DEVMAJOR","DEVMINOR")
            and type(q["shape"])is str and q["shape"] in ("ALL_NUL","ALL_PADDING","BINARY_MARKER","UNTERMINATED_DIGITS","OTHER"))

NATIVE_SHAPE_CHECKS=frozenset(('ADDON_ENTRY_MAPPING', 'ADDON_EXEC_INTENT', 'ADDON_DYNAMIC', 'ALIGN', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_ENTRY', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'ELF_SIZE', 'ELF_TYPE', 'ENTRY', 'HEADER', 'IDENT', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEEDED_NAME', 'PAGE_WX', 'PH', 'PHDR', 'PHDR_MAPPING', 'PH_FILE', 'PH_OFFSET', 'PH_SIZE', 'PH_TABLE', 'PH_TYPE', 'ROLE', 'SH_ABSENCE', 'SH_HEADER', 'SH_TABLE', 'SONAME', 'STACK', 'STACK_REQUIRED', 'STRTAB', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_FILE', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NAME', 'VERNEED_NEXT', 'VERNEED_PAIR', 'WX'))
def valid_native_failure(q,check):
    if type(q)is not dict or set(q)!={"ordinal","role","check","elf_type","entry","ident_valid","header_valid","type_entry_valid"}:return False
    if type(q["ordinal"])is not int or (q["ordinal"],q["role"]) not in ((21,"EXECUTABLE"),(32,"ADDON")):return False
    if type(q["check"])is not str or q["check"]!=check or check not in NATIVE_SHAPE_CHECKS:return False
    if any(q[k] is not None and type(q[k])is not bool for k in ("ident_valid","header_valid","type_entry_valid")):return False
    if q["ident_valid"] is not True:
        return check in ("ELF_SIZE","IDENT","HEADER") and all(q[k] is None for k in ("header_valid","type_entry_valid","elf_type","entry"))
    if q["elf_type"] not in ("ET_NONE","ET_REL","ET_EXEC","ET_DYN","ET_CORE","OTHER") or q["entry"] not in ("ZERO","NONZERO") or type(q["header_valid"])is not bool:return False
    expected=(q["role"]=="ADDON" and q["elf_type"]=="ET_DYN") or (q["role"]=="EXECUTABLE" and q["elf_type"] in ("ET_EXEC","ET_DYN") and q["entry"]=="NONZERO")
    if q["type_entry_valid"] is not expected:return False
    if check=="ELF_TYPE":return q["header_valid"] is True and not expected
    if check in ("ELF_SIZE","HEADER","IDENT"):return True
    return q["header_valid"] is True and expected

TEXT_TAIL_SHAPES=("TAIL_SPACES_ONLY","TAIL_SPACES_NUL","TAIL_OTHER_PRINTABLE","TAIL_NONASCII_CONTROL")
TEXT_CHARACTER_SHAPES=("TEXT_NONASCII_AND_CONTROL","TEXT_NONASCII","TEXT_CONTROL")
TEXT_FIELD_SHAPES=TEXT_TAIL_SHAPES+TEXT_CHARACTER_SHAPES+("EMPTY_NUL_PADDED","ASCII_NUL_PADDED","ASCII_UNTERMINATED")
def valid_text_failure(q,check):
    if type(q)is not dict or set(q)!={"ordinal","member","field","shape","field_shapes","legacy_prefix"}:return False
    if type(q["ordinal"])is not int or not 0<=q["ordinal"]<223 or type(q["member"])is not int or not 1<=q["member"]<=4096:return False
    legacy=q["legacy_prefix"]
    if type(legacy)is not dict or set(legacy)!={"boundary_nul","prefix130_ascii_valid","atime_absent","atime_octal","ctime_absent","ctime_octal"} or any(type(v)is not bool for v in legacy.values()):return False
    if (legacy["atime_absent"] and legacy["atime_octal"]) or (legacy["ctime_absent"] and legacy["ctime_octal"]):return False
    f=q["field_shapes"]
    if type(f)is not dict or set(f)!={"UNAME","GNAME","PREFIX","NAME"} or any(type(v)is not str or v not in TEXT_FIELD_SHAPES for v in f.values()):return False
    if type(q["field"])is not str or q["field"] not in f or type(q["shape"])is not str or f[q["field"]]!=q["shape"]:return False
    return (check=="TEXT_PADDING" and q["shape"] in TEXT_TAIL_SHAPES) or (check=="TEXT_FIELD" and q["shape"] in TEXT_CHARACTER_SHAPES)

def valid_prefix_failure(q):
    return (type(q)is dict and set(q)=={"ordinal","member","root_category","member_kind","component_count","root_only"}
            and type(q["ordinal"])is int and 0<=q["ordinal"]<223 and type(q["member"])is int and 1<=q["member"]<=4096
            and type(q["root_category"])is str and q["root_category"] in ("EXACT_SCOPED_PAIR","EXACT_SELECTED_BASENAME","EXACT_SELECTED_UNSCOPED","EXACT_SCOPE_ONLY","CASEFOLD_BASENAME_ONLY","CASEFOLD_SCOPE_ONLY","OTHER")
            and type(q["member_kind"])is str and q["member_kind"] in ("DIRECTORY","REGULAR")
            and type(q["component_count"])is int and 1<=q["component_count"]<=32 and q["root_only"] is (q["component_count"]==1)
            and (q["root_category"]!="EXACT_SCOPED_PAIR" or q["component_count"]>=2))

def valid_json_survey(q):
    # This exact quarantine diagnostic must stop at or before ordinal181.
    # The predecessor complete223 receipt is impossible, even with valid shape.
    return False

def valid_partial_json_masks(q,stopped):
    if type(q)is not str or len(q)%8 or len(q)>181*8 or re.fullmatch(r"[0-9a-f]*",q) is None:return False
    if stopped is not None and len(q)//8!=stopped:return False
    return all(int(q[i:i+4],16)&~0x3fff==0 and int(q[i+4:i+8],16)&~0x3fe0==0 for i in range(0,len(q),8))

def valid_resolve_quarantine(q):
    if type(q)is not dict or set(q)!={"ordinal","tree_sha256","source_tree","matched_files","matched_dirs","matched_sha256","first","refused_member","reason","complete","authority"} or type(q["ordinal"])is not int or q["ordinal"]!=181 or q["tree_sha256"]!="bc41fa7537793a38ebc57c3733125166a9bbd6e64f0a5547c84ecfa063fef2d5" or q["source_tree"]!="aa0d9e573c347ba035a9e6315fcf69747fe33f99" or q["authority"] is not False or type(q["complete"])is not bool:return False
    f,d=q["matched_files"],q["matched_dirs"]
    if type(f)is not int or type(d)is not int or not 0<=f<=19 or not 0<=d<=26 or f+d>45 or not h(q["matched_sha256"]):return False
    reason=q["reason"];first=q["first"];r=q["refused_member"]
    if type(reason)is not str or reason not in ("HARD_GUARD","UNKNOWN_PATH","SOURCE_LINK","KIND","SIZE","EXEC_MODE","BLOB_SHA","COMPLETE_HOLD","NO_EMBEDDED_FOUND"):return False
    if q["complete"] is (reason not in ("COMPLETE_HOLD","NO_EMBEDDED_FOUND")):return False
    if first is None:
        if f+d or r is not None or reason not in ("HARD_GUARD","NO_EMBEDDED_FOUND"):return False
    elif type(first)is not dict or set(first)!={"member","kind","source_member","source_link","test_root"} or type(first["member"])is not int or not 1<=first["member"]<=4096 or type(first["kind"])is not int or first["kind"] not in (1,2) or any(type(first[k])is not bool for k in ("source_member","source_link","test_root")) or first["source_link"] and not first["source_member"]:return False
    if f+d==0 and q["matched_sha256"]!="4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945":return False
    if first is not None:
        if first["source_member"] and not first["test_root"]:return False
        if not first["source_member"] and (f+d or reason!="UNKNOWN_PATH" or r!=first["member"]):return False
        if first["source_link"] and (f+d or reason!="SOURCE_LINK" or r!=first["member"]):return False
    if reason=="COMPLETE_HOLD" and (first is None or f+d==0 or r is not None):return False
    if reason=="NO_EMBEDDED_FOUND" and (first is not None or f+d or r is not None):return False
    if r is not None and (first is None or type(r)is not int or not first["member"]<=r<=4096):return False
    if reason not in ("HARD_GUARD","COMPLETE_HOLD","NO_EMBEDDED_FOUND") and r is None:return False
    return True

def valid_remaining_json(q,check):
    if type(q)is not dict or set(q)!={"historical_run","historical_masks_sha256","historical_masks","manifest_rows","suffix_masks","resolve","active_ordinal","complete","authority"} or type(q["historical_run"])is not int or q["historical_run"]!=53225338236 or q["historical_masks_sha256"]!="aa38060b443d117ba38ae5b6f30e0acf5db1d056a1e6b89d7750c8fd4c6ece17" or q["authority"] is not False or type(q["complete"])is not bool:return False
    if q["historical_masks"]!="".join("00020000" if i in (96,102) else "00000000" for i in range(181)):return False
    mr=q["manifest_rows"];suffix=q["suffix_masks"];r=q["resolve"];active=q["active_ordinal"]
    if type(mr)is not list or len(mr)>2 or type(suffix)is not str or len(suffix)>42*8 or not valid_partial_json_masks(suffix,None):return False
    for i,x in enumerate(mr):
        if type(x)is not dict or set(x)!={"ordinal","mode","sha256","masks"} or type(x["ordinal"])is not int or x["ordinal"]!=(96,102)[i] or type(x["mode"])is not int or not 0<=x["mode"]<=511 or not x["mode"]&0o111 or not h(x["sha256"]) or x["masks"]!="00020000":return False
    if r is not None and not valid_resolve_quarantine(r):return False
    if suffix and (len(mr)!=2 or r is None or r["complete"] is not True or r["reason"]!="COMPLETE_HOLD" or r["matched_files"]!=2 or r["matched_dirs"]!=0 or r["matched_sha256"]!="5bd33cf21e41b9cf929b2a5301fba66d80d210d13ea76670edea90302f2557ba"):return False
    if r is not None and len(mr)!=2:return False
    if active is not None:
        if type(active)is not int or active not in (96,102,*range(181,223)):return False
        if active==96 and (mr or suffix or r is not None):return False
        if active==102 and (len(mr)!=1 or suffix or r is not None):return False
        if active>=181 and (len(mr)!=2 or len(suffix)//8!=active-181):return False
    if q["complete"]:
        return check=="REMAINING_JSON_DIAGNOSTIC_COMPLETE_NO_ACCEPTANCE" and active is None and len(mr)==2 and len(suffix)==42*8 and r is not None and r["complete"] is True
    return check!="REMAINING_JSON_DIAGNOSTIC_COMPLETE_NO_ACCEPTANCE"

def typed_hold(exc):
    ad=sys.modules.get("role_adapters") if LOADER_PHASE=="ROLE" else None
    phase=getattr(ad,"ROLE_PHASE",None)
    rc=getattr(ad,"ROLE_CHECK",None)
    intents=getattr(ad,"ROLE_INTENT_COUNT",None);worker=getattr(ad,"ROLE_WORKER_HOLD",None)
    if type(phase)is not str or phase not in ROLE_PHASES:phase=None
    if type(rc)is not str or rc not in ROLE_CODES|ERROR_KINDS:rc=None
    if type(intents)is not int or not 0<=intents<=223:intents=None
    out={"status":"HOLD_SOURCE_ONLY_NO_RETRY","loader_phase":LOADER_PHASE,"module_ordinal":MODULE_ORDINAL,"binding":BINDING,
            "check":rc if rc is not None else safe_role_check(exc),"role_phase":phase,"owned_intents_observed":intents,"worker_hold":worker,"provider_get_count":None,"authority":False}
    if LOADER_PHASE=="ROLE" and phase=="OBSERVE" and out["check"]=="OCTAL" and type(BINDING)is dict and BINDING.get("role") in ("OBSERVER_1","OBSERVER_2"):
        q=getattr(sys.modules.get("batch_inspection"),"BATCH_OCTAL_HOLD",None)
        if valid_octal_failure(q):out["octal_failure"]=q
    if LOADER_PHASE=="ROLE" and phase=="OBSERVE" and type(BINDING)is dict and BINDING.get("role") in ("OBSERVER_1","OBSERVER_2"):
        q=getattr(sys.modules.get("batch_inspection"),"BATCH_NATIVE_HOLD",None)
        if valid_native_failure(q,out["check"]):out["native_failure"]=q
        q=getattr(sys.modules.get("batch_inspection"),"BATCH_TEXT_HOLD",None)
        if valid_text_failure(q,out["check"]):out["text_failure"]=q
        q=getattr(sys.modules.get("batch_inspection"),"BATCH_PREFIX_HOLD",None)
        if out["check"]=="PACKAGE_PREFIX" and valid_prefix_failure(q):out["prefix_failure"]=q
        if BINDING.get("role")=="OBSERVER_1" and getattr(ad,"JSON_SURVEY_ONLY",False) is True:
            q=getattr(sys.modules.get("batch_inspection"),"BATCH_REMAINING",None)
            if valid_remaining_json(q,out["check"]):out["remaining_json"]=q
    return out

def need(ok,code):
    if not ok:raise Hold(code)
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def strict(raw,cap):
    need(type(raw)is bytes and 0<len(raw)<=cap,"JSON_CAP")
    def pairs(seq):
        out={}
        for k,v in seq:need(k not in out,"JSON_DUP");out[k]=v
        return out
    def reject(_):raise Hold("JSON_NUMBER")
    try:o=json.loads(raw.decode("utf-8","strict"),object_pairs_hook=pairs,parse_constant=reject)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON") from None
    need(type(o)is dict and canonical(o)==raw,"JSON_CANONICAL");return o
def review_path(role,base):
    need(type(role)is str and role in ("ACQUIRE","OBSERVER_1","OBSERVER_2"),"ROLE")
    if role=="ACQUIRE":need(type(base)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-acquire",base),"HOST_REVIEW")
    else:need(base=="/review","OBSERVER_REVIEW")
    return base
def validate_manifest(raw,pin):
    need(h(pin) and sha(raw)==pin,"MANIFEST_PIN");m=strict(raw,32768)
    need(set(m)=={"schema","files"} and m["schema"]=="FIXED_HOST_FETCH_OBSERVER_SOURCE_R001" and type(m["files"])is dict and set(m["files"])==set(FILES),"MANIFEST_SCHEMA")
    for name,r in m["files"].items():
        need(type(r)is list and len(r)==2 and type(r[0])is int and 0<r[0]<=CAP and h(r[1]),"SOURCE_RECORD")
    need(sum(r[0] for r in m["files"].values())<=1024*1024,"SOURCE_BYTES");return m["files"]

def validate_gate(raw,pin,role,manifest_pin,scope_pin,expected_run=None,expected_claim=None):
    need(h(pin) and sha(raw)==pin,"GATE_PIN");g=strict(raw,CAP)
    base={"schema","role","source_manifest_sha256","scope_sha256","run_sha256","claim_sha256","nonce","preflight_binding_sha256","phase_end_ns","archive_key","result_key","authority"}
    more={"ca_sha256","reconcile_end_ns","termination_consent","watchdog_group"} if role=="ACQUIRE" else {"transport","file_keys","prior"}
    need(set(g)==base|more and g["schema"]=="FIXED_HOST_FETCH_ROLE_GATE_R001" and g["role"]==role and g["source_manifest_sha256"]==manifest_pin and g["scope_sha256"]==scope_pin and g["authority"] is False and all(h(g[k]) for k in ("run_sha256","claim_sha256","nonce","preflight_binding_sha256")),"GATE")
    need(type(g["phase_end_ns"])is int and g["phase_end_ns"]>0,"DEADLINE")
    if expected_run is not None or expected_claim is not None:
        need(h(expected_run) and h(expected_claim) and g["run_sha256"]==expected_run and g["claim_sha256"]==expected_claim,"LAUNCHER_RUN_CLAIM")
    for key in ("archive_key","result_key"):need(type(g[key])is list and len(g[key])==2 and all(type(x)is int and x>0 for x in g[key]),"ROOT_KEY")
    need(g["archive_key"][0]!=g["result_key"][0],"ROOT_DEVICE")
    if role=="ACQUIRE":need(h(g["ca_sha256"]) and type(g["reconcile_end_ns"])is int and 0<g["reconcile_end_ns"]-g["phase_end_ns"]<=60*10**9 and g["termination_consent"] is None and type(g["watchdog_group"])is int and g["watchdog_group"]>0,"ACQUIRE_GATE")
    else:need(type(g["transport"])is dict and type(g["file_keys"])is list and len(g["file_keys"])==223 and type(g["prior"])is dict,"OBSERVER_GATE")
    return g

def held_key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def capture(fd,name,cap,guard):
    need(name in FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json"),"SOURCE_NAME")
    guard();before=os.stat(name,dir_fd=fd,follow_symlinks=False)
    need(stat.S_ISREG(before.st_mode) and before.st_uid==before.st_gid==0 and stat.S_IMODE(before.st_mode)==0o444 and before.st_nlink==1 and 0<before.st_size<=cap,"SOURCE_FILE")
    child=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    try:
        seen=os.fstat(child);need(held_key(seen)==held_key(before),"SOURCE_OPEN")
        raw=bytearray();remain=seen.st_size
        while remain:
            guard();b=os.read(child,min(65536,remain));need(0<len(b)<=remain,"SOURCE_SHORT");raw.extend(b);remain-=len(b)
        guard();need(os.read(child,1)==b"" and held_key(os.fstat(child))==held_key(seen)==held_key(os.stat(name,dir_fd=fd,follow_symlinks=False)),"SOURCE_DRIFT")
        out=bytes(raw)
    finally:os.close(child)
    guard();return out

def ca_capture(pin,guard):
    # Existing managed runner CA path only; signed/provider trust remains adopted
    # externally. No SSL_CERT_* overrides and no alternate CA fallback.
    path="/etc/ssl/certs/ca-certificates.crt"
    for q in ("/","/etc","/etc/ssl","/etc/ssl/certs"):
        s=os.stat(q,follow_symlinks=False);need(stat.S_ISDIR(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022,"CA_PARENT")
    guard();s=os.stat(path,follow_symlinks=False);need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=1024*1024,"CA_FILE")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        need(held_key(os.fstat(fd))==held_key(s),"CA_OPEN")
        raw=bytearray();remain=s.st_size
        while remain:
            guard();b=os.read(fd,min(65536,remain));need(0<len(b)<=remain,"CA_SHORT");raw.extend(b);remain-=len(b)
        need(os.read(fd,1)==b"" and held_key(os.fstat(fd))==held_key(s)==held_key(os.stat(path,follow_symlinks=False)),"CA_DRIFT")
    finally:os.close(fd)
    body=bytes(raw);guard();need(sha(body)==pin,"CA_PIN");return body

def load_and_run(role,base,manifest_pin,gate_pin,scope_pin,run_sha,claim_sha,deadline_ns):
    global LOADER_PHASE,MODULE_ORDINAL
    LOADER_PHASE="ADMISSION"
    need(ACTUAL_LOADER_SEAL is not None and ACTUAL_LOADER_SEAL==manifest_pin,"ACTUAL_LOADER_UNBOUND")
    need(h(run_sha) and h(claim_sha),"LAUNCHER_RUN_CLAIM")
    LOADER_PHASE="CONTEXT"
    base=review_path(role,base);need(os.getcwd()==base and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"LOADER_CONTEXT")
    LOADER_PHASE="DEADLINE"
    need(type(deadline_ns)is int and time.monotonic_ns()<deadline_ns,"DEADLINE");last=time.monotonic_ns()
    def guard():
        nonlocal last
        now=time.monotonic_ns();need(last<=now<deadline_ns,"LOADER_DEADLINE");last=now
    LOADER_PHASE="SOURCE_ROOT_OPEN"
    fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        LOADER_PHASE="SOURCE_ROOT"
        s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o755 and held_key(s)==held_key(os.stat(base,follow_symlinks=False)),"SOURCE_ROOT")
        need(set(os.listdir(fd))==set(FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json","source_loader.py")),"SOURCE_INVENTORY")
        LOADER_PHASE="MANIFEST"
        m=validate_manifest(capture(fd,"SOURCE_MANIFEST.json",32768,guard),manifest_pin)
        LOADER_PHASE="GATE"
        g=validate_gate(capture(fd,"ROLE_GATE.json",CAP,guard),gate_pin,role,manifest_pin,scope_pin,run_sha,claim_sha)
        need(g["phase_end_ns"]==deadline_ns,"DEADLINE_BIND")
        LOADER_PHASE="SOURCE_CAPTURE"
        data={}
        for name,(size,pin) in m.items():
            b=capture(fd,name,size,guard);need(len(b)==size and sha(b)==pin,"SOURCE_PIN");data[name]=b
        LOADER_PHASE="SOURCE_ROOT_RECHECK"
        need(held_key(os.fstat(fd))==held_key(s)==held_key(os.stat(base,follow_symlinks=False)) and set(os.listdir(fd))==set(FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json","source_loader.py")),"SOURCE_ROOT_DRIFT")
    finally:os.close(fd)
    # Load ONLY immutable verified captured source, not arbitrary import path.
    # Module literal actual seals remain None in this source candidate; future
    # approved successor must pin exact changed bytes, never monkeypatch.
    LOADER_PHASE="MODULES"
    for ordinal,name in enumerate(MODULES):
        MODULE_ORDINAL=ordinal
        guard();need(name not in sys.modules,"MODULE_PRELOADED")
        module=types.ModuleType(name);module.__file__=base+"/"+name+".py";module.__package__=""
        sys.modules[name]=module;exec(compile(data[name+".py"],module.__file__,"exec"),module.__dict__)
    MODULE_ORDINAL=None;guard();ad=sys.modules["role_adapters"]
    if role=="ACQUIRE":
        LOADER_PHASE="CA_CAPTURE"
        ca=ca_capture(g["ca_sha256"],guard)
        LOADER_PHASE="FETCH_SCOPE"
        scope=sys.modules["package_admission"].strict_json(data["FIXED_FETCH_SCOPE.json"],65536)
        LOADER_PHASE="ROLE"
        out=ad.acquisition_role(scope,ca,g["ca_sha256"],tuple(g["archive_key"]),tuple(g["result_key"]),g["run_sha256"],g["claim_sha256"],deadline_ns,g["reconcile_end_ns"],g["termination_consent"],g["nonce"],base,g["watchdog_group"])
    else:
        tr=g["transport"];tr["rows"]=tuple(tuple(x) for x in tr["rows"])
        LOADER_PHASE="ROLE"
        out=ad.observation_role(int(role[-1]),data["SCOPE.json"],data["FIXED_FETCH_SCOPE.json"],tr,tuple(g["archive_key"]),tuple(tuple(x) for x in g["file_keys"]),tuple(g["result_key"]),g["prior"],deadline_ns)
    guard();return out

def main():
    global LOADER_PHASE,BINDING
    LOADER_PHASE="ARGS";BINDING=None
    need(ACTUAL_LOADER_SEAL is not None and len(sys.argv)==9,"ACTUAL_LOADER_UNBOUND")
    role,base,manifest,gate,scope,run_sha,claim_sha,deadline=sys.argv[1:]
    need(deadline.isascii() and deadline.isdecimal(),"DEADLINE")
    need(role in ("ACQUIRE","OBSERVER_1","OBSERVER_2") and all(h(x) for x in (manifest,gate,scope,run_sha,claim_sha)),"LAUNCHER_RUN_CLAIM")
    BINDING={"role":role,"manifest":manifest,"gate":gate,"scope":scope,"run_sha":run_sha,"claim_sha":claim_sha}
    out=load_and_run(role,base,manifest,gate,scope,run_sha,claim_sha,int(deadline))
    LOADER_PHASE="RECEIPT"
    # Only finite small private-file pin receipt, never raw output.
    need(type(out)is dict and set(out)=={"name","body_bytes","body_sha256","size","sha256","device","inode","authority"} and out["authority"] is False and h(out["body_sha256"]) and h(out["sha256"]),"ROLE_RECEIPT")
    expected={"ACQUIRE":"acquire.transport","OBSERVER_1":"observer-1.json","OBSERVER_2":"observer-2.json"}[role]
    need(out["name"]==expected and all(type(out[k])is int and out[k]>0 for k in ("body_bytes","size","device","inode")),"ROLE_RECEIPT")
    body=canonical(out)+b"\n";need(len(body)<=1024,"ROLE_RECEIPT");sys.stdout.buffer.write(body)
if __name__=="__main__":
    try:main()
    except BaseException as exc:sys.stdout.buffer.write(canonical(typed_hold(exc))+b"\n");raise SystemExit(2)
