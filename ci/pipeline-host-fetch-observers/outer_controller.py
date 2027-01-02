"""Outer trusted managed lifecycle. Host fetch only; observers network-none.
No actual source/owner/runner gate bound here."""
import os,subprocess,selectors,select,time,hashlib,json,re,math
import observer_oci as oci
import managed_closure as pc
import podman_operator_npm as operator
import source_loader as sl
import host_readback as hr
import stage_bundle as stage
import private_result_lane as result
import inspection_workflow as w
import package_admission as pkg
import archive_inspection as obs
import watchdog_anchor as wa
import batch_inspection as batch
ACTUAL_OUTER_SEAL="6098a294dc88aae96366f0363084622e16bf8b434b7440ef45e8f31b83f5f949"
ACTUAL_HOST_EGRESS_POLICY="d20791922d8527d6b5e9a3300c0396dd57493eab44ba3c050c801292115f2b98"
ACTUAL_ROOT_PORT_SEAL="e6d41fb67ec8d03a4401035153f485ad6a580f3e50f7e9167f47f5009a8e7696"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
IMAGE=oci.IMAGE
HOST_EGRESS="TRUSTED_FIXED_APP_HTTPS_ONLY_KERNEL_EGRESS_UNRESTRICTED"
class Hold(ValueError):pass
DIAG_PHASES=("OUTER_GATE","PREPARE","ENGINE_PREFLIGHT","POLICY_PINS","TOOL_CA_WATCHDOG_OBSERVE","TOOL_CA_WATCHDOG_VALIDATE","TOOL_ROUTE_MATCH","QUOTA_CREATE","QUOTA_VALIDATE","SET_PRIV_NEUTRAL","PREFLIGHT_VALIDATE","IMAGE_PULL","IMAGE_VERIFY","POST_IMAGE_VALIDATE","ACQUIRE_GATE","ACQUIRE_STAGE","ACQUIRE_LAUNCH","ACQUIRE_READBACK","OBSERVER_GATE","OBSERVER_STAGE","OBSERVER_LAUNCH","OBSERVER_READBACK","FINAL_COMPARE","FINAL_VALIDATE","MATERIAL_GATE","MATERIAL_STAGE","MATERIAL_LAUNCH","MATERIAL_READBACK","MATERIAL_COMPLETE","RESOLUTION_IMAGE","RESOLUTION_STAGE","RESOLUTION_LAUNCH","RESOLUTION_PROJECT","RESOLUTION_COMPLETE")
ROOT_ACTIONS=("CREATE_QUOTA","VALIDATE_QUOTA","OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG","STAGE","RECHECK_STAGE","READ_ACQUIRE","READ_OBSERVER","FINAL_COMPARE","MATERIAL_STAGE","MATERIAL_RECHECK_STAGE","MATERIAL_READ_WRITER","RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT")
ROOT_PHASES=("ENTRY","INPUT","CONTEXT","CLOCK","MODULES","ACTION","TOOL_FACTS","CA_FACTS","WATCHDOG_FACTS","QUOTA","STAGE","READBACK","RESULT")
DIAG={"phase":"OUTER_GATE","image":"NOT_ADMITTED_BY_CONTROLLER","archives":"NOT_ADMITTED_BY_CONTROLLER","root_action":None,"root_state":"NOT_ADMITTED","root_phase":None,"root_check":None,"root_module_ordinal":None,"accepted_archive_records":None,"provider_get_count":None,"image_route":None,"image_verify":"NOT_ATTEMPTED","host_client":None,"host_role_hold":None,"observer":None,"observer_prior":None,"engine_step":None,"engine_tool":None}
ENGINE_STEPS=('ISOLATED_ENGINE_ROOT', 'ISOLATED_STORAGE_SETUP', 'PODMAN_INFO_CGROUP', 'PODMAN_INFO_COMMAND', 'PODMAN_INFO_CONMON', 'PODMAN_INFO_JSON_PARSE', 'PODMAN_INFO_LOCAL_ROOTFUL', 'PODMAN_INFO_OCI_RUNTIME', 'PODMAN_INFO_SECCOMP', 'PODMAN_INFO_STORE', 'PODMAN_INFO_VERSION_OS', 'PREFLIGHT_COMPLETE', 'RUNNER_IDENTITY', 'SECCOMP_UPSTREAM_PROFILE_STAGE', 'TOOL_BINARY_PIN', 'TOOL_PACKAGE_OWNER', 'TOOL_PACKAGE_VERIFY', 'TOOL_PACKAGE_VERSION')
ENGINE_TOOLS=("podman","crun","conmon","catatonit","sudo","seccomp_profile")
def engine_snapshot(state):
    q=state.get("podman_preflight_step",{})
    DIAG["engine_step"]=q.get("step") if q.get("step") in ENGINE_STEPS else None
    DIAG["engine_tool"]=q.get("tool") if q.get("tool") in ENGINE_TOOLS else None
def image_route_snapshot(diag):
    # Only finite known stock route diagnostics; never raw error text, paths,
    # timings, tool output or arbitrary keys.
    valid_stage=("RECHECK","ADMISSION_RECHECK","COMMAND","RETURNED")
    fixed_roles=("podman","crun","conmon","catatonit","sudo","seccomp_profile")
    recheck=diag.get("recheck",{})
    pin_results=("ATTEMPTED","PASS","HASH_OR_SIZE_MISMATCH","PIN_OS_ERROR","PIN_REFUSED","PIN_UNCLASSIFIED")
    def pick(v,values):return v if type(v)is str and v in values else None
    command=diag.get("command",{})
    allowed_result=("NOT_RETURNED","DEADLINE_BEFORE_COMMAND","TEMPFILE_SETUP","SUBPROCESS_ATTEMPTED","RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED")
    def count(k,limit):
        v=command.get(k);return v if type(v)is int and 0<=v<=limit else None
    rc=command.get("returncode")
    cats=command.get("stderr_categories")
    from podman_start_diag_v007 import PATTERNS
    valid_cats=tuple(x[0] for x in PATTERNS)+("UNKNOWN","OVER_CAP","EMPTY","UNCLASSIFIED_NONEMPTY")
    DIAG["image_route"]={"stage":pick(diag.get("stage"),valid_stage),"admission":pick(diag.get("admission"),("ATTEMPTED","PASS","REFUSED","UNCLASSIFIED")),
       "recheck":{k:pick(recheck.get(k,{}).get("result"),pin_results) for k in fixed_roles},
       "command":{"result":pick(command.get("result"),allowed_result),"returncode":rc if type(rc)is int and -(2**31)<=rc<2**31 else None,
        "stdout_bytes":count("stdout_bytes",2**63-1),"stderr_bytes":count("stderr_bytes",2**63-1),"output_cap_ok":command.get("output_cap_ok") if type(command.get("output_cap_ok"))is bool else None,
        "stderr_categories":cats if type(cats)is list and len(cats)<=len(valid_cats) and all(type(x)is str and x in valid_cats for x in cats) else None}}
def mark(phase):
    need(phase in DIAG_PHASES,"DIAG_PHASE");DIAG["phase"]=phase
def intent(kind):
    need(kind in ("image","archives") and DIAG[kind]=="NOT_ADMITTED_BY_CONTROLLER","DIAG_INTENT")
    DIAG[kind]="INTENT_RECORDED_EFFECT_UNKNOWN"
    print(json.dumps({"status":"ADMISSION_INTENT","kind":kind,"effect":"UNKNOWN","authority":False},sort_keys=True,separators=(",",":")),flush=True)
def returned(kind):
    need(DIAG[kind]=="INTENT_RECORDED_EFFECT_UNKNOWN","DIAG_RETURN");DIAG[kind]="RETURNED_VERIFIED"

DIAG_CODES=frozenset(('ACQUIRE_COUNT', 'ACQUIRE_GATE', 'ACQUIRE_INPUT', 'ACQUIRE_RECEIPT', 'ACQUISITION_ROLE_HOLD_NO_RETRY', 'ACQUISITION_ROLE_UNBOUND', 'ACTION', 'ACTUAL_ABI_ADMISSION_UNBOUND', 'ACTUAL_ADMISSION_UNBOUND', 'ACTUAL_BATCH_UNBOUND', 'ACTUAL_FETCH_PORT_UNBOUND', 'ACTUAL_HOST_READBACK_UNBOUND', 'ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND', 'ACTUAL_INDEPENDENT_REVIEW_UNBOUND', 'ACTUAL_INSPECTION_UNBOUND', 'ACTUAL_LOADER_UNBOUND', 'ACTUAL_MATERIALIZATION_ADMISSION_UNBOUND', 'ACTUAL_OBSERVER_UNBOUND', 'ACTUAL_OWNER_HOST_EGRESS_STORAGE_LOADER_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_STORAGE_TRANSPORT_OBSERVER_ADAPTERS_UNBOUND', 'ACTUAL_PORT_UNBOUND', 'ACTUAL_READER_UNBOUND', 'ACTUAL_RESULT_UNBOUND', 'ACTUAL_STAGE_UNBOUND', 'ACTUAL_WORKER_UNBOUND', 'ADDON_DYNAMIC', 'ADMISSION_BEGIN', 'ADMISSION_SCOPE', 'AGGREGATE', 'AGGREGATE_BIND', 'AGGREGATE_EXHAUSTED', 'ALIGN', 'ANCHOR', 'ANCHOR_BIND', 'ANCHOR_DRIFT', 'ARCHIVE_CAP', 'ARCHIVE_COUNT', 'ARCHIVE_DRIFT', 'ARCHIVE_FD', 'ARCHIVE_IDENTITY', 'ARCHIVE_IDENTITY_DRIFT', 'ARCHIVE_INVENTORY', 'ARCHIVE_NAME', 'ARCHIVE_PIN', 'ARCHIVE_QUOTA', 'ARCHIVE_READBACK', 'ARCHIVE_REPLAY_DRIFT', 'ARCHIVE_ROOT', 'ARCHIVE_SCOPE', 'ARCHIVE_SRI', 'ARCHIVE_TYPE', 'B64', 'B64_CAP', 'BATCH_BIND', 'BATCH_COUNT', 'BATCH_ID', 'BIN', 'BIN_TARGET', 'BIN_TYPE', 'BODY_CAP', 'BODY_PIN', 'BOOTSTRAP_BIND', 'BOOTSTRAP_POLICY', 'BOOTSTRAP_POLICY_UNBOUND', 'BOOTSTRAP_ROOT', 'BOOTSTRAP_UNBOUND', 'BUDGET', 'BUNDLE_DECLARATION', 'BUNDLE_OR_WORKSPACE', 'CALL', 'CAPS', 'CASE_COLLISION', 'CA_CONTEXT', 'CA_DRIFT', 'CA_EMPTY', 'CA_FACTS', 'CA_FILE', 'CA_OPEN', 'CA_PARENT', 'CA_PIN', 'CA_POLICY', 'CA_SHORT', 'CHECKSUM', 'CHUNK_COUNT', 'CHUNK_HEADER', 'CHUNK_TERMINAL', 'CHUNK_TRAILER', 'CLASS_UNKNOWN', 'CLIENT_EXIT', 'CLIENT_OUTPUT_CAP', 'CLIENT_PIDFD', 'CLOCK', 'CLOCK_OR_DEADLINE', 'CLOCK_SAMPLE', 'CLOSED', 'CLOSURE', 'CLOSURE_COUNTS', 'COMMIT', 'COMPARE_PIN', 'COMPRESSED_CAP', 'CONNECTION', 'CONTENT_ENCODING', 'CONTENT_TYPE', 'CONTEXT', 'COORDINATES', 'COUNT', 'CREATE_FILE', 'CREATE_ID_HOLD', 'CREATE_NAME', 'CURRENT_TOOL_CA_WATCHDOG_DRIFT', 'CUSTODY_INPUT', 'DEADLINE', 'DEADLINE_BIND', 'DECLARATION_HOLD', 'DECLARATION_KEY', 'DECLARATION_MAP', 'DECLARATION_VALUE', 'DETACHED_GROUP', 'DEVICE', 'DISTINCT_FIXTURE', 'DNS', 'DUPLICATE', 'DUPLICATE_ARCHIVE_DRIFT', 'DUPLICATE_COORDINATE', 'DUPLICATE_PATH', 'DUPLICATE_TARGET', 'DUP_HEADER', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'EGRESS_POLICY', 'ELF_SIZE', 'ELF_TYPE', 'EMBEDDED_NODE_MODULES', 'ENTRY', 'ENTRY_FRAMING', 'ENTRY_TYPE', 'ENV', 'EVENT_BODY', 'EVENT_ENV', 'EXTERNAL_PIN', 'FD_CLOSE', 'FD_INVENTORY', 'FETCH_PIN', 'FILE', 'FILE_ALIAS', 'FILE_CAP', 'FILE_COLLISION', 'FILE_DRIFT', 'FILE_ID', 'FILE_KEYS', 'FILE_PARENT_ALIAS', 'FILE_SHORT', 'FILE_TRAILING', 'FILE_VFS', 'FINAL_BIND', 'FINAL_CAP', 'FINAL_INPUT', 'FINAL_READBACK_UNBOUND', 'FIXED_SCOPE_PIN', 'FIXTURE', 'FIXTURE_ENTRY', 'FIXTURE_EXPECTED', 'FIXTURE_FETCH', 'FIXTURE_FIELDS', 'FIXTURE_LOCATION', 'FIXTURE_MODE', 'FIXTURE_SCOPE', 'FIXTURE_TERMINALS', 'FORK_PID', 'FRAMING', 'FRESH_DISTINCT_INVOCATIONS', 'FRESH_OBSERVATION', 'FRESH_PAIR', 'FRESH_SET', 'FRESH_TIMING', 'FRESH_VALIDATION', 'GATE', 'GATE_PIN', 'GATE_PUBLICATION', 'GIT_BLOB', 'GIT_READ', 'GYPFILE_TYPE', 'GZIP_CAP', 'GZIP_EXPANDED', 'GZIP_FORMAT', 'GZIP_HEADER', 'GZIP_TERMINAL', 'HEADER', 'HEADERS_CAP', 'HEADER_SYNTAX', 'HELD_ARCHIVE_PIN', 'HELD_FILE', 'HELPER_MANIFEST', 'HELPER_PIN', 'HELPER_SOURCE', 'HELPER_UNBOUND', 'HIDDEN_BUNDLE', 'HOLD', 'HOLD_ACTUAL_SOURCE_MOUNT_AUTHORITY_UNBOUND', 'HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND', 'HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND', 'HOLD_NO_RETRY', 'HOST_ARGV', 'HOST_CLOSURE_UNBOUND', 'HOST_CWD_GROUP', 'HOST_EGRESS_UNBOUND', 'HOST_GROUP', 'HOST_NONCE', 'HOST_OBSERVER_READBACK', 'HOST_READBACK', 'HOST_READBACK_UNBOUND', 'HOST_REVIEW', 'HOST_SOURCE', 'HOST_STDERR', 'HOST_TERMINAL', 'HOST_UID', 'HTTP_STATUS', 'IDENT', 'IDENTITY', 'INIT', 'INPUT', 'INSPECT', 'INSPECT_DUP', 'INSPECT_NUMBER', 'INSTALL_FLAG_TYPE', 'INSUFFICIENT_WORKER_WINDOW', 'INTENT', 'INTENTS', 'INTENT_BIND', 'INTENT_CAP', 'INTENT_COUNT', 'INTENT_JOURNAL', 'INTENT_READBACK', 'INTENT_ROW', 'INTENT_UNBOUND', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'INVENTORY', 'INVENTORY_COUNT', 'INVENTORY_SIZE', 'IP_SCOPE', 'JOURNAL', 'JOURNAL_EMPTY', 'JOURNAL_ID', 'JSON', 'JSON_CANONICAL', 'JSON_CAP', 'JSON_COMPLEXITY', 'JSON_DUP', 'JSON_DUPLICATE', 'JSON_INVALID', 'JSON_NUMBER', 'JSON_OBJECT', 'JSON_PARSE', 'JSON_SURROGATE', 'LANE_PIN', 'LAUNCHER_RUN_CLAIM', 'LAYOUT_CAP', 'LAYOUT_CASE_COLLISION', 'LAYOUT_COLLISION', 'LAYOUT_COMPRESSED_CAP', 'LAYOUT_COUNT', 'LAYOUT_DUPLICATE', 'LAYOUT_IDENTITY', 'LAYOUT_MISSING_PARENT', 'LAYOUT_OVERLAP', 'LAYOUT_PACKAGE', 'LAYOUT_PATH', 'LAYOUT_PATH_CAP', 'LAYOUT_RECEIPT_CAP', 'LENGTH', 'LINE_CAP', 'LINE_EOF_OR_CAP', 'LOADER_CONTEXT', 'LOADER_DEADLINE', 'LOADER_DRIFT', 'LOADER_PIN', 'LOADER_SHORT', 'LOADER_STAGE', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'LOCATION', 'LOCATIONS', 'LOCATION_ALIAS', 'LOCATION_IDENTITY', 'MANIFEST_PIN', 'MANIFEST_SCHEMA', 'MEMBER_CAP', 'MEMORY_HEADROOM', 'METADATA', 'MISSING_PARENT', 'MODULE', 'MODULE_PRELOADED', 'MOUNTINFO', 'MOUNT_ALIAS', 'MOUNT_COUNT', 'MOUNT_DESTINATION', 'MOUNT_DEVICE', 'MOUNT_DEVICE_ALIAS', 'MOUNT_DRIFT', 'MOUNT_ID', 'MOUNT_NESTED', 'MOUNT_OPPOSITE', 'MOUNT_OPTIONS', 'MOUNT_POLICY', 'MOUNT_SHAPE', 'NAMED_FILE', 'NATIVE_ELF_X64', 'NATIVE_EXPECTATION', 'NATIVE_EXPECTED', 'NATIVE_IDENTITY', 'NATIVE_PATH', 'NATIVE_REPLAY_PIN', 'NATIVE_SET', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEUTRAL_HOST_RECEIPT', 'NONCE', 'NO_WORKER', 'OBSERVATION', 'OBSERVATION_HOLD', 'OBSERVATION_MISMATCH', 'OBSERVATION_ROLE_HOLD_NO_RETRY', 'OBSERVATION_ROLE_UNBOUND', 'OBSERVATION_SCHEMA', 'OBSERVER_ADAPTER_UNBOUND', 'OBSERVER_CLOSURE', 'OBSERVER_GATE', 'OBSERVER_INPUT', 'OBSERVER_LAUNCH_BIND', 'OBSERVER_NETWORK', 'OBSERVER_NONCE', 'OBSERVER_ORDER', 'OBSERVER_PROOF', 'OBSERVER_READBACK_UNBOUND', 'OBSERVER_RECEIPT', 'OBSERVER_REVIEW', 'OBSERVER_SOURCE_BIND', 'OBSERVER_STDERR', 'OBSERVER_TERMINAL', 'OBSERVER_TIMING', 'OCTAL', 'ORDINAL', 'OUTER_CLIENT_UNBOUND', 'OUTER_CLOCK', 'OUTER_MANIFEST', 'OUTER_MANIFEST_PIN', 'OUTER_SOURCE', 'OUTER_UNBOUND', 'OWNER_HASH', 'OWNER_PIN', 'OWNER_RESERVE', 'OWNER_SCOPE', 'PACKAGE_BIN', 'PACKAGE_BUFFER', 'PACKAGE_JSON', 'PACKAGE_JSON_DUPLICATE', 'PACKAGE_JSON_IDENTITY', 'PACKAGE_JSON_NUMBER', 'PACKAGE_JSON_RECEIPT_BIND', 'PACKAGE_JSON_SIZE', 'PACKAGE_PIN', 'PACKAGE_PREFIX', 'PACKAGE_SCRIPTS', 'PACKAGE_TOTAL', 'PACKAGE_VERIFY', 'PAGE_WX', 'PARENT', 'PARENT_DRIFT', 'PATH', 'PATH_CAP', 'PATH_OVERLAP', 'PATH_TABLE_CAP', 'PEER_META_DECLARATION', 'PHASE_CLOCK', 'PHDR', 'PHDR_MAPPING', 'PHYSICAL_CAP', 'PH_OFFSET', 'PH_SIZE', 'PH_TYPE', 'PID', 'PIPE_CANONICAL', 'PIPE_CAP', 'PIPE_FRAMING', 'PLATFORM_DECLARATION', 'PODMAN_COMMAND_HOLD', 'PODMAN_INFO_JSON_HOLD', 'PODMAN_QUALIFICATION_HOLD', 'POLICY_PIN', 'PORT_PIN', 'POST_INTENT_DEADLINE', 'PREFLIGHT', 'PREFLIGHT_BIND', 'PREFLIGHT_COMPLETE', 'PREFLIGHT_INPUT', 'PREFLIGHT_ORDER', 'PRE_CREATE_WINDOW', 'PRE_FORK_WINDOW', 'PRIOR_DEVICE', 'PRIOR_DRIFT', 'PRIOR_FILES', 'PRIOR_PIN', 'PRIVATE_OBSERVATION_MISMATCH', 'PROC_CAP', 'PROC_POLICY', 'PROC_SHAPE', 'PROC_STAT', 'PROC_STATUS', 'PUBLICATION_BLOB', 'PUBLICATION_CONTRACT', 'PUBLICATION_DIFF', 'PUBLICATION_MANIFEST_SET', 'PUBLICATION_PATHS', 'PUBLICATION_PIN', 'PUBLIC_ARCHIVE', 'PUBLIC_BIND', 'PUBLIC_CAP', 'PUBLIC_COMPARISON', 'PUBLIC_COUNT', 'PUBLIC_COUNTS', 'PUBLIC_ENUM', 'PUBLIC_ORDINAL', 'PUBLIC_PATH', 'PUBLIC_ROW', 'PUBLIC_ROWS', 'PUBLIC_SCHEMA', 'PUBLIC_SCOPE', 'PUBLIC_TERMINALS', 'QUOTA_DISTINCT', 'QUOTA_DRIFT', 'QUOTA_FACTS', 'QUOTA_INPUT', 'QUOTA_KEY', 'QUOTA_PARENT', 'QUOTA_POLICY', 'QUOTA_ROOT', 'R006_BIN_BIND', 'R006_NATIVE_BIND', 'R006_RECEIPT', 'R006_RECORD', 'R006_RELATION_BIND', 'READBACK', 'READBACK_CAP', 'READBACK_COUNT', 'READBACK_KEYS', 'READBACK_ROW', 'READBACK_SHORT', 'READBACK_TRAILING', 'READER_ID', 'READ_CAP', 'RECEIPT_AUTHORITY', 'RECEIPT_BIND', 'RECEIPT_CAP', 'RECEIPT_FILE', 'RECEIPT_FILES', 'RECEIPT_HASH', 'RECEIPT_SCHEMA', 'RECEIPT_TYPE', 'RECONCILE_WINDOW', 'RECORD', 'RECORD_PIN', 'RELATIONS', 'RELATION_DRIFT', 'RELATION_TYPE', 'REPLAY_ADMISSION_MISMATCH', 'REPLAY_COMPLETE', 'REPLAY_FILE_PIN', 'REPLAY_FILE_SET', 'REPLAY_ORDER', 'REPLAY_VIEW', 'RESERVATION', 'RESERVATION_DRIFT', 'RESOLVED', 'RESULT_CANONICAL', 'RESULT_CAP', 'RESULT_COMPLEXITY', 'RESULT_CREATE', 'RESULT_DRIFT', 'RESULT_DUP', 'RESULT_FILE', 'RESULT_FRAME', 'RESULT_FRAME_NAME', 'RESULT_INVENTORY', 'RESULT_JSON', 'RESULT_NAME', 'RESULT_NUMBER', 'RESULT_OBJECT', 'RESULT_PIN', 'RESULT_QUOTA', 'RESULT_READ_DRIFT', 'RESULT_READ_FD', 'RESULT_READ_HASH', 'RESULT_READ_NAME', 'RESULT_READ_PIN', 'RESULT_ROOT', 'RESULT_SET', 'RESULT_SHORT', 'RESULT_SURROGATE', 'RESULT_UID', 'REVIEWED_DIGESTS', 'REVIEWED_RECEIPT_MISMATCH', 'REVIEW_DRIFT', 'ROLE', 'ROLE_CWD', 'ROLE_DEADLINE', 'ROLE_ID', 'ROLE_INCOMPLETE', 'ROLE_INPUT', 'ROLE_ORDER', 'ROLE_RECEIPT', 'ROLE_WIRE', 'ROOT', 'ROOT_ACTION', 'ROOT_BIND', 'ROOT_CONTEXT', 'ROOT_DEVICE', 'ROOT_EXIT', 'ROOT_HELPER_UNBOUND', 'ROOT_ID', 'ROOT_INPUT', 'ROOT_INPUT_CAP', 'ROOT_KEY', 'ROOT_KEYS', 'ROOT_MOUNT', 'ROOT_OUTPUT_CAP', 'ROOT_POLICY', 'ROOT_PORT_UNBOUND', 'ROOT_QUOTA', 'ROOT_TIMING', 'ROOT_WIRE', 'ROUTE_TOOL_DRIFT', 'ROW', 'RUNNER', 'RUNTIME', 'RUNTIME_FLAGS', 'RUN_BIND', 'RUN_IDENTITY', 'SCOPE', 'SCOPE_COUNT', 'SCOPE_DIGEST', 'SCOPE_IDENTITY', 'SCOPE_LOCATION', 'SCOPE_PIN', 'SCOPE_SCHEMA', 'SCRIPTS_TYPE', 'SECCOMP_UPSTREAM_HOLD', 'SET_PRIV_NEUTRAL', 'SHORT_BODY', 'SH_ABSENCE', 'SH_HEADER', 'SOLE_PARENT', 'SOURCE_BYTES', 'SOURCE_DRIFT', 'SOURCE_FILE', 'SOURCE_INVENTORY', 'SOURCE_NAME', 'SOURCE_OPEN', 'SOURCE_PIN', 'SOURCE_RECORD', 'SOURCE_ROOT', 'SOURCE_ROOT_DRIFT', 'SOURCE_SHORT', 'SPAWN_SCOPE', 'SPAWN_WINDOW', 'SRI', 'STACK', 'STACK_REQUIRED', 'STAGE_DIRECTORY', 'STAGE_DRIFT', 'STAGE_FRESH_ROOT', 'STAGE_IDENTITY', 'STAGE_INPUT', 'STAGE_ONCE', 'STAGE_PARENT', 'STAGE_PATH', 'STAGE_PIN', 'STAGE_READBACK', 'STAGE_RECEIPT', 'STAGE_ROOT_DRIFT', 'STAGE_ROOT_MODE', 'STAGE_ROOT_NAME', 'STAGE_UNBOUND', 'START', 'START_ADMISSION_HOLD', 'START_DIAGNOSTIC_HOLD', 'STRTAB', 'SUDO_POLICY', 'SUDO_VERIFICATION_HOLD', 'SUPERBLOCK_POLICY', 'TARGET', 'TARGET_ID', 'TARGET_URL', 'TAR_BLOCK', 'TAR_EMPTY', 'TAR_EOF', 'TERMINAL', 'TERMINAL_BIND', 'TERMINAL_CLOSURE', 'TERMINAL_TIMING', 'TERMINATION_AUTHORITY_UNBOUND', 'TERMINATION_CONSENT', 'TEXT_FIELD', 'TEXT_PADDING', 'TIMEOUT_DRIFT', 'TIMEOUT_EXIT', 'TIMEOUT_ID', 'TIMEOUT_LATE', 'TIMEOUT_START', 'TLS_ALPN', 'TLS_CONTEXT', 'TOOL_COMMAND', 'TOOL_DRIFT', 'TOOL_FACTS', 'TOOL_FILE', 'TOOL_ID', 'TOOL_KNOWN_PIN', 'TOOL_OWNER', 'TOOL_PATH', 'TOOL_POLICY', 'TOOL_SHORT', 'TOOL_TIME', 'TOOL_VERSION', 'TOTAL_CAP', 'TRAILING_BYTES', 'TRANSPORT', 'TRANSPORT_ROW', 'TRANSPORT_ROWS', 'TREE', 'UID', 'UNEXPECTED_HEADER', 'UNEXPECTED_PAYLOAD', 'UNKNOWN_WORKER', 'USTAR_ONLY', 'VALIDATION_TIMING', 'VALIDATOR_DIGEST', 'VALIDATOR_OBSERVATION', 'VALIDATOR_SET', 'VALIDATOR_SOURCE', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NEXT', 'VERNEED_PAIR', 'VFS_DRIFT', 'VFS_FLAGS', 'VFS_QUOTA', 'WAIT', 'WAIT_FD', 'WAIT_ID', 'WAIT_SCOPE', 'WATCHDOG', 'WATCHDOG_ANCHOR', 'WATCHDOG_ARGV', 'WATCHDOG_BIND', 'WATCHDOG_DRIFT', 'WATCHDOG_EXIT', 'WATCHDOG_FACTS', 'WATCHDOG_GROUP', 'WATCHDOG_PARENT', 'WATCHDOG_POLICY', 'WIRE_CAP', 'WIRE_RECV', 'WIRE_REQUEST', 'WORKER_DEADLINE', 'WORKER_GROUP', 'WORKER_ID', 'WORKER_RECEIPT', 'WORKER_TERMINAL', 'WRITER_PIN', 'WRITER_ROW', 'WRITE_BYTES', 'WRITE_SHORT', 'WX'))|frozenset(("ROUTE_ADMISSION_ARGUMENTS","ROUTE_ADMISSION_DEADLINE","ROUTE_ADMISSION_BIND","OBSERVER_CHILD_HOLD_NO_RETRY"))
DIAG_CODES=DIAG_CODES|frozenset(('ACTUAL_NATIVE_STATIC_RECEIPT_UNBOUND', 'NATIVE_STATIC_BIND', 'NATIVE_STATIC_CLOSURE', 'NATIVE_STATIC_CUSTODY', 'NATIVE_STATIC_FILE', 'NATIVE_STATIC_FILES', 'NATIVE_STATIC_FILE_BIND', 'NATIVE_STATIC_HOLD', 'NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD', 'NATIVE_STATIC_LINKAGE_PROJECTION_R001', 'NATIVE_STATIC_MOUNT', 'NATIVE_STATIC_NAPI', 'NATIVE_STATIC_PROVIDER', 'NATIVE_STATIC_PROVIDER_COUNT', 'NATIVE_STATIC_PROVIDER_VERSION', 'NATIVE_STATIC_PUBLIC', 'NATIVE_STATIC_PUBLIC_BIND', 'NATIVE_STATIC_PUBLIC_CLOSURE', 'NATIVE_STATIC_PUBLIC_COUNTS', 'NATIVE_STATIC_PUBLIC_MATCH', 'NATIVE_STATIC_PUBLIC_PROJECTION', 'NATIVE_STATIC_PUBLIC_PROVIDER', 'NATIVE_STATIC_PUBLIC_SYMBOL', 'NATIVE_STATIC_PUBLIC_TREE', 'NATIVE_STATIC_PUBLIC_UNMATCHED_CAP', 'NATIVE_STATIC_PUBLIC_VERSION', 'NATIVE_STATIC_RESULT', 'NATIVE_STATIC_SCHEMA', 'NATIVE_STATIC_SCOPE', 'NATIVE_STATIC_SOURCE', 'NATIVE_STATIC_SYMBOL', 'NATIVE_STATIC_SYMBOL_COUNT', 'NATIVE_STATIC_SYMBOL_COUNTS', 'NATIVE_STATIC_SYMBOL_MATCH', 'NATIVE_STATIC_SYMBOL_VERSION', 'NATIVE_STATIC_VERSION', 'NATIVE_STATIC_WIRE'))
DIAG_CODES=DIAG_CODES|frozenset(('QA_REPORT_ASSERTION_SHAPE', 'QA_REPORT_ASSERTION_STATUS', 'QA_REPORT_COUNTS', 'QA_REPORT_DUPLICATE_KEY', 'QA_REPORT_DURATION', 'QA_REPORT_FILES', 'QA_REPORT_FILE_IDENTITY', 'QA_REPORT_FILE_SHAPE', 'QA_REPORT_FILE_STATUS', 'QA_REPORT_FILE_TIME', 'QA_REPORT_MALFORMED', 'QA_REPORT_NONFINITE', 'QA_REPORT_REPORT_SIZE', 'QA_REPORT_START', 'QA_REPORT_SUCCESS_SNAPSHOT', 'QA_REPORT_TEST_ANCESTRY', 'QA_REPORT_TEST_COUNT', 'QA_REPORT_TEST_IDENTITY', 'QA_REPORT_TOP'))
DIAG_CODES=DIAG_CODES|frozenset(('ACTUAL_USE_SITE_RECEIPT_UNBOUND', 'ACTUAL_USE_SITE_UNBOUND', 'USE_BODY_PIN', 'USE_BYTE_CAP', 'USE_CORE_BIND', 'USE_DECLARATION', 'USE_DECLARATION_DUP', 'USE_DECLARATION_HASH', 'USE_DECLARATION_ID', 'USE_DECLARATION_JSON', 'USE_DECLARATION_LEAF', 'USE_DECLARATION_NULL', 'USE_DECLARATION_PIN', 'USE_FILE_CAP', 'USE_HOLD', 'USE_HOLD_FRAME', 'USE_HOLD_ORDINAL', 'USE_HOLD_STAGE', 'USE_INVENTORY_COUNT', 'USE_INVENTORY_OWNER', 'USE_INVENTORY_ROW', 'USE_LITERAL_CAP', 'USE_MOUNT', 'USE_NATIVE_BIND', 'USE_NATIVE_LEAF', 'USE_OCCURRENCES', 'USE_OUTCOME', 'USE_OUTCOME_CONTEXT', 'USE_OUTCOME_FILE', 'USE_OUTCOME_STATUS', 'USE_OUTCOME_TARGET', 'USE_OUTPUT_BIND', 'USE_OUTPUT_FRAME', 'USE_OUTPUT_SCHEMA', 'USE_OWNER_FILE_COUNT', 'USE_OWNER_SCOPE', 'USE_PATH', 'USE_PUBLIC_BIND', 'USE_PUBLIC_CORE', 'USE_PUBLIC_COUNTS', 'USE_PUBLIC_DECLARATION', 'USE_PUBLIC_NATIVE', 'USE_PUBLIC_PROJECTION', 'USE_PUBLIC_ROW', 'USE_PUBLIC_SCHEMA', 'USE_PUBLIC_SUMMARY', 'USE_PUBLIC_TREE', 'USE_REQUEST_CAP', 'USE_ROW', 'USE_ROW_BIND', 'USE_ROW_COUNT', 'USE_ROW_DUP', 'USE_ROW_ORDER', 'USE_ROW_ORDINAL', 'USE_SCAN_BOUND', 'USE_SCOPE', 'USE_SCOPE_BIND', 'USE_SITE_LITERAL_CANDIDATES_PRIVATE_R001', 'USE_SITE_RESOLUTION_OBSERVED_REVIEW_HOLD', 'USE_SITE_RESOLUTION_PROJECTION_R001', 'USE_SITE_RESOLVE', 'USE_SITE_TEXT', 'USE_SOURCE_PIN', 'USE_SOURCE_SCOPE', 'USE_SUMMARY', 'USE_SUMMARY_BIND', 'USE_SUMMARY_SEEN', 'USE_TEXT_NUL', 'USE_TEXT_UTF8', 'USE_TOTAL_CAP'))
DIAG_CODES=DIAG_CODES|frozenset(('ABSENCE_BIND', 'ABSENCE_COUNT', 'ABSENCE_CUSTODY', 'ABSENCE_ROW', 'ABSENCE_SEARCH', 'ABSENCE_SOURCE', 'ABSENCE_STATUS', 'ACTUAL_CUSTODY_UNBOUND', 'ACTUAL_RESOLUTION_AUTHORITY_UNBOUND', 'BRIDGE_BYTES', 'BRIDGE_CONTEXT', 'BRIDGE_DIR', 'BRIDGE_FILE', 'BRIDGE_IDS', 'BRIDGE_OMITTED', 'BRIDGE_PATHS', 'BRIDGE_PLAN', 'BRIDGE_SEALED', 'BRIDGE_SNAPSHOT', 'BRIDGE_SOURCE_OVERLAP', 'BRIDGE_SOURCE_SET', 'HISTORICAL_COUNTS', 'HISTORICAL_INVENTORY', 'HISTORICAL_PLAN', 'HISTORICAL_UNKNOWN', 'RESOLUTION', 'RESOLUTION_B64', 'RESOLUTION_CHILD_HOLD', 'RESOLUTION_COMPLETE', 'RESOLUTION_CONTROLLER_UNBOUND', 'RESOLUTION_CUSTODY_CAP', 'RESOLUTION_HOST_CONTEXT', 'RESOLUTION_HOST_INPUT', 'RESOLUTION_HOST_UNBOUND', 'RESOLUTION_IMAGE', 'RESOLUTION_LAUNCH', 'RESOLUTION_MATERIAL_BIND', 'RESOLUTION_MATERIAL_CLOSURE', 'RESOLUTION_MATERIAL_ORDER', 'RESOLUTION_MATERIAL_PLAN', 'RESOLUTION_MATERIAL_ROLES', 'RESOLUTION_MATERIAL_STATUS', 'RESOLUTION_MATERIAL_TERMS', 'RESOLUTION_MOUNT', 'RESOLUTION_OPERATOR_UNBOUND', 'RESOLUTION_OWNER_SCOPE', 'RESOLUTION_PARENT', 'RESOLUTION_PARENT_DRIFT', 'RESOLUTION_PROJECT', 'RESOLUTION_PROJECT_BIND', 'RESOLUTION_PUBLIC', 'RESOLUTION_PUBLIC_CATEGORY', 'RESOLUTION_PUBLIC_COUNT', 'RESOLUTION_PUBLIC_COUNTS', 'RESOLUTION_PUBLIC_ENUM', 'RESOLUTION_PUBLIC_PROJECTION', 'RESOLUTION_RECEIPT_DRIFT', 'RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD', 'RESOLUTION_RECHECK', 'RESOLUTION_ROOT_ACTION', 'RESOLUTION_SCRIPT_PIN', 'RESOLUTION_SCRIPT_SEAL', 'RESOLUTION_SOURCE_PIN', 'RESOLUTION_STAGE', 'RESOLUTION_STAGE_DRIFT', 'RESOLUTION_STAGE_FRESH', 'RESOLUTION_STAGE_ID', 'RESOLUTION_STAGE_ONCE', 'RESOLUTION_STAGE_RECEIPT', 'RESOLUTION_STAGE_SET', 'RESOLUTION_STAGE_SHORT', 'RESOLUTION_STAGE_SIZE', 'RESOLUTION_STAGE_WRITE', 'RESOLUTION_STATIC', 'RESOLUTION_STATIC_SEAL', 'RESOLUTION_TERMINAL', 'RESOLUTION_TREE_DRIFT', 'RESOLUTION_TREE_ROOT', 'RESOLUTION_WIRE', 'RESOLUTION_WRITER_BIND', 'RESOLUTION_WRITER_DRIFT', 'WRITER_INTERNAL'))
DIAG_CODES=DIAG_CODES|frozenset(('ABSENCE_BIND', 'ABSENCE_COUNT', 'ABSENCE_CUSTODY', 'ABSENCE_ROW', 'ABSENCE_SEARCH', 'ABSENCE_SOURCE', 'ABSENCE_STATUS', 'ACTUAL_CUSTODY_UNBOUND', 'ACTUAL_RESOLUTION_AUTHORITY_UNBOUND', 'BRIDGE_BYTES', 'BRIDGE_CONTEXT', 'BRIDGE_DIR', 'BRIDGE_FILE', 'BRIDGE_IDS', 'BRIDGE_OMITTED', 'BRIDGE_PATHS', 'BRIDGE_PLAN', 'BRIDGE_SEALED', 'BRIDGE_SNAPSHOT', 'BRIDGE_SOURCE_OVERLAP', 'BRIDGE_SOURCE_SET', 'HISTORICAL_COUNTS', 'HISTORICAL_INVENTORY', 'HISTORICAL_PLAN', 'RESOLUTION', 'RESOLUTION_B64', 'RESOLUTION_CHILD_HOLD', 'RESOLUTION_COMPLETE', 'RESOLUTION_CONTROLLER_UNBOUND', 'RESOLUTION_CUSTODY_CAP', 'RESOLUTION_HOST_CONTEXT', 'RESOLUTION_HOST_INPUT', 'RESOLUTION_HOST_UNBOUND', 'RESOLUTION_IMAGE', 'RESOLUTION_LAUNCH', 'RESOLUTION_MATERIAL_BIND', 'RESOLUTION_MATERIAL_CLOSURE', 'RESOLUTION_MATERIAL_ORDER', 'RESOLUTION_MATERIAL_PLAN', 'RESOLUTION_MATERIAL_ROLES', 'RESOLUTION_MATERIAL_STATUS', 'RESOLUTION_MATERIAL_TERMS', 'RESOLUTION_OPERATOR_UNBOUND', 'RESOLUTION_PARENT', 'RESOLUTION_PARENT_DRIFT', 'RESOLUTION_PROJECT', 'RESOLUTION_PROJECT_BIND', 'RESOLUTION_PUBLIC', 'RESOLUTION_RECEIPT_DRIFT', 'RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD', 'RESOLUTION_RECHECK', 'RESOLUTION_SCRIPT_PIN', 'RESOLUTION_SCRIPT_SEAL', 'RESOLUTION_SOURCE_PIN', 'RESOLUTION_STAGE', 'RESOLUTION_STAGE_DRIFT', 'RESOLUTION_STAGE_FRESH', 'RESOLUTION_STAGE_ID', 'RESOLUTION_STAGE_ONCE', 'RESOLUTION_STAGE_RECEIPT', 'RESOLUTION_STAGE_SET', 'RESOLUTION_STAGE_SHORT', 'RESOLUTION_STAGE_SIZE', 'RESOLUTION_STAGE_WRITE', 'RESOLUTION_STATIC', 'RESOLUTION_STATIC_SEAL', 'RESOLUTION_TERMINAL', 'RESOLUTION_TREE_DRIFT', 'RESOLUTION_TREE_ROOT', 'RESOLUTION_WIRE', 'RESOLUTION_WRITER_BIND', 'RESOLUTION_WRITER_DRIFT'))
DIAG_CODES=DIAG_CODES|frozenset(("INSPECTION_CORRECTION_PIN",))
def error_code(exc):
    # No raw message, traceback, path, arbitrary type, or attacker-defined str.
    if type(exc) in (Hold,RuntimeError,ValueError) or (isinstance(exc,ValueError) and type(exc).__name__=="Hold"):
        if len(exc.args)==1 and type(exc.args[0]) is str and exc.args[0] in DIAG_CODES:return exc.args[0]
    if isinstance(exc,TimeoutError):return "TIMEOUT_EXCEPTION"
    if isinstance(exc,OSError):return "OS_EXCEPTION"
    if isinstance(exc,KeyError):return "KEY_EXCEPTION"
    if isinstance(exc,TypeError):return "TYPE_EXCEPTION"
    if isinstance(exc,ImportError):return "IMPORT_EXCEPTION"
    if isinstance(exc,AssertionError):return "ASSERTION_EXCEPTION"
    return "UNCLASSIFIED_HOLD"

def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def h(s):return type(s)is str and re.fullmatch("[a-f0-9]{64}",s) is not None
def role_receipt(raw,role):
    need(type(raw)is bytes and 0<len(raw)<=1024 and raw.endswith(b"\n") and raw.count(b"\n")==1,"ROLE_WIRE")
    q=sl.strict(raw[:-1],1024)
    expected={"ACQUIRE":"acquire.transport","OBSERVER_1":"observer-1.json","OBSERVER_2":"observer-2.json"}[role]
    need(set(q)=={"name","body_bytes","body_sha256","size","sha256","device","inode","authority"} and q["name"]==expected and q["authority"] is False and all(h(q[k]) for k in ("body_sha256","sha256")) and all(type(q[k])is int and q[k]>0 for k in ("body_bytes","size","device","inode")) and q["body_bytes"]<=result.CAP and q["body_bytes"]<q["size"]<=q["body_bytes"]+128,"ROLE_RECEIPT")
    return q
def receipt_pin(q):return {k:q[k] for k in ("device","inode","size","sha256")}
def host_fetch_argv(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns):
    sl.review_path("ACQUIRE",base)
    need(all(h(x) for x in (manifest,role_gate,scope,run_sha,claim_sha)) and type(phase_end_ns)is int and phase_end_ns>0,"HOST_ARGV")
    return ["/usr/bin/sudo","-n","/usr/bin/env","-i","HOME=/nonexistent","TMPDIR=/nonexistent","PATH=/usr/bin:/bin","LANG=C.UTF-8",
            "/usr/bin/setpriv","--reuid=65532","--regid=65532","--clear-groups","--no-new-privs","--bounding-set=-all","--inh-caps=-all","--ambient-caps=-all",
            "/usr/bin/python3.12","-I","-B","-S",base+"/source_loader.py","ACQUIRE",base,manifest,role_gate,scope,run_sha,claim_sha,str(phase_end_ns)]

class Clock:
    def __init__(self,wall_end_ns,mono_end_ns,anchor):
        need(wa.verify(anchor)==mono_end_ns,"WATCHDOG_ANCHOR")
        self.anchor=anchor;self.group=anchor["group"]
        self.wall_end=wall_end_ns;self.mono_end=mono_end_ns;self.w0=self.last_wall=time.time_ns();self.t0=self.last=time.monotonic_ns()
        need(type(wall_end_ns)is int and type(mono_end_ns)is int and self.w0<wall_end_ns and self.t0<mono_end_ns,"OUTER_CLOCK")
    def guard(self,end_ns,reserve_ns=0):
        wa.require_group(os.getpgrp(),self.group);w0=time.time_ns();t=time.monotonic_ns()
        need(self.last<=t and self.last_wall<=w0 and abs((w0-self.w0)-(t-self.t0))<=2*10**9 and t+reserve_ns<min(end_ns,self.mono_end) and w0+reserve_ns<self.wall_end,"OUTER_CLOCK")
        self.last=t;self.last_wall=w0;return t

def host_hold_wire(raw,binding):
    if type(raw)is not bytes or not 0<len(raw)<=2048 or not raw.endswith(b"\n") or raw.count(b"\n")!=1:return None
    try:q=sl.strict(raw[:-1],2048)
    except ValueError:return None
    if set(q)!={"status","loader_phase","module_ordinal","binding","check","role_phase","owned_intents_observed","worker_hold","provider_get_count","authority"} or q["status"]!="HOLD_SOURCE_ONLY_NO_RETRY" or q["authority"] is not False or q["provider_get_count"] is not None:return None
    if type(q["loader_phase"])is not str or q["loader_phase"] not in sl.LOADER_PHASES or type(q["check"])is not str or q["check"] not in sl.ROLE_CODES|sl.ERROR_KINDS:return None
    if q["loader_phase"]=="ARGS":
        if q["binding"] not in (None,binding):return None
    elif q["binding"]!=binding:return None
    if q["module_ordinal"] is not None and (q["loader_phase"]!="MODULES" or type(q["module_ordinal"])is not int or not 0<=q["module_ordinal"]<len(sl.MODULES)):return None
    if q["role_phase"] is not None and (q["loader_phase"]!="ROLE" or type(q["role_phase"])is not str or q["role_phase"] not in sl.ROLE_PHASES):return None
    if q["owned_intents_observed"] is not None and (q["loader_phase"]!="ROLE" or q["role_phase"] not in ("ACQUIRE_SCHEDULE","OWNED_READBACK","TRANSPORT_EMIT","CLOSE","RETURNED") or type(q["owned_intents_observed"])is not int or not 0<=q["owned_intents_observed"]<=223):return None
    worker=q["worker_hold"]
    if worker is not None:
        if q["loader_phase"]!="ROLE" or q["role_phase"]!="ACQUIRE_SCHEDULE" or type(worker)is not dict or set(worker)!={"ordinal","returncode","phase","check","direct_pidfd_exited","eof","reaped"} or type(worker["ordinal"])is not int or not 0<=worker["ordinal"]<223 or type(worker["returncode"])is not int or worker["returncode"]!=2 or any(worker[k] is not True for k in ("direct_pidfd_exited","eof","reaped")):return None
        if worker["phase"] is not None and (type(worker["phase"])is not str or worker["phase"] not in ("ENTRY","GROUP","FD_CLOSURE","FETCH","PIPE")):return None
        if worker["check"] is not None and (type(worker["check"])is not str or worker["check"] not in sl.ROLE_CODES|sl.ERROR_KINDS):return None
        if (worker["phase"] is None)!=(worker["check"] is None):return None
    # Identity validated but omit hashes to keep public projection compact.
    return {k:q[k] for k in ("loader_phase","module_ordinal","check","role_phase","owned_intents_observed","worker_hold","provider_get_count")}
def observer_hold_wire(raw,binding):
    # Exact role/run/gate identity even for an ARGS-phase refusal. No
    # acquisition-only intent/worker evidence or arbitrary exception strings.
    if type(raw)is not bytes or not 0<len(raw)<=2048 or not raw.endswith(b"\n") or raw.count(b"\n")!=1:return None
    try:original=sl.strict(raw[:-1],2048)
    except ValueError:return None
    octal=None;native=None;text=None;prefix=None
    if "octal_failure" in original:
        octal=original.pop("octal_failure")
        if original.get("check")!="OCTAL" or original.get("loader_phase")!="ROLE" or original.get("role_phase")!="OBSERVE" or not sl.valid_octal_failure(octal):return None
    if "native_failure" in original:
        native=original.pop("native_failure")
        if octal is not None or original.get("loader_phase")!="ROLE" or original.get("role_phase")!="OBSERVE" or not sl.valid_native_failure(native,original.get("check")):return None
    if "text_failure" in original:
        text=original.pop("text_failure")
        if octal is not None or native is not None or original.get("loader_phase")!="ROLE" or original.get("role_phase")!="OBSERVE" or not sl.valid_text_failure(text,original.get("check")):return None
    if "prefix_failure" in original:
        prefix=original.pop("prefix_failure")
        if octal is not None or native is not None or text is not None or original.get("check")!="PACKAGE_PREFIX" or original.get("loader_phase")!="ROLE" or original.get("role_phase")!="OBSERVE" or not sl.valid_prefix_failure(prefix):return None
    q=host_hold_wire(sl.canonical(original)+b"\n",binding)
    if q is None:return None
    if original["binding"]!=binding:return None
    if octal is not None:q["octal_failure"]=octal
    if native is not None:q["native_failure"]=native
    if text is not None:q["text_failure"]=text
    if prefix is not None:q["prefix_failure"]=prefix
    if q["owned_intents_observed"] is not None or q["worker_hold"] is not None:return None
    if q["role_phase"] not in (None,"ENTRY","ADMISSION","CONTEXT","RESULT_ROOT","OBSERVE","OBSERVATION_EMIT","CLOSE","RETURNED"):return None
    return q

def bounded_cli(argv,end_ns,cap,clock,cwd="/",prelaunch=None,host_binding=None,observer_record=None):
    """Fixed caller-only Popen; stdout/stderr bounded and never echoed.
    Actual process group/kill/reap authority for failure remains external.
    Exact direct client closure on success; timeout unknown burns scope."""
    need(ACTUAL_OUTER_SEAL is not None,"OUTER_CLIENT_UNBOUND")
    clock.guard(end_ns,2*10**9)
    if prelaunch is not None:prelaunch();clock.guard(end_ns,2*10**9)
    if host_binding is not None:DIAG["host_role_hold"]=None
    if host_binding is not None:DIAG["host_client"]={"returncode":None,"stdout_bytes":None,"stderr_bytes":None,"stdout_eof":False,"stderr_eof":False,"direct_reaped":False,"direct_pidfd_exited":False,"direct_group_verified":False,"historical_descendants":"UNKNOWN"}
    if observer_record is not None:observer_record["state"]="INTENT_EFFECT_UNKNOWN"
    p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd=cwd,
                       env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},start_new_session=False)
    out=[bytearray(),bytearray()];eof=[False,False];pidfd=None
    try:
        wa.require_group(os.getpgid(p.pid),clock.group);pidfd=os.pidfd_open(p.pid,0)
        if host_binding is not None:DIAG["host_client"]["direct_group_verified"]=True
        if observer_record is not None:observer_record["direct_group_verified"]=True
        with selectors.DefaultSelector() as s:
            for i,f in enumerate((p.stdout,p.stderr)):os.set_blocking(f.fileno(),False);s.register(f,selectors.EVENT_READ,i)
            while s.get_map():
                now=clock.guard(end_ns)
                for k,_ in s.select(min(0.1,(end_ns-now)/10**9)):
                    i=k.data;b=os.read(k.fileobj.fileno(),min(4096,cap+1-len(out[i])))
                    if b:out[i].extend(b);need(len(out[i])<=cap,"CLIENT_OUTPUT_CAP")
                    else:eof[i]=True;s.unregister(k.fileobj)
            now=clock.guard(end_ns)
            rc=p.wait(timeout=(end_ns-now)/10**9)
            if host_binding is not None:DIAG["host_client"].update(returncode=rc if type(rc)is int and -(2**31)<=rc<2**31 else None,stdout_bytes=len(out[0]),stderr_bytes=len(out[1]),stdout_eof=eof[0],stderr_eof=eof[1],direct_reaped=True)
            if observer_record is not None:
                from podman_start_diag_v007 import classify
                observer_record.update(returncode=rc if type(rc)is int and -(2**31)<=rc<2**31 else None,stdout_bytes=len(out[0]),stderr_bytes=len(out[1]),stdout_eof=eof[0],stderr_eof=eof[1],direct_reaped=True,stderr_categories=classify(bytes(out[1])))
            clock.guard(end_ns)
            poll=select.poll();poll.register(pidfd,select.POLLIN);events=poll.poll(0)
            pidfd_exited=len(events)==1 and events[0][0]==pidfd and bool(events[0][1]&select.POLLIN) and not events[0][1]&(select.POLLERR|select.POLLNVAL)
            if host_binding is not None:
                DIAG["host_client"]["direct_pidfd_exited"]=bool(pidfd_exited)
                if rc==2 and all(eof) and pidfd_exited and not out[1]:
                    DIAG["host_role_hold"]=host_hold_wire(bytes(out[0]),host_binding)
            if observer_record is not None:observer_record["direct_pidfd_exited"]=bool(pidfd_exited)
            need(rc==0 and all(eof),"CLIENT_EXIT")
            need(pidfd_exited,"CLIENT_PIDFD")
            if observer_record is not None:observer_record["state"]="RETURNED_VERIFIED"
            return bytes(out[0]),{"exit":0,"stdout_eof":True,"stderr_eof":True,"direct_reaped":True,"direct_pidfd_exited":True,"direct_group_verified":True,"historical_descendants":"UNKNOWN","stdout_bytes":len(out[0]),"stderr_bytes":len(out[1])}
    finally:
        p.stdout.close();p.stderr.close()
        if pidfd is not None:os.close(pidfd)
        # No signal, cleanup or retry from this function. Actual outer
        # watchdog owns separate bounded containment/unknown closure handling.

def host_fetch(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns,clock,tool_receipt_sha,egress_policy_sha,egress_adoption_sha,prelaunch):
    need(ACTUAL_OUTER_SEAL is not None and ACTUAL_HOST_EGRESS_POLICY is not None and ACTUAL_HOST_EGRESS_POLICY==egress_policy_sha and h(egress_adoption_sha) and h(tool_receipt_sha),"HOST_EGRESS_UNBOUND")
    def admit():
        prelaunch();clock.guard(phase_end_ns,2*10**9);intent("archives")
    binding={"role":"ACQUIRE","manifest":manifest,"gate":role_gate,"scope":scope,"run_sha":run_sha,"claim_sha":claim_sha}
    raw,terminal=bounded_cli(host_fetch_argv(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns),phase_end_ns,4096,clock,base,admit,host_binding=binding)
    q=role_receipt(raw,"ACQUIRE");need(terminal["stderr_bytes"]==0,"HOST_STDERR")
    # Direct setpriv/sudo wrapper exact exit/EOF + trusted acquisition port
    # receipt; historical process tree is not proven; external adoption needed.
    return q,{**terminal,"scope_sha256":scope,"role_gate_sha256":role_gate,"source_manifest_sha256":manifest,"run_sha256":run_sha,"claim_sha256":claim_sha,"tool_receipt_sha256":tool_receipt_sha,"egress_policy_sha256":egress_policy_sha,"egress_adoption_sha256":egress_adoption_sha}

OBSERVER_STEPS=("ADMISSION","ARGV","CREATE","CREATE_ID","INSPECT_BEFORE","CHECK_BEFORE","INIT","INIT_ACK","INSPECT_AFTER_INIT","SPEC_READ","OCI_POLICY","BIND","LIVE","START","START_ACK","WAIT","WAIT_EXIT","INSPECT_TERMINAL","TERMINAL","CLOSURE","LOGS","RECEIPT","RETURNED")
BEFORE_CHECKS=("IDENTITY_IMAGE","RUNTIME_RESTART","NETWORK_ROOT_NAMESPACE","USER_CAPABILITIES_SECURITY","CGROUPS","RESOURCE_LIMITS","DEVICES_PORTS_RESTART","NOT_RUNNING_PID0")
OCI_PREDICATES=("ROOT_PATH","ROOT_READONLY","UID_GID","ADDITIONAL_GIDS","NO_NEW_PRIVILEGES","CAPABILITIES","ARGV","ENV_KEYS","CGROUP_PATH","CGROUP_SUBGROUP","NAMESPACE_SET","NAMESPACE_PRIVATE","NETWORK_NAMESPACE","SECCOMP_FULL_POLICY","PIDS_LIMIT","MEMORY_LIMIT","CPU_LIMIT","MOUNT_LIST","MOUNT_USER_SET","NO_LEAF_BINDS","DEVICE_SET")
OCI_ROLES=("SOURCE","WHEELS","REVIEW","INIT","HOSTNAME","RESOLV","CONTAINERENV","PASSWD","GROUP","PROC","DEV","DEVPTS","SHM","MQUEUE","SYS","CGROUP","TMP","ARCHIVE","RESULT","OTHER","MALFORMED")
def observer_mark(step):
    need(step in OBSERVER_STEPS,"OBSERVER_DIAG_STEP");DIAG["observer"]["step"]=step
def observer_spec_snapshot(d):
    sets={"entry":("ENTERED",),"bundle_resolution":("ATTEMPTED","RESOLVED"),"path":("EXPECTED","MISSING","OTHER"),"bundle":("RUNROOT","GRAPHROOT"),"read":("ATTEMPTED","RETURNED"),"parse":("ATTEMPTED","JSON_REFUSED","DUPLICATE_KEY","OBJECT","OTHER")}
    q={k:d[k] if type(d.get(k))is str and d[k] in v else None for k,v in sets.items()}
    read=d.get("read_command",{});result=read.get("result")
    q["read_command"]={"result":result if result in ("NOT_RETURNED","DEADLINE_BEFORE_COMMAND","TEMPFILE_SETUP","SUBPROCESS_ATTEMPTED","RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED") else None,
      **{k:read[k] if type(read.get(k))is int and 0<=read[k]<=2**63-1 else None for k in ("stdout_bytes","stderr_bytes")}}
    q["sha256"]=d["sha256"] if h(d.get("sha256")) else None
    return q
def observer_oci_snapshot(d):
    p=d.get("predicates",{});mounts=d.get("mounts",[]);shape=d.get("policy_shape",{});shm=d.get("shm")
    safe_shm=None
    if type(shm)is dict:
        counts=shm.get("counts",{})
        fixed=("bind","rprivate","ro","nosuid","noexec","nodev")
        def count(v):return v if type(v)is int and 0<=v<=9 else None
        safe_shm={**{k:shm[k] if type(shm.get(k))is bool else None for k in ("destination_unique","type_bind","source_exact","mappings_absent","options_bounded","readonly","private","nosuid","noexec","nodev")},
            "option_count":count(shm.get("option_count")),"unknown_count":count(shm.get("unknown_count")),"counts":{k:count(counts.get(k)) for k in fixed},
            "shape":shm["shape"] if shm.get("shape") in ("EXACT_SINGLE","EXACT_GENERATED_PROTECTIVE_DOUBLE","REFUSED") else None}
    return {"shm":safe_shm,"predicates":{k:p[k] for k in OCI_PREDICATES if type(p.get(k))is str and p[k] in ("PASS","REFUSED","MALFORMED")},
      "mounts":[{"role":m["role"],"pass":m["pass"]} for m in mounts if type(m)is dict and m.get("role") in OCI_ROLES and type(m.get("pass"))is bool] if type(mounts)is list and len(mounts)<=64 else [],
      "policy_sha256":d["policy_sha256"] if h(d.get("policy_sha256")) else None,
      "policy_shape":{**{k:shape[k] if type(shape.get(k))is bool else None for k in ("object","default_match","errno_match","architecture_match","groups_exact")},"groups":shape["groups"] if type(shape.get("groups"))is int and 0<=shape["groups"]<=1000 else None}}
def cmd(route,args,end_ns,clock,cap=65536,prelaunch=None):
    obs=DIAG.get("observer");record=None
    if type(obs)is dict:
        step=obs["step"];need(step in ("CREATE","INSPECT_BEFORE","INIT","INSPECT_AFTER_INIT","START","WAIT","INSPECT_TERMINAL","LOGS"),"OBSERVER_DIAG_STEP")
        record={"state":"PRE_RECHECK","returncode":None,"stdout_bytes":None,"stderr_bytes":None,"stdout_eof":False,"stderr_eof":False,"direct_reaped":False,"direct_pidfd_exited":False,"direct_group_verified":False,"stderr_categories":None,"post_recheck_verified":False}
        obs["commands"][step]=record
    clock.guard(end_ns,2*10**9);route.recheck({},end_ns/10**9);clock.guard(end_ns,2*10**9)
    if record is not None:record["state"]="PRE_RECHECK_VERIFIED"
    if args[0] in ("create","init","start"):
        def guarded_prelaunch():
            if prelaunch is not None:prelaunch()
            route.admission_guard(end_ns/10**9,50 if args[0]=="start" else 5)
        launch=guarded_prelaunch
    else:launch=prelaunch
    raw,t=bounded_cli(route.prefix+args,end_ns,cap,clock,prelaunch=launch,observer_record=record)
    route.recheck({},end_ns/10**9);clock.guard(end_ns)
    if record is not None:record["post_recheck_verified"]=True
    return raw,t
def inspect(route,cid,end,clock):
    raw,t=cmd(route,["container","inspect",cid],end,clock)
    def unique(seq):
        q={}
        for k,v in seq:need(k not in q,"INSPECT_DUP");q[k]=v
        return q
    def finite(v):
        n=float(v);need(math.isfinite(n),"INSPECT_NUMBER");return n
    def bad(_):raise Hold("INSPECT_NUMBER")
    x=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=finite)
    need(type(x)is list and len(x)==1 and x[0]["Id"]==cid,"INSPECT");return x[0],t
def observer(route,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns,clock,prelaunch,bootstrap_policy_sha):
    need(role in ("OBSERVER_1","OBSERVER_2"),"OBSERVER_DIAG_STEP")
    previous=DIAG.get("observer")
    if role=="OBSERVER_2" and type(previous)is dict and previous.get("role")=="OBSERVER_1" and previous.get("step")=="RETURNED":DIAG["observer_prior"]=previous
    DIAG["observer"]={"role":role,"step":"ADMISSION","commands":{},"cid_sha256":None,"before":{},"spec":None,"oci":None,"wait_exit":None,"inspect_exit":None,"closure":None,"child_receipt":"NOT_OBSERVED","child_hold":None}
    need(ACTUAL_OUTER_SEAL is not None and pc.ACTUAL_SCOPE==bootstrap_policy_sha and oci.ACTUAL_SEAL==bootstrap_policy_sha and h(bootstrap_policy_sha),"OBSERVER_ADAPTER_UNBOUND")
    start=clock.guard(end_ns,50*10**9)
    observer_mark("ARGV");name,args,tail=oci.role_args(route.profile,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns)
    observer_mark("CREATE");raw,t=cmd(route,args,end_ns,clock,32768,prelaunch)
    observer_mark("CREATE_ID");cid=operator.create_id_receipt(raw,{});DIAG["observer"]["cid_sha256"]=sha(cid.encode())
    observer_mark("INSPECT_BEFORE");x,_=inspect(route,cid,end_ns,clock)
    observer_mark("CHECK_BEFORE");oci.check_before(route,x,cid,name,set(),DIAG["observer"]["before"])
    observer_mark("INIT");raw,_=cmd(route,["init",cid],end_ns,clock,32768,prelaunch)
    observer_mark("INIT_ACK");need(raw.strip()==cid.encode(),"INIT")
    observer_mark("INSPECT_AFTER_INIT");x,_=inspect(route,cid,end_ns,clock)
    observer_mark("SPEC_READ");spec_diag={}
    try:spec=route.spec(x,cid,end_ns/10**9,spec_diag)
    finally:DIAG["observer"]["spec"]=observer_spec_snapshot(spec_diag)
    observer_mark("OCI_POLICY");projection={}
    try:policy=oci.check_spec(route,spec,cid,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns,tail,projection)
    finally:DIAG["observer"]["oci"]=observer_oci_snapshot(projection)
    observer_mark("BIND");bind=pc.binding(cid,x)
    try:
        observer_mark("LIVE");pc.check_live(bind);clock.guard(end_ns,50*10**9)
        observer_mark("START");raw,_=cmd(route,["start",cid],end_ns,clock,32768,prelaunch)
        observer_mark("START_ACK");need(raw.strip()==cid.encode(),"START")
        observer_mark("WAIT");raw,_=cmd(route,["wait",cid],end_ns,clock,4096)
        observer_mark("WAIT_EXIT")
        if re.fullmatch(rb"(?:0|[1-9][0-9]{0,2})\n?",raw) and int(raw)<=255:DIAG["observer"]["wait_exit"]=int(raw)
        need(raw in (b"0\n",b"0",b"2\n",b"2"),"WAIT");wait_exit=int(raw)
        observer_mark("INSPECT_TERMINAL");x,_=inspect(route,cid,end_ns,clock);st=x["State"]
        observer_mark("TERMINAL")
        if type(st.get("ExitCode"))is int and -2**31<=st["ExitCode"]<2**31:DIAG["observer"]["inspect_exit"]=st["ExitCode"]
        need(operator.terminal_state(st)=="EXITED_PID0" and type(st["ExitCode"])is int and st["ExitCode"]==wait_exit and st["OOMKilled"] is False,"TERMINAL")
        observer_mark("CLOSURE");closure=pc.terminal(bind,end_ns/10**9,lambda deadline,reserve:clock.guard(int(deadline*10**9),int(reserve*10**9)))
        DIAG["observer"]["closure"]={k:closure[k] for k in ("init","conmon","both_pidfd_exited","historical_descendant_closure")}
        observer_mark("LOGS");raw,t=cmd(route,["logs",cid],end_ns,clock,4096)
        need(t["stderr_bytes"]==0,"OBSERVER_STDERR")
        observer_mark("RECEIPT")
        if wait_exit==2:
            # Direct logs command returned verified EOF/PIDFD, same CID
            # terminal exit2/PID0 and held managed closure already verified.
            clock.guard(end_ns)
            binding={"role":role,"manifest":manifest,"gate":gate,"scope":scope,"run_sha":run_sha,"claim_sha":claim_sha}
            child=observer_hold_wire(raw,binding)
            DIAG["observer"]["child_hold"]=child
            DIAG["observer"]["child_receipt"]="TYPED_HOLD_VERIFIED" if child is not None else "HOLD_WIRE_UNQUALIFIED"
            raise Hold("OBSERVER_CHILD_HOLD_NO_RETRY")
        q=role_receipt(raw,role);end=clock.guard(end_ns);DIAG["observer"]["child_receipt"]="RETURNED_VERIFIED"
        proof={"role":role,"cid_sha256":sha(cid.encode()),"start_ns":start,"end_ns":end,
               "policy_sha256":policy,"closure":closure,"receipt_sha256":sha(raw),"exit":0,"pid":0,
               "historical_descendants":"UNKNOWN","authority":False,"cli_eof":True,"oci_verified":True,"network_none":True,"readonly_source":True,
               "scope_sha256":scope,"role_gate_sha256":gate,"source_manifest_sha256":manifest,"run_sha256":run_sha,"claim_sha256":claim_sha}
        observer_mark("RETURNED");return q,proof
    finally:pc.close(bind)

def observer_terminal(role,proof,source_sha,transport_sha,custody_sha,batch_sha,root_readback_sha):
    """Shape bridge from exact direct owned OCI route and independent host
    receipt. Authentication/host readback outside this function mandatory."""
    need(type(role)is int and role in (1,2) and proof["role"]==f"OBSERVER_{role}" and proof["exit"]==0 and proof["pid"]==0 and proof["historical_descendants"]=="UNKNOWN" and proof["authority"] is False and all(h(x) for x in (source_sha,transport_sha,custody_sha,batch_sha,root_readback_sha)),"OBSERVER_PROOF")
    need(proof.get("source_manifest_sha256")==source_sha,"OBSERVER_SOURCE_BIND")
    need(type(proof)is dict and set(proof)=={"role","cid_sha256","start_ns","end_ns","policy_sha256","closure","receipt_sha256","exit","pid","historical_descendants","authority","cli_eof","oci_verified","network_none","readonly_source","scope_sha256","role_gate_sha256","source_manifest_sha256","run_sha256","claim_sha256"} and all(proof[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and all(h(proof[k]) for k in ("cid_sha256","policy_sha256","receipt_sha256","scope_sha256","role_gate_sha256","source_manifest_sha256","run_sha256","claim_sha256")),"OBSERVER_PROOF")
    c=proof["closure"];need(type(c)is dict and set(c)=={"init","conmon","both_pidfd_exited","historical_descendant_closure"} and c["both_pidfd_exited"] is True and c["historical_descendant_closure"]=="UNKNOWN" and all(c[k] in ("SCOPE_ABSENT_HISTORICAL_UNKNOWN","SAME_SCOPE_CURRENT_EMPTY") for k in ("init","conmon")),"OBSERVER_CLOSURE")
    need(type(proof["start_ns"]) is int and type(proof["end_ns"]) is int and 0<=proof["start_ns"]<proof["end_ns"] and proof["end_ns"]-proof["start_ns"]<=450*10**9,"OBSERVER_TIMING")
    return {"role":role,"source_sha256":source_sha,"transport_sha256":transport_sha,"custody_sha256":custody_sha,
            "batch_sha256":batch_sha,"terminal_sha256":w.d(proof),"owned_invocation_sha256":proof["cid_sha256"],
            "root_readback_sha256":root_readback_sha,"started_ns":proof["start_ns"],"finished_ns":proof["end_ns"],
            "exit":0,"pid":0,"owned_reaped":True,"eof":True,"network_none":True,"readonly_source":True,"scope_history":"UNKNOWN"}

def outer_gate(raw,pin,now_unix):
    need(h(pin) and sha(raw)==pin,"OWNER_PIN");g=sl.strict(raw,32768)
    keys={"schema","parent","branch","runner","run_attempt","nonce","source_manifest_sha256","loader_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","egress_adoption_sha256","egress_policy_sha256","managed_lifecycle_sha256","quota_proof_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256","watchdog_policy_sha256","tool_policy_sha256","ca_policy_sha256","ca_expected_sha256","quota_contract_sha256","approved_unix","expiry_unix","host_egress","watchdog_residual","material_source_manifest_sha256","material_loader_sha256","material_dispositions","resolution_scope_sha256","native_static_scope_sha256","resolution_mode","authority"}
    need(set(g)==keys and g["schema"]=="HOST_FETCH_TWO_OBSERVERS_OWNER_SCOPE_R003" and g["parent"]==PARENT and g["branch"]=="refs/heads/codex/pipeline-host-fetch-observers-r037-once-20270101" and g["runner"]=="ubuntu24/20261129.29.1" and type(g["run_attempt"])is int and g["run_attempt"]==1 and g["host_egress"]==HOST_EGRESS and g["watchdog_residual"]=="COOPERATIVE_DEADLINES_CROSS_UID_TERMINATION_AND_PROVIDER_DISPOSAL_UNKNOWN" and g["authority"] is False,"OWNER_SCOPE")
    need(all(h(g[k]) for k in ("nonce","source_manifest_sha256","loader_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","egress_adoption_sha256","egress_policy_sha256","managed_lifecycle_sha256","quota_proof_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256","watchdog_policy_sha256","tool_policy_sha256","ca_policy_sha256","ca_expected_sha256","quota_contract_sha256")),"OWNER_HASH")
    import noexec_controller as nc
    need(h(g["material_source_manifest_sha256"]) and h(g["material_loader_sha256"]) and tuple(g["material_dispositions"])==nc.DISPOSITIONS,"MATERIAL_OWNER_SCOPE")
    need(g["resolution_scope_sha256"]=="fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536" and g["resolution_mode"]=="FIXED_DIRECT_FRONTEND_TEN_TESTS" and g["native_static_scope_sha256"]=="8b00245fb6fef45e61733e993a71dd7cb6cb0d547dec6fcc2c3b53bb9e3ca45e","RESOLUTION_OWNER_SCOPE")
    a,e=g["approved_unix"],g["expiry_unix"]
    need(type(a)is int and type(e)is int and type(now_unix)is int and e-a==2700 and a<=now_unix<e and e-now_unix>=2010,"OWNER_RESERVE")
    return g

def role_gate(g,role,archive_key,result_key,phase_end_ns,ca_sha=None,transport=None,keys=None,prior=None):
    base={"schema":"FIXED_HOST_FETCH_ROLE_GATE_R001","role":role,"source_manifest_sha256":g["source_manifest_sha256"],
          "scope_sha256":g["scope_sha256"],"run_sha256":g["run_sha256"],"claim_sha256":g["claim_sha256"],"nonce":g["nonce"],
          "preflight_binding_sha256":g["preflight_binding_sha256"],"phase_end_ns":phase_end_ns,"archive_key":archive_key,"result_key":result_key,"authority":False}
    if role=="ACQUIRE":
        need(h(ca_sha),"CA_PIN");base.update(ca_sha256=ca_sha,reconcile_end_ns=phase_end_ns+60*10**9,termination_consent=None,watchdog_group=g["watchdog_group"])
    else:
        need(role in ("OBSERVER_1","OBSERVER_2") and type(transport)is dict and type(keys)is tuple and type(prior)is dict,"ROLE_INPUT")
        base.update(transport=transport,file_keys=keys,prior=prior)
    raw=sl.canonical(base);sl.validate_gate(raw,sha(raw),role,g["source_manifest_sha256"],g["scope_sha256"],g["run_sha256"],g["claim_sha256"]);return raw

def validate_final_public(raw):
    p=sl.strict(raw,w.PUBLIC_CAP)
    keys={"schema","status","scope_sha256","fetch_sha256","batch_sha256","transport_sha256","terminal_hashes","class_order","hold_order","rows","authority","raw_emitted","independent_review_verified"}
    kinds=sorted(obs.CLASS_DISPOSITIONS)
    holds=["ACCEPT_DEPENDENCIES_REVIEW","BIN_DRIFT","BIN_UNPROJECTED_REVIEW","DECLARATION_DRIFT","EXACT_SOURCE_EXCEPTION_REVIEW","INSTALL_BEHAVIOR_REVIEW","OPTIONAL_OVERRIDE_REVIEW","SCRIPT_DIGEST_DRIFT","SCRIPT_PRESENCE_DRIFT","UNEXPECTED_PAYLOAD","UNPROJECTED_METADATA"]
    need(set(p)==keys and p["schema"]=="PUBLIC_ARCHIVE_INSPECTION_DIGESTS_R001" and p["status"]=="REVIEW_HOLD" and p["scope_sha256"]==pkg.SCOPE_SHA and p["fetch_sha256"]==batch.FETCH_SHA and all(h(p[k]) for k in ("batch_sha256","transport_sha256")) and all(p[k] is False for k in ("authority","raw_emitted","independent_review_verified")) and p["class_order"]==kinds and p["hold_order"]==holds,"PUBLIC_SCHEMA")
    t=p["terminal_hashes"];need(type(t)is list and len(t)==2 and all(h(x) for x in t) and t[0]!=t[1],"PUBLIC_TERMINALS")
    rows=p["rows"];need(type(rows)is list and len(rows)==225,"PUBLIC_ROWS")
    for i,r in enumerate(rows):
        need(type(r)is list and len(r)==5 and type(r[0])is int and r[0]==i and h(r[1]) and h(r[2]) and type(r[3])is list and len(r[3])==len(kinds) and all(type(n)is int and 0<=n<=4096 for n in r[3]) and type(r[4])is int and 0<=r[4]<(1<<len(holds)),"PUBLIC_ROW")
    return p

# Immutable policy references are acyclic. No predicted actual run/PID/mount,
# actual observation receipt hash or watchdog terminal in the owner gate.
PREPARED_BINDINGS=("scope_sha256","claim_sha256","owner_receipt_sha256","outer_manifest_sha256","run_sha256","nonce","egress_adoption_sha256","egress_policy_sha256","quota_proof_sha256","managed_lifecycle_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256")
FRESH_POLICIES={"TOOL":"tool_policy_sha256","CA":"ca_policy_sha256","QUOTA":"quota_contract_sha256","WATCHDOG":"watchdog_policy_sha256"}
def bind_current_run(g,gate_pin,identity,bootstrap):
    """Authenticated provider identity/bootstrap still external; this is exact
    shape and binding, not proof from caller-created strings."""
    need(type(identity)is dict and set(identity)=={"schema","run_id","attempt","ref","commit_sha","tree_sha","parent_sha","source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","scope_sha256","claim_sha256","nonce","event","created","deleted","authority"} and identity["schema"]=="CURRENT_HOST_FETCH_RUN_R001","RUN_IDENTITY")
    need(type(identity["run_id"])is int and identity["run_id"]>0 and type(identity["attempt"])is int and identity["attempt"]==1 and identity["ref"]==g["branch"] and type(identity["commit_sha"])is str and re.fullmatch("[a-f0-9]{40}",identity["commit_sha"]) and type(identity["tree_sha"])is str and re.fullmatch("[a-f0-9]{40}",identity["tree_sha"]) and identity["parent_sha"]==g["parent"] and identity["event"]=="push" and identity["created"] is True and identity["deleted"] is False and identity["authority"] is False,"RUN_BIND")
    need(identity["scope_sha256"]==gate_pin and all(identity[k]==g[k] for k in ("source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","claim_sha256","nonce")),"RUN_BIND")
    run_sha=w.d(identity)
    keys={"schema","bootstrap_policy_sha256","owner_gate_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","run_sha256","claim_sha256","nonce","bootstrap_invocation_sha256","verification_receipt_sha256","publication_readback_sha256","commit_sha","tree_sha","authority"}
    need(type(bootstrap)is dict and set(bootstrap)==keys and bootstrap["schema"]=="EXTERNAL_BOOTSTRAP_BINDING_R001" and bootstrap["owner_gate_sha256"]==gate_pin and bootstrap["run_sha256"]==run_sha and bootstrap["commit_sha"]==identity["commit_sha"] and bootstrap["tree_sha"]==identity["tree_sha"] and bootstrap["authority"] is False,"BOOTSTRAP_BIND")
    need(all(bootstrap[k]==g[k] for k in ("bootstrap_policy_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","nonce")) and all(h(bootstrap[k]) for k in ("bootstrap_invocation_sha256","verification_receipt_sha256","publication_readback_sha256")),"BOOTSTRAP_BIND")
    return run_sha

def fresh_observation(kind,pair,g,clock,now):
    """Fresh current observed bytes + distinct validation of those bytes.
    No pre-run digest prediction; source gates/authentication still unbound."""
    need(kind in FRESH_POLICIES and type(pair)is dict and set(pair)=={"observed","validation"},"FRESH_PAIR")
    raw=pair["observed"];verify=pair["validation"]
    o=sl.strict(raw,32768);v=sl.strict(verify,8192);policy=g[FRESH_POLICIES[kind]]
    common=("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")
    keys={"schema","kind","policy_sha256","observation_invocation_sha256","started_ns","finished_ns","facts","authority"}|set(common)
    need(set(o)==keys and o["schema"]=="CURRENT_PREFLIGHT_OBSERVATION_R003" and o["kind"]==kind and o["policy_sha256"]==policy and all(o[k]==g[k] for k in common) and h(o["observation_invocation_sha256"]) and o["authority"] is False,"FRESH_OBSERVATION")
    need(type(o["started_ns"])is int and type(o["finished_ns"])is int and clock.t0<=o["started_ns"]<o["finished_ns"]<=now,"FRESH_TIMING")
    keys={"schema","kind","policy_sha256","observed_sha256","validator_source_sha256","validator_invocation_sha256","terminal_sha256","started_ns","finished_ns","verdict","authority"}|set(common)
    need(set(v)==keys and v["schema"]=="CURRENT_PREFLIGHT_VALIDATION_R003" and v["kind"]==kind and v["policy_sha256"]==policy and all(v[k]==g[k] for k in common) and v["observed_sha256"]==sha(raw) and v["validator_source_sha256"]==g["receipt_validator_source_sha256"] and h(v["validator_invocation_sha256"]) and v["validator_invocation_sha256"]!=o["observation_invocation_sha256"] and h(v["terminal_sha256"]) and v["verdict"]=="CURRENT_VALIDATED_SHAPE" and v["authority"] is False,"FRESH_VALIDATION")
    need(type(v["started_ns"])is int and type(v["finished_ns"])is int and o["finished_ns"]<=v["started_ns"]<v["finished_ns"]<=now,"VALIDATION_TIMING")
    return o["facts"],sha(raw),sha(verify),o["observation_invocation_sha256"],v["validator_invocation_sha256"]

def validate_prepared(prepared,g,clock,*,image_required=True):
    keys={"route","base","archive_key","result_key","image_exact","current_source_exact","host_app_only_adopted","clock_deadline_ns","clock_wall_end_ns","neutral_host_receipt_sha256","fresh_receipts"}|set(PREPARED_BINDINGS)
    need(type(prepared)is dict and set(prepared)==keys and type(image_required)is bool and prepared["image_exact"] is image_required and all(prepared[k] is True for k in ("current_source_exact","host_app_only_adopted")),"PREFLIGHT")
    need(all(h(prepared[k]) and prepared[k]==g[k] for k in PREPARED_BINDINGS),"PREFLIGHT_BIND")
    need(type(prepared["clock_deadline_ns"])is int and prepared["clock_deadline_ns"]==clock.mono_end and type(prepared["clock_wall_end_ns"])is int and prepared["clock_wall_end_ns"]==clock.wall_end and prepared["clock_wall_end_ns"]==g["expiry_unix"]*10**9 and type(clock.t0)is int and 0<clock.mono_end-clock.t0<=1980*10**9,"WATCHDOG_BIND")
    need(h(prepared["neutral_host_receipt_sha256"]),"NEUTRAL_HOST_RECEIPT")
    now=clock.guard(clock.mono_end)
    pairs=prepared["fresh_receipts"];need(type(pairs)is dict and set(pairs)==set(FRESH_POLICIES),"FRESH_SET")
    current={};digests={};origins=set();validators=set()
    for kind,pair in pairs.items():
        facts,observed,validation,origin,validator=fresh_observation(kind,pair,g,clock,now)
        current[kind]=facts;digests[kind]={"observed_sha256":observed,"validation_sha256":validation}
        origins.add(origin);validators.add(validator)
    need(not origins&validators,"FRESH_DISTINCT_INVOCATIONS")
    t=current["TOOL"]
    need(type(t)is dict and set(t)=={"runner","python_version","toolchain_sha256","installed_verified","setpriv_verified"} and t["runner"]==g["runner"] and t["python_version"]=="3.12.3" and h(t["toolchain_sha256"]) and t["installed_verified"] is True and t["setpriv_verified"] is True,"TOOL_FACTS")
    c=current["CA"]
    need(type(c)is dict and set(c)=={"path","content_sha256","bytes","root_owned","nonwritable","hostname_verification","keylog_disabled"} and c["path"]=="/etc/ssl/certs/ca-certificates.crt" and c["content_sha256"]==g["ca_expected_sha256"] and type(c["bytes"])is int and 0<c["bytes"]<=1024*1024 and all(c[k] is True for k in ("root_owned","nonwritable","hostname_verification","keylog_disabled")),"CA_FACTS")
    q=current["QUOTA"]
    need(type(q)is dict and set(q)=={"archive","result","parent_identity","empty","mount_policy"} and q["empty"] is True and q["mount_policy"]=="RW_PRIVATE_NOSUID_NODEV_NOEXEC","QUOTA_FACTS")
    parent=q["parent_identity"];need(type(parent)is list and len(parent)==5 and all(type(x)is int and x>=0 for x in parent) and parent[0]>0 and parent[1]>0 and parent[2:]==[0,0,0o711],"QUOTA_PARENT")
    roots=[]
    for name,size,inodes in (("archive",335544320,4096),("result",671088640,262144)):
        r=q[name];need(type(r)is dict and set(r)=={"device","inode","uid","gid","mode","mount_id","bytes","inodes"} and all(type(x)is int for x in r.values()) and r["device"]>0 and r["inode"]>0 and r["mount_id"]>0 and r["uid"]==r["gid"]==65532 and r["mode"]==0o700 and r["bytes"]==size and r["inodes"]==inodes,"QUOTA_ROOT")
        need(type(prepared[name+"_key"])is tuple and all(type(x)is int for x in prepared[name+"_key"]) and prepared[name+"_key"]==(r["device"],r["inode"]),"QUOTA_KEY")
        roots.append(r)
    need(roots[0]["device"]!=roots[1]["device"] and roots[0]["mount_id"]!=roots[1]["mount_id"],"QUOTA_DISTINCT")
    wd=current["WATCHDOG"]
    need(type(wd)is dict and set(wd)=={"clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","outer_limit_ns","owned_invocation_sha256","direct_group_membership_verified","runner_timeout_configured","privileged_or_other_uid_absolute_termination","managed_container_external_absolute","coverage","group","anchor_sha256","no_retry"} and all(type(wd[k])is int for k in ("clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","outer_limit_ns")) and (wd["clock_t0_ns"],wd["wall_t0_ns"],wd["mono_end_ns"],wd["wall_end_ns"],wd["outer_limit_ns"])==(clock.t0,clock.w0,clock.mono_end,clock.wall_end,1980*10**9) and h(wd["owned_invocation_sha256"]) and wd["direct_group_membership_verified"] is True and wd["runner_timeout_configured"] is True and wd["privileged_or_other_uid_absolute_termination"] is False and wd["managed_container_external_absolute"] is False and wd["coverage"]=="RUNNER_TIMEOUT_CONFIGURED_CROSS_UID_TERMINATION_UNKNOWN_MANAGED_SCOPE_UNKNOWN" and type(wd["group"])is int and wd["group"]==clock.group and wd["anchor_sha256"]==w.d(clock.anchor) and wd["no_retry"] is True,"WATCHDOG_FACTS")
    # Fresh computed hashes, never caller pre-predicted in owner gate.
    preflight_hash=w.d({"bindings":{k:g[k] for k in PREPARED_BINDINGS},"policies":{k:g[v] for k,v in FRESH_POLICIES.items()},"fresh_receipt_digests":digests,"neutral_host_receipt_sha256":prepared["neutral_host_receipt_sha256"], "ca_expected_sha256":g["ca_expected_sha256"]})
    return {**prepared,"preflight_binding_sha256":preflight_hash,"fresh_receipt_digests":digests,"tool_receipt_sha256":digests["TOOL"]["observed_sha256"],
            "ca_receipt_sha256":digests["CA"]["observed_sha256"],"ca_sha256":c["content_sha256"],
            "quota_receipt_sha256":digests["QUOTA"]["observed_sha256"],"watchdog_receipt_sha256":digests["WATCHDOG"]["observed_sha256"]}
def staged_path(receipt,role,base,g,gate_pin):
    path=base+"/review-"+role.lower()
    stage.validate_stage_receipt(receipt,role,path,g["source_manifest_sha256"],g["loader_sha256"],gate_pin)
    return path
def stage_launch_guard(root_port,receipt,g,clock,end_ns):
    """Independent current retained parent/review identity + exact file check
    after route checks and immediately before each launch. No atomic rename
    protection against malicious runner: trusted runner remains prerequisite."""
    def check():
        clock.guard(end_ns,2*10**9)
        observed=root_port.recheck_stage_exact(receipt,g,clock,end_ns)
        stage.validate_stage_receipt(observed,receipt["role"],receipt["path"],receipt["source_manifest_sha256"],receipt["loader_sha256"],receipt["gate_sha256"])
        need(observed==receipt,"STAGE_DRIFT")
        clock.guard(end_ns,2*10**9)
    return check

def run_fixed_lane(gate_raw,gate_pin,source_bundle,root_port,clock,run_identity=None,bootstrap=None):
    """Exact prospective orchestration. root_port is still unbound privileged
    fixed stage/quota/readback seam; never a generic command or network port.
    Result raw bytes stay on root's private quota lane and final compare there."""
    need(ACTUAL_OUTER_SEAL is not None,"OUTER_UNBOUND")
    mark("OUTER_GATE")
    g=outer_gate(gate_raw,gate_pin,int(time.time()));g["scope_sha256"]=gate_pin
    need(ACTUAL_OUTER_SEAL==g["bootstrap_policy_sha256"],"BOOTSTRAP_POLICY_UNBOUND")
    g["run_sha256"]=bind_current_run(g,gate_pin,run_identity,bootstrap)
    need(ACTUAL_HOST_EGRESS_POLICY==g["egress_policy_sha256"],"HOST_EGRESS_UNBOUND")
    need(ACTUAL_ROOT_PORT_SEAL is not None and ACTUAL_ROOT_PORT_SEAL==g["root_port_source_sha256"],"ROOT_PORT_UNBOUND")
    # One exact CP312 image, empty fixed quotas, protected source and tool/CA
    # facts. No Node image, native leaf, or filesystem/package execution.
    import stock_material_loader as ml
    need(ml.validate_bundle(source_bundle,g["material_source_manifest_sha256"],g["material_loader_sha256"],g["bootstrap_policy_sha256"]) is True,"MATERIAL_SOURCE_PIN")
    import resolution_controller as rc
    need(rc.preflight(g,source_bundle),"RESOLUTION_STATIC")
    mark("PREPARE")
    prepared=root_port.prepare_exact(g,source_bundle,clock)
    mark("POST_IMAGE_VALIDATE")
    prepared=validate_prepared(prepared,g,clock)
    g["preflight_binding_sha256"]=prepared["preflight_binding_sha256"];g["watchdog_group"]=clock.group
    archive,result_key=prepared["archive_key"],prepared["result_key"];route=prepared["route"];base=prepared["base"]
    # Host-only acquisition gate; no internally granted termination consent.
    mark("ACQUIRE_GATE")
    end=min(clock.mono_end-1230*10**9,clock.guard(clock.mono_end,1230*10**9)+422*10**9)
    raw=role_gate(g,"ACQUIRE",archive,result_key,end,ca_sha=prepared["ca_sha256"])
    mark("ACQUIRE_STAGE")
    staged=root_port.stage_exact("ACQUIRE",source_bundle,raw,sha(raw),g,clock)
    path=staged_path(staged,"ACQUIRE",base,g,sha(raw));check=stage_launch_guard(root_port,staged,g,clock,end)
    mark("ACQUIRE_LAUNCH")
    q,host_terminal=host_fetch(path,g["source_manifest_sha256"],sha(raw),gate_pin,g["run_sha256"],g["claim_sha256"],end,clock,prepared["tool_receipt_sha256"],g["egress_policy_sha256"],g["egress_adoption_sha256"],check)
    mark("ACQUIRE_READBACK")
    current=root_port.host_acquire_exact(receipt_pin(q),host_terminal,g,clock)
    need(type(current)is dict and set(current)=={"transport","file_keys","prior","readback_sha256","archive_rows_sha256"} and all(h(current[k]) for k in ("readback_sha256","archive_rows_sha256")),"HOST_READBACK")
    tr=current["transport"];keys=current["file_keys"];prior=current["prior"]
    need(type(tr)is dict and tr["authority"] is False and tr["fixture_only"] is False and type(keys)is tuple and len(keys)==223 and type(prior)is dict and set(prior)=={"acquire.intent","acquire.transport"},"HOST_READBACK")
    returned("archives");DIAG["accepted_archive_records"]=223
    terms=[]
    for number in (1,2):
        mark("OBSERVER_GATE")
        role=f"OBSERVER_{number}"
        reserve=830+(2-number)*200
        end=min(clock.mono_end-reserve*10**9,clock.guard(clock.mono_end,reserve*10**9)+200*10**9)
        raw=role_gate(g,role,archive,result_key,end,transport=tr,keys=keys,prior=prior)
        mark("OBSERVER_STAGE")
        staged=root_port.stage_exact(role,source_bundle,raw,sha(raw),g,clock)
        path=staged_path(staged,role,base,g,sha(raw));check=stage_launch_guard(root_port,staged,g,clock,end)
        mark("OBSERVER_LAUNCH")
        q,proof=observer(route,path,g["nonce"],role,gate_pin,sha(raw),g["source_manifest_sha256"],g["run_sha256"],g["claim_sha256"],end,clock,check,g["bootstrap_policy_sha256"])
        need((proof["scope_sha256"],proof["role_gate_sha256"],proof["source_manifest_sha256"],proof["run_sha256"],proof["claim_sha256"])==(gate_pin,sha(raw),g["source_manifest_sha256"],g["run_sha256"],g["claim_sha256"]),"OBSERVER_LAUNCH_BIND")
        mark("OBSERVER_READBACK")
        read=root_port.host_observer_exact(number,receipt_pin(q),prior,current,proof,g,clock)
        need(type(read)is dict and set(read)=={"prior","batch_sha256","root_readback_sha256"} and all(h(read[k]) for k in ("batch_sha256","root_readback_sha256")),"HOST_OBSERVER_READBACK")
        expect={**prior,f"observer-{number}.json":receipt_pin(q)}
        need(read["prior"]==expect,"PRIOR_DRIFT");prior=expect
        term=observer_terminal(number,proof,g["source_manifest_sha256"],tr["transport_sha256"],tr["custody_sha256"],read["batch_sha256"],read["root_readback_sha256"])
        if terms:need(terms[0]["finished_ns"]<=term["started_ns"] and terms[0]["owned_invocation_sha256"]!=term["owned_invocation_sha256"],"ROLE_ORDER")
        terms.append(term)
    # Final compare executes in trusted host private readback, only sanitized
    # bounded projection returned. No raw private receipt to public channel.
    mark("FINAL_COMPARE")
    final=root_port.host_final_exact(prior,tuple(terms),current,g,clock)
    need(type(final)is bytes and 0<len(final)<=w.PUBLIC_CAP,"FINAL_CAP")
    mark("FINAL_VALIDATE")
    projection=validate_final_public(final)
    need(projection["terminal_hashes"]==[t["terminal_sha256"] for t in terms] and projection["batch_sha256"]==terms[0]["batch_sha256"]==terms[1]["batch_sha256"] and projection["transport_sha256"]==tr["transport_sha256"],"FINAL_BIND")
    clock.guard(clock.mono_end)
    import stock_material_controller as mc
    return mc.run(g,source_bundle,root_port,clock,prepared,current,prior,terms,projection)

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_OWNER_HOST_EGRESS_STORAGE_LOADER_WATCHDOG_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
