"""Bounded fixed privileged helper. Actual source seals deliberately unset."""
import os,sys,stat,hashlib,json,base64,re,types,time,subprocess,ssl,select
ACTUAL_HELPER_POLICY="fe35d010ce08cd7d3dc7e4e367bb0a9d98ef7d5478e74d04b58d4c397dee0938"
ROOT_HELPER_MANIFEST_SHA="4e946e6a574a0ed6983e2a2175cbd805e3afa879df475925c981b95c0e4bf6d5"
MODULES=("watchdog_anchor","materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters","source_loader","stage_bundle","host_readback","quota_host","dirfd_writer","inspection_replay_noexec","noexec_dirfd_role","noexec_controller","sequential_noexec","stock_work_lane","stock_material_role","stock_material_loader","stock_stage_bundle","stock_material_host","resolution_receipt","custody_binding","direct_qa","native_static_receipt","resolution_host")
ACTIONS=("CREATE_QUOTA","VALIDATE_QUOTA","OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG","STAGE","RECHECK_STAGE","READ_ACQUIRE","READ_OBSERVER","FINAL_COMPARE","MATERIAL_STAGE","MATERIAL_RECHECK_STAGE","MATERIAL_READ_WRITER","RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT")
CAP=2*1024*1024
OUT=512*1024
class Hold(ValueError):pass
PHASE="ENTRY"
ACTION=None
MODULE_ORDINAL=None
CONTEXT_SHA=None

DIAG_CODES=frozenset(('ACQUIRE_COUNT', 'ACQUIRE_GATE', 'ACQUIRE_INPUT', 'ACQUIRE_RECEIPT', 'ACQUISITION_ROLE_HOLD_NO_RETRY', 'ACQUISITION_ROLE_UNBOUND', 'ACTION', 'ACTUAL_ABI_ADMISSION_UNBOUND', 'ACTUAL_ADMISSION_UNBOUND', 'ACTUAL_BATCH_UNBOUND', 'ACTUAL_FETCH_PORT_UNBOUND', 'ACTUAL_HOST_READBACK_UNBOUND', 'ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND', 'ACTUAL_INDEPENDENT_REVIEW_UNBOUND', 'ACTUAL_INSPECTION_UNBOUND', 'ACTUAL_LOADER_UNBOUND', 'ACTUAL_MATERIALIZATION_ADMISSION_UNBOUND', 'ACTUAL_OBSERVER_UNBOUND', 'ACTUAL_OWNER_HOST_EGRESS_STORAGE_LOADER_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_STORAGE_TRANSPORT_OBSERVER_ADAPTERS_UNBOUND', 'ACTUAL_PORT_UNBOUND', 'ACTUAL_READER_UNBOUND', 'ACTUAL_RESULT_UNBOUND', 'ACTUAL_STAGE_UNBOUND', 'ACTUAL_WORKER_UNBOUND', 'ADDON_DYNAMIC', 'ADMISSION_BEGIN', 'ADMISSION_SCOPE', 'AGGREGATE', 'AGGREGATE_BIND', 'AGGREGATE_EXHAUSTED', 'ALIGN', 'ANCHOR', 'ANCHOR_BIND', 'ANCHOR_DRIFT', 'ARCHIVE_CAP', 'ARCHIVE_COUNT', 'ARCHIVE_DRIFT', 'ARCHIVE_FD', 'ARCHIVE_IDENTITY', 'ARCHIVE_IDENTITY_DRIFT', 'ARCHIVE_INVENTORY', 'ARCHIVE_NAME', 'ARCHIVE_PIN', 'ARCHIVE_QUOTA', 'ARCHIVE_READBACK', 'ARCHIVE_REPLAY_DRIFT', 'ARCHIVE_ROOT', 'ARCHIVE_SCOPE', 'ARCHIVE_SRI', 'ARCHIVE_TYPE', 'B64', 'B64_CAP', 'BATCH_BIND', 'BATCH_COUNT', 'BATCH_ID', 'BIN', 'BIN_TARGET', 'BIN_TYPE', 'BODY_CAP', 'BODY_PIN', 'BOOTSTRAP_BIND', 'BOOTSTRAP_POLICY', 'BOOTSTRAP_POLICY_UNBOUND', 'BOOTSTRAP_ROOT', 'BOOTSTRAP_UNBOUND', 'BUDGET', 'BUNDLE_DECLARATION', 'BUNDLE_OR_WORKSPACE', 'CALL', 'CAPS', 'CASE_COLLISION', 'CA_CONTEXT', 'CA_DRIFT', 'CA_EMPTY', 'CA_FACTS', 'CA_FILE', 'CA_OPEN', 'CA_PARENT', 'CA_PIN', 'CA_POLICY', 'CA_SHORT', 'CHECKSUM', 'CHUNK_COUNT', 'CHUNK_HEADER', 'CHUNK_TERMINAL', 'CHUNK_TRAILER', 'CLASS_UNKNOWN', 'CLIENT_EXIT', 'CLIENT_OUTPUT_CAP', 'CLIENT_PIDFD', 'CLOCK', 'CLOCK_OR_DEADLINE', 'CLOCK_SAMPLE', 'CLOSED', 'CLOSURE', 'CLOSURE_COUNTS', 'COMMIT', 'COMPARE_PIN', 'COMPRESSED_CAP', 'CONNECTION', 'CONTENT_ENCODING', 'CONTENT_TYPE', 'CONTEXT', 'COORDINATES', 'COUNT', 'CREATE_FILE', 'CREATE_ID_HOLD', 'CREATE_NAME', 'CURRENT_TOOL_CA_WATCHDOG_DRIFT', 'CUSTODY_INPUT', 'DEADLINE', 'DEADLINE_BIND', 'DECLARATION_HOLD', 'DECLARATION_KEY', 'DECLARATION_MAP', 'DECLARATION_VALUE', 'DETACHED_GROUP', 'DEVICE', 'DISTINCT_FIXTURE', 'DNS', 'DUPLICATE', 'DUPLICATE_ARCHIVE_DRIFT', 'DUPLICATE_COORDINATE', 'DUPLICATE_PATH', 'DUPLICATE_TARGET', 'DUP_HEADER', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'EGRESS_POLICY', 'ELF_SIZE', 'ELF_TYPE', 'EMBEDDED_NODE_MODULES', 'ENTRY', 'ENTRY_FRAMING', 'ENTRY_TYPE', 'ENV', 'EVENT_BODY', 'EVENT_ENV', 'EXTERNAL_PIN', 'FD_CLOSE', 'FD_INVENTORY', 'FETCH_PIN', 'FILE', 'FILE_ALIAS', 'FILE_CAP', 'FILE_COLLISION', 'FILE_DRIFT', 'FILE_ID', 'FILE_KEYS', 'FILE_PARENT_ALIAS', 'FILE_SHORT', 'FILE_TRAILING', 'FILE_VFS', 'FINAL_BIND', 'FINAL_CAP', 'FINAL_INPUT', 'FINAL_READBACK_UNBOUND', 'FIXED_SCOPE_PIN', 'FIXTURE', 'FIXTURE_ENTRY', 'FIXTURE_EXPECTED', 'FIXTURE_FETCH', 'FIXTURE_FIELDS', 'FIXTURE_LOCATION', 'FIXTURE_MODE', 'FIXTURE_SCOPE', 'FIXTURE_TERMINALS', 'FORK_PID', 'FRAMING', 'FRESH_DISTINCT_INVOCATIONS', 'FRESH_OBSERVATION', 'FRESH_PAIR', 'FRESH_SET', 'FRESH_TIMING', 'FRESH_VALIDATION', 'GATE', 'GATE_PIN', 'GATE_PUBLICATION', 'GIT_BLOB', 'GIT_READ', 'GYPFILE_TYPE', 'GZIP_CAP', 'GZIP_EXPANDED', 'GZIP_FORMAT', 'GZIP_HEADER', 'GZIP_TERMINAL', 'HEADER', 'HEADERS_CAP', 'HEADER_SYNTAX', 'HELD_ARCHIVE_PIN', 'HELD_FILE', 'HELPER_MANIFEST', 'HELPER_PIN', 'HELPER_SOURCE', 'HELPER_UNBOUND', 'HIDDEN_BUNDLE', 'HOLD', 'HOLD_ACTUAL_SOURCE_MOUNT_AUTHORITY_UNBOUND', 'HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND', 'HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND', 'HOLD_NO_RETRY', 'HOST_ARGV', 'HOST_CLOSURE_UNBOUND', 'HOST_CWD_GROUP', 'HOST_EGRESS_UNBOUND', 'HOST_GROUP', 'HOST_NONCE', 'HOST_OBSERVER_READBACK', 'HOST_READBACK', 'HOST_READBACK_UNBOUND', 'HOST_REVIEW', 'HOST_SOURCE', 'HOST_STDERR', 'HOST_TERMINAL', 'HOST_UID', 'HTTP_STATUS', 'IDENT', 'IDENTITY', 'INIT', 'INPUT', 'INSPECT', 'INSPECT_DUP', 'INSPECT_NUMBER', 'INSTALL_FLAG_TYPE', 'INSUFFICIENT_WORKER_WINDOW', 'INTENT', 'INTENTS', 'INTENT_BIND', 'INTENT_CAP', 'INTENT_COUNT', 'INTENT_JOURNAL', 'INTENT_READBACK', 'INTENT_ROW', 'INTENT_UNBOUND', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'INVENTORY', 'INVENTORY_COUNT', 'INVENTORY_SIZE', 'IP_SCOPE', 'JOURNAL', 'JOURNAL_EMPTY', 'JOURNAL_ID', 'JSON', 'JSON_CANONICAL', 'JSON_CAP', 'JSON_COMPLEXITY', 'JSON_DUP', 'JSON_DUPLICATE', 'JSON_INVALID', 'JSON_NUMBER', 'JSON_OBJECT', 'JSON_PARSE', 'JSON_SURROGATE', 'LANE_PIN', 'LAUNCHER_RUN_CLAIM', 'LAYOUT_CAP', 'LAYOUT_CASE_COLLISION', 'LAYOUT_COLLISION', 'LAYOUT_COMPRESSED_CAP', 'LAYOUT_COUNT', 'LAYOUT_DUPLICATE', 'LAYOUT_IDENTITY', 'LAYOUT_MISSING_PARENT', 'LAYOUT_OVERLAP', 'LAYOUT_PACKAGE', 'LAYOUT_PATH', 'LAYOUT_PATH_CAP', 'LAYOUT_RECEIPT_CAP', 'LENGTH', 'LINE_CAP', 'LINE_EOF_OR_CAP', 'LOADER_CONTEXT', 'LOADER_DEADLINE', 'LOADER_DRIFT', 'LOADER_PIN', 'LOADER_SHORT', 'LOADER_STAGE', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'LOCATION', 'LOCATIONS', 'LOCATION_ALIAS', 'LOCATION_IDENTITY', 'MANIFEST_PIN', 'MANIFEST_SCHEMA', 'MEMBER_CAP', 'MEMORY_HEADROOM', 'METADATA', 'MISSING_PARENT', 'MODULE', 'MODULE_PRELOADED', 'MOUNTINFO', 'MOUNT_ALIAS', 'MOUNT_COUNT', 'MOUNT_DESTINATION', 'MOUNT_DEVICE', 'MOUNT_DEVICE_ALIAS', 'MOUNT_DRIFT', 'MOUNT_ID', 'MOUNT_NESTED', 'MOUNT_OPPOSITE', 'MOUNT_OPTIONS', 'MOUNT_POLICY', 'MOUNT_SHAPE', 'NAMED_FILE', 'NATIVE_ELF_X64', 'NATIVE_EXPECTATION', 'NATIVE_EXPECTED', 'NATIVE_IDENTITY', 'NATIVE_PATH', 'NATIVE_REPLAY_PIN', 'NATIVE_SET', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEUTRAL_HOST_RECEIPT', 'NONCE', 'NO_WORKER', 'OBSERVATION', 'OBSERVATION_HOLD', 'OBSERVATION_MISMATCH', 'OBSERVATION_ROLE_HOLD_NO_RETRY', 'OBSERVATION_ROLE_UNBOUND', 'OBSERVATION_SCHEMA', 'OBSERVER_ADAPTER_UNBOUND', 'OBSERVER_CLOSURE', 'OBSERVER_GATE', 'OBSERVER_INPUT', 'OBSERVER_LAUNCH_BIND', 'OBSERVER_NETWORK', 'OBSERVER_NONCE', 'OBSERVER_ORDER', 'OBSERVER_PROOF', 'OBSERVER_READBACK_UNBOUND', 'OBSERVER_RECEIPT', 'OBSERVER_REVIEW', 'OBSERVER_SOURCE_BIND', 'OBSERVER_STDERR', 'OBSERVER_TERMINAL', 'OBSERVER_TIMING', 'OCTAL', 'ORDINAL', 'OUTER_CLIENT_UNBOUND', 'OUTER_CLOCK', 'OUTER_MANIFEST', 'OUTER_MANIFEST_PIN', 'OUTER_SOURCE', 'OUTER_UNBOUND', 'OWNER_HASH', 'OWNER_PIN', 'OWNER_RESERVE', 'OWNER_SCOPE', 'PACKAGE_BIN', 'PACKAGE_BUFFER', 'PACKAGE_JSON', 'PACKAGE_JSON_DUPLICATE', 'PACKAGE_JSON_IDENTITY', 'PACKAGE_JSON_NUMBER', 'PACKAGE_JSON_RECEIPT_BIND', 'PACKAGE_JSON_SIZE', 'PACKAGE_PIN', 'PACKAGE_PREFIX', 'PACKAGE_SCRIPTS', 'PACKAGE_TOTAL', 'PACKAGE_VERIFY', 'PAGE_WX', 'PARENT', 'PARENT_DRIFT', 'PATH', 'PATH_CAP', 'PATH_OVERLAP', 'PATH_TABLE_CAP', 'PEER_META_DECLARATION', 'PHASE_CLOCK', 'PHDR', 'PHDR_MAPPING', 'PHYSICAL_CAP', 'PH_OFFSET', 'PH_SIZE', 'PH_TYPE', 'PID', 'PIPE_CANONICAL', 'PIPE_CAP', 'PIPE_FRAMING', 'PLATFORM_DECLARATION', 'PODMAN_COMMAND_HOLD', 'PODMAN_INFO_JSON_HOLD', 'PODMAN_QUALIFICATION_HOLD', 'POLICY_PIN', 'PORT_PIN', 'POST_INTENT_DEADLINE', 'PREFLIGHT', 'PREFLIGHT_BIND', 'PREFLIGHT_COMPLETE', 'PREFLIGHT_INPUT', 'PREFLIGHT_ORDER', 'PRE_CREATE_WINDOW', 'PRE_FORK_WINDOW', 'PRIOR_DEVICE', 'PRIOR_DRIFT', 'PRIOR_FILES', 'PRIOR_PIN', 'PRIVATE_OBSERVATION_MISMATCH', 'PROC_CAP', 'PROC_POLICY', 'PROC_SHAPE', 'PROC_STAT', 'PROC_STATUS', 'PUBLICATION_BLOB', 'PUBLICATION_CONTRACT', 'PUBLICATION_DIFF', 'PUBLICATION_MANIFEST_SET', 'PUBLICATION_PATHS', 'PUBLICATION_PIN', 'PUBLIC_ARCHIVE', 'PUBLIC_BIND', 'PUBLIC_CAP', 'PUBLIC_COMPARISON', 'PUBLIC_COUNT', 'PUBLIC_COUNTS', 'PUBLIC_ENUM', 'PUBLIC_ORDINAL', 'PUBLIC_PATH', 'PUBLIC_ROW', 'PUBLIC_ROWS', 'PUBLIC_SCHEMA', 'PUBLIC_SCOPE', 'PUBLIC_TERMINALS', 'QUOTA_DISTINCT', 'QUOTA_DRIFT', 'QUOTA_FACTS', 'QUOTA_INPUT', 'QUOTA_KEY', 'QUOTA_PARENT', 'QUOTA_POLICY', 'QUOTA_ROOT', 'R006_BIN_BIND', 'R006_NATIVE_BIND', 'R006_RECEIPT', 'R006_RECORD', 'R006_RELATION_BIND', 'READBACK', 'READBACK_CAP', 'READBACK_COUNT', 'READBACK_KEYS', 'READBACK_ROW', 'READBACK_SHORT', 'READBACK_TRAILING', 'READER_ID', 'READ_CAP', 'RECEIPT_AUTHORITY', 'RECEIPT_BIND', 'RECEIPT_CAP', 'RECEIPT_FILE', 'RECEIPT_FILES', 'RECEIPT_HASH', 'RECEIPT_SCHEMA', 'RECEIPT_TYPE', 'RECONCILE_WINDOW', 'RECORD', 'RECORD_PIN', 'RELATIONS', 'RELATION_DRIFT', 'RELATION_TYPE', 'REPLAY_ADMISSION_MISMATCH', 'REPLAY_COMPLETE', 'REPLAY_FILE_PIN', 'REPLAY_FILE_SET', 'REPLAY_ORDER', 'REPLAY_VIEW', 'RESERVATION', 'RESERVATION_DRIFT', 'RESOLVED', 'RESULT_CANONICAL', 'RESULT_CAP', 'RESULT_COMPLEXITY', 'RESULT_CREATE', 'RESULT_DRIFT', 'RESULT_DUP', 'RESULT_FILE', 'RESULT_FRAME', 'RESULT_FRAME_NAME', 'RESULT_INVENTORY', 'RESULT_JSON', 'RESULT_NAME', 'RESULT_NUMBER', 'RESULT_OBJECT', 'RESULT_PIN', 'RESULT_QUOTA', 'RESULT_READ_DRIFT', 'RESULT_READ_FD', 'RESULT_READ_HASH', 'RESULT_READ_NAME', 'RESULT_READ_PIN', 'RESULT_ROOT', 'RESULT_SET', 'RESULT_SHORT', 'RESULT_SURROGATE', 'RESULT_UID', 'REVIEWED_DIGESTS', 'REVIEWED_RECEIPT_MISMATCH', 'REVIEW_DRIFT', 'ROLE', 'ROLE_CWD', 'ROLE_DEADLINE', 'ROLE_ID', 'ROLE_INCOMPLETE', 'ROLE_INPUT', 'ROLE_ORDER', 'ROLE_RECEIPT', 'ROLE_WIRE', 'ROOT', 'ROOT_ACTION', 'ROOT_BIND', 'ROOT_CONTEXT', 'ROOT_DEVICE', 'ROOT_EXIT', 'ROOT_HELPER_UNBOUND', 'ROOT_ID', 'ROOT_INPUT', 'ROOT_INPUT_CAP', 'ROOT_KEY', 'ROOT_KEYS', 'ROOT_MOUNT', 'ROOT_OUTPUT_CAP', 'ROOT_POLICY', 'ROOT_PORT_UNBOUND', 'ROOT_QUOTA', 'ROOT_TIMING', 'ROOT_WIRE', 'ROUTE_TOOL_DRIFT', 'ROW', 'RUNNER', 'RUNTIME', 'RUNTIME_FLAGS', 'RUN_BIND', 'RUN_IDENTITY', 'SCOPE', 'SCOPE_COUNT', 'SCOPE_DIGEST', 'SCOPE_IDENTITY', 'SCOPE_LOCATION', 'SCOPE_PIN', 'SCOPE_SCHEMA', 'SCRIPTS_TYPE', 'SECCOMP_UPSTREAM_HOLD', 'SET_PRIV_NEUTRAL', 'SHORT_BODY', 'SH_ABSENCE', 'SH_HEADER', 'SOLE_PARENT', 'SOURCE_BYTES', 'SOURCE_DRIFT', 'SOURCE_FILE', 'SOURCE_INVENTORY', 'SOURCE_NAME', 'SOURCE_OPEN', 'SOURCE_PIN', 'SOURCE_RECORD', 'SOURCE_ROOT', 'SOURCE_ROOT_DRIFT', 'SOURCE_SHORT', 'SPAWN_SCOPE', 'SPAWN_WINDOW', 'SRI', 'STACK', 'STACK_REQUIRED', 'STAGE_DIRECTORY', 'STAGE_DRIFT', 'STAGE_FRESH_ROOT', 'STAGE_IDENTITY', 'STAGE_INPUT', 'STAGE_ONCE', 'STAGE_PARENT', 'STAGE_PATH', 'STAGE_PIN', 'STAGE_READBACK', 'STAGE_RECEIPT', 'STAGE_ROOT_DRIFT', 'STAGE_ROOT_MODE', 'STAGE_ROOT_NAME', 'STAGE_UNBOUND', 'START', 'START_ADMISSION_HOLD', 'START_DIAGNOSTIC_HOLD', 'STRTAB', 'SUDO_POLICY', 'SUDO_VERIFICATION_HOLD', 'SUPERBLOCK_POLICY', 'TARGET', 'TARGET_ID', 'TARGET_URL', 'TAR_BLOCK', 'TAR_EMPTY', 'TAR_EOF', 'TERMINAL', 'TERMINAL_BIND', 'TERMINAL_CLOSURE', 'TERMINAL_TIMING', 'TERMINATION_AUTHORITY_UNBOUND', 'TERMINATION_CONSENT', 'TEXT_FIELD', 'TEXT_PADDING', 'TIMEOUT_DRIFT', 'TIMEOUT_EXIT', 'TIMEOUT_ID', 'TIMEOUT_LATE', 'TIMEOUT_START', 'TLS_ALPN', 'TLS_CONTEXT', 'TOOL_COMMAND', 'TOOL_DRIFT', 'TOOL_FACTS', 'TOOL_FILE', 'TOOL_ID', 'TOOL_KNOWN_PIN', 'TOOL_OWNER', 'TOOL_PATH', 'TOOL_POLICY', 'TOOL_SHORT', 'TOOL_TIME', 'TOOL_VERSION', 'TOTAL_CAP', 'TRAILING_BYTES', 'TRANSPORT', 'TRANSPORT_ROW', 'TRANSPORT_ROWS', 'TREE', 'UID', 'UNEXPECTED_HEADER', 'UNEXPECTED_PAYLOAD', 'UNKNOWN_WORKER', 'USTAR_ONLY', 'VALIDATION_TIMING', 'VALIDATOR_DIGEST', 'VALIDATOR_OBSERVATION', 'VALIDATOR_SET', 'VALIDATOR_SOURCE', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NEXT', 'VERNEED_PAIR', 'VFS_DRIFT', 'VFS_FLAGS', 'VFS_QUOTA', 'WAIT', 'WAIT_FD', 'WAIT_ID', 'WAIT_SCOPE', 'WATCHDOG', 'WATCHDOG_ANCHOR', 'WATCHDOG_ARGV', 'WATCHDOG_BIND', 'WATCHDOG_DRIFT', 'WATCHDOG_EXIT', 'WATCHDOG_FACTS', 'WATCHDOG_GROUP', 'WATCHDOG_PARENT', 'WATCHDOG_POLICY', 'WIRE_CAP', 'WIRE_RECV', 'WIRE_REQUEST', 'WORKER_DEADLINE', 'WORKER_GROUP', 'WORKER_ID', 'WORKER_RECEIPT', 'WORKER_TERMINAL', 'WRITER_PIN', 'WRITER_ROW', 'WRITE_BYTES', 'WRITE_SHORT', 'WX'))|frozenset(("ROUTE_ADMISSION_ARGUMENTS","ROUTE_ADMISSION_DEADLINE","ROUTE_ADMISSION_BIND"))
DIAG_CODES=DIAG_CODES|frozenset(('ACTUAL_NATIVE_STATIC_RECEIPT_UNBOUND', 'NATIVE_STATIC_BIND', 'NATIVE_STATIC_CLOSURE', 'NATIVE_STATIC_CUSTODY', 'NATIVE_STATIC_FILE', 'NATIVE_STATIC_FILES', 'NATIVE_STATIC_FILE_BIND', 'NATIVE_STATIC_HOLD', 'NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD', 'NATIVE_STATIC_LINKAGE_PROJECTION_R001', 'NATIVE_STATIC_MOUNT', 'NATIVE_STATIC_NAPI', 'NATIVE_STATIC_PROVIDER', 'NATIVE_STATIC_PROVIDER_COUNT', 'NATIVE_STATIC_PROVIDER_VERSION', 'NATIVE_STATIC_PUBLIC', 'NATIVE_STATIC_PUBLIC_BIND', 'NATIVE_STATIC_PUBLIC_CLOSURE', 'NATIVE_STATIC_PUBLIC_COUNTS', 'NATIVE_STATIC_PUBLIC_MATCH', 'NATIVE_STATIC_PUBLIC_PROJECTION', 'NATIVE_STATIC_PUBLIC_PROVIDER', 'NATIVE_STATIC_PUBLIC_SYMBOL', 'NATIVE_STATIC_PUBLIC_TREE', 'NATIVE_STATIC_PUBLIC_UNMATCHED_CAP', 'NATIVE_STATIC_PUBLIC_VERSION', 'NATIVE_STATIC_RESULT', 'NATIVE_STATIC_SCHEMA', 'NATIVE_STATIC_SCOPE', 'NATIVE_STATIC_SOURCE', 'NATIVE_STATIC_SYMBOL', 'NATIVE_STATIC_SYMBOL_COUNT', 'NATIVE_STATIC_SYMBOL_COUNTS', 'NATIVE_STATIC_SYMBOL_MATCH', 'NATIVE_STATIC_SYMBOL_VERSION', 'NATIVE_STATIC_VERSION', 'NATIVE_STATIC_WIRE'))
DIAG_CODES=DIAG_CODES|frozenset(('QA_REPORT_ASSERTION_SHAPE', 'QA_REPORT_ASSERTION_STATUS', 'QA_REPORT_COUNTS', 'QA_REPORT_DUPLICATE_KEY', 'QA_REPORT_DURATION', 'QA_REPORT_FILES', 'QA_REPORT_FILE_IDENTITY', 'QA_REPORT_FILE_SHAPE', 'QA_REPORT_FILE_STATUS', 'QA_REPORT_FILE_TIME', 'QA_REPORT_MALFORMED', 'QA_REPORT_NONFINITE', 'QA_REPORT_REPORT_SIZE', 'QA_REPORT_START', 'QA_REPORT_SUCCESS_SNAPSHOT', 'QA_REPORT_TEST_ANCESTRY', 'QA_REPORT_TEST_COUNT', 'QA_REPORT_TEST_IDENTITY', 'QA_REPORT_TOP'))
DIAG_CODES=DIAG_CODES|frozenset(('ACTUAL_USE_SITE_RECEIPT_UNBOUND', 'ACTUAL_USE_SITE_UNBOUND', 'USE_BODY_PIN', 'USE_BYTE_CAP', 'USE_CORE_BIND', 'USE_DECLARATION', 'USE_DECLARATION_DUP', 'USE_DECLARATION_HASH', 'USE_DECLARATION_ID', 'USE_DECLARATION_JSON', 'USE_DECLARATION_LEAF', 'USE_DECLARATION_NULL', 'USE_DECLARATION_PIN', 'USE_FILE_CAP', 'USE_HOLD', 'USE_HOLD_FRAME', 'USE_HOLD_ORDINAL', 'USE_HOLD_STAGE', 'USE_INVENTORY_COUNT', 'USE_INVENTORY_OWNER', 'USE_INVENTORY_ROW', 'USE_LITERAL_CAP', 'USE_MOUNT', 'USE_NATIVE_BIND', 'USE_NATIVE_LEAF', 'USE_OCCURRENCES', 'USE_OUTCOME', 'USE_OUTCOME_CONTEXT', 'USE_OUTCOME_FILE', 'USE_OUTCOME_STATUS', 'USE_OUTCOME_TARGET', 'USE_OUTPUT_BIND', 'USE_OUTPUT_FRAME', 'USE_OUTPUT_SCHEMA', 'USE_OWNER_FILE_COUNT', 'USE_OWNER_SCOPE', 'USE_PATH', 'USE_PUBLIC_BIND', 'USE_PUBLIC_CORE', 'USE_PUBLIC_COUNTS', 'USE_PUBLIC_DECLARATION', 'USE_PUBLIC_NATIVE', 'USE_PUBLIC_PROJECTION', 'USE_PUBLIC_ROW', 'USE_PUBLIC_SCHEMA', 'USE_PUBLIC_SUMMARY', 'USE_PUBLIC_TREE', 'USE_REQUEST_CAP', 'USE_ROW', 'USE_ROW_BIND', 'USE_ROW_COUNT', 'USE_ROW_DUP', 'USE_ROW_ORDER', 'USE_ROW_ORDINAL', 'USE_SCAN_BOUND', 'USE_SCOPE', 'USE_SCOPE_BIND', 'USE_SITE_LITERAL_CANDIDATES_PRIVATE_R001', 'USE_SITE_RESOLUTION_OBSERVED_REVIEW_HOLD', 'USE_SITE_RESOLUTION_PROJECTION_R001', 'USE_SITE_RESOLVE', 'USE_SITE_TEXT', 'USE_SOURCE_PIN', 'USE_SOURCE_SCOPE', 'USE_SUMMARY', 'USE_SUMMARY_BIND', 'USE_SUMMARY_SEEN', 'USE_TEXT_NUL', 'USE_TEXT_UTF8', 'USE_TOTAL_CAP'))
DIAG_CODES=DIAG_CODES|frozenset(('ABSENCE_BIND', 'ABSENCE_COUNT', 'ABSENCE_CUSTODY', 'ABSENCE_ROW', 'ABSENCE_SEARCH', 'ABSENCE_SOURCE', 'ABSENCE_STATUS', 'ACTUAL_CUSTODY_UNBOUND', 'ACTUAL_RESOLUTION_AUTHORITY_UNBOUND', 'BRIDGE_BYTES', 'BRIDGE_CONTEXT', 'BRIDGE_DIR', 'BRIDGE_FILE', 'BRIDGE_IDS', 'BRIDGE_OMITTED', 'BRIDGE_PATHS', 'BRIDGE_PLAN', 'BRIDGE_SEALED', 'BRIDGE_SNAPSHOT', 'BRIDGE_SOURCE_OVERLAP', 'BRIDGE_SOURCE_SET', 'HISTORICAL_COUNTS', 'HISTORICAL_INVENTORY', 'HISTORICAL_PLAN', 'HISTORICAL_UNKNOWN', 'RESOLUTION', 'RESOLUTION_B64', 'RESOLUTION_CHILD_HOLD', 'RESOLUTION_COMPLETE', 'RESOLUTION_CONTROLLER_UNBOUND', 'RESOLUTION_CUSTODY_CAP', 'RESOLUTION_HOST_CONTEXT', 'RESOLUTION_HOST_INPUT', 'RESOLUTION_HOST_UNBOUND', 'RESOLUTION_IMAGE', 'RESOLUTION_LAUNCH', 'RESOLUTION_MATERIAL_BIND', 'RESOLUTION_MATERIAL_CLOSURE', 'RESOLUTION_MATERIAL_ORDER', 'RESOLUTION_MATERIAL_PLAN', 'RESOLUTION_MATERIAL_ROLES', 'RESOLUTION_MATERIAL_STATUS', 'RESOLUTION_MATERIAL_TERMS', 'RESOLUTION_MOUNT', 'RESOLUTION_OPERATOR_UNBOUND', 'RESOLUTION_OWNER_SCOPE', 'RESOLUTION_PARENT', 'RESOLUTION_PARENT_DRIFT', 'RESOLUTION_PROJECT', 'RESOLUTION_PROJECT_BIND', 'RESOLUTION_PUBLIC', 'RESOLUTION_PUBLIC_CATEGORY', 'RESOLUTION_PUBLIC_COUNT', 'RESOLUTION_PUBLIC_COUNTS', 'RESOLUTION_PUBLIC_ENUM', 'RESOLUTION_PUBLIC_PROJECTION', 'RESOLUTION_RECEIPT_DRIFT', 'RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD', 'RESOLUTION_RECHECK', 'RESOLUTION_ROOT_ACTION', 'RESOLUTION_SCRIPT_PIN', 'RESOLUTION_SCRIPT_SEAL', 'RESOLUTION_SOURCE_PIN', 'RESOLUTION_STAGE', 'RESOLUTION_STAGE_DRIFT', 'RESOLUTION_STAGE_FRESH', 'RESOLUTION_STAGE_ID', 'RESOLUTION_STAGE_ONCE', 'RESOLUTION_STAGE_RECEIPT', 'RESOLUTION_STAGE_SET', 'RESOLUTION_STAGE_SHORT', 'RESOLUTION_STAGE_SIZE', 'RESOLUTION_STAGE_WRITE', 'RESOLUTION_STATIC', 'RESOLUTION_STATIC_SEAL', 'RESOLUTION_TERMINAL', 'RESOLUTION_TREE_DRIFT', 'RESOLUTION_TREE_ROOT', 'RESOLUTION_WIRE', 'RESOLUTION_WRITER_BIND', 'RESOLUTION_WRITER_DRIFT', 'WRITER_INTERNAL'))
DIAG_CODES=DIAG_CODES|frozenset(('ABSENCE_BIND', 'ABSENCE_COUNT', 'ABSENCE_CUSTODY', 'ABSENCE_ROW', 'ABSENCE_SEARCH', 'ABSENCE_SOURCE', 'ABSENCE_STATUS', 'ACTUAL_CUSTODY_UNBOUND', 'ACTUAL_RESOLUTION_AUTHORITY_UNBOUND', 'BRIDGE_BYTES', 'BRIDGE_CONTEXT', 'BRIDGE_DIR', 'BRIDGE_FILE', 'BRIDGE_IDS', 'BRIDGE_OMITTED', 'BRIDGE_PATHS', 'BRIDGE_PLAN', 'BRIDGE_SEALED', 'BRIDGE_SNAPSHOT', 'BRIDGE_SOURCE_OVERLAP', 'BRIDGE_SOURCE_SET', 'HISTORICAL_COUNTS', 'HISTORICAL_INVENTORY', 'HISTORICAL_PLAN', 'RESOLUTION', 'RESOLUTION_B64', 'RESOLUTION_CHILD_HOLD', 'RESOLUTION_COMPLETE', 'RESOLUTION_CONTROLLER_UNBOUND', 'RESOLUTION_CUSTODY_CAP', 'RESOLUTION_HOST_CONTEXT', 'RESOLUTION_HOST_INPUT', 'RESOLUTION_HOST_UNBOUND', 'RESOLUTION_IMAGE', 'RESOLUTION_LAUNCH', 'RESOLUTION_MATERIAL_BIND', 'RESOLUTION_MATERIAL_CLOSURE', 'RESOLUTION_MATERIAL_ORDER', 'RESOLUTION_MATERIAL_PLAN', 'RESOLUTION_MATERIAL_ROLES', 'RESOLUTION_MATERIAL_STATUS', 'RESOLUTION_MATERIAL_TERMS', 'RESOLUTION_OPERATOR_UNBOUND', 'RESOLUTION_PARENT', 'RESOLUTION_PARENT_DRIFT', 'RESOLUTION_PROJECT', 'RESOLUTION_PROJECT_BIND', 'RESOLUTION_PUBLIC', 'RESOLUTION_RECEIPT_DRIFT', 'RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD', 'RESOLUTION_RECHECK', 'RESOLUTION_SCRIPT_PIN', 'RESOLUTION_SCRIPT_SEAL', 'RESOLUTION_SOURCE_PIN', 'RESOLUTION_STAGE', 'RESOLUTION_STAGE_DRIFT', 'RESOLUTION_STAGE_FRESH', 'RESOLUTION_STAGE_ID', 'RESOLUTION_STAGE_ONCE', 'RESOLUTION_STAGE_RECEIPT', 'RESOLUTION_STAGE_SET', 'RESOLUTION_STAGE_SHORT', 'RESOLUTION_STAGE_SIZE', 'RESOLUTION_STAGE_WRITE', 'RESOLUTION_STATIC', 'RESOLUTION_STATIC_SEAL', 'RESOLUTION_TERMINAL', 'RESOLUTION_TREE_DRIFT', 'RESOLUTION_TREE_ROOT', 'RESOLUTION_WIRE', 'RESOLUTION_WRITER_BIND', 'RESOLUTION_WRITER_DRIFT'))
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

def typed_hold(exc):
    return {"status":"ROOT_HELPER_HOLD_NO_RETRY","phase":PHASE,"action":ACTION,"module_ordinal":MODULE_ORDINAL,"context_sha256":CONTEXT_SHA,"check":error_code(exc),"authority":False}

def need(ok,code):
    if not ok:raise Hold(code)
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def strict(raw,cap=CAP):
    need(type(raw)is bytes and 0<len(raw)<=cap,"JSON_CAP")
    def pairs(seq):
        d={}
        for k,v in seq:need(k not in d,"JSON_DUP");d[k]=v
        return d
    def bad(_):raise Hold("JSON_NUMBER")
    try:x=json.loads(raw.decode("ascii"),object_pairs_hook=pairs,parse_constant=bad)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON") from None
    need(type(x)is dict and canon(x)==raw,"JSON_CANONICAL");return x
def decode(x,cap):
    need(type(x)is str and len(x)<=((cap+2)//3)*4,"B64_CAP")
    try:b=base64.b64decode(x,validate=True)
    except ValueError:raise Hold("B64") from None
    need(len(b)<=cap and base64.b64encode(b).decode()==x,"B64");return b
def load_modules(manifest,files,pin):
    need(h(pin) and sha(manifest)==pin,"HELPER_MANIFEST");m=strict(manifest,32768)
    need(set(m)=={"schema","files"} and m["schema"]=="ROOT_HELPER_SOURCE_R001" and type(m["files"])is dict and set(m["files"])=={x+".py" for x in MODULES} and type(files)is dict and set(files)==set(m["files"]),"HELPER_MANIFEST")
    captured={}
    for k,v in m["files"].items():
        need(type(v)is list and len(v)==2 and type(v[0])is int and 0<v[0]<=65536 and h(v[1]),"HELPER_SOURCE")
        b=decode(files[k],v[0]);need(len(b)==v[0] and sha(b)==v[1],"HELPER_PIN");captured[k]=b
    return captured
def activate(captured):
    global MODULE_ORDINAL
    need(ACTUAL_HELPER_POLICY is not None and ROOT_HELPER_MANIFEST_SHA is not None,"HELPER_UNBOUND")
    for ordinal,name in enumerate(MODULES):
        MODULE_ORDINAL=ordinal
        need(name not in sys.modules,"MODULE_PRELOADED")
        m=types.ModuleType(name);m.__file__="<verified-root-helper>/"+name+".py";m.__package__=""
        sys.modules[name]=m;exec(compile(captured[name+".py"],m.__file__,"exec"),m.__dict__)
def source_pin(path,guard,cap=64*1024*1024):
    # Fixed tool path only, root-owned current regular byte readback. No shell.
    need(os.path.realpath(path)==path,"TOOL_PATH");guard()
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=cap,"TOOL_FILE")
        key=lambda x:(x.st_dev,x.st_ino,x.st_mode,x.st_uid,x.st_gid,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
        need(key(s)==key(os.stat(path,follow_symlinks=False)),"TOOL_ID")
        hash=hashlib.sha256();n=0
        while n<s.st_size:
            guard();b=os.read(fd,min(65536,s.st_size-n));need(bool(b),"TOOL_SHORT");hash.update(b);n+=len(b)
        need(os.read(fd,1)==b"" and key(s)==key(os.fstat(fd))==key(os.stat(path,follow_symlinks=False)),"TOOL_DRIFT");guard()
        return {"bytes":n,"sha256":hash.hexdigest()}
    finally:os.close(fd)
def fixed_cmd(args,guard,end):
    guard();remain=(end-time.monotonic_ns())/10**9;need(remain>0,"TOOL_TIME")
    p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},timeout=remain,check=False)
    need(p.returncode==0 and len(p.stdout)<=8192 and len(p.stderr)<=8192 and not p.stderr,"TOOL_COMMAND");guard();return p.stdout
def tool_facts(policy,guard,end):
    names={"podman":("/usr/bin/podman","podman"),"crun":("/usr/bin/crun","crun"),"conmon":("/usr/bin/conmon","conmon"),"catatonit":("/usr/bin/catatonit","catatonit"),"sudo":("/usr/bin/sudo","sudo"),"mount":("/usr/bin/mount","mount"),"python":("/usr/bin/python3.12","python3.12-minimal"),"setpriv":("/usr/bin/setpriv","util-linux"),"timeout":("/usr/bin/timeout","coreutils")}
    need(type(policy)is dict and set(policy)=={"schema","known","managed_dynamic"} and policy["schema"]=="FIXED_TOOL_POLICY_R001" and type(policy["known"])is dict and type(policy["managed_dynamic"])is list and set(policy["known"])|set(policy["managed_dynamic"])==set(names) and not set(policy["known"])&set(policy["managed_dynamic"]),"TOOL_POLICY")
    out={}
    for k,(path,deb) in names.items():
        rec=source_pin(path,guard)
        need(fixed_cmd(["/usr/bin/dpkg-query","-S",path],guard,end).decode().strip()==deb+": "+path,"TOOL_OWNER")
        ver=fixed_cmd(["/usr/bin/dpkg-query","-W","-f=${Version}",deb],guard,end).decode().strip();need(re.fullmatch("[A-Za-z0-9.+:~_-]{1,120}",ver),"TOOL_VERSION")
        # Existing sudo full verification from conventional Route is additional.
        # Installed dpkg consistency, not independently signed binary provenance.
        if k!="sudo":need(fixed_cmd(["/usr/bin/dpkg","-V",deb],guard,end)==b"","PACKAGE_VERIFY")
        else:need(k in policy["known"],"SUDO_POLICY")
        full={**rec,"version":ver}
        if k in policy["known"]:
            expected=policy["known"][k];need(type(expected)is dict and set(expected) in ({"bytes","sha256"},{"bytes","sha256","version"}) and all(full[x]==expected[x] for x in expected),"TOOL_KNOWN_PIN")
        out[k]=full
    return out
def ca_facts(expected,guard):
    sl=sys.modules["source_loader"];body=sl.ca_capture(expected,guard)
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cadata=body.decode("ascii","strict"))
    need(ctx.verify_mode==ssl.CERT_REQUIRED and ctx.check_hostname and ctx.keylog_filename is None and ctx.cert_store_stats()["x509_ca"]>0,"CA_CONTEXT")
    return {"path":"/etc/ssl/certs/ca-certificates.crt","content_sha256":sha(body),"bytes":len(body),"root_owned":True,"nonwritable":True,"hostname_verification":True,"keylog_disabled":True}
def watchdog_facts(x,guard):
    need(type(x)is dict and set(x)=={"pid","bootstrap_pid","argv","clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","anchor"} and all(type(x[k])is int and x[k]>0 for k in ("pid","bootstrap_pid","clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns")),"WATCHDOG")
    need(type(x["argv"])is list and len(x["argv"])>=7 and x["argv"][:4]==["/usr/bin/timeout","--signal=TERM","--kill-after=10s","1980s"] and all(type(v)is str and len(v)<=4096 for v in x["argv"]),"WATCHDOG_ARGV")
    def proc(pid,leaf,cap):
        with open(f"/proc/{pid}/{leaf}","rb") as f:b=f.read(cap+1)
        need(len(b)<=cap,"PROC_CAP");return b
    wa=sys.modules["watchdog_anchor"];need(x["anchor"]["pid"]==x["pid"] and wa.verify(x["anchor"])==x["mono_end_ns"],"WATCHDOG_ANCHOR")
    guard();pid=x["pid"];pfd=os.pidfd_open(pid,0)
    try:
        poll=select.poll();poll.register(pfd,select.POLLIN);need(not poll.poll(0),"WATCHDOG_EXIT")
        need(proc(pid,"cmdline",65536)==b"\0".join(v.encode("ascii") for v in x["argv"])+b"\0","WATCHDOG_ARGV")
        stat1=proc(pid,"stat",8192);stat2=proc(x["bootstrap_pid"],"stat",8192)
        t=stat2.rsplit(b") ",1)[1].split();need(len(t)>=20 and int(t[1])==pid,"WATCHDOG_PARENT")
        need(stat1.rsplit(b") ",1)[1].split()[19]==proc(pid,"stat",8192).rsplit(b") ",1)[1].split()[19] and not poll.poll(0),"WATCHDOG_DRIFT")
        inv=sha(canon({"pid":pid,"start":stat1.rsplit(b") ",1)[1].split()[19].decode(),"bootstrap_pid":x["bootstrap_pid"],"argv_sha256":sha(proc(pid,"cmdline",65536))}))
    finally:os.close(pfd)
    return {"clock_t0_ns":x["clock_t0_ns"],"wall_t0_ns":x["wall_t0_ns"],"mono_end_ns":x["mono_end_ns"],"wall_end_ns":x["wall_end_ns"],"outer_limit_ns":1980*10**9,"owned_invocation_sha256":inv,"direct_group_membership_verified":True,"runner_timeout_configured":True,"privileged_or_other_uid_absolute_termination":False,"managed_container_external_absolute":False,"coverage":"RUNNER_TIMEOUT_CONFIGURED_CROSS_UID_TERMINATION_UNKNOWN_MANAGED_SCOPE_UNKNOWN","group":x["anchor"]["group"],"anchor_sha256":sha(canon(x["anchor"])),"no_retry":True}

def validate_observed(encoded,kind,facts,context,policy_sha):
    raw=decode(encoded,32768);o=strict(raw,32768)
    common=("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")
    need(set(o)=={"schema","kind","policy_sha256","observation_invocation_sha256","started_ns","finished_ns","facts","authority"}|set(common) and o["schema"]=="CURRENT_PREFLIGHT_OBSERVATION_R003" and o["kind"]==kind and o["policy_sha256"]==policy_sha and all(o[k]==context[k] for k in common) and o["facts"]==facts and o["authority"] is False,"VALIDATOR_OBSERVATION")
    return sha(raw)

def quota_facts(q):
    parent=q["parent"]
    return {"archive":q["roots"]["archive"],"result":q["roots"]["tree"],"parent_identity":[parent["device"],parent["inode"],parent["uid"],parent["gid"],parent["mode"]],"empty":True,"mount_policy":"RW_PRIVATE_NOSUID_NODEV_NOEXEC"}
def fixed_action(action,payload,context,guard):
    global PHASE
    need(action in ACTIONS and type(payload)is dict,"ACTION")
    nonce=context["nonce"];end=context["mono_end_ns"];wall=context["wall_end_ns"]
    qh=sys.modules["quota_host"];hr=sys.modules["host_readback"];st=sys.modules["stage_bundle"];rr=sys.modules["private_result_lane"]
    if action in ("CREATE_QUOTA","VALIDATE_QUOTA"):
        need(set(payload)==({"mount_pin","expected"} if action=="CREATE_QUOTA" else {"mount_pin","expected","observed","policy_sha256"}),"QUOTA_INPUT")
        if action=="CREATE_QUOTA":need(qh.available_memory(qh.small("/proc/meminfo",8192))>=3472*1024*1024,"MEMORY_HEADROOM")
        PHASE="QUOTA"
        q=qh.observed(nonce,"CREATE" if action=="CREATE_QUOTA" else "HOST_BEFORE_WRITE",payload["expected"],wall,end,payload["mount_pin"])
        if action=="CREATE_QUOTA":return q
        return {"quota":q,"validated_sha256":validate_observed(payload["observed"],"QUOTA",quota_facts(q),context,payload["policy_sha256"])}
    if action in ("OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG"):
        need(set(payload)==({"tool_policy","ca_sha256","watchdog"} if action=="OBSERVE_TOOL_CA_WATCHDOG" else {"tool_policy","ca_sha256","watchdog","observed","policy_sha"}),"PREFLIGHT_INPUT")
        PHASE="TOOL_FACTS"
        facts=tool_facts(payload["tool_policy"],guard,end)
        PHASE="CA_FACTS";ca=ca_facts(payload["ca_sha256"],guard)
        PHASE="WATCHDOG_FACTS";watchdog=watchdog_facts(payload["watchdog"],guard)
        current={"toolchain":facts,"ca":ca,"watchdog":watchdog}
        if action=="OBSERVE_TOOL_CA_WATCHDOG":return current
        tool={"runner":"ubuntu24/20261129.29.1","python_version":"3.12.3","toolchain_sha256":sha(canon(facts)),"installed_verified":True,"setpriv_verified":True}
        need(set(payload["observed"])==set(payload["policy_sha"])=={"TOOL","CA","WATCHDOG"},"VALIDATOR_SET")
        validated={k:validate_observed(payload["observed"][k],k,v,context,payload["policy_sha"][k]) for k,v in (("TOOL",tool),("CA",current["ca"]),("WATCHDOG",current["watchdog"]))}
        return {"current":current,"validated_sha256":validated}
    if action in ("STAGE","RECHECK_STAGE","MATERIAL_STAGE","MATERIAL_RECHECK_STAGE"):
        if action.startswith("MATERIAL_"):st=sys.modules["stock_stage_bundle"]
        need(set(payload)=={"parent","role","source_files","manifest","manifest_pin","gate","gate_pin","scope_pin","loader","loader_pin","receipt"},"STAGE_INPUT")
        PHASE="STAGE"
        files={k:decode(v,512*1024) for k,v in payload["source_files"].items()};manifest=decode(payload["manifest"],32768);gate=decode(payload["gate"],512*1024);loader=decode(payload["loader"],65536)
        if action.startswith("MATERIAL_"):
            mg=sys.modules["stock_material_loader"].strict(gate,512*1024)
            need(all(mg[k]==context[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")) and mg["role"]==payload["role"] and payload["scope_pin"]==context["scope_sha256"],"MATERIAL_STAGE_BIND")
        if action in ("STAGE","MATERIAL_STAGE"):
            need(payload["receipt"] is None,"STAGE_ONCE")
            return st.stage(payload["parent"],payload["role"],files,manifest,payload["manifest_pin"],gate,payload["gate_pin"],payload["scope_pin"],loader,payload["loader_pin"],end)
        return st.recheck(payload["receipt"],files,manifest,gate,loader,guard)
    if action in ("RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT"):
        PHASE="STAGE" if action=="RESOLUTION_STAGE" else "READBACK"
        return sys.modules["resolution_host"].run(action,payload,context,guard)
    need(set(payload)>={"archive_key","result_key"},"READBACK_KEYS")
    PHASE="READBACK"
    roots=hr.Roots(nonce,tuple(payload["archive_key"]),tuple(payload["result_key"]),end)
    try:
        if action=="READ_ACQUIRE":
            need(set(payload)=={"archive_key","result_key","scope","scope_raw","role_pin","run_sha","claim_sha","owned_host_closed"},"ACQUIRE_INPUT")
            tr,ids,prior,readback=hr.acquire_readback(roots,payload["scope"],decode(payload["scope_raw"],512*1024),payload["role_pin"],payload["run_sha"],payload["claim_sha"],payload["owned_host_closed"])
            return {"transport":tr,"file_keys":ids,"prior":prior,"readback":readback}
        if action=="READ_OBSERVER":
            need(set(payload)=={"archive_key","result_key","role","role_pin","prior","targets","expected_archive_rows"},"OBSERVER_INPUT")
            acq=rr.strict_private_json(rr.split_frame(roots.read_result("acquire.transport",payload["prior"]["acquire.transport"])))
            prior,batch,root=hr.observer_readback(roots,payload["role"],payload["role_pin"],payload["prior"],payload["targets"],acq["owned_readback"],payload["expected_archive_rows"])
            return {"prior":prior,"batch_sha256":batch,"root_readback_sha256":root}
        if action=="MATERIAL_READ_WRITER":
            need(set(payload)=={"archive_key","result_key","pin","role_gate","child"},"MATERIAL_READ_INPUT")
            g=payload["role_gate"]
            need(all(g[k]==context[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")),"MATERIAL_READ_BIND")
            return sys.modules["stock_material_host"].read_writer_metadata(roots,payload["pin"],g,payload["child"])
        need(action=="FINAL_COMPARE" and set(payload)=={"archive_key","result_key","pins","term1","term2","source_sha","transport_sha","custody_sha","scope_raw","fetch_raw"},"FINAL_INPUT")
        # Public projection already finite and sanitized; no raw receipt output.
        raw=hr.final_private_compare(roots,payload["pins"],payload["term1"],payload["term2"],payload["source_sha"],payload["transport_sha"],payload["custody_sha"],decode(payload["scope_raw"],512*1024),decode(payload["fetch_raw"],65536))
        return {"public_b64":base64.b64encode(raw).decode("ascii")}
    finally:roots.close()

def main():
    global PHASE,ACTION,MODULE_ORDINAL,CONTEXT_SHA
    need(ACTUAL_HELPER_POLICY is not None and ROOT_HELPER_MANIFEST_SHA is not None and os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0 and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"ROOT_HELPER_UNBOUND")
    PHASE="INPUT"
    raw=sys.stdin.buffer.read(CAP+1);q=strict(raw)
    need(set(q)=={"schema","manifest","files","action","payload","context"} and q["schema"]=="FIXED_ROOT_HELPER_CALL_R001","CALL")
    PHASE="CONTEXT"
    ACTION=q["action"] if type(q["action"]) is str and q["action"] in ACTIONS else None
    ctx=q["context"];need(type(ctx)is dict and set(ctx)=={"policy_sha256","scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256","watchdog_group","mono_end_ns","wall_end_ns"} and ctx["policy_sha256"]==ACTUAL_HELPER_POLICY and all(h(ctx[k]) for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")),"CONTEXT")
    need(type(ctx["watchdog_group"])is int and ctx["watchdog_group"]>0 and os.getpgrp()==ctx["watchdog_group"],"DETACHED_GROUP")
    CONTEXT_SHA=sha(canon(ctx))
    PHASE="CLOCK"
    t0=last=time.monotonic_ns();w0=time.time_ns();need(type(ctx["mono_end_ns"])is int and type(ctx["wall_end_ns"])is int,"CLOCK")
    def guard():
        nonlocal last
        t=time.monotonic_ns();w=time.time_ns();need(last<=t and w0<=w and abs((t-t0)-(w-w0))<=2*10**9 and t+10**9<ctx["mono_end_ns"] and w+10**9<ctx["wall_end_ns"],"CLOCK");last=t
    PHASE="MODULES"
    guard();activate(load_modules(decode(q["manifest"],32768),q["files"],ROOT_HELPER_MANIFEST_SHA))
    MODULE_ORDINAL=None
    PHASE="ACTION"
    start=time.monotonic_ns();result=fixed_action(q["action"],q["payload"],ctx,guard);guard()
    PHASE="RESULT"
    out=canon({"schema":"FIXED_ROOT_HELPER_RESULT_R001","action":q["action"],"scope_sha256":ctx["scope_sha256"],"run_sha256":ctx["run_sha256"],"claim_sha256":ctx["claim_sha256"],"nonce":ctx["nonce"],"started_ns":start,"finished_ns":time.monotonic_ns(),"pid":os.getpid(),"result":result,"authority":False})
    need(len(out)<=OUT,"RESULT_CAP");sys.stdout.buffer.write(out+b"\n")
if __name__=="__main__":
    try:main()
    except BaseException as exc:sys.stdout.buffer.write(canon(typed_hold(exc))+b"\n");raise SystemExit(2)
