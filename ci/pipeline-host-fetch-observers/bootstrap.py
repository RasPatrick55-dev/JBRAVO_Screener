"""External reviewed bootstrap; inactive seals until genuine owner gate/final review."""
import os,sys,stat,time,pathlib,re,json,hashlib,types,subprocess,tempfile
ACTUAL_BOOTSTRAP_POLICY="0e55f288c60a6ec111f5d87d5b1d7e705c55d0fb58b1924101cb1dbaa159eddb"
ACTUAL_OUTER_MANIFEST="0dce23111fde9ff3319f9764dfa8146b593c092a358de1121db1241387337a22"
ACTUAL_PUBLICATION_CONTRACT="b90b0f732eae17822266c8796fbdc4951e9c138f1d1a3ea6d153422e43ba329d"
REPO="RasPatrick55-dev/JBRAVO_Screener"
PREFIX="ci/pipeline-host-fetch-observers/"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
MODULES=("watchdog_anchor","handoff_contract","sudo_verify_v010","podman_start_diag_v007","seccomp_upstream_v015","podman_route_npm","podman_operator_npm","managed_closure","observer_oci","materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters","source_loader","stage_bundle","host_readback","outer_controller","root_port","dirfd_writer","inspection_replay_noexec","noexec_dirfd_role","noexec_controller","sequential_noexec","stock_work_lane","stock_material_role","stock_material_loader","stock_stage_bundle","stock_material_host","stock_material_oci","stock_material_operator","stock_material_controller","resolution_receipt","custody_binding","use_site_probe","use_site_receipt","resolution_host","resolution_oci","resolution_operator","resolution_controller")
class Hold(ValueError):pass
PHASE="ENTRY"
MODULE_ORDINAL=None

DIAG_CODES=frozenset(('ACQUIRE_COUNT', 'ACQUIRE_GATE', 'ACQUIRE_INPUT', 'ACQUIRE_RECEIPT', 'ACQUISITION_ROLE_HOLD_NO_RETRY', 'ACQUISITION_ROLE_UNBOUND', 'ACTION', 'ACTUAL_ABI_ADMISSION_UNBOUND', 'ACTUAL_ADMISSION_UNBOUND', 'ACTUAL_BATCH_UNBOUND', 'ACTUAL_FETCH_PORT_UNBOUND', 'ACTUAL_HOST_READBACK_UNBOUND', 'ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND', 'ACTUAL_INDEPENDENT_REVIEW_UNBOUND', 'ACTUAL_INSPECTION_UNBOUND', 'ACTUAL_LOADER_UNBOUND', 'ACTUAL_MATERIALIZATION_ADMISSION_UNBOUND', 'ACTUAL_OBSERVER_UNBOUND', 'ACTUAL_OWNER_HOST_EGRESS_STORAGE_LOADER_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND', 'ACTUAL_OWNER_STORAGE_TRANSPORT_OBSERVER_ADAPTERS_UNBOUND', 'ACTUAL_PORT_UNBOUND', 'ACTUAL_READER_UNBOUND', 'ACTUAL_RESULT_UNBOUND', 'ACTUAL_STAGE_UNBOUND', 'ACTUAL_WORKER_UNBOUND', 'ADDON_DYNAMIC', 'ADMISSION_BEGIN', 'ADMISSION_SCOPE', 'AGGREGATE', 'AGGREGATE_BIND', 'AGGREGATE_EXHAUSTED', 'ALIGN', 'ANCHOR', 'ANCHOR_BIND', 'ANCHOR_DRIFT', 'ARCHIVE_CAP', 'ARCHIVE_COUNT', 'ARCHIVE_DRIFT', 'ARCHIVE_FD', 'ARCHIVE_IDENTITY', 'ARCHIVE_IDENTITY_DRIFT', 'ARCHIVE_INVENTORY', 'ARCHIVE_NAME', 'ARCHIVE_PIN', 'ARCHIVE_QUOTA', 'ARCHIVE_READBACK', 'ARCHIVE_REPLAY_DRIFT', 'ARCHIVE_ROOT', 'ARCHIVE_SCOPE', 'ARCHIVE_SRI', 'ARCHIVE_TYPE', 'B64', 'B64_CAP', 'BATCH_BIND', 'BATCH_COUNT', 'BATCH_ID', 'BIN', 'BIN_TARGET', 'BIN_TYPE', 'BODY_CAP', 'BODY_PIN', 'BOOTSTRAP_BIND', 'BOOTSTRAP_POLICY', 'BOOTSTRAP_POLICY_UNBOUND', 'BOOTSTRAP_ROOT', 'BOOTSTRAP_UNBOUND', 'BUDGET', 'BUNDLE_DECLARATION', 'BUNDLE_OR_WORKSPACE', 'CALL', 'CAPS', 'CASE_COLLISION', 'CA_CONTEXT', 'CA_DRIFT', 'CA_EMPTY', 'CA_FACTS', 'CA_FILE', 'CA_OPEN', 'CA_PARENT', 'CA_PIN', 'CA_POLICY', 'CA_SHORT', 'CHECKSUM', 'CHUNK_COUNT', 'CHUNK_HEADER', 'CHUNK_TERMINAL', 'CHUNK_TRAILER', 'CLASS_UNKNOWN', 'CLIENT_EXIT', 'CLIENT_OUTPUT_CAP', 'CLIENT_PIDFD', 'CLOCK', 'CLOCK_OR_DEADLINE', 'CLOCK_SAMPLE', 'CLOSED', 'CLOSURE', 'CLOSURE_COUNTS', 'COMMIT', 'COMPARE_PIN', 'COMPRESSED_CAP', 'CONNECTION', 'CONTENT_ENCODING', 'CONTENT_TYPE', 'CONTEXT', 'COORDINATES', 'COUNT', 'CREATE_FILE', 'CREATE_ID_HOLD', 'CREATE_NAME', 'CURRENT_TOOL_CA_WATCHDOG_DRIFT', 'CUSTODY_INPUT', 'DEADLINE', 'DEADLINE_BIND', 'DECLARATION_HOLD', 'DECLARATION_KEY', 'DECLARATION_MAP', 'DECLARATION_VALUE', 'DETACHED_GROUP', 'DEVICE', 'DISTINCT_FIXTURE', 'DNS', 'DUPLICATE', 'DUPLICATE_ARCHIVE_DRIFT', 'DUPLICATE_COORDINATE', 'DUPLICATE_PATH', 'DUPLICATE_TARGET', 'DUP_HEADER', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'EGRESS_POLICY', 'ELF_SIZE', 'ELF_TYPE', 'EMBEDDED_NODE_MODULES', 'ENTRY', 'ENTRY_FRAMING', 'ENTRY_TYPE', 'ENV', 'EVENT_BODY', 'EVENT_ENV', 'EXTERNAL_PIN', 'FD_CLOSE', 'FD_INVENTORY', 'FETCH_PIN', 'FILE', 'FILE_ALIAS', 'FILE_CAP', 'FILE_COLLISION', 'FILE_DRIFT', 'FILE_ID', 'FILE_KEYS', 'FILE_PARENT_ALIAS', 'FILE_SHORT', 'FILE_TRAILING', 'FILE_VFS', 'FINAL_BIND', 'FINAL_CAP', 'FINAL_INPUT', 'FINAL_READBACK_UNBOUND', 'FIXED_SCOPE_PIN', 'FIXTURE', 'FIXTURE_ENTRY', 'FIXTURE_EXPECTED', 'FIXTURE_FETCH', 'FIXTURE_FIELDS', 'FIXTURE_LOCATION', 'FIXTURE_MODE', 'FIXTURE_SCOPE', 'FIXTURE_TERMINALS', 'FORK_PID', 'FRAMING', 'FRESH_DISTINCT_INVOCATIONS', 'FRESH_OBSERVATION', 'FRESH_PAIR', 'FRESH_SET', 'FRESH_TIMING', 'FRESH_VALIDATION', 'GATE', 'GATE_PIN', 'GATE_PUBLICATION', 'GIT_BLOB', 'GIT_READ', 'GYPFILE_TYPE', 'GZIP_CAP', 'GZIP_EXPANDED', 'GZIP_FORMAT', 'GZIP_HEADER', 'GZIP_TERMINAL', 'HEADER', 'HEADERS_CAP', 'HEADER_SYNTAX', 'HELD_ARCHIVE_PIN', 'HELD_FILE', 'HELPER_MANIFEST', 'HELPER_PIN', 'HELPER_SOURCE', 'HELPER_UNBOUND', 'HIDDEN_BUNDLE', 'HOLD', 'HOLD_ACTUAL_SOURCE_MOUNT_AUTHORITY_UNBOUND', 'HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND', 'HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND', 'HOLD_NO_RETRY', 'HOST_ARGV', 'HOST_CLOSURE_UNBOUND', 'HOST_CWD_GROUP', 'HOST_EGRESS_UNBOUND', 'HOST_GROUP', 'HOST_NONCE', 'HOST_OBSERVER_READBACK', 'HOST_READBACK', 'HOST_READBACK_UNBOUND', 'HOST_REVIEW', 'HOST_SOURCE', 'HOST_STDERR', 'HOST_TERMINAL', 'HOST_UID', 'HTTP_STATUS', 'IDENT', 'IDENTITY', 'INIT', 'INPUT', 'INSPECT', 'INSPECT_DUP', 'INSPECT_NUMBER', 'INSTALL_FLAG_TYPE', 'INSUFFICIENT_WORKER_WINDOW', 'INTENT', 'INTENTS', 'INTENT_BIND', 'INTENT_CAP', 'INTENT_COUNT', 'INTENT_JOURNAL', 'INTENT_READBACK', 'INTENT_ROW', 'INTENT_UNBOUND', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'INVENTORY', 'INVENTORY_COUNT', 'INVENTORY_SIZE', 'IP_SCOPE', 'JOURNAL', 'JOURNAL_EMPTY', 'JOURNAL_ID', 'JSON', 'JSON_CANONICAL', 'JSON_CAP', 'JSON_COMPLEXITY', 'JSON_DUP', 'JSON_DUPLICATE', 'JSON_INVALID', 'JSON_NUMBER', 'JSON_OBJECT', 'JSON_PARSE', 'JSON_SURROGATE', 'LANE_PIN', 'LAUNCHER_RUN_CLAIM', 'LAYOUT_CAP', 'LAYOUT_CASE_COLLISION', 'LAYOUT_COLLISION', 'LAYOUT_COMPRESSED_CAP', 'LAYOUT_COUNT', 'LAYOUT_DUPLICATE', 'LAYOUT_IDENTITY', 'LAYOUT_MISSING_PARENT', 'LAYOUT_OVERLAP', 'LAYOUT_PACKAGE', 'LAYOUT_PATH', 'LAYOUT_PATH_CAP', 'LAYOUT_RECEIPT_CAP', 'LENGTH', 'LINE_CAP', 'LINE_EOF_OR_CAP', 'LOADER_CONTEXT', 'LOADER_DEADLINE', 'LOADER_DRIFT', 'LOADER_PIN', 'LOADER_SHORT', 'LOADER_STAGE', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'LOCATION', 'LOCATIONS', 'LOCATION_ALIAS', 'LOCATION_IDENTITY', 'MANIFEST_PIN', 'MANIFEST_SCHEMA', 'MEMBER_CAP', 'MEMORY_HEADROOM', 'METADATA', 'MISSING_PARENT', 'MODULE', 'MODULE_PRELOADED', 'MOUNTINFO', 'MOUNT_ALIAS', 'MOUNT_COUNT', 'MOUNT_DESTINATION', 'MOUNT_DEVICE', 'MOUNT_DEVICE_ALIAS', 'MOUNT_DRIFT', 'MOUNT_ID', 'MOUNT_NESTED', 'MOUNT_OPPOSITE', 'MOUNT_OPTIONS', 'MOUNT_POLICY', 'MOUNT_SHAPE', 'NAMED_FILE', 'NATIVE_ELF_X64', 'NATIVE_EXPECTATION', 'NATIVE_EXPECTED', 'NATIVE_IDENTITY', 'NATIVE_PATH', 'NATIVE_REPLAY_PIN', 'NATIVE_SET', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEUTRAL_HOST_RECEIPT', 'NONCE', 'NO_WORKER', 'OBSERVATION', 'OBSERVATION_HOLD', 'OBSERVATION_MISMATCH', 'OBSERVATION_ROLE_HOLD_NO_RETRY', 'OBSERVATION_ROLE_UNBOUND', 'OBSERVATION_SCHEMA', 'OBSERVER_ADAPTER_UNBOUND', 'OBSERVER_CLOSURE', 'OBSERVER_GATE', 'OBSERVER_INPUT', 'OBSERVER_LAUNCH_BIND', 'OBSERVER_NETWORK', 'OBSERVER_NONCE', 'OBSERVER_ORDER', 'OBSERVER_PROOF', 'OBSERVER_READBACK_UNBOUND', 'OBSERVER_RECEIPT', 'OBSERVER_REVIEW', 'OBSERVER_SOURCE_BIND', 'OBSERVER_STDERR', 'OBSERVER_TERMINAL', 'OBSERVER_TIMING', 'OCTAL', 'ORDINAL', 'OUTER_CLIENT_UNBOUND', 'OUTER_CLOCK', 'OUTER_MANIFEST', 'OUTER_MANIFEST_PIN', 'OUTER_SOURCE', 'OUTER_UNBOUND', 'OWNER_HASH', 'OWNER_PIN', 'OWNER_RESERVE', 'OWNER_SCOPE', 'PACKAGE_BIN', 'PACKAGE_BUFFER', 'PACKAGE_JSON', 'PACKAGE_JSON_DUPLICATE', 'PACKAGE_JSON_IDENTITY', 'PACKAGE_JSON_NUMBER', 'PACKAGE_JSON_RECEIPT_BIND', 'PACKAGE_JSON_SIZE', 'PACKAGE_PIN', 'PACKAGE_PREFIX', 'PACKAGE_SCRIPTS', 'PACKAGE_TOTAL', 'PACKAGE_VERIFY', 'PAGE_WX', 'PARENT', 'PARENT_DRIFT', 'PATH', 'PATH_CAP', 'PATH_OVERLAP', 'PATH_TABLE_CAP', 'PEER_META_DECLARATION', 'PHASE_CLOCK', 'PHDR', 'PHDR_MAPPING', 'PHYSICAL_CAP', 'PH_OFFSET', 'PH_SIZE', 'PH_TYPE', 'PID', 'PIPE_CANONICAL', 'PIPE_CAP', 'PIPE_FRAMING', 'PLATFORM_DECLARATION', 'PODMAN_COMMAND_HOLD', 'PODMAN_INFO_JSON_HOLD', 'PODMAN_QUALIFICATION_HOLD', 'POLICY_PIN', 'PORT_PIN', 'POST_INTENT_DEADLINE', 'PREFLIGHT', 'PREFLIGHT_BIND', 'PREFLIGHT_COMPLETE', 'PREFLIGHT_INPUT', 'PREFLIGHT_ORDER', 'PRE_CREATE_WINDOW', 'PRE_FORK_WINDOW', 'PRIOR_DEVICE', 'PRIOR_DRIFT', 'PRIOR_FILES', 'PRIOR_PIN', 'PRIVATE_OBSERVATION_MISMATCH', 'PROC_CAP', 'PROC_POLICY', 'PROC_SHAPE', 'PROC_STAT', 'PROC_STATUS', 'PUBLICATION_BLOB', 'PUBLICATION_CONTRACT', 'PUBLICATION_DIFF', 'PUBLICATION_MANIFEST_SET', 'PUBLICATION_PATHS', 'PUBLICATION_PIN', 'PUBLIC_ARCHIVE', 'PUBLIC_BIND', 'PUBLIC_CAP', 'PUBLIC_COMPARISON', 'PUBLIC_COUNT', 'PUBLIC_COUNTS', 'PUBLIC_ENUM', 'PUBLIC_ORDINAL', 'PUBLIC_PATH', 'PUBLIC_ROW', 'PUBLIC_ROWS', 'PUBLIC_SCHEMA', 'PUBLIC_SCOPE', 'PUBLIC_TERMINALS', 'QUOTA_DISTINCT', 'QUOTA_DRIFT', 'QUOTA_FACTS', 'QUOTA_INPUT', 'QUOTA_KEY', 'QUOTA_PARENT', 'QUOTA_POLICY', 'QUOTA_ROOT', 'R006_BIN_BIND', 'R006_NATIVE_BIND', 'R006_RECEIPT', 'R006_RECORD', 'R006_RELATION_BIND', 'READBACK', 'READBACK_CAP', 'READBACK_COUNT', 'READBACK_KEYS', 'READBACK_ROW', 'READBACK_SHORT', 'READBACK_TRAILING', 'READER_ID', 'READ_CAP', 'RECEIPT_AUTHORITY', 'RECEIPT_BIND', 'RECEIPT_CAP', 'RECEIPT_FILE', 'RECEIPT_FILES', 'RECEIPT_HASH', 'RECEIPT_SCHEMA', 'RECEIPT_TYPE', 'RECONCILE_WINDOW', 'RECORD', 'RECORD_PIN', 'RELATIONS', 'RELATION_DRIFT', 'RELATION_TYPE', 'REPLAY_ADMISSION_MISMATCH', 'REPLAY_COMPLETE', 'REPLAY_FILE_PIN', 'REPLAY_FILE_SET', 'REPLAY_ORDER', 'REPLAY_VIEW', 'RESERVATION', 'RESERVATION_DRIFT', 'RESOLVED', 'RESULT_CANONICAL', 'RESULT_CAP', 'RESULT_COMPLEXITY', 'RESULT_CREATE', 'RESULT_DRIFT', 'RESULT_DUP', 'RESULT_FILE', 'RESULT_FRAME', 'RESULT_FRAME_NAME', 'RESULT_INVENTORY', 'RESULT_JSON', 'RESULT_NAME', 'RESULT_NUMBER', 'RESULT_OBJECT', 'RESULT_PIN', 'RESULT_QUOTA', 'RESULT_READ_DRIFT', 'RESULT_READ_FD', 'RESULT_READ_HASH', 'RESULT_READ_NAME', 'RESULT_READ_PIN', 'RESULT_ROOT', 'RESULT_SET', 'RESULT_SHORT', 'RESULT_SURROGATE', 'RESULT_UID', 'REVIEWED_DIGESTS', 'REVIEWED_RECEIPT_MISMATCH', 'REVIEW_DRIFT', 'ROLE', 'ROLE_CWD', 'ROLE_DEADLINE', 'ROLE_ID', 'ROLE_INCOMPLETE', 'ROLE_INPUT', 'ROLE_ORDER', 'ROLE_RECEIPT', 'ROLE_WIRE', 'ROOT', 'ROOT_ACTION', 'ROOT_BIND', 'ROOT_CONTEXT', 'ROOT_DEVICE', 'ROOT_EXIT', 'ROOT_HELPER_UNBOUND', 'ROOT_ID', 'ROOT_INPUT', 'ROOT_INPUT_CAP', 'ROOT_KEY', 'ROOT_KEYS', 'ROOT_MOUNT', 'ROOT_OUTPUT_CAP', 'ROOT_POLICY', 'ROOT_PORT_UNBOUND', 'ROOT_QUOTA', 'ROOT_TIMING', 'ROOT_WIRE', 'ROUTE_TOOL_DRIFT', 'ROW', 'RUNNER', 'RUNTIME', 'RUNTIME_FLAGS', 'RUN_BIND', 'RUN_IDENTITY', 'SCOPE', 'SCOPE_COUNT', 'SCOPE_DIGEST', 'SCOPE_IDENTITY', 'SCOPE_LOCATION', 'SCOPE_PIN', 'SCOPE_SCHEMA', 'SCRIPTS_TYPE', 'SECCOMP_UPSTREAM_HOLD', 'SET_PRIV_NEUTRAL', 'SHORT_BODY', 'SH_ABSENCE', 'SH_HEADER', 'SOLE_PARENT', 'SOURCE_BYTES', 'SOURCE_DRIFT', 'SOURCE_FILE', 'SOURCE_INVENTORY', 'SOURCE_NAME', 'SOURCE_OPEN', 'SOURCE_PIN', 'SOURCE_RECORD', 'SOURCE_ROOT', 'SOURCE_ROOT_DRIFT', 'SOURCE_SHORT', 'SPAWN_SCOPE', 'SPAWN_WINDOW', 'SRI', 'STACK', 'STACK_REQUIRED', 'STAGE_DIRECTORY', 'STAGE_DRIFT', 'STAGE_FRESH_ROOT', 'STAGE_IDENTITY', 'STAGE_INPUT', 'STAGE_ONCE', 'STAGE_PARENT', 'STAGE_PATH', 'STAGE_PIN', 'STAGE_READBACK', 'STAGE_RECEIPT', 'STAGE_ROOT_DRIFT', 'STAGE_ROOT_MODE', 'STAGE_ROOT_NAME', 'STAGE_UNBOUND', 'START', 'START_ADMISSION_HOLD', 'START_DIAGNOSTIC_HOLD', 'STRTAB', 'SUDO_POLICY', 'SUDO_VERIFICATION_HOLD', 'SUPERBLOCK_POLICY', 'TARGET', 'TARGET_ID', 'TARGET_URL', 'TAR_BLOCK', 'TAR_EMPTY', 'TAR_EOF', 'TERMINAL', 'TERMINAL_BIND', 'TERMINAL_CLOSURE', 'TERMINAL_TIMING', 'TERMINATION_AUTHORITY_UNBOUND', 'TERMINATION_CONSENT', 'TEXT_FIELD', 'TEXT_PADDING', 'TIMEOUT_DRIFT', 'TIMEOUT_EXIT', 'TIMEOUT_ID', 'TIMEOUT_LATE', 'TIMEOUT_START', 'TLS_ALPN', 'TLS_CONTEXT', 'TOOL_COMMAND', 'TOOL_DRIFT', 'TOOL_FACTS', 'TOOL_FILE', 'TOOL_ID', 'TOOL_KNOWN_PIN', 'TOOL_OWNER', 'TOOL_PATH', 'TOOL_POLICY', 'TOOL_SHORT', 'TOOL_TIME', 'TOOL_VERSION', 'TOTAL_CAP', 'TRAILING_BYTES', 'TRANSPORT', 'TRANSPORT_ROW', 'TRANSPORT_ROWS', 'TREE', 'UID', 'UNEXPECTED_HEADER', 'UNEXPECTED_PAYLOAD', 'UNKNOWN_WORKER', 'USTAR_ONLY', 'VALIDATION_TIMING', 'VALIDATOR_DIGEST', 'VALIDATOR_OBSERVATION', 'VALIDATOR_SET', 'VALIDATOR_SOURCE', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NEXT', 'VERNEED_PAIR', 'VFS_DRIFT', 'VFS_FLAGS', 'VFS_QUOTA', 'WAIT', 'WAIT_FD', 'WAIT_ID', 'WAIT_SCOPE', 'WATCHDOG', 'WATCHDOG_ANCHOR', 'WATCHDOG_ARGV', 'WATCHDOG_BIND', 'WATCHDOG_DRIFT', 'WATCHDOG_EXIT', 'WATCHDOG_FACTS', 'WATCHDOG_GROUP', 'WATCHDOG_PARENT', 'WATCHDOG_POLICY', 'WIRE_CAP', 'WIRE_RECV', 'WIRE_REQUEST', 'WORKER_DEADLINE', 'WORKER_GROUP', 'WORKER_ID', 'WORKER_RECEIPT', 'WORKER_TERMINAL', 'WRITER_PIN', 'WRITER_ROW', 'WRITE_BYTES', 'WRITE_SHORT', 'WX'))|frozenset(("ROUTE_ADMISSION_ARGUMENTS","ROUTE_ADMISSION_DEADLINE","ROUTE_ADMISSION_BIND"))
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

def terminal_hold(exc):
    outer=sys.modules.get("outer_controller")
    d=outer.DIAG if PHASE in ("OUTER_LANE","FINAL_PUBLIC") and outer is not None else {"phase":None,"image":"NOT_ADMITTED_BY_CONTROLLER","archives":"NOT_ADMITTED_BY_CONTROLLER","root_action":None,"root_state":"NOT_ADMITTED","root_phase":None,"root_check":None,"root_module_ordinal":None,"accepted_archive_records":None,"provider_get_count":None,"image_route":None,"image_verify":"NOT_ATTEMPTED","host_client":None,"host_role_hold":None,"observer":None,"observer_prior":None,"engine_step":None,"engine_tool":None}
    return {"status":"HOLD_NO_RETRY","phase":PHASE,"module_ordinal":MODULE_ORDINAL,"check":error_code(exc),"diagnostic":d.copy(),"termination":"UNKNOWN","authority":False}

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
def bootstrap_policy(raw,pin,branch):
    need(h(pin) and sha(raw)==pin,"BOOTSTRAP_POLICY")
    q=decode_json(raw,32768,True)
    need(q=={"attempt":1,"authority":False,"branch":branch,"created_only":True,"parent":PARENT,"repo":REPO,"schema":"EXTERNAL_ACYCLIC_BOOTSTRAP_POLICY_R001"} and type(q["attempt"])is int and q["authority"] is False and q["created_only"] is True,"BOOTSTRAP_POLICY")
    return q
def publication_contract(raw,pin):
    need(h(pin) and sha(raw)==pin,"PUBLICATION_PIN");q=decode_json(raw,32768,True)
    need(set(q)=={"schema","repository","branch","parent","paths","outer_manifest_sha256","bootstrap_policy_sha256"} and q["schema"]=="HOST_FETCH_PUBLICATION_CONTRACT_R001" and q["repository"]==REPO and q["parent"]==PARENT and type(q["branch"])is str and q["branch"].startswith("refs/heads/codex/") and all(h(q[k]) for k in ("outer_manifest_sha256","bootstrap_policy_sha256")),"PUBLICATION_CONTRACT")
    paths=q["paths"];need(type(paths)is list and paths==sorted(set(paths)) and 1<=len(paths)<=96 and all(type(p)is str and (p==".github/workflows/pipeline-host-fetch-observers-once.yml" or (p.startswith(PREFIX) and re.fullmatch("[A-Za-z0-9_.-]+",p[len(PREFIX):]))) for p in paths),"PUBLICATION_PATHS")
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
    global MODULE_ORDINAL
    need(ACTUAL_BOOTSTRAP_POLICY is not None,"BOOTSTRAP_UNBOUND")
    for ordinal,n in enumerate(MODULES):
        MODULE_ORDINAL=ordinal
        need(n not in sys.modules and n+".py" in bundle,"MODULE")
        m=types.ModuleType(n);m.__file__="<verified-outer>/"+n+".py";m.__package__=""
        sys.modules[n]=m;exec(compile(bundle[n+".py"],m.__file__,"exec"),m.__dict__)
def main():
    global PHASE,MODULE_ORDINAL
    need(all(h(x) for x in (ACTUAL_BOOTSTRAP_POLICY,ACTUAL_OUTER_MANIFEST,ACTUAL_PUBLICATION_CONTRACT)) and len(sys.argv)==3,"BOOTSTRAP_UNBOUND")
    PHASE="ARGUMENTS"
    gitroot,gate_pin=sys.argv[1:];need(h(gate_pin) and re.fullmatch(r"/tmp/jbravo-hostfetch-public-[A-Za-z0-9]{8}",gitroot),"BOOTSTRAP_ROOT")
    commit=os.environ["GITHUB_SHA"];need(re.fullmatch("[a-f0-9]{40}",commit),"COMMIT")
    PHASE="PUBLICATION_CONTRACT"
    raw=git_call(gitroot,["show",commit+":"+PREFIX+"PUBLICATION_CONTRACT.json"],32768)
    contract=publication_contract(raw,ACTUAL_PUBLICATION_CONTRACT)
    need(contract["outer_manifest_sha256"]==ACTUAL_OUTER_MANIFEST and contract["bootstrap_policy_sha256"]==ACTUAL_BOOTSTRAP_POLICY,"BOOTSTRAP_POLICY")
    PHASE="PUBLICATION_BLOBS"
    tree,files,pub=verify_publication(gitroot,contract,commit)
    PHASE="OWNER_GATE_PIN"
    gate_raw=files[PREFIX+"APPROVED_SCOPE.json"];need(sha(gate_raw)==gate_pin,"OWNER_PIN")
    PHASE="OUTER_MANIFEST"
    bundle=validate_outer_manifest(files[PREFIX+"OUTER_MANIFEST.json"],ACTUAL_OUTER_MANIFEST,files)
    policy=bootstrap_policy(bundle["BOOTSTRAP_POLICY.json"],ACTUAL_BOOTSTRAP_POLICY,contract["branch"])
    need(set(contract["paths"])=={".github/workflows/pipeline-host-fetch-observers-once.yml"}|{PREFIX+n for n in set(bundle)|{"bootstrap.py","OUTER_MANIFEST.json","PUBLICATION_CONTRACT.json","APPROVED_SCOPE.json"}},"PUBLICATION_MANIFEST_SET")
    PHASE="PROVIDER_EVENT"
    env={k:os.environ[k] for k in ("GITHUB_REPOSITORY","GITHUB_EVENT_NAME","GITHUB_REF","GITHUB_RUN_ATTEMPT","GITHUB_SHA","GITHUB_RUN_ID")}
    with open(os.environ["GITHUB_EVENT_PATH"],"rb") as f:e=decode_json(f.read(1024*1024+1),1024*1024)
    run_id=event_identity(e,env,contract["branch"],commit)
    # Current hosted provider context + immutable public commit diff, not
    # signatures against a malicious runner/admin. Owner adopts trusted runner.
    PHASE="RUNNER_IDENTITY"
    need(os.environ["ImageOS"]=="ubuntu24" and os.environ["ImageVersion"]=="20261129.29.1" and os.environ["GITHUB_ACTIONS"]=="true" and os.environ["RUNNER_OS"]=="Linux","RUNNER")
    PHASE="ACTIVATE_MODULES"
    activate(bundle);outer=sys.modules["outer_controller"];rp=sys.modules["root_port"]
    MODULE_ORDINAL=None
    PHASE="GATE_BIND"
    g=outer.outer_gate(gate_raw,gate_pin,int(time.time()));g["scope_sha256"]=gate_pin
    need(g["outer_manifest_sha256"]==ACTUAL_OUTER_MANIFEST and g["publication_contract_sha256"]==ACTUAL_PUBLICATION_CONTRACT and g["bootstrap_policy_sha256"]==ACTUAL_BOOTSTRAP_POLICY and g["branch"]==contract["branch"]==policy["branch"],"GATE_PUBLICATION")
    need(sys.modules["stock_material_loader"].validate_bundle(bundle,g["material_source_manifest_sha256"],g["material_loader_sha256"],g["bootstrap_policy_sha256"]) is True,"MATERIAL_SOURCE_PIN")
    need(sys.modules["resolution_controller"].preflight(g,bundle),"RESOLUTION_STATIC")
    PHASE="RUN_BIND"
    ident={"schema":"CURRENT_HOST_FETCH_RUN_R001","run_id":run_id,"attempt":1,"ref":contract["branch"],"commit_sha":commit,"tree_sha":tree,"parent_sha":PARENT,
           **{k:g[k] for k in ("source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","scope_sha256","claim_sha256","nonce")},"event":"push","created":True,"deleted":False,"authority":False}
    run_sha=outer.w.d(ident)
    boot={"schema":"EXTERNAL_BOOTSTRAP_BINDING_R001","owner_gate_sha256":gate_pin,"run_sha256":run_sha,
          **{k:g[k] for k in ("bootstrap_policy_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","nonce")},
          "bootstrap_invocation_sha256":sha(canonical({"pid":os.getpid(),"run":run_sha,"time":time.monotonic_ns()})),"verification_receipt_sha256":pub,"publication_readback_sha256":pub,"commit_sha":commit,"tree_sha":tree,"authority":False}
    g["run_sha256"]=outer.bind_current_run(g,gate_pin,ident,boot)
    # GNU timeout began before source verification. Conservative current
    # parent start-tick anchor, not a restarted 1980s clock.
    PHASE="WATCHDOG_ANCHOR"
    anchor=sys.modules["watchdog_anchor"].capture()
    PHASE="CLOCK"
    clock=outer.Clock(g["expiry_unix"]*10**9,anchor["deadline_ns"],anchor)
    # Exact one fresh runner-owned scratch root, mode0711 for nonroot fetch
    # role traversal. Trusted runner parent rename limitation explicitly adopted.
    PHASE="SCRATCH_CREATE"
    base=tempfile.mkdtemp(prefix="jbravo-cp312-",dir="/tmp");os.chmod(base,0o711)
    watchdog={"pid":os.getppid(),"bootstrap_pid":os.getpid(),"argv":["/usr/bin/timeout","--signal=TERM","--kill-after=10s","1980s","/usr/bin/python3.12","-I","-B","-S",sys.argv[0],gitroot,gate_pin],
              "clock_t0_ns":clock.t0,"wall_t0_ns":clock.w0,"mono_end_ns":clock.mono_end,"wall_end_ns":clock.wall_end,"anchor":anchor}
    PHASE="ROOT_PORT_CONSTRUCT"
    port=rp.RootPort(bundle,g,clock,base,watchdog)
    PHASE="OUTER_LANE"
    public=outer.run_fixed_lane(gate_raw,gate_pin,bundle,port,clock,ident,boot)
    PHASE="FINAL_PUBLIC"
    sys.modules["resolution_controller"].validate_public(public);sys.stdout.buffer.write(public+b"\n")
if __name__=="__main__":
    try:main()
    except BaseException as exc:sys.stdout.buffer.write(canonical(terminal_hold(exc))+b"\n");raise SystemExit(2)
