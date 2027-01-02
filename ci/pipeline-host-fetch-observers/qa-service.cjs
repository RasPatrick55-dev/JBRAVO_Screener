// Cooperative observation only, not adversarial code attestation.
"use strict";
const fs=require("node:fs"),crypto=require("node:crypto"),cp=require("node:child_process"),module_=require("node:module"),util=require("node:util");
const E="/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild",R="/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node";
const scratch=process.env.TMPDIR;
let precheck="CONTEXT";
function need(x){if(!x)throw Error("HOLD_QA_PRELOAD_"+precheck);}
need(typeof scratch==="string"&&/^\/tmp\/jbravo-qa-[a-f0-9]{64}$/.test(scratch)&&process.env.HOME===scratch&&process.env.ESBUILD_BINARY_PATH===E&&process.cwd()==="/project/frontend");
precheck="GATE_PIN";
const gatePin=process.env.QA_GATE_SHA;need(typeof gatePin==="string"&&/^[a-f0-9]{64}$/.test(gatePin));
function loadGate(){
 precheck="GATE_READ";
 const p="/review/ROLE_GATE.json",s=fs.lstatSync(p,{bigint:true});need(s.isFile()&&s.uid===0n&&s.gid===0n&&(s.mode&0o777n)===0o444n&&s.nlink===1n&&s.size>0n&&s.size<=65536n);
 const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW|fs.constants.O_NONBLOCK);
 try{const b=Buffer.alloc(Number(s.size)+1),z=fs.fstatSync(fd,{bigint:true});need(z.dev===s.dev&&z.ino===s.ino&&z.size===s.size);let n=0;while(n<b.length){const k=fs.readSync(fd,b,n,b.length-n,n);if(k===0)break;n+=k;}need(n===Number(s.size)&&crypto.createHash("sha256").update(b.subarray(0,n)).digest("hex")===gatePin&&fs.fstatSync(fd,{bigint:true}).size===s.size&&fs.lstatSync(p,{bigint:true}).ino===s.ino);return JSON.parse(b.subarray(0,n).toString("ascii"));}finally{fs.closeSync(fd);}
}
const gate=loadGate();precheck="GATE_ROWS";need(Array.isArray(gate.rows)&&gate.rows.length===2&&gate.rows[0].leaf==="esbuild"&&gate.rows[1].leaf==="rollup.node");
function pinned(p,n,h,mode){
 precheck=p===E?"ESBUILD_FILE":"ROLLUP_FILE";
 const row=gate.rows[p===E?0:1],s=fs.lstatSync(p,{bigint:true});need(Array.isArray(row.copy_id)&&row.copy_id.length===2&&row.copy_id[0]===s.dev.toString()&&row.copy_id[1]===s.ino.toString()&&s.isFile()&&s.uid===65532n&&s.gid===65532n&&s.nlink===1n&&(s.mode&0o777n)===BigInt(mode)&&s.size===BigInt(n));
 const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);const dig=crypto.createHash("sha256");const b=Buffer.alloc(65536);let off=0;
 const same=(a,z)=>a.dev===z.dev&&a.ino===z.ino&&a.size===z.size&&a.mode===z.mode&&a.uid===z.uid&&a.gid===z.gid&&a.nlink===z.nlink&&a.mtimeNs===z.mtimeNs&&a.ctimeNs===z.ctimeNs;
 try{need(same(s,fs.fstatSync(fd,{bigint:true})));while(off<n){const k=fs.readSync(fd,b,0,Math.min(b.length,n-off),off);need(k>0);dig.update(b.subarray(0,k));off+=k;}need(fs.readSync(fd,b,0,1,off)===0&&dig.digest("hex")===h&&same(s,fs.fstatSync(fd,{bigint:true}))&&same(s,fs.lstatSync(p,{bigint:true})));}finally{fs.closeSync(fd);}
}
function mark(name,value){
 precheck="MARKER_IO";
 const p=scratch+"/"+name;const b=Buffer.from(value,"ascii");let fd;
 try{fd=fs.openSync(p,fs.constants.O_WRONLY|fs.constants.O_CREAT|fs.constants.O_EXCL|fs.constants.O_NOFOLLOW,0o600);}
 catch(e){if(e.code!=="EEXIST")throw e;const s=fs.lstatSync(p,{bigint:true});need(s.isFile()&&s.uid===65532n&&s.gid===65532n&&s.nlink===1n&&(s.mode&0o777n)===0o600n&&s.size===BigInt(b.length));const q=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW|fs.constants.O_NONBLOCK);try{const z=fs.fstatSync(q,{bigint:true});need(z.dev===s.dev&&z.ino===s.ino&&z.size===s.size&&z.mode===s.mode&&z.nlink===1n);const out=Buffer.alloc(b.length+1);need(fs.readSync(q,out,0,out.length,0)===b.length&&out.subarray(0,b.length).equals(b)&&fs.fstatSync(q,{bigint:true}).size===s.size&&fs.lstatSync(p,{bigint:true}).ino===s.ino);}finally{fs.closeSync(q);}return;}
 try{need(fs.writeSync(fd,b,0,b.length)===b.length);fs.fsyncSync(fd);}finally{fs.closeSync(fd);}
}
// v0.28.2 lib/npm/node.ts:232-242 ordinary options: windowsHide true,
// stdio pipe/pipe/inherit, cwd defaultWD. No redirects or shell mediation.
function serviceOptions(o){
 if(o===undefined)return true;
 if(o===null||typeof o!=="object"||(Object.getPrototypeOf(o)!==Object.prototype&&Object.getPrototypeOf(o)!==null))return false;
 const keys=Reflect.ownKeys(o),allowed=new Set(["windowsHide","stdio","cwd","shell","argv0"]);
 if(keys.some(k=>typeof k!=="string"||!allowed.has(k)))return false;
 const d=Object.getOwnPropertyDescriptors(o);
 for(const k of keys)if(!Object.hasOwn(d[k],"value"))return false;
 const v=k=>Object.hasOwn(d,k)?d[k].value:undefined;
 if(v("shell")!==undefined&&v("shell")!==false)return false;
 if(v("argv0")!==undefined&&v("argv0")!==E)return false;
 if(v("cwd")!==undefined&&v("cwd")!=="/project/frontend")return false;
 if(v("windowsHide")!==undefined&&v("windowsHide")!==true)return false;
 const stdio=v("stdio");
 if(stdio!==undefined){
  if(!Array.isArray(stdio)||Object.getPrototypeOf(stdio)!==Array.prototype||Reflect.ownKeys(stdio).length!==4)return false;
  const sd=Object.getOwnPropertyDescriptors(stdio);
  for(const k of ["0","1","2","length"])if(!Object.hasOwn(sd,k)||!Object.hasOwn(sd[k],"value"))return false;
  if(sd.length.value!==3||sd["0"].value!=="pipe"||sd["1"].value!=="pipe"||sd["2"].value!=="inherit")return false;
 }
 return true;
}
const spawn=cp.spawn;
cp.spawn=function(...argv){
 const [command,args]=argv;
 precheck="SPAWN_FORBIDDEN";
 const forbidden=x=>typeof x==="string"&&/(?:^|\/)(?:npm|npx|pnpm|yarn|corepack|npm-cli[.]js|npx-cli[.]js)$/.test(x);need(!forbidden(command)&&!(Array.isArray(args)&&args.some(forbidden)));
 const svc=Array.isArray(args)&&args.some(a=>typeof a==="string"&&a.startsWith("--service="));
 if(svc||command===E){
  precheck="SPAWN_ARGS";need((argv.length===2||argv.length===3)&&command===E&&Array.isArray(args)&&args.length===2&&args[0]==="--service=0.28.2"&&args[1]==="--ping");
  precheck="SPAWN_OPTIONS";need(serviceOptions(argv[2]));
  pinned(E,11427952,"e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100",0o500);
  const result=Reflect.apply(spawn,this,argv);
  result.once("spawn",()=>mark("esbuild.ok","EXACT_ESBUILD_SERVICE_SPAWNED\n"));
  return result;
 }
 return Reflect.apply(spawn,this,argv);
};
module_.syncBuiltinESMExports();
precheck="LOADER_HOOK";
const load=module_._extensions[".node"];need(typeof load==="function");
module_._extensions[".node"]=function(mod,path){
 precheck="ROLLUP_PATH";need(path===R);pinned(R,2030680,"c3aedeb1740b7363287f97013b4e03e3485bf0a74c442e90862e8cf53c9144f5",0o400);
 let r;
 try{r=Reflect.apply(load,this,[mod,path]);}
 catch(e){const category=e&&e.code==="ERR_DLOPEN_FAILED"?"DLOPEN_FAILED":e&&e.code==="MODULE_NOT_FOUND"?"MODULE_NOT_FOUND":"OTHER";try{mark("rollup.error",category+"\n");}finally{throw e;}}
 mark("rollup.ok","EXACT_ROLLUP_ADDON_INITIALIZED\n");return r;
};


// Exact tagged Vitest 4.1.12 cac.ts start() banner then console.error(e).
// Only the main CLI process, not incidental fork/worker preloads.
function startupProjection(e,api){
 const refused=status=>({status,name:null,code:null,message_state:null,message_categories:[]});
 if(e===null||(typeof e!=="object"&&typeof e!=="function"))return refused("NON_NATIVE_REFUSED");
 if(api.isProxy(e))return refused("PROXY_REFUSED");
 if(!api.isNativeError(e))return refused("NON_NATIVE_REFUSED");
 // Only these ordinary own descriptors, never e.stack, e.cause, inherited
 // getters, custom toString/inspect, JSON.stringify(e), or arbitrary fields.
 const vals=api.create(null);
 for(const k of ["name","code","message"]){
  const d=api.desc(e,k);
  if(d!==undefined&&!api.hasOwn(d,"value"))return refused("ACCESSOR_REFUSED");
  vals[k]=d===undefined?undefined:d.value;
 }
 const names=["Error", "TypeError", "RangeError", "ReferenceError", "SyntaxError", "AggregateError", "EvalError", "URIError", "SystemError", "OTHER_NATIVE_ERROR"],codes=["ABSENT","OTHER_CODE","ABORT_ERR","E2BIG","EACCES","EADDRINUSE","EADDRNOTAVAIL","EAFNOSUPPORT","EAGAIN","EAI_ADDRFAMILY","EAI_AGAIN","EAI_BADFLAGS","EAI_BADHINTS","EAI_CANCELED","EAI_FAIL","EAI_FAMILY","EAI_MEMORY","EAI_NODATA","EAI_NONAME","EAI_OVERFLOW","EAI_PROTOCOL","EAI_SERVICE","EAI_SOCKTYPE","EALREADY","EBADF","EBUSY","ECANCELED","ECHARSET","ECONNABORTED","ECONNREFUSED","ECONNRESET","EDESTADDRREQ","EEXIST","EFAULT","EFBIG","EFTYPE","EHOSTDOWN","EHOSTUNREACH","EILSEQ","EINTR","EINVAL","EIO","EISCONN","EISDIR","ELOOP","EMFILE","EMLINK","EMSGSIZE","ENAMETOOLONG","ENETDOWN","ENETUNREACH","ENFILE","ENOBUFS","ENODATA","ENODEV","ENOENT","ENOEXEC","ENOMEM","ENONET","ENOPROTOOPT","ENOSPC","ENOSYS","ENOTCONN","ENOTDIR","ENOTEMPTY","ENOTSOCK","ENOTSUP","ENOTTY","ENXIO","EOF","EOVERFLOW","EPERM","EPIPE","EPROTO","EPROTONOSUPPORT","EPROTOTYPE","ERANGE","EREMOTEIO","EROFS","ERR_ACCESS_DENIED","ERR_AMBIGUOUS_ARGUMENT","ERR_ARG_NOT_ITERABLE","ERR_ASSERTION","ERR_ASYNC_CALLBACK","ERR_ASYNC_LOADER_REQUEST_NEVER_SETTLED","ERR_ASYNC_TYPE","ERR_BROTLI_COMPRESSION_FAILED","ERR_BROTLI_INVALID_PARAM","ERR_BUFFER_CONTEXT_NOT_AVAILABLE","ERR_BUFFER_OUT_OF_BOUNDS","ERR_BUFFER_TOO_LARGE","ERR_CANNOT_TRANSFER_OBJECT","ERR_CANNOT_WATCH_SIGINT","ERR_CHILD_CLOSED_BEFORE_REPLY","ERR_CHILD_PROCESS_IPC_REQUIRED","ERR_CHILD_PROCESS_STDIO_MAXBUFFER","ERR_CLOSED_MESSAGE_PORT","ERR_CONSOLE_WRITABLE_STREAM","ERR_CONSTRUCT_CALL_INVALID","ERR_CONSTRUCT_CALL_REQUIRED","ERR_CONTEXT_NOT_INITIALIZED","ERR_CPU_PROFILE_ALREADY_STARTED","ERR_CPU_PROFILE_NOT_STARTED","ERR_CPU_PROFILE_TOO_MANY","ERR_CPU_USAGE","ERR_CRYPTO_ARGON2_NOT_SUPPORTED","ERR_CRYPTO_CUSTOM_ENGINE_NOT_SUPPORTED","ERR_CRYPTO_ECDH_INVALID_FORMAT","ERR_CRYPTO_ECDH_INVALID_PUBLIC_KEY","ERR_CRYPTO_ENGINE_UNKNOWN","ERR_CRYPTO_FIPS_FORCED","ERR_CRYPTO_FIPS_UNAVAILABLE","ERR_CRYPTO_HASH_DIGEST_NO_UTF16","ERR_CRYPTO_HASH_FINALIZED","ERR_CRYPTO_HASH_UPDATE_FAILED","ERR_CRYPTO_INCOMPATIBLE_KEY","ERR_CRYPTO_INCOMPATIBLE_KEY_OPTIONS","ERR_CRYPTO_INITIALIZATION_FAILED","ERR_CRYPTO_INVALID_AUTH_TAG","ERR_CRYPTO_INVALID_COUNTER","ERR_CRYPTO_INVALID_CURVE","ERR_CRYPTO_INVALID_DIGEST","ERR_CRYPTO_INVALID_IV","ERR_CRYPTO_INVALID_JWK","ERR_CRYPTO_INVALID_KEYLEN","ERR_CRYPTO_INVALID_KEYPAIR","ERR_CRYPTO_INVALID_KEYTYPE","ERR_CRYPTO_INVALID_KEY_OBJECT_TYPE","ERR_CRYPTO_INVALID_MAC","ERR_CRYPTO_INVALID_MESSAGELEN","ERR_CRYPTO_INVALID_SCRYPT_PARAMS","ERR_CRYPTO_INVALID_STATE","ERR_CRYPTO_INVALID_TAG_LENGTH","ERR_CRYPTO_INVALID_X509_CERTIFICATE","ERR_CRYPTO_JOB_INIT_FAILED","ERR_CRYPTO_JWK_UNSUPPORTED_CURVE","ERR_CRYPTO_JWK_UNSUPPORTED_KEY_TYPE","ERR_CRYPTO_KEM_NOT_SUPPORTED","ERR_CRYPTO_MAC_FINALIZED","ERR_CRYPTO_MAC_NOT_SUPPORTED","ERR_CRYPTO_MAC_UPDATE_FAILED","ERR_CRYPTO_OPERATION_FAILED","ERR_CRYPTO_PBKDF2_ERROR","ERR_CRYPTO_SCRYPT_INVALID_PARAMETER","ERR_CRYPTO_SCRYPT_NOT_SUPPORTED","ERR_CRYPTO_SIGN_KEY_REQUIRED","ERR_CRYPTO_TIMING_SAFE_EQUAL_LENGTH","ERR_CRYPTO_UNKNOWN_CIPHER","ERR_CRYPTO_UNKNOWN_DH_GROUP","ERR_CRYPTO_UNSUPPORTED_OPERATION","ERR_DEBUGGER_ERROR","ERR_DEBUGGER_STARTUP_ERROR","ERR_DIR_CLOSED","ERR_DIR_CONCURRENT_OPERATION","ERR_DLOPEN_DISABLED","ERR_DLOPEN_FAILED","ERR_DNS_SET_SERVERS_FAILED","ERR_DOMAIN_CALLBACK_NOT_AVAILABLE","ERR_DOMAIN_CANNOT_SET_UNCAUGHT_EXCEPTION_CAPTURE","ERR_DUPLICATE_STARTUP_SNAPSHOT_MAIN_FUNCTION","ERR_ENCODING_INVALID_ENCODED_DATA","ERR_ENCODING_NOT_SUPPORTED","ERR_EVAL_ESM_CANNOT_PRINT","ERR_EVENT_RECURSION","ERR_EXECUTION_ENVIRONMENT_NOT_AVAILABLE","ERR_FALSY_VALUE_REJECTION","ERR_FEATURE_UNAVAILABLE_ON_PLATFORM","ERR_FFI_CALL_FAILED","ERR_FFI_INVALID_POINTER","ERR_FFI_LIBRARY_CLOSED","ERR_FS_CP_DIR_TO_NON_DIR","ERR_FS_CP_EEXIST","ERR_FS_CP_EINVAL","ERR_FS_CP_FIFO_PIPE","ERR_FS_CP_NON_DIR_TO_DIR","ERR_FS_CP_SOCKET","ERR_FS_CP_SYMLINK_TO_SUBDIRECTORY","ERR_FS_CP_UNKNOWN","ERR_FS_EISDIR","ERR_FS_FILE_TOO_LARGE","ERR_FS_INVALID_SYMLINK_TYPE","ERR_FS_WATCH_QUEUE_OVERFLOW","ERR_HEAP_PROFILE_HAVE_BEEN_STARTED","ERR_HEAP_PROFILE_NOT_STARTED","ERR_HTTP2_ALTSVC_INVALID_ORIGIN","ERR_HTTP2_ALTSVC_LENGTH","ERR_HTTP2_CONNECT_AUTHORITY","ERR_HTTP2_CONNECT_PATH","ERR_HTTP2_CONNECT_SCHEME","ERR_HTTP2_ERROR","ERR_HTTP2_FRAME_ERROR","ERR_HTTP2_GOAWAY_SESSION","ERR_HTTP2_HEADERS_AFTER_RESPOND","ERR_HTTP2_HEADERS_OBJECT","ERR_HTTP2_HEADERS_SENT","ERR_HTTP2_HEADER_REQUIRED","ERR_HTTP2_HEADER_SINGLE_VALUE","ERR_HTTP2_INFO_HEADERS_AFTER_RESPOND","ERR_HTTP2_INFO_STATUS_NOT_ALLOWED","ERR_HTTP2_INVALID_CONNECTION_HEADERS","ERR_HTTP2_INVALID_HEADER_VALUE","ERR_HTTP2_INVALID_INFO_STATUS","ERR_HTTP2_INVALID_ORIGIN","ERR_HTTP2_INVALID_PACKED_SETTINGS_LENGTH","ERR_HTTP2_INVALID_PSEUDOHEADER","ERR_HTTP2_INVALID_SESSION","ERR_HTTP2_INVALID_SETTING_VALUE","ERR_HTTP2_INVALID_STREAM","ERR_HTTP2_MAX_PENDING_SETTINGS_ACK","ERR_HTTP2_NESTED_PUSH","ERR_HTTP2_NO_MEM","ERR_HTTP2_NO_SOCKET_MANIPULATION","ERR_HTTP2_ORIGIN_LENGTH","ERR_HTTP2_OUT_OF_STREAMS","ERR_HTTP2_PAYLOAD_FORBIDDEN","ERR_HTTP2_PING_CANCEL","ERR_HTTP2_PING_LENGTH","ERR_HTTP2_PSEUDOHEADER_NOT_ALLOWED","ERR_HTTP2_PUSH_DISABLED","ERR_HTTP2_SEND_FILE","ERR_HTTP2_SEND_FILE_NOSEEK","ERR_HTTP2_SESSION_ERROR","ERR_HTTP2_SETTINGS_CANCEL","ERR_HTTP2_SOCKET_BOUND","ERR_HTTP2_SOCKET_UNBOUND","ERR_HTTP2_STATUS_101","ERR_HTTP2_STATUS_INVALID","ERR_HTTP2_STREAM_CANCEL","ERR_HTTP2_STREAM_CLOSED","ERR_HTTP2_STREAM_ERROR","ERR_HTTP2_STREAM_SELF_DEPENDENCY","ERR_HTTP2_TOO_MANY_CUSTOM_SETTINGS","ERR_HTTP2_TOO_MANY_INVALID_FRAMES","ERR_HTTP2_TOO_MANY_ORIGINS","ERR_HTTP2_TRAILERS_ALREADY_SENT","ERR_HTTP2_TRAILERS_NOT_READY","ERR_HTTP2_UNSUPPORTED_PROTOCOL","ERR_HTTP_BODY_NOT_ALLOWED","ERR_HTTP_CONTENT_LENGTH_MISMATCH","ERR_HTTP_HEADERS_SENT","ERR_HTTP_INVALID_CHAR","ERR_HTTP_INVALID_HEADER_VALUE","ERR_HTTP_INVALID_STATUS_CODE","ERR_HTTP_REQUEST_TIMEOUT","ERR_HTTP_SOCKET_ASSIGNED","ERR_HTTP_SOCKET_ENCODING","ERR_HTTP_TRAILER_INVALID","ERR_ILLEGAL_CONSTRUCTOR","ERR_IMPORT_ASSERTION_TYPE_FAILED","ERR_IMPORT_ASSERTION_TYPE_MISSING","ERR_IMPORT_ASSERTION_TYPE_UNSUPPORTED","ERR_IMPORT_ATTRIBUTE_MISSING","ERR_IMPORT_ATTRIBUTE_TYPE_INCOMPATIBLE","ERR_IMPORT_ATTRIBUTE_UNSUPPORTED","ERR_INCOMPATIBLE_OPTION_PAIR","ERR_INDEX_OUT_OF_RANGE","ERR_INPUT_TYPE_NOT_ALLOWED","ERR_INSPECTOR_ALREADY_ACTIVATED","ERR_INSPECTOR_ALREADY_CONNECTED","ERR_INSPECTOR_CLOSED","ERR_INSPECTOR_COMMAND","ERR_INSPECTOR_NOT_ACTIVE","ERR_INSPECTOR_NOT_AVAILABLE","ERR_INSPECTOR_NOT_CONNECTED","ERR_INSPECTOR_NOT_WORKER","ERR_INTERNAL_ASSERTION","ERR_INVALID_ADDRESS","ERR_INVALID_ADDRESS_FAMILY","ERR_INVALID_ARG_TYPE","ERR_INVALID_ARG_VALUE","ERR_INVALID_ASYNC_ID","ERR_INVALID_BUFFER_SIZE","ERR_INVALID_CHAR","ERR_INVALID_CURSOR_POS","ERR_INVALID_FD","ERR_INVALID_FD_TYPE","ERR_INVALID_FILE_URL_HOST","ERR_INVALID_FILE_URL_PATH","ERR_INVALID_HANDLE_TYPE","ERR_INVALID_HTTP_TOKEN","ERR_INVALID_INVOCATION","ERR_INVALID_IP_ADDRESS","ERR_INVALID_MIME_SYNTAX","ERR_INVALID_MODULE","ERR_INVALID_MODULE_SPECIFIER","ERR_INVALID_OBJECT_DEFINE_PROPERTY","ERR_INVALID_OPT_VALUE","ERR_INVALID_OPT_VALUE_ENCODING","ERR_INVALID_PACKAGE_CONFIG","ERR_INVALID_PACKAGE_TARGET","ERR_INVALID_PERFORMANCE_MARK","ERR_INVALID_PROTOCOL","ERR_INVALID_REPL_EVAL_CONFIG","ERR_INVALID_REPL_INPUT","ERR_INVALID_RETURN_PROPERTY","ERR_INVALID_RETURN_PROPERTY_VALUE","ERR_INVALID_RETURN_VALUE","ERR_INVALID_STATE","ERR_INVALID_SYNC_FORK_INPUT","ERR_INVALID_THIS","ERR_INVALID_TRANSFER_OBJECT","ERR_INVALID_TUPLE","ERR_INVALID_TYPESCRIPT_SYNTAX","ERR_INVALID_URI","ERR_INVALID_URL","ERR_INVALID_URL_PATTERN","ERR_INVALID_URL_SCHEME","ERR_IPC_CHANNEL_CLOSED","ERR_IPC_DISCONNECTED","ERR_IPC_ONE_PIPE","ERR_IPC_SYNC_FORK","ERR_IP_BLOCKED","ERR_LOADER_CHAIN_INCOMPLETE","ERR_LOAD_SQLITE_EXTENSION","ERR_MANIFEST_ASSERT_INTEGRITY","ERR_MANIFEST_DEPENDENCY_MISSING","ERR_MANIFEST_INTEGRITY_MISMATCH","ERR_MANIFEST_INVALID_RESOURCE_FIELD","ERR_MANIFEST_INVALID_SPECIFIER","ERR_MANIFEST_PARSE_POLICY","ERR_MANIFEST_TDZ","ERR_MANIFEST_UNKNOWN_ONERROR","ERR_MEMORY_ALLOCATION_FAILED","ERR_MESSAGE_TARGET_CONTEXT_UNAVAILABLE","ERR_METHOD_NOT_IMPLEMENTED","ERR_MISSING_ARGS","ERR_MISSING_MESSAGE_PORT_IN_TRANSFER_LIST","ERR_MISSING_OPTION","ERR_MISSING_PASSPHRASE","ERR_MISSING_PLATFORM_FOR_WORKER","ERR_MISSING_TRANSFERABLE_IN_TRANSFER_LIST","ERR_MODULE_LINK_MISMATCH","ERR_MODULE_NOT_FOUND","ERR_MODULE_NOT_INSTANTIATED","ERR_MULTIPLE_CALLBACK","ERR_NAPI_CONS_FUNCTION","ERR_NAPI_CONS_PROTOTYPE_OBJECT","ERR_NAPI_INVALID_DATAVIEW_ARGS","ERR_NAPI_INVALID_TYPEDARRAY_ALIGNMENT","ERR_NAPI_INVALID_TYPEDARRAY_LENGTH","ERR_NAPI_TSFN_CALL_JS","ERR_NAPI_TSFN_GET_UNDEFINED","ERR_NAPI_TSFN_START_IDLE_LOOP","ERR_NAPI_TSFN_STOP_IDLE_LOOP","ERR_NON_CONTEXT_AWARE_DISABLED","ERR_NOT_BUILDING_SNAPSHOT","ERR_NOT_IN_SINGLE_EXECUTABLE_APPLICATION","ERR_NOT_SUPPORTED_IN_SNAPSHOT","ERR_NO_CRYPTO","ERR_NO_ICU","ERR_NO_LONGER_SUPPORTED","ERR_NO_TEMPORAL","ERR_NO_TYPESCRIPT","ERR_OPERATION_FAILED","ERR_OPTIONS_BEFORE_BOOTSTRAPPING","ERR_OSSL_EVP_INVALID_DIGEST","ERR_OUTOFMEMORY","ERR_OUT_OF_RANGE","ERR_PACKAGE_IMPORT_NOT_DEFINED","ERR_PACKAGE_MAP_EXTERNAL_FILE","ERR_PACKAGE_MAP_INVALID","ERR_PACKAGE_MAP_KEY_NOT_FOUND","ERR_PACKAGE_PATH_NOT_EXPORTED","ERR_PARSE_ARGS_INVALID_OPTION_VALUE","ERR_PARSE_ARGS_UNEXPECTED_POSITIONAL","ERR_PARSE_ARGS_UNKNOWN_OPTION","ERR_PARSE_HISTORY_DATA","ERR_PERFORMANCE_INVALID_TIMESTAMP","ERR_PERFORMANCE_MEASURE_INVALID_OPTIONS","ERR_PROTO_ACCESS","ERR_PROXY_INVALID_CONFIG","ERR_PROXY_TUNNEL","ERR_QUIC_APPLICATION_ERROR","ERR_QUIC_CONNECTION_FAILED","ERR_QUIC_ENDPOINT_CLOSED","ERR_QUIC_OPEN_STREAM_FAILED","ERR_QUIC_STREAM_ABORTED","ERR_QUIC_STREAM_RESET","ERR_QUIC_TRANSPORT_ERROR","ERR_QUIC_VERSION_NEGOTIATION_ERROR","ERR_REQUIRE_ASYNC_MODULE","ERR_REQUIRE_CYCLE_MODULE","ERR_REQUIRE_ESM","ERR_REQUIRE_ESM_RACE_CONDITION","ERR_RX_MEMORY_NOT_SUPPORTED","ERR_SCRIPT_EXECUTION_INTERRUPTED","ERR_SCRIPT_EXECUTION_TIMEOUT","ERR_SERVER_ALREADY_LISTEN","ERR_SERVER_NOT_RUNNING","ERR_SINGLE_EXECUTABLE_APPLICATION_ASSET_NOT_FOUND","ERR_SOCKET_ALREADY_BOUND","ERR_SOCKET_BAD_BUFFER_SIZE","ERR_SOCKET_BAD_PORT","ERR_SOCKET_BAD_TYPE","ERR_SOCKET_BUFFER_SIZE","ERR_SOCKET_CANNOT_SEND","ERR_SOCKET_CLOSED","ERR_SOCKET_CLOSED_BEFORE_CONNECTION","ERR_SOCKET_CONNECTION_TIMEOUT","ERR_SOCKET_DGRAM_IS_CONNECTED","ERR_SOCKET_DGRAM_NOT_CONNECTED","ERR_SOCKET_DGRAM_NOT_RUNNING","ERR_SOCKET_HANDLE_ADOPTED","ERR_SOURCE_MAP_CORRUPT","ERR_SOURCE_MAP_MISSING_SOURCE","ERR_SOURCE_PHASE_NOT_DEFINED","ERR_SQLITE_ERROR","ERR_SRI_PARSE","ERR_STDERR_CLOSE","ERR_STDOUT_CLOSE","ERR_STREAM_ALREADY_FINISHED","ERR_STREAM_CANNOT_PIPE","ERR_STREAM_DESTROYED","ERR_STREAM_ITER_MISSING_FLAG","ERR_STREAM_NULL_VALUES","ERR_STREAM_PREMATURE_CLOSE","ERR_STREAM_PUSH_AFTER_EOF","ERR_STREAM_READ_NOT_IMPLEMENTED","ERR_STREAM_UNABLE_TO_PIPE","ERR_STREAM_UNSHIFT_AFTER_END_EVENT","ERR_STREAM_WRAP","ERR_STREAM_WRITE_AFTER_END","ERR_STRING_TOO_LONG","ERR_SYNTHETIC","ERR_SYSTEM_ERROR","ERR_TAP_LEXER_ERROR","ERR_TAP_PARSER_ERROR","ERR_TAP_VALIDATION_ERROR","ERR_TEST_FAILURE","ERR_THROTTLED","ERR_TLS_ALPN_CALLBACK_INVALID_RESULT","ERR_TLS_ALPN_CALLBACK_WITH_PROTOCOLS","ERR_TLS_CERT_ALTNAME_FORMAT","ERR_TLS_CERT_ALTNAME_INVALID","ERR_TLS_DH_PARAM_SIZE","ERR_TLS_HANDSHAKE_TIMEOUT","ERR_TLS_INVALID_CONTEXT","ERR_TLS_INVALID_PROTOCOL_METHOD","ERR_TLS_INVALID_PROTOCOL_VERSION","ERR_TLS_INVALID_STATE","ERR_TLS_PROTOCOL_VERSION_CONFLICT","ERR_TLS_PSK_SET_IDENTITY_HINT_FAILED","ERR_TLS_RENEGOTIATION_DISABLED","ERR_TLS_RENEGOTIATION_FAILED","ERR_TLS_RENEGOTIATION_UNSUPPORTED","ERR_TLS_REQUIRED_SERVER_NAME","ERR_TLS_SESSION_ATTACK","ERR_TLS_SNI_FROM_SERVER","ERR_TRACE_EVENTS_CATEGORY_REQUIRED","ERR_TRACE_EVENTS_UNAVAILABLE","ERR_TRAILING_JUNK_AFTER_STREAM_END","ERR_TRANSFERRING_EXTERNALIZED_SHAREDARRAYBUFFER","ERR_TRANSFORM_ALREADY_TRANSFORMING","ERR_TRANSFORM_WITH_LENGTH_0","ERR_TTY_INIT_FAILED","ERR_UNAVAILABLE_DURING_EXIT","ERR_UNCAUGHT_EXCEPTION_CAPTURE_ALREADY_SET","ERR_UNESCAPED_CHARACTERS","ERR_UNHANDLED_ERROR","ERR_UNKNOWN_BUILTIN_MODULE","ERR_UNKNOWN_CREDENTIAL","ERR_UNKNOWN_ENCODING","ERR_UNKNOWN_FILE_EXTENSION","ERR_UNKNOWN_MODULE_FORMAT","ERR_UNKNOWN_SIGNAL","ERR_UNKNOWN_STDIN_TYPE","ERR_UNKNOWN_STREAM_TYPE","ERR_UNSUPPORTED_DIR_IMPORT","ERR_UNSUPPORTED_ESM_URL_SCHEME","ERR_UNSUPPORTED_NODE_MODULES_TYPE_STRIPPING","ERR_UNSUPPORTED_RESOLVE_REQUEST","ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX","ERR_USE_AFTER_CLOSE","ERR_V8BREAKITERATOR","ERR_VALID_PERFORMANCE_ENTRY_TYPE","ERR_VALUE_OUT_OF_RANGE","ERR_VFS_INVALID_TARGET","ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING","ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING_FLAG","ERR_VM_MODULE_ALREADY_LINKED","ERR_VM_MODULE_CACHED_DATA_REJECTED","ERR_VM_MODULE_CANNOT_CREATE_CACHED_DATA","ERR_VM_MODULE_DIFFERENT_CONTEXT","ERR_VM_MODULE_LINKING_ERRORED","ERR_VM_MODULE_LINK_FAILURE","ERR_VM_MODULE_NOT_LINKED","ERR_VM_MODULE_NOT_MODULE","ERR_VM_MODULE_STATUS","ERR_WASI_ALREADY_STARTED","ERR_WASI_NOT_STARTED","ERR_WEBASSEMBLY_NOT_SUPPORTED","ERR_WEBASSEMBLY_RESPONSE","ERR_WORKER_HANDLE_NOT_TRANSFERABLE","ERR_WORKER_INIT_FAILED","ERR_WORKER_INVALID_EXEC_ARGV","ERR_WORKER_MESSAGING_ERRORED","ERR_WORKER_MESSAGING_FAILED","ERR_WORKER_MESSAGING_SAME_THREAD","ERR_WORKER_MESSAGING_TIMEOUT","ERR_WORKER_NOT_RUNNING","ERR_WORKER_OUT_OF_MEMORY","ERR_WORKER_PATH","ERR_WORKER_UNSERIALIZABLE_ERROR","ERR_WORKER_UNSUPPORTED_EXTENSION","ERR_WORKER_UNSUPPORTED_OPERATION","ERR_ZIP_ARCHIVE_TOO_LARGE","ERR_ZIP_ENTRY_CORRUPT","ERR_ZIP_ENTRY_NOT_FOUND","ERR_ZIP_ENTRY_TOO_LARGE","ERR_ZIP_INVALID_ARCHIVE","ERR_ZIP_NOT_WRITABLE","ERR_ZIP_UNSUPPORTED_FEATURE","ERR_ZLIB_BINDING_CLOSED","ERR_ZLIB_INITIALIZATION_FAILED","ERR_ZSTD_INVALID_PARAM","ESHUTDOWN","ESOCKTNOSUPPORT","ESPIPE","ESRCH","ETIMEDOUT","ETXTBSY","EUNATCH","EXDEV","MODULE_NOT_FOUND","UNKNOWN"];
 const proto=api.proto(e);let name=api.names.get(proto)||"OTHER_NATIVE_ERROR";
 if(vals.name!==undefined){
  if(typeof vals.name!=="string"||vals.name.length>64)return refused("SHAPE_REFUSED");
  name=names.includes(vals.name)?vals.name:"OTHER_NATIVE_ERROR";
 }
 let code="ABSENT";
 if(vals.code!==undefined){
  if(typeof vals.code!=="string"||vals.code.length>49)return refused("SHAPE_REFUSED");
  code=codes.includes(vals.code)&&vals.code!=="ABSENT"&&vals.code!=="OTHER_CODE"?vals.code:"OTHER_CODE";
 }
 if(vals.message!==undefined&&(typeof vals.message!=="string"||vals.message.length>2048))return refused("SHAPE_REFUSED");
 const rules=[["CONFIG_LOADER_VALUE",/^Unsupported configLoader:/i],["CONFIG_EXPORT_OBJECT",/^config must export or return an object[.]/i],["CONFIG_WRAPPER_CONTEXT",/^HOLD_QA_CACHE_CONTEXT$/i],["CONFIG_WRAPPER_SHAPE",/^HOLD_QA_CONFIG_SHAPE$/i],["CONFIG_FILE_LOAD",/failed to load config|error loading config/i],["VITEST_ROOT_PROJECT",/Root project is not initialized/i],["VITEST_NO_PROJECT",/Vitest wasn't able to resolve any project|No projects matched the filter/i],["VITEST_BEFORE_SERVER",/was called before the Vite server was established/i],["VITEST_WORKSPACE_REMOVED",/test[.]workspace.*removed in Vitest 4/i],["VITEST_BROWSER_CONFIG",/browser[.]instances|browser configuration/i],["VITEST_CONFIG_CONSTRAINT",/Cannot merge reports with --watch|Vitest standalone mode requires|You cannot use .*--no-file-parallelism/i],["DEPENDENCY_MISSING",/Cannot find (?:module|package|dependency)|Failed to resolve import|MISSING DEPENDENCY/i],["PACKAGE_EXPORTS",/Package subpath .*not defined by .exports.|Package import specifier .*not defined/i],["MODULE_FORMAT",/Unknown file extension|require[(][)] of ES Module|TypeScript syntax|require[(][)] cannot be used/i],["WORKER_EXEC_ARGV",/invalid execArgv|unsupported flag.*execArgv|worker.*invalid argument/i],["WORKER_IPC",/IPC channel|worker.*(?:exited|terminated|failed|connect)|failed to start (?:worker|fork)/i],["VITE_CACHE",/cacheDir|[.]vite-temp|cache integrity|cache directory/i],["FILESYSTEM",/permission denied|operation not permitted|read-only file system|no space left|no such file or directory|not a directory/i],["NETWORK_LISTEN",/listen E|WebSocket server error/i],["NATIVE_LOADER",/native module|shared object file|wrong ELF class|invalid ELF header/i],["PRELOAD",/^HOLD_QA_PRELOAD_/i],["REPORTER",/reporter|report file/i],["NO_TEST_FILES",/No test files found|No test suite found/i]],m=vals.message;
 const categories=m===undefined?[]:rules.filter(([,rx])=>rx.test(m)).map(([k])=>k);
 return {status:"NATIVE_ERROR_PROJECTED",name,code,message_state:m===undefined?"ABSENT":categories.length?"MATCHED":"UNMATCHED",message_categories:categories};
}

function startupSequence(api,note,strip){
 let state="WAIT_BANNER",pending=null,finished=false;
 const banner="\n"+"\u23af".repeat(7)+" Startup Error "+"\u23af".repeat(8);
 function isBanner(v){return typeof v==="string"&&v.length<=1024&&strip(v)===banner;}
 function ambiguous(){state="AMBIGUOUS";pending=null;}
 function observe(argv){
  if(finished)return;
  try{
   const exact=argv.length===1&&isBanner(argv[0]);
   if(exact){
    if(state!=="WAIT_BANNER")ambiguous();else state="WAIT_ERROR";
   }else if(state==="WAIT_ERROR"){
    if(argv.length!==1)ambiguous();
    else{pending=startupProjection(argv[0],api);state="WAIT_TRAILER";}
   }else if(state==="WAIT_TRAILER"){
    // Retain only after exact upstream third console.error('\n\n').
    if(argv.length!==1||argv[0]!=="\n\n")ambiguous();
    else state="CAPTURED";
   }
  }catch{ambiguous();}
 }
 function finalize(){
  if(finished)return;
  finished=true;
  // Exactly one selected outcome at the observed main process exit boundary.
  // No earlier write and no retry, including if the final write fails.
  const value=pending;pending=null;
  try{
   if(state==="CAPTURED")note("startup.error.json",JSON.stringify(value)+"\n");
   else if(state!=="WAIT_BANNER")note("startup.ambiguous","AMBIGUOUS_STARTUP_SEQUENCE\n");
  }catch{}
 }
 return {observe,finalize};
}
if(process.argv[1]==="/project/frontend/node_modules/vitest/vitest.mjs"){
 const originalError=console.error,apply=Reflect.apply,strip=util.stripVTControlCharacters;
 const api={isProxy:util.types.isProxy,isNativeError:util.types.isNativeError,desc:Object.getOwnPropertyDescriptor,hasOwn:Object.hasOwn,proto:Object.getPrototypeOf,create:Object.create,names:new Map([[Error.prototype,"Error"],[TypeError.prototype,"TypeError"],[RangeError.prototype,"RangeError"],[ReferenceError.prototype,"ReferenceError"],[SyntaxError.prototype,"SyntaxError"],[AggregateError.prototype,"AggregateError"],[EvalError.prototype,"EvalError"],[URIError.prototype,"URIError"]])};
 function note(name,body){try{mark(name,body);}catch{}} // observation cannot change forwarding
 const {observe,finalize}=startupSequence(api,note,strip);
 // Capture the registration before package code. Exit hook may be absent if
 // process terminates abnormally; no earlier diagnostic projection exists.
 try{apply(process.once,process,["exit",finalize]);}catch{}
 console.error=function(...argv){
  try{observe(argv);}catch{} // never intercept original result/error
  return apply(originalError,this,argv);
 };
}

mark("preload.ok","EXACT_QA_PRELOAD_READY\n");
