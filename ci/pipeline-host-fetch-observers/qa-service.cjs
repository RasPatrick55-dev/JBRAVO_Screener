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
 const names=["Error", "TypeError", "RangeError", "ReferenceError", "SyntaxError", "AggregateError", "EvalError", "URIError", "OTHER_NATIVE_ERROR"],codes=["ABSENT", "OTHER_CODE", "ERR_MODULE_NOT_FOUND", "MODULE_NOT_FOUND", "ERR_PACKAGE_PATH_NOT_EXPORTED", "ERR_PACKAGE_IMPORT_NOT_DEFINED", "ERR_REQUIRE_ESM", "ERR_UNKNOWN_FILE_EXTENSION", "ERR_REQUIRE_ASYNC_MODULE", "ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX", "ERR_WORKER_INVALID_EXEC_ARGV", "ERR_WORKER_INIT_FAILED", "ERR_IPC_CHANNEL_CLOSED", "ERR_DLOPEN_FAILED", "ERR_INVALID_ARG_VALUE", "ERR_INVALID_ARG_TYPE", "ERR_SOCKET_BAD_PORT", "ERR_UNHANDLED_ERROR", "EACCES", "EPERM", "EROFS", "ENOENT", "ENOTDIR", "ENOSPC", "ENOBUFS", "EADDRINUSE", "EADDRNOTAVAIL", "EAGAIN", "ENOMEM", "EINVAL"];
 const proto=api.proto(e);let name=api.names.get(proto)||"OTHER_NATIVE_ERROR";
 if(vals.name!==undefined){
  if(typeof vals.name!=="string"||vals.name.length>64)return refused("SHAPE_REFUSED");
  name=names.includes(vals.name)?vals.name:"OTHER_NATIVE_ERROR";
 }
 let code="ABSENT";
 if(vals.code!==undefined){
  if(typeof vals.code!=="string"||vals.code.length>128)return refused("SHAPE_REFUSED");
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
