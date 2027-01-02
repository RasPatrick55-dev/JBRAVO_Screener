// Prospective native-only execution role. This file is NOT in static CI payload.
// Actual activation requires separately reviewed fresh owner/OCI/source/copy
// bindings; no runtime override. Package/native initialization is real code.
import fs from "node:fs";
import { PRIOR } from "./elf-static.mjs";
import crypto from "node:crypto";
import { spawnSync } from "node:child_process";

const ACTUAL_SEAL="d8cb99f66a8ba2551d09367b58350d23497e77fadb0297b307fd498cbc56249c";
const FIXED=[
 {leaf:"esbuild",bytes:11427952,sha256:"e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100",mode:0o500},
 {leaf:"rollup.node",bytes:2030680,sha256:"c3aedeb1740b7363287f97013b4e03e3485bf0a74c442e90862e8cf53c9144f5",mode:0o400}
];
let phase="ENTRY",gate=null,childExit=null,reportB64=null,rollupStatus="NOT_OBSERVED",diagnostic=null;
function need(x){if(!x)throw Error("NATIVE_ONLY_HOLD");}
const sha=b=>crypto.createHash("sha256").update(b).digest("hex"),hex=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
function eqKeys(x,n){need(x!==null&&typeof x==="object"&&!Array.isArray(x)&&JSON.stringify(Object.keys(x).sort())===JSON.stringify([...n].sort()));}
function guard(){if(gate)need(process.hrtime.bigint()<BigInt(gate.phase_end_ns)&&BigInt(Date.now())<BigInt(gate.wall_end_ms));}
function stable(a,b){return a.dev===b.dev&&a.ino===b.ino&&a.mode===b.mode&&a.size===b.size&&a.uid===b.uid&&a.gid===b.gid&&a.nlink===b.nlink&&a.mtimeNs===b.mtimeNs&&a.ctimeNs===b.ctimeNs;}
function readHeld(p,cap,pin,uid,gid,mode,id=null){
 guard();const before=fs.lstatSync(p,{bigint:true});
 need(before.isFile()&&before.uid===BigInt(uid)&&before.gid===BigInt(gid)&&(before.mode&0o777n)===BigInt(mode)&&before.nlink===1n&&before.size>0n&&before.size<=BigInt(cap));
 if(id!==null)need(before.dev.toString()===id[0]&&before.ino.toString()===id[1]);
 const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
 try{
  need(stable(before,fs.fstatSync(fd,{bigint:true})));const b=Buffer.alloc(Number(before.size));let n=0;
  while(n<b.length){guard();const k=fs.readSync(fd,b,n,Math.min(65536,b.length-n),n);need(k>0);n+=k;}
  need(fs.readSync(fd,Buffer.alloc(1),0,1,n)===0&&stable(before,fs.fstatSync(fd,{bigint:true}))&&stable(before,fs.lstatSync(p,{bigint:true}))&&sha(b)===pin);return {b,stat:before};
 }finally{fs.closeSync(fd);}
}
function proc(p,cap){
 guard();const fd=fs.openSync(p,fs.constants.O_RDONLY);
 try{const b=Buffer.alloc(cap+1);let n=0;while(n<b.length){guard();const k=fs.readSync(fd,b,n,b.length-n,null);if(k===0)break;n+=k;}need(n>0&&n<=cap&&b.subarray(0,n).every(c=>c<128));return b.subarray(0,n).toString("ascii");}finally{fs.closeSync(fd);}
}
const ROOT="/project/frontend",NM=ROOT+"/node_modules",E=NM+"/@esbuild/linux-x64/bin/esbuild",R=NM+"/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node";
function mounts(){
 const raw=proc("/proc/self/mountinfo",65536),wanted=new Map([["/review",false],[ROOT,false],[NM,false],[E,true],[R,true]]),got=new Map(),ids=new Set();let tmp=false;
 for(const line of raw.trimEnd().split("\n")){
  const t=line.split(" "),k=t.indexOf("-");need(t.every(Boolean)&&k>=6&&t.length===k+4&&/^[1-9][0-9]*$/.test(t[0])&&!ids.has(t[0]));ids.add(t[0]);const p=t[4];
  if(p.startsWith("/archive")||p.startsWith("/work")||p.startsWith("/review-native"))need(false);
  if(p==="/tmp"){
   const a=t[5].split(","),x=new Set(a);need(!tmp&&k===6&&t[k+1]==="tmpfs"&&a.length===x.size&&["rw","nosuid","nodev","noexec"].every(v=>x.has(v))&&!["ro","suid","dev","exec"].some(v=>x.has(v)));
   const st=fs.lstatSync("/tmp",{bigint:true}),v=fs.statfsSync("/tmp",{bigint:true});need(st.isDirectory()&&(st.mode&0o1777n)===0o1777n&&v.bsize*v.blocks===67108864n);tmp=true;
  }else if(p.startsWith("/tmp/"))need(false);
  if(p==="/review"||p.startsWith("/review/")||p.startsWith("/project")){
   need(wanted.has(p)&&!got.has(p)&&k===6);const a=t[5].split(","),x=new Set(a),exec=wanted.get(p);
   need(a.length===x.size&&["ro","nosuid","nodev"].every(v=>x.has(v))&&!["rw","suid","dev"].some(v=>x.has(v))&&(exec?!x.has("noexec"):x.has("noexec")&&!x.has("exec")));
   got.set(p,{mount:t[0],device:t[2]});
  }
 }
 need(got.size===5&&tmp);
 for(const [p,x] of got){const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);try{const i=proc("/proc/self/fdinfo/"+fd,4096),m=i.match(/^mnt_id:\s*([1-9][0-9]*)$/m);need(m&&m[1]===x.mount&&stable(fs.fstatSync(fd,{bigint:true}),fs.lstatSync(p,{bigint:true})));}finally{fs.closeSync(fd);}}
 const dev=got.get(NM).device;need(got.get(E).device===dev&&got.get(R).device===dev&&raw.trimEnd().split("\n").filter(l=>l.split(" ")[2]===dev).length===3);
 return sha(Buffer.from(raw,"ascii"));
}
function verifyImage(){
 const base="/usr/lib/x86_64-linux-gnu/";
 function trustedDir(p){const s=fs.lstatSync(p,{bigint:true});need(s.isDirectory()&&s.uid===0n&&s.gid===0n&&(s.mode&0o22n)===0n);}
 for(const p of ["/","/usr","/usr/lib","/usr/lib/x86_64-linux-gnu","/usr/local","/usr/local/bin","/etc"])trustedDir(p);
 function absent(p){try{fs.lstatSync(p);return false;}catch(e){if(e.code==="ENOENT")return true;throw e;}}
 function alias(p,target){const s=fs.lstatSync(p,{bigint:true});need(s.uid===0n&&s.gid===0n&&fs.realpathSync(p)===target);}
 alias("/lib","/usr/lib");need(absent("/etc/ld.so.preload"));
 for(const p of [base+"glibc-hwcaps","/lib/x86_64-linux-gnu/glibc-hwcaps"]){if(!absent(p)){const rp=fs.realpathSync(p);trustedDir(rp);need(fs.readdirSync(rp).length===0);}}
 const known=new Map(),seen=new Set();
 function capture(p,pin,n){
  guard();const s=fs.lstatSync(p,{bigint:true});need(s.isFile()&&s.uid===0n&&s.gid===0n&&(s.mode&0o22n)===0n&&s.nlink===1n&&s.size===BigInt(n));
  const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);const hash=crypto.createHash("sha256");
  try{need(stable(s,fs.fstatSync(fd,{bigint:true})));const b=Buffer.alloc(65536);let off=0;while(off<n){guard();const k=fs.readSync(fd,b,0,Math.min(b.length,n-off),off);need(k>0);hash.update(b.subarray(0,k));off+=k;}need(fs.readSync(fd,b,0,1,off)===0&&stable(s,fs.fstatSync(fd,{bigint:true}))&&stable(s,fs.lstatSync(p,{bigint:true}))&&hash.digest("hex")===pin);return s;}finally{fs.closeSync(fd);}
 }
 for(const r of PRIOR.providers){
  const p=r.name==="NODE_EXECUTABLE"?"/usr/local/bin/node":base+PRIOR.provider_paths[r.name];
  if(r.name==="NODE_EXECUTABLE"){need(fs.realpathSync(p)===p&&fs.readlinkSync("/proc/self/exe")===p);}
  else{alias(base+r.name,p);for(const alt of ["/usr/local/lib/"+r.name,"/usr/lib/"+r.name,"/lib/"+r.name])need(absent(alt));}
  const s=capture(p,r.sha256,r.bytes);const k={r,s};known.set(p,k);
  if(r.name==="NODE_EXECUTABLE")need(stable(s,fs.statSync("/proc/self/exe",{bigint:true})));
  else{known.set("/lib/x86_64-linux-gnu/"+r.name,k);known.set(base+r.name,k);if(r.name==="ld-linux-x86-64.so.2"){alias("/lib64/ld-linux-x86-64.so.2",p);known.set("/lib64/ld-linux-x86-64.so.2",k);}}
 }
 capture("/etc/ld.so.cache",PRIOR.ld_cache_sha256,PRIOR.ld_cache_bytes);
 const maps=proc("/proc/self/maps",524288);
 for(const line of maps.trimEnd().split("\n")){
  const m=line.match(/^[0-9a-f]+-[0-9a-f]+ [rwxps-]{4} [0-9a-f]+ ([0-9a-f]+):([0-9a-f]+) ([0-9]+)\s*(.*)$/);need(m);
  const o=known.get(m[4]);if(o){const d=o.s.dev,maj=Number(((d>>8n)&0xfffn)|((d>>32n)&0xfffff000n)),min=Number((d&0xffn)|((d>>12n)&0xffffff00n));need(maj===parseInt(m[1],16)&&min===parseInt(m[2],16)&&BigInt(m[3])===o.s.ino);seen.add(o.r.name);}
  else need(!m[4].includes(".so")&&!m[4].includes("(deleted)"));
 }
 need(PRIOR.providers.every(r=>seen.has(r.name)===r.mapped_in_node));
}

function observedStream(b){
 if(!Buffer.isBuffer(b)||b.length>65536)return null;
 const text=b.toString("utf8"); // bounded, no publication of text or matches
 const rules=[["PRELOAD_CONTEXT",/HOLD_QA_PRELOAD_CONTEXT/i],["PRELOAD_GATE_PIN",/HOLD_QA_PRELOAD_GATE_PIN/i],["PRELOAD_GATE_READ",/HOLD_QA_PRELOAD_GATE_READ/i],["PRELOAD_GATE_ROWS",/HOLD_QA_PRELOAD_GATE_ROWS/i],["PRELOAD_ESBUILD_FILE",/HOLD_QA_PRELOAD_ESBUILD_FILE/i],["PRELOAD_ROLLUP_FILE",/HOLD_QA_PRELOAD_ROLLUP_FILE/i],["PRELOAD_MARKER_IO",/HOLD_QA_PRELOAD_MARKER_IO/i],["PRELOAD_SPAWN_FORBIDDEN",/HOLD_QA_PRELOAD_SPAWN_FORBIDDEN/i],["PRELOAD_SPAWN_ARGS",/HOLD_QA_PRELOAD_SPAWN_ARGS/i],["PRELOAD_SPAWN_OPTIONS",/HOLD_QA_PRELOAD_SPAWN_OPTIONS/i],["PRELOAD_LOADER_HOOK",/HOLD_QA_PRELOAD_LOADER_HOOK/i],["PRELOAD_ROLLUP_PATH",/HOLD_QA_PRELOAD_ROLLUP_PATH/i],["CACHE_CONTEXT",/HOLD_QA_CACHE_CONTEXT/i],["CACHE_CONFIG_SHAPE",/HOLD_QA_CONFIG_SHAPE/i],["CONFIG_LOAD",/failed to load config|error loading config|failed to resolve config/i],["CLI_UNKNOWN_OPTION",/Unknown option|CACError|Unknown command/i],["MODULE_NOT_FOUND",/ERR_MODULE_NOT_FOUND|MODULE_NOT_FOUND|Cannot find (?:module|package)|Failed to resolve import/i],["PACKAGE_EXPORTS",/ERR_PACKAGE_PATH_NOT_EXPORTED|ERR_PACKAGE_IMPORT_NOT_DEFINED/i],["MODULE_FORMAT",/ERR_REQUIRE_ESM|ERR_UNKNOWN_FILE_EXTENSION|ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX|ERR_REQUIRE_ASYNC_MODULE/i],["DEPENDENCY_INSTALL_REQUEST",/MISSING DEPENDENCY|Do you want to install|Cannot find dependency/i],["PERMISSION",/\bEACCES\b|\bEPERM\b|Permission denied|Operation not permitted/i],["READONLY_FILESYSTEM",/\bEROFS\b|read-only file system/i],["STORAGE_LIMIT",/\bENOSPC\b|\bEDQUOT\b|\bENOBUFS\b/i],["FILE_PATH",/\bENOENT\b|\bENOTDIR\b/i],["WORKER_IPC",/ERR_IPC_CHANNEL_CLOSED|ERR_WORKER_INIT_FAILED|ERR_WORKER_OUT_OF_MEMORY|Worker exited|Worker terminated|Failed to start (?:worker|fork)|Failed to connect to worker/i],["LISTEN",/\blisten E(?:ACCES|PERM|ADDRINUSE|ADDRNOTAVAIL)\b|\bWebSocket error\b/i],["NO_TEST_FILES",/No test files found|No test suite found/i],["REPORTER",/Failed to load (?:custom )?reporter|Error (?:while )?(?:writing|saving) (?:the )?report|reporter.*(?:failed|error)/i],["NATIVE_LOADER",/ERR_DLOPEN_FAILED|Cannot open shared object file|wrong ELF class|invalid ELF header/i],["SYNTAX_ERROR",/\bSyntaxError\b/i],["TYPE_ERROR",/\bTypeError\b/i],["REFERENCE_ERROR",/\bReferenceError\b/i],["VITEST_STARTUP_ERROR",/Startup Error|Vitest failed to start/i],["TEST_FAILURE_TEXT",/Failed Tests|Test Files.*failed|AssertionError/i]];
 const cats=rules.filter(([,re])=>re.test(text)).map(([k])=>k);
 return {bytes:b.length,sha256:sha(b),categories:cats};
}
function spawnError(e){
 if(!e)return "NONE";
 const k=e.code;return ["ETIMEDOUT","ENOBUFS","EACCES","EPERM","ENOENT","EINVAL","EAGAIN","ENOMEM"].includes(k)?k:"OTHER";
}
function childSignal(s){return s===null?"NONE":["SIGTERM","SIGKILL","SIGABRT","SIGSEGV","SIGILL","SIGBUS"].includes(s)?s:"OTHER";}

function startupStackOrigins(b){
 if(!Buffer.isBuffer(b)||b.length>65536)return null;
 const seen=new Set(),lines=b.toString("utf8").split("\n");
 for(const line of lines){
  if(!/^\s+at\s/.test(line)||line.length>4096)continue;
  const p=line;
  if(p.includes("/review/qa-cache.mjs"))seen.add("CONFIG_WRAPPER");
  else if(p.includes("/project/frontend/vite.config.ts"))seen.add("PROJECT_CONFIG");
  else if(p.includes("/project/frontend/node_modules/vitest/")||p.includes("/project/frontend/node_modules/@vitest/"))seen.add("VITEST");
  else if(p.includes("/project/frontend/node_modules/vite/"))seen.add("VITE");
  else if(p.includes("/project/frontend/node_modules/@vitejs/plugin-react/"))seen.add("PLUGIN_REACT");
  else if(p.includes("/project/frontend/node_modules/esbuild/"))seen.add("ESBUILD");
  else if(p.includes("/project/frontend/node_modules/rollup/"))seen.add("ROLLUP");
  else if(p.includes("/project/frontend/node_modules/"))seen.add("OTHER_SELECTED_PACKAGE");
  else if(p.includes("node:internal/"))seen.add("NODE_INTERNAL");
  else seen.add("OTHER_FRAME");
 }
 return ["CONFIG_WRAPPER", "PROJECT_CONFIG", "VITEST", "VITE", "PLUGIN_REACT", "ESBUILD", "ROLLUP", "OTHER_SELECTED_PACKAGE", "NODE_INTERNAL", "OTHER_FRAME"].filter(k=>seen.has(k));
}

function run(g){
 eqKeys(g,["policy_sha256","run_sha256","claim_sha256","static_sha256","native_qualification_sha256","copy_sha256","tree_receipt_sha256","source_dirs","source_files","copy_root","backing","wrapper_sha256","service_sha256","nonce","node_napi","node_modules_abi","phase_end_ns","wall_end_ms","rows","authority"]);
 need(typeof ACTUAL_SEAL==="string"&&hex(ACTUAL_SEAL)&&g.policy_sha256===ACTUAL_SEAL&&g.authority===false&&["run_sha256","claim_sha256","static_sha256","native_qualification_sha256","copy_sha256","tree_receipt_sha256","wrapper_sha256","service_sha256","nonce"].every(k=>hex(g[k]))&&/^[1-9][0-9]{0,19}$/.test(g.phase_end_ns)&&/^[1-9][0-9]{0,19}$/.test(g.wall_end_ms));
 gate=g;guard();need(g.static_sha256===PRIOR.prior_terminal_sha256&&g.native_qualification_sha256==="0686c72a9d17136c5ab25db276d327bb8042b00023ba7221db809ec5029786dc"&&g.node_napi===PRIOR.node_napi&&g.node_modules_abi===PRIOR.node_modules_abi);
 need(process.version==="v26.15.1"&&process.execPath==="/usr/local/bin/node"&&process.platform==="linux"&&process.arch==="x64"&&process.getuid()===65532&&process.geteuid()===65532&&process.getgid()===65532&&process.getegid()===65532&&process.getgroups().every(x=>x===65532)&&process.cwd()===ROOT&&process.versions.napi===g.node_napi&&process.versions.modules===g.node_modules_abi);
 need(JSON.stringify(process.execArgv)===JSON.stringify(["--no-global-search-paths"])&&process.argv.length===3&&process.argv[0]==="/usr/local/bin/node"&&process.argv[1]==="/review/resolve-only.mjs"&&hex(process.argv[2])&&!process.stdin.isTTY&&!process.stdout.isTTY&&!process.stderr.isTTY);
 const scratch="/tmp/jbravo-qa-"+g.nonce,env={HOME:scratch,TMPDIR:scratch,PATH:"/usr/local/bin:/usr/bin:/bin",LANG:"C.UTF-8",CI:"1",NODE_DISABLE_COMPILE_CACHE:"1",ESBUILD_BINARY_PATH:E};
 eqKeys(process.env,Object.keys(env));need(Object.keys(env).every(k=>process.env[k]===env[k]));
 const status=proc("/proc/self/status",16384),field=k=>{const a=status.split("\n").filter(s=>s.startsWith(k+":"));need(a.length===1);return a[0].slice(k.length+1).trim();};
 need(field("NoNewPrivs")==="1"&&field("Seccomp")==="2"&&["CapEff","CapBnd","CapPrm","CapAmb","CapInh"].every(k=>/^0+$/.test(field(k))));
 phase="IMAGE_RECHECK";verifyImage();
 phase="MOUNTS";const before=mounts();need(Array.isArray(g.rows)&&g.rows.length===2);
 function native(){for(let i=0;i<2;i++){const f=FIXED[i],r=g.rows[i];eqKeys(r,["leaf","bytes","sha256","mode","copy_id"]);need(r.leaf===f.leaf&&r.bytes===f.bytes&&r.sha256===f.sha256&&r.mode===f.mode&&Array.isArray(r.copy_id)&&r.copy_id.length===2);need(readHeld(i?R:E,f.bytes,f.sha256,65532,65532,f.mode,r.copy_id).b.length===f.bytes);}}
 function source(){
  need(Array.isArray(g.source_files)&&g.source_files.length===18&&Array.isArray(g.source_dirs)&&g.source_dirs.length>0&&g.source_dirs.length<64);
  function safe(p){return typeof p==="string"&&!p.startsWith("/")&&p.split("/").every(c=>/^[A-Za-z0-9_@.+-]+$/.test(c)&&c!=="."&&c!=="..");}
  for(const x of g.source_dirs){need(x.path===""||safe(x.path));const p=x.path?ROOT+"/"+x.path:ROOT,s=fs.lstatSync(p,{bigint:true});need(s.isDirectory()&&s.uid===0n&&s.gid===0n&&(s.mode&0o777n)===0o555n&&s.dev.toString()===x.device&&s.ino.toString()===x.inode);}
  for(const x of g.source_files){need(safe(x.path)&&readHeld(ROOT+"/"+x.path,x.size,x.sha256,0,0,0o444,[x.device,x.inode]).b.length===x.size);}
  need(Array.isArray(g.backing)&&g.backing.length===4);const n=fs.lstatSync(NM,{bigint:true});need(n.isDirectory()&&n.uid===65532n&&n.gid===65532n&&(n.mode&0o777n)===0o500n&&n.dev.toString()===g.backing[2]&&n.ino.toString()===g.backing[3]);
  readHeld("/review/qa-cache.mjs",20636,g.wrapper_sha256,0,0,0o444);readHeld("/review/qa-service.cjs",26662,g.service_sha256,0,0,0o444);
 }
 phase="LEAF_PRECHECK";native();source();need(mounts()===before);
 phase="SCRATCH";guard();need(fs.readdirSync("/tmp").length===0);fs.mkdirSync(scratch,{mode:0o700});const sd=fs.lstatSync(scratch,{bigint:true});need(sd.isDirectory()&&sd.uid===65532n&&sd.gid===65532n&&(sd.mode&0o777n)===0o700n&&fs.readdirSync(scratch).length===0);need(mounts()===before);
 function readLocal(name,cap,mode=null){
  guard();const p=scratch+"/"+name;const initial=fs.lstatSync(p,{bigint:true});need(initial.isFile()&&initial.uid===65532n&&initial.gid===65532n&&initial.nlink===1n&&initial.dev===sd.dev&&initial.size>0n&&initial.size<=BigInt(cap)&&(mode===null||(initial.mode&0o777n)===BigInt(mode))&&(initial.mode&0o022n)===0n);
  const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW|fs.constants.O_NONBLOCK);try{need(stable(initial,fs.fstatSync(fd,{bigint:true})));const b=Buffer.alloc(Number(initial.size));let k=0;while(k<b.length){guard();const n=fs.readSync(fd,b,k,b.length-k,k);need(n>0);k+=n;}need(fs.readSync(fd,Buffer.alloc(1),0,1,k)===0&&stable(initial,fs.fstatSync(fd,{bigint:true}))&&stable(initial,fs.lstatSync(p,{bigint:true})));return b;}finally{fs.closeSync(fd);}
 }
 phase="VITEST";guard();need(process.hrtime.bigint()+95000000000n<BigInt(g.phase_end_ns)&&BigInt(Date.now())+95000n<BigInt(g.wall_end_ms));
 const args=["--no-global-search-paths","--require","/review/qa-service.cjs",NM+"/vitest/vitest.mjs","run","--config=/review/qa-cache.mjs","--configLoader=native","--no-cache","--no-file-parallelism","--maxWorkers=1","--pool=forks","--retry=0","--reporter=json","--outputFile="+scratch+"/report.json",ROOT+"/src/components/screener/pricingSummary.test.ts",ROOT+"/qa/ScreenerPricingLifecycle.test.tsx"];
 const p=spawnSync("/usr/local/bin/node",args,{cwd:ROOT,env:{...env,QA_GATE_SHA:process.argv[2]},stdio:["ignore","pipe","pipe"],shell:false,timeout:80000,killSignal:"SIGTERM",maxBuffer:65536,encoding:"buffer"});
 childExit=Number.isInteger(p.status)&&p.status>=0&&p.status<=255?p.status:null;
 diagnostic={stdout:observedStream(p.stdout),stderr:observedStream(p.stderr),spawn_error:spawnError(p.error),signal:childSignal(p.signal),report_state:"NOT_OBSERVED",preload_marker:"NOT_OBSERVED",esbuild_marker:"NOT_OBSERVED",rollup_marker:"NOT_OBSERVED",rollup_error_marker:"NOT_OBSERVED",config_entry_marker:"NOT_OBSERVED",config_return_marker:"NOT_OBSERVED",startup_error_marker:"NOT_OBSERVED",startup_ambiguous_marker:"NOT_OBSERVED",startup_error_b64:null,worker_error_marker:"NOT_OBSERVED",worker_error_b64:null,stack_origins:startupStackOrigins(p.stderr)};
 phase="REPORT";guard();
 function stableScratch(){guard();const cur=fs.lstatSync(scratch,{bigint:true});need(cur.isDirectory()&&cur.dev===sd.dev&&cur.ino===sd.ino&&cur.uid===sd.uid&&cur.gid===sd.gid&&cur.mode===sd.mode&&mounts()===before);guard();}
 function localState(name,cap,mode,expected){
  const refused={state:"READ_REFUSED",body:null},path=scratch+"/"+name;
  try{
   stableScratch();let initial;
   try{initial=fs.lstatSync(path,{bigint:true});}
   catch(e){
    if(!e||e.code!=="ENOENT")return refused;
    // Only initial named ENOENT, same held private root/mount; a second
    // absent read must agree. Any appearance or custody drift is refusal.
    stableScratch();
    try{fs.lstatSync(path,{bigint:true});return refused;}
    catch(second){if(!second||second.code!=="ENOENT")return refused;}
    stableScratch();return {state:"ABSENT",body:null};
   }
   const b=readLocal(name,cap,mode);
   // Initial named existence followed by ENOENT, replacement, short read
   // or other discrepancy can never become an ABSENT marker.
   stableScratch();need(stable(initial,fs.lstatSync(path,{bigint:true})));
   if(expected!==null&&!b.equals(Buffer.from(expected)))return refused;
   return {state:"EXACT_PRESENT",body:b};
  }catch{return refused;}
 }
 const report=localState("report.json",65536,null,null);diagnostic.report_state=report.state;if(report.body!==null)reportB64=report.body.toString("base64");
 diagnostic.preload_marker=localState("preload.ok",64,0o600,"EXACT_QA_PRELOAD_READY\n").state;
 diagnostic.esbuild_marker=localState("esbuild.ok",64,0o600,"EXACT_ESBUILD_SERVICE_SPAWNED\n").state;
 diagnostic.rollup_marker=localState("rollup.ok",64,0o600,"EXACT_ROLLUP_ADDON_INITIALIZED\n").state;
 diagnostic.config_entry_marker=localState("config-entry.ok",64,0o600,"EXACT_CONFIG_WRAPPER_ENTERED\n").state;
 diagnostic.config_return_marker=localState("config-return.ok",64,0o600,"EXACT_ORIGINAL_CONFIG_IMPORT_RETURNED\n").state;
 diagnostic.startup_ambiguous_marker=localState("startup.ambiguous",64,0o600,"AMBIGUOUS_STARTUP_SEQUENCE\n").state;
 const startup=localState("startup.error.json",4096,0o600,null);diagnostic.startup_error_marker=startup.state;
 if(startup.body!==null)diagnostic.startup_error_b64=startup.body.toString("base64");
 const worker=localState("worker-errors.json",8192,0o600,null);diagnostic.worker_error_marker=worker.state;
 if(worker.body!==null)diagnostic.worker_error_b64=worker.body.toString("base64");
 const errorMarker=localState("rollup.error",32,0o600,null);diagnostic.rollup_error_marker=errorMarker.state;
 if(errorMarker.body!==null){const e=errorMarker.body.toString("ascii");if(["DLOPEN_FAILED\n","MODULE_NOT_FOUND\n","OTHER\n"].includes(e))rollupStatus=e.slice(0,-1);else diagnostic.rollup_error_marker="READ_REFUSED";}
 need(!p.error&&p.status===0&&p.signal===null&&reportB64!==null&&rollupStatus==="NOT_OBSERVED"&&diagnostic.rollup_error_marker==="ABSENT");
 phase="SERVICE";need(diagnostic.esbuild_marker==="EXACT_PRESENT"&&diagnostic.rollup_marker==="EXACT_PRESENT"&&readLocal("esbuild.ok",64,0o600).equals(Buffer.from("EXACT_ESBUILD_SERVICE_SPAWNED\n"))&&readLocal("rollup.ok",64,0o600).equals(Buffer.from("EXACT_ROLLUP_ADDON_INITIALIZED\n")));
 phase="READBACK";native();source();need(mounts()===before); // scratch mtime expected to change; identity below.
 const sa=fs.lstatSync(scratch,{bigint:true});need(fs.readdirSync("/tmp").length===1&&fs.readdirSync("/tmp")[0]===scratch.slice(5)&&sa.dev===sd.dev&&sa.ino===sd.ino&&sa.uid===sd.uid&&sa.gid===sd.gid&&sa.mode===sd.mode&&mounts()===before);guard();
 process.stdout.write(JSON.stringify({schema:"DIRECT_FRONTEND_QA_OBSERVATION_R001",run_sha256:g.run_sha256,claim_sha256:g.claim_sha256,static_sha256:g.static_sha256,native_qualification_sha256:g.native_qualification_sha256,copy_sha256:g.copy_sha256,tree_receipt_sha256:g.tree_receipt_sha256,report_b64:reportB64,esbuild_service_spawn_observed:true,rollup_loader_returned:true,vitest_exit:0,authority:false})+"\n");
}
if(ACTUAL_SEAL===null){process.stdout.write('{"status":"QA_UNBOUND","authority":false}\n');process.exitCode=2;}
else{try{need(process.argv.length===3&&hex(process.argv[2]));const g=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(readHeld("/review/ROLE_GATE.json",65536,process.argv[2],0,0,0o444).b));run(g);}catch{process.stdout.write(JSON.stringify({status:"QA_HOLD_NO_RETRY",phase,child_exit:childExit,rollup_status:rollupStatus,report_b64:reportB64,diagnostic,authority:false})+"\n");process.exitCode=2;}}
