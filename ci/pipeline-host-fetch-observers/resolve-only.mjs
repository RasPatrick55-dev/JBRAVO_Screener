// Prospective native-only execution role. This file is NOT in static CI payload.
// Actual activation requires separately reviewed fresh owner/OCI/source/copy
// bindings; no runtime override. Package/native initialization is real code.
import fs from "node:fs";
import { PRIOR } from "./elf-static.mjs";
import crypto from "node:crypto";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
const ACTUAL_SEAL="25fa8dac493b73aa45ab0253fe1b37febd5071dda7f3e3d3d6004418491ef916";
const FIXED=[
 {leaf:"esbuild",bytes:11427952,sha256:"e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100",mode:0o500},
 {leaf:"rollup.node",bytes:2030680,sha256:"c3aedeb1740b7363287f97013b4e03e3485bf0a74c442e90862e8cf53c9144f5",mode:0o400}
];
let phase="ENTRY",gate=null;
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
function mounts(){
 const raw=proc("/proc/self/mountinfo",65536),wanted=new Map([["/review",false],["/review-native",false],["/review-native/esbuild",true],["/review-native/rollup.node",true]]),got=new Map(),ids=new Set();
 for(const line of raw.trimEnd().split("\n")){
  const t=line.split(" "),k=t.indexOf("-");need(t.every(Boolean)&&k>=6&&t.length===k+4&&/^[1-9][0-9]*$/.test(t[0])&&!ids.has(t[0]));ids.add(t[0]);
  const p=t[4];if(p.startsWith("/project")||p.startsWith("/archive")||p.startsWith("/work"))need(false);
  if(p==="/review"||p.startsWith("/review/")||p==="/review-native"||p.startsWith("/review-native/")){
   need(wanted.has(p)&&!got.has(p)&&k===6);
   const a=t[5].split(","),x=new Set(a),exec=wanted.get(p);
   need(a.length===x.size&&["ro","nosuid","nodev"].every(v=>x.has(v))&&!["rw","suid","dev"].some(v=>x.has(v))&&(exec?!x.has("noexec"):x.has("noexec")&&!x.has("exec")));
   got.set(p,{mount:t[0],device:t[2]});
  }
 }
 need(got.size===4);
 for(const [p,x] of got){
  const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
  try{const i=proc("/proc/self/fdinfo/"+fd,4096),m=i.match(/^mnt_id:\s*([1-9][0-9]*)$/m);need(m&&m[1]===x.mount&&stable(fs.fstatSync(fd,{bigint:true}),fs.lstatSync(p,{bigint:true})));}finally{fs.closeSync(fd);}
 }
 const dev=got.get("/review-native").device;need(got.get("/review-native/esbuild").device===dev&&got.get("/review-native/rollup.node").device===dev&&raw.trimEnd().split("\n").filter(l=>l.split(" ")[2]===dev).length===3);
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

function run(g){
 eqKeys(g,["policy_sha256","run_sha256","claim_sha256","static_sha256","copy_sha256","tree_receipt_sha256","nonce","node_napi","node_modules_abi","phase_end_ns","wall_end_ms","rows","authority"]);
 need(typeof ACTUAL_SEAL==="string"&&hex(ACTUAL_SEAL)&&g.policy_sha256===ACTUAL_SEAL&&g.authority===false&&["run_sha256","claim_sha256","static_sha256","copy_sha256","tree_receipt_sha256","nonce"].every(k=>hex(g[k]))&&/^[1-9][0-9]{0,19}$/.test(g.phase_end_ns)&&/^[1-9][0-9]{0,19}$/.test(g.wall_end_ms));
 gate=g;guard();
 need(process.version==="v26.15.1"&&process.execPath==="/usr/local/bin/node"&&process.platform==="linux"&&process.arch==="x64"&&process.getuid()===65532&&process.geteuid()===65532&&process.getgid()===65532&&process.getegid()===65532&&process.getgroups().every(x=>x===65532)&&process.cwd()==="/review"&&process.versions.napi===g.node_napi&&process.versions.modules===g.node_modules_abi);
 need(JSON.stringify(process.execArgv)===JSON.stringify(["--no-global-search-paths"])&&process.argv.length===3&&process.argv[0]==="/usr/local/bin/node"&&process.argv[1]==="/review/resolve-only.mjs"&&hex(process.argv[2])&&!process.stdin.isTTY&&!process.stdout.isTTY&&!process.stderr.isTTY);
 const scratch="/tmp/jbravo-native-"+g.nonce,env={HOME:scratch,TMPDIR:scratch,PATH:"/usr/local/bin:/usr/bin:/bin",LANG:"C.UTF-8",CI:"1",NODE_DISABLE_COMPILE_CACHE:"1"};
 eqKeys(process.env,Object.keys(env));need(Object.keys(env).every(k=>process.env[k]===env[k]));
 const status=proc("/proc/self/status",16384),field=k=>{const a=status.split("\n").filter(s=>s.startsWith(k+":"));need(a.length===1);return a[0].slice(k.length+1).trim();};
 need(field("NoNewPrivs")==="1"&&field("Seccomp")==="2"&&["CapEff","CapBnd","CapPrm","CapAmb","CapInh"].every(k=>/^0+$/.test(field(k))));
 need(g.static_sha256===PRIOR.prior_terminal_sha256&&g.node_napi===PRIOR.node_napi&&g.node_modules_abi===PRIOR.node_modules_abi);
 phase="IMAGE_RECHECK";verifyImage();
 phase="MOUNTS";const before=mounts();need(Array.isArray(g.rows)&&g.rows.length===2);
 function verify(i){const f=FIXED[i],r=g.rows[i];eqKeys(r,["leaf","bytes","sha256","mode","copy_id"]);need(r.leaf===f.leaf&&r.bytes===f.bytes&&r.sha256===f.sha256&&r.mode===f.mode&&Array.isArray(r.copy_id)&&r.copy_id.length===2&&r.copy_id.every(x=>typeof x==="string"&&/^[1-9][0-9]{0,19}$/.test(x)));const p="/review-native/"+f.leaf,v=readHeld(p,f.bytes,f.sha256,65532,65532,f.mode,r.copy_id);need(v.b.length===f.bytes);}
 phase="LEAF_PRECHECK";verify(0);verify(1);need(mounts()===before);guard();
 // Future explicitly owner-adopted native binary execution ONLY.
 phase="ESBUILD_VERSION";guard();need(process.hrtime.bigint()+15000000000n<BigInt(g.phase_end_ns)&&BigInt(Date.now())+15000n<BigInt(g.wall_end_ms));const p=spawnSync("/review-native/esbuild",["--version"],{cwd:"/review",env,stdio:["ignore","pipe","pipe"],shell:false,timeout:10000,killSignal:"SIGTERM",maxBuffer:1024,encoding:"buffer"});
 need(!p.error&&p.status===0&&p.signal===null&&Buffer.isBuffer(p.stdout)&&p.stdout.equals(Buffer.from("0.28.2\n"))&&Buffer.isBuffer(p.stderr)&&p.stderr.length===0);
 phase="ROLLUP_PRECHECK";guard();verify(0);verify(1);need(mounts()===before);
 // Future explicitly owner-adopted addon initialization ONLY, no calls to
 // addon exports, no package JS import or package-root fallback.
 phase="ROLLUP_INITIALIZATION";guard();need(process.hrtime.bigint()+10000000000n<BigInt(g.phase_end_ns)&&BigInt(Date.now())+10000n<BigInt(g.wall_end_ms));const req=createRequire("/review/resolve-only.mjs");need(req.resolve("/review-native/rollup.node")==="/review-native/rollup.node");
 const addon=req("/review-native/rollup.node");need(addon!==null&&typeof addon==="object");
 phase="READBACK";guard();verify(0);verify(1);need(mounts()===before);
 process.stdout.write(JSON.stringify({schema:"NATIVE_ONLY_PROFILE_OBSERVED_R001",run_sha256:g.run_sha256,claim_sha256:g.claim_sha256,static_sha256:g.static_sha256,copy_sha256:g.copy_sha256,tree_receipt_sha256:g.tree_receipt_sha256,esbuild_version:"0.28.2",rollup_initialization_returned:true,node_napi:g.node_napi,node_modules_abi:g.node_modules_abi,actual_qa:false,actual_production_abi:false,authority:false})+"\n");
}
if(ACTUAL_SEAL===null){process.stdout.write('{"status":"NATIVE_ONLY_UNBOUND","authority":false}\n');process.exitCode=2;}
else{try{need(process.argv.length===3&&hex(process.argv[2]));const g=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(readHeld("/review/ROLE_GATE.json",4096,process.argv[2],0,0,0o444).b));run(g);}catch{process.stdout.write(JSON.stringify({status:"NATIVE_ONLY_HOLD_NO_RETRY",phase,authority:false})+"\n");process.exitCode=2;}}
