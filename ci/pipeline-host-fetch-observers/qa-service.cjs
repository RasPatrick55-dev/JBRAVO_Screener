// Cooperative observation only, not adversarial code attestation.
"use strict";
const fs=require("node:fs"),crypto=require("node:crypto"),cp=require("node:child_process"),module_=require("node:module");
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

mark("preload.ok","EXACT_QA_PRELOAD_READY\n");
