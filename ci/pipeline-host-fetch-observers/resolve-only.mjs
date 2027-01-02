// Inert selected resolution observation. Only node: builtin imports. No module bodies loaded.
import fs from "node:fs";
import path from "node:path";
import { createRequire, isBuiltin } from "node:module";
import { pathToFileURL, fileURLToPath } from "node:url";
import crypto from "node:crypto";
const ACTUAL_SEAL="ba6d93adb51ba3985fcbbe702fcfba975110906f87f3bcd7872beed063a68277"; // exact static independently reviewed policy hash; current gate separate
const ROOT = "/project/frontend";
const SCOPE_SHA = "fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536";
const SCOPE_PATH = "/review/RESOLUTION_SCOPE.json";
const CUSTODY_PATH = "/review/RESOLUTION_CUSTODY.json";
let stage="CONTEXT", activeOrdinal=null, currentGate=null;
const HOLD = () => { throw new Error("RESOLUTION_HOLD"); };
function need(x) { if (!x) HOLD(); }
function guard(){if(currentGate)need(process.hrtime.bigint()<BigInt(currentGate.phase_end_ns)&&BigInt(Date.now())<BigInt(currentGate.wall_end_ms));}
function sha(raw) { return crypto.createHash("sha256").update(raw).digest("hex"); }
const hex = x => typeof x === "string" && /^[a-f0-9]{64}$/.test(x);
function keys(o, names) { need(o !== null && typeof o === "object" && !Array.isArray(o)); const a=Object.keys(o).sort(), b=[...names].sort(); need(sameArray(a,b)); }
function sameArray(a,b) { return Array.isArray(a)&&a.length===b.length&&a.every((x,i)=>x===b[i]); }
function rel(p) {
  need(typeof p==="string"&&p.length>0&&p.length<=1024&&p.split("/").every(x=>/^[A-Za-z0-9_@+.,~!#$%&'=() -]{1,255}$/.test(x)&&x!=="."&&x!==".."));
  return p;
}
function existsAbsent(p) {
  try { fs.lstatSync(p,{bigint:true}); return false; }
  catch(e) { if(e?.code==="ENOENT")return true; HOLD(); }
}
function statEq(s,r) {
  return s.dev.toString()===r.device && s.ino.toString()===r.inode &&
      Number(s.uid)===r.uid && Number(s.gid)===r.gid && Number(s.mode&0o777n)===r.mode;
}
function stable(a,b) {
  return a.dev===b.dev&&a.ino===b.ino&&a.size===b.size&&a.mode===b.mode&&a.nlink===b.nlink&&
      a.ctimeNs===b.ctimeNs&&a.mtimeNs===b.mtimeNs;
}
function readPinned(p,cap,pin) {
  guard();need(hex(pin));
  const before=fs.lstatSync(p,{bigint:true});need(before.isFile()&&before.uid===0n&&before.gid===0n&&(before.mode&0o777n)===0o444n&&before.nlink===1n&&before.size>0n&&before.size<=BigInt(cap));
  const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
  try {
    need(stable(before,fs.fstatSync(fd,{bigint:true})));
    const b=Buffer.alloc(Number(before.size));let n=0;
    while(n<b.length){guard();const k=fs.readSync(fd,b,n,b.length-n,n);need(k>0);n+=k;}
    need(fs.readSync(fd,Buffer.alloc(1),0,1,n)===0&&stable(before,fs.fstatSync(fd,{bigint:true}))&&stable(before,fs.lstatSync(p,{bigint:true}))&&sha(b)===pin);
    // Strict JSON duplicate-key/UTF8 controls belong to independently pinned
    // source/custody builder. No unverified raw metadata is parsed.
    return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(b));
  } finally {fs.closeSync(fd);}
}
function procBound(p,cap){
  guard();const fd=fs.openSync(p,fs.constants.O_RDONLY);
  try{const b=Buffer.alloc(cap+1);let n=0;
    while(n<b.length){guard();const k=fs.readSync(fd,b,n,b.length-n,null);if(k===0)break;n+=k;}
    need(n>0&&n<=cap&&b.subarray(0,n).every(x=>x<128));return b.subarray(0,n).toString("ascii");
  }finally{fs.closeSync(fd);}
}
function mountProof(custody){
  guard();
  const raw=procBound("/proc/self/mountinfo",65536);
  need(Buffer.byteLength(raw)<=65536&&raw.endsWith("\n"));
  const target=new Map(), seen=new Set();
  for(const line of raw.trimEnd().split("\n")){
    const t=line.split(" "),k=t.indexOf("-");
    need(t.every(Boolean)&&k>=6&&t.length===k+4&&/^[1-9][0-9]*$/.test(t[0])&&!seen.has(t[0]));
    seen.add(t[0]);
    const dest=t[4];if(dest==="/project"||dest.startsWith("/project/")||dest==="/review"||dest.startsWith("/review/")){
      need(["/project/frontend","/project/frontend/node_modules","/review"].includes(dest)&&!target.has(dest)&&k===6);
      const opts=t[5].split(","),set=new Set(opts);
      need(opts.length===set.size&&["ro","nosuid","nodev","noexec"].every(x=>set.has(x))&&!["rw","suid","dev","exec"].some(x=>set.has(x)));
      target.set(dest,{id:t[0],device:t[2],kind:t[k+1]});
    }
  }
  need(target.size===3&&target.get(ROOT+"/node_modules").kind==="tmpfs");
  const row=custody.dirs.find(r=>r.path==="node_modules"),root=custody.dirs.find(r=>r.path==="");
  need(row&&root);
  for(const dest of [ROOT,ROOT+"/node_modules","/review"]){
    const fd=fs.openSync(dest,fs.constants.O_RDONLY|fs.constants.O_DIRECTORY|fs.constants.O_NOFOLLOW);
    try{
      const v=fs.fstatSync(fd,{bigint:true});need(v.isDirectory());
      const info=procBound("/proc/self/fdinfo/"+fd,4096);
      need(Buffer.byteLength(info)<=4096&&info.split("\n").filter(x=>x.startsWith("mnt_id:")).length===1);
      const m=info.match(/^mnt_id:\s*([1-9][0-9]*)$/m);need(m&&m[1]===target.get(dest).id);
      if(dest===ROOT)need(statEq(v,root));
      if(dest===ROOT+"/node_modules")need(statEq(v,row));
      if(dest==="/review")need(v.uid===0n&&v.gid===0n&&(v.mode&0o777n)===0o555n);
      need(stable(v,fs.lstatSync(dest,{bigint:true})));
    }finally{fs.closeSync(fd);}
  }
  const pkgdev=target.get(ROOT+"/node_modules").device;
  need(raw.trimEnd().split("\n").filter(x=>x.split(" ")[2]===pkgdev).length===1);
  guard();return {sha256:sha(Buffer.from(raw,"ascii")),source_mount:target.get(ROOT).id,package_mount:target.get(ROOT+"/node_modules").id,review_mount:target.get("/review").id,all_readonly_noexec:true};
}
function inspect(seal){
  need(typeof ACTUAL_SEAL==="string"&&hex(ACTUAL_SEAL)&&seal.policy_sha256===ACTUAL_SEAL);
  keys(seal,["policy_sha256","scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","nonce","phase_end_ns","wall_end_ms","plan_sha256","inventory_sha256","authority"]);
  need(seal.authority===false&&seal.scope_sha256===SCOPE_SHA&&[seal.custody_sha256,seal.tree_receipt_sha256,seal.test_scope_sha256,seal.run_sha256,seal.claim_sha256,seal.nonce,seal.plan_sha256,seal.inventory_sha256].every(hex));
  need(seal.plan_sha256==="433eef7e85839aa162b7d2b96a819b60116fb3c2cd243c282293c53909ebdbf6"&&seal.inventory_sha256==="be5b6ee5e17c4a69adbcb4074c09e58321c303c849ec2c3de23796c2f7a3dc21"&&/^[1-9][0-9]{0,19}$/.test(seal.phase_end_ns)&&/^[1-9][0-9]{0,19}$/.test(seal.wall_end_ms));
  currentGate=seal;guard();
  need(process.version==="v26.15.1"&&process.execPath==="/usr/local/bin/node"&&process.platform==="linux"&&process.arch==="x64"&&process.getuid()===65532&&process.geteuid()===65532&&process.getgid()===65532&&process.getegid()===65532&&process.getgroups().every(x=>x===65532)&&process.cwd()===ROOT);
  need(sameArray(process.execArgv,["--no-global-search-paths","--experimental-import-meta-resolve"])&&process.argv.length===3&&process.argv[0]==="/usr/local/bin/node"&&process.argv[1]==="/review/resolve-only.mjs"&&hex(process.argv[2]));
  const scratch="/tmp/jbravo-qa-"+seal.nonce;
  const env={HOME:scratch,TMPDIR:scratch,PATH:"/usr/local/bin:/usr/bin:/bin",LANG:"C.UTF-8",CI:"1",NODE_DISABLE_COMPILE_CACHE:"1"};
  keys(process.env,Object.keys(env));need(Object.keys(env).every(k=>process.env[k]===env[k]));
  // External OCI owns absent stdin/TTY, network-none and private /review.
  need(!process.stdin.isTTY&&!process.stdout.isTTY&&!process.stderr.isTTY);
  const st=procBound("/proc/self/status",16384);
  const procField=k=>{const a=st.split("\n").filter(x=>x.startsWith(k+":"));need(a.length===1);return a[0].slice(k.length+1).trim();};
  need(procField("NoNewPrivs")==="1"&&procField("Seccomp")==="2"&&["CapEff","CapBnd","CapPrm","CapAmb","CapInh"].every(k=>/^0+$/.test(procField(k))));
  need(fs.lstatSync("/project",{bigint:true}).isDirectory()&&fs.lstatSync("/review",{bigint:true}).isDirectory());
  need(existsAbsent("/project/node_modules")&&existsAbsent("/node_modules"));
  stage="SCOPE_CUSTODY";
  const scope=readPinned(SCOPE_PATH,262144,SCOPE_SHA);
  const custody=readPinned(CUSTODY_PATH,48*1024*1024,seal.custody_sha256);
  keys(custody,["schema","scope_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","dirs","files","authority"]);
  need(custody.schema==="NODE_RESOLUTION_CUSTODY_SHAPE_R001"&&custody.scope_sha256===SCOPE_SHA&&custody.tree_receipt_sha256===seal.tree_receipt_sha256&&custody.test_scope_sha256===seal.test_scope_sha256&&custody.run_sha256===seal.run_sha256&&custody.claim_sha256===seal.claim_sha256&&custody.authority===false);
  need(Array.isArray(custody.dirs)&&custody.dirs.length<=160001&&Array.isArray(custody.files)&&custody.files.length<=80018&&scope.paths.length===225&&scope.probes.length===354&&scope.absence_probes.length===77);
  const mountBefore=mountProof(custody);
  const dirs=new Map(), files=new Map(), ids=new Set();
  function identity(row) {
    need(typeof row.device==="string"&&/^[1-9][0-9]{0,19}$/.test(row.device)&&typeof row.inode==="string"&&/^[1-9][0-9]{0,19}$/.test(row.inode)&&Number.isInteger(row.uid)&&Number.isInteger(row.gid)&&Number.isInteger(row.mode)&&row.mode>=0&&row.mode<=0o777);
    const id=row.device+":"+row.inode;need(!ids.has(id));ids.add(id);
  }
  for(const r of custody.dirs){
    keys(r,["path","device","inode","uid","gid","mode"]);if(r.path!=="")rel(r.path);
    need(!dirs.has(r.path));identity(r);dirs.set(r.path,r);
  }
  let prev="";
  for(let i=0;i<custody.files.length;i++){
    const r=custody.files[i];keys(r,["path","device","inode","uid","gid","mode","size","sha256","nlink"]);
    rel(r.path);need(r.path>prev&&!files.has(r.path)&&!dirs.has(r.path)&&Number.isSafeInteger(r.size)&&r.size>=0&&r.size<=32*1024*1024&&hex(r.sha256)&&r.nlink===1);
    prev=r.path;identity(r);files.set(r.path,{...r,index:i});
  }
  function dirCheck(rp,allowAbsent=false) {
    guard();const expected=dirs.get(rp);
    const absolute=rp===""?ROOT:ROOT+"/"+rel(rp);
    let st;
    try {st=fs.lstatSync(absolute,{bigint:true});}
    catch(e){if(allowAbsent&&e?.code==="ENOENT"&&expected===undefined)return false;HOLD();}
    need(expected!==undefined&&st.isDirectory()&&statEq(st,expected));return true;
  }
  function chainDir(rp,allowAbsent=false) {
    need(dirCheck(""));
    if(rp==="")return true;
    const a=rel(rp).split("/");
    for(let i=1;i<=a.length;i++)if(!dirCheck(a.slice(0,i).join("/"),allowAbsent))return false;
    return true;
  }
  function fileCheck(rp,read=false) {
    guard();rel(rp);
    const expected=files.get(rp);need(expected!==undefined&&chainDir(path.posix.dirname(rp)==="."?"":path.posix.dirname(rp)));
    const p=ROOT+"/"+rp;
    const before=fs.lstatSync(p,{bigint:true});need(before.isFile()&&before.nlink===1n&&Number(before.size)===expected.size&&statEq(before,expected));
    const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
    try{
      need(stable(before,fs.fstatSync(fd,{bigint:true})));
      let body=null;
      if(read){
        need(expected.size>0&&expected.size<=65536);
        body=Buffer.alloc(expected.size);let n=0;
        while(n<body.length){const k=fs.readSync(fd,body,n,body.length-n,n);need(k>0);n+=k;}
        need(fs.readSync(fd,Buffer.alloc(1),0,1,n)===0&&sha(body)===expected.sha256);
      }
      need(stable(before,fs.fstatSync(fd,{bigint:true}))&&stable(before,fs.lstatSync(p,{bigint:true})));
      return {index:expected.index,body};
    } finally{fs.closeSync(fd);}
  }
  // All 18 source leaf expectations, no application body execution.
  stage="SOURCE_FILES";
  for(const r of scope.source_files){const rp=r.path.slice("frontend/".length);need(r.path.startsWith("frontend/")&&files.get(rp)?.sha256===r.sha256&&files.get(rp)?.size===r.bytes);fileCheck(rp,true);}
  stage="PACKAGE_FILES";
  const pkg=[];
  for(const x of scope.paths){
    activeOrdinal=pkg.length;
    need(chainDir(x.path));const rp=x.path+"/package.json",f=fileCheck(rp,true);
    const o=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(f.body));
    need(o!==null&&typeof o==="object"&&!Array.isArray(o)&&o.name===x.name&&o.version===x.version);
    let typeIndex=null,typeStatus="NO_DECLARATION_FIELD";
    const v=o.types??o.typings;
    if(v!==undefined){
      typeStatus="DECLARATION_PATH_UNQUALIFIED";
      if(typeof v==="string"){
        const leaf=v.startsWith("./")?v.slice(2):v;
        try{rel(leaf);if(files.has(x.path+"/"+leaf)&&packageOwner(x.path+"/"+leaf)===ROOT+"/"+x.path){typeIndex=fileCheck(x.path+"/"+leaf).index;typeStatus="DECLARED_FILE_PRESENT";}}
        catch{typeIndex=null;typeStatus="DECLARATION_PATH_UNQUALIFIED";}
      }
    }
    pkg.push({jsonIndex:f.index,hasExports:Object.hasOwn(o,"exports"),typeStatus,typeIndex});
  }
  const lookup=new Map(scope.paths.map((x,i)=>[ROOT+"/"+x.path,i]));
  function errorStatus(e) {
    if(e?.code==="ERR_PACKAGE_PATH_NOT_EXPORTED")return "EXPORTS_BLOCKED";
    if(e?.code==="MODULE_NOT_FOUND"||e?.code==="ERR_MODULE_NOT_FOUND")return "MODULE_NOT_FOUND_NOT_ABSENCE";
    if(e?.code==="ERR_UNSUPPORTED_DIR_IMPORT")return "DIRECTORY_IMPORT_UNSUPPORTED";
    if(e?.code==="ERR_INVALID_PACKAGE_CONFIG"||e?.code==="ERR_INVALID_PACKAGE_TARGET")return "PACKAGE_CONFIG_REFUSED";
    return "UNCLASSIFIED_LOADER_HOLD";
  }
  function packageOwner(rp) {
    const matches=scope.paths.filter(x=>rp.startsWith(x.path+"/")).sort((a,b)=>b.path.length-a.path.length);
    return matches.length?ROOT+"/"+matches[0].path:null;
  }
  function resolved(call,targetRoot,esm,jsonIndex=null) {
    let v;try{v=call();}catch(e){return {status:errorStatus(e),file_index:null};}
    if(esm){
      try{const u=new URL(v);if(u.protocol!=="file:"||u.search||u.hash)return {status:"NONFILE_RESULT_HOLD",file_index:null};v=fileURLToPath(u);}
      catch{return {status:"NONFILE_RESULT_HOLD",file_index:null};}
    }
    if(typeof v!=="string"||!v.startsWith(targetRoot+"/")||path.posix.normalize(v)!==v)
      return {status:"OUTSIDE_TARGET_HOLD",file_index:null};
    const rp=v.slice(ROOT.length+1);
    if(packageOwner(rp)!==targetRoot)return {status:"OUTSIDE_TARGET_HOLD",file_index:null};
    if(!files.has(rp))return {status:"RESOLVED_FILE_UNQUALIFIED",file_index:null};
    let index;
    try{index=fileCheck(rp).index;}catch{return {status:"RESOLVED_FILE_UNQUALIFIED",file_index:null};}
    if(jsonIndex!==null&&index!==jsonIndex)return {status:"MANIFEST_EXPORT_OTHER_FILE",file_index:null};
    return {status:"RESOLVED_TARGET_FILE",file_index:index};
  }
  const rows=[];
  for(const probe of scope.probes){
    guard();stage="NEAREST_SEARCH";activeOrdinal=probe.ordinal;
    const from=ROOT+"/"+rel(probe.source),target=scope.paths[probe.target_index],meta=pkg[probe.target_index],targetRoot=ROOT+"/"+target.path;
    fileCheck(probe.source);
    // Actual nearest directory evidence: no fallback or alias. For every
    // modeled lookup path, only exact selected directory can exist.
    let nearest=null;
    for(const search of probe.search){
      if(!search.startsWith(ROOT+"/")){need(search==="/project/node_modules"||search==="/node_modules");need(existsAbsent(search));continue;}
      const abs=search+"/"+probe.package,rp=abs.slice(ROOT.length+1);
      if(chainDir(rp,true)){
        need(lookup.has(abs));if(nearest===null)nearest=lookup.get(abs);
      } else need(!lookup.has(abs));
    }
    need(nearest===probe.target_index);
    const req=createRequire(from);
    let searchStatus="MATCH",searchSha=null;
    const builtin=isBuiltin(probe.specifier);
    if(builtin){need(req.resolve.paths(probe.specifier)===null);searchStatus="CORE_COLLISION_HOLD";}
    else {
      const actual=req.resolve.paths(probe.specifier);
      need(sameArray(actual,probe.search));searchSha=sha(Buffer.from(JSON.stringify(actual),"utf8"));
    }
    stage="CJS_RESOLVE";
    const cjs=builtin?{status:"CORE_COLLISION_HOLD",file_index:null}:resolved(()=>req.resolve(probe.specifier),targetRoot,false);
    stage="ESM_RESOLVE";
    const esm=builtin?{status:"CORE_COLLISION_HOLD",file_index:null}:resolved(()=>import.meta.resolve(probe.specifier,pathToFileURL(from).href),targetRoot,true);
    stage="MANIFEST_EXPORT";
    const manifest=resolved(()=>req.resolve(probe.package+"/package.json"),targetRoot,false,meta.jsonIndex);
    rows.push({ordinal:probe.ordinal,target_index:probe.target_index,nearest_index:nearest,package_json_index:meta.jsonIndex,
               search_status:searchStatus,search_sha256:searchSha,has_exports:meta.hasExports,type_status:meta.typeStatus,type_file_index:meta.typeIndex,cjs,esm,manifest_cjs:manifest});
  }
  const absent=[];
  for(const probe of scope.absence_probes){
    guard();stage="OPTIONAL_ABSENCE";activeOrdinal=probe.ordinal;
    const from=ROOT+"/"+rel(probe.source);
    fileCheck(probe.source);
    for(const search of probe.search){
      if(!search.startsWith(ROOT+"/")){need(search==="/project/node_modules"||search==="/node_modules");need(existsAbsent(search));continue;}
      const rp=(search+"/"+probe.package).slice(ROOT.length+1);
      need(!chainDir(rp,true));
      // A package name can also resolve as a directly named file or via
      // package self-reference. The real resolver observations below test this.
    }
    const req=createRequire(from);need(!isBuiltin(probe.specifier));
    const actual=req.resolve.paths(probe.specifier);need(sameArray(actual,probe.search));
    function absentStatus(call,expected){
      try{call();return "UNEXPECTED_RESOLUTION_HOLD";}
      catch(e){return e?.code===expected?"MODULE_NOT_FOUND_OBSERVED":"OTHER_LOADER_REFUSAL_HOLD";}
    }
    absent.push({ordinal:probe.ordinal,optional_ordinal:probe.optional_ordinal,physical:"SEARCH_DIRS_ABSENT",
      search_sha256:sha(Buffer.from(JSON.stringify(actual),"utf8")),
      cjs:absentStatus(()=>req.resolve(probe.specifier),"MODULE_NOT_FOUND"),
      esm:absentStatus(()=>import.meta.resolve(probe.specifier,pathToFileURL(from).href),"ERR_MODULE_NOT_FOUND")});
  }
  // Exact shape observation only. No import()/require() bodies, no ESM graph,
  // subpath/dynamic exports qualification, engine or optional placement claim.
  stage="OUTPUT";activeOrdinal=null;guard();need(JSON.stringify(mountBefore)===JSON.stringify(mountProof(custody)));
  const result={schema:"NODE_RESOLUTION_OBSERVED_SHAPE_R001",scope_sha256:SCOPE_SHA,custody_sha256:seal.custody_sha256,
    tree_receipt_sha256:seal.tree_receipt_sha256,test_scope_sha256:seal.test_scope_sha256,run_sha256:seal.run_sha256,claim_sha256:seal.claim_sha256,
    node_version:"26.15.1",mount_proof:mountBefore,rows,absence_rows:absent,modeled_bindings:331,root_bindings:13,test_direct_probes:4,optional_edges_unqualified:85,
    actual_resolution_qualified:false,authority:false};
  const raw=JSON.stringify(result);need(Buffer.byteLength(raw)<=262144);
  process.stdout.write(raw+"\n");
}
if(ACTUAL_SEAL===null){process.stdout.write('{"status":"HOLD_RESOLUTION_UNBOUND","authority":false}\n');process.exitCode=2;}
else{try{need(process.argv.length===3&&hex(process.argv[2]));inspect(readPinned("/review/ROLE_GATE.json",4096,process.argv[2]));}catch{process.stdout.write(JSON.stringify({status:"HOLD_RESOLUTION_NO_RETRY",stage,ordinal:activeOrdinal,authority:false})+"\n");process.exitCode=2;}}
