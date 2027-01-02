// Inert selected resolution observation. Only node: builtin imports. No module bodies loaded.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import {parseElf,matchSymbols} from "./elf-static.mjs";
const ACTUAL_SEAL="1a24d6c446a48fc0c41a5fcffd6a0d25c8a9e85805ce705241b3bfdb60601cb9"; // exact static independently reviewed policy hash; current gate separate
const ROOT = "/project/frontend";
const SCOPE_SHA = "fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536";
const SCOPE_PATH = "/review/RESOLUTION_SCOPE.json";
const CUSTODY_PATH = "/review/RESOLUTION_CUSTODY.json";
const NATIVE_SCOPE_SHA="8b00245fb6fef45e61733e993a71dd7cb6cb0d547dec6fcc2c3b53bb9e3ca45e";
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
  keys(seal,["policy_sha256","scope_sha256","native_static_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","nonce","phase_end_ns","wall_end_ms","plan_sha256","inventory_sha256","authority"]);
  need(seal.authority===false&&seal.scope_sha256===SCOPE_SHA&&seal.native_static_scope_sha256===NATIVE_SCOPE_SHA&&[seal.custody_sha256,seal.tree_receipt_sha256,seal.test_scope_sha256,seal.run_sha256,seal.claim_sha256,seal.nonce,seal.plan_sha256,seal.inventory_sha256].every(hex));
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
  function fileCheck(rp,read=false,cap=65536,empty=false) {
    guard();rel(rp);
    const expected=files.get(rp);need(expected!==undefined&&chainDir(path.posix.dirname(rp)==="."?"":path.posix.dirname(rp)));
    const p=ROOT+"/"+rp;
    const before=fs.lstatSync(p,{bigint:true});need(before.isFile()&&before.nlink===1n&&Number(before.size)===expected.size&&statEq(before,expected));
    const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
    try{
      need(stable(before,fs.fstatSync(fd,{bigint:true})));
      let body=null;
      if(read){
        need((empty||expected.size>0)&&expected.size<=cap);
        body=Buffer.alloc(expected.size);let n=0;
        while(n<body.length){guard();const k=fs.readSync(fd,body,n,body.length-n,n);need(k>0);n+=k;}
        need(fs.readSync(fd,Buffer.alloc(1),0,1,n)===0&&sha(body)===expected.sha256);
      }
      need(stable(before,fs.fstatSync(fd,{bigint:true}))&&stable(before,fs.lstatSync(p,{bigint:true})));
      return {index:expected.index,body};
    } finally{fs.closeSync(fd);}
  }
  // No repeat resolver or use-site requests. Read only the exact two native
  // files as inert data and fixed trusted image executable/library candidates.
  stage="SOURCE_FILES";
  for(const r of scope.source_files){const rp=r.path.slice("frontend/".length);need(r.path.startsWith("frontend/")&&files.get(rp)?.sha256===r.sha256&&files.get(rp)?.size===r.bytes);fileCheck(rp,true);}
  const fixed=readPinned("/review/NATIVE_STATIC_SCOPE.json",32768,NATIVE_SCOPE_SHA);
  need(fixed.authority===false&&fixed.actual_abi===false&&fixed.no_native_loading===true&&fixed.plan_sha256===seal.plan_sha256&&fixed.inventory_sha256===seal.inventory_sha256&&fixed.node_image==="sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c"&&fixed.native.length===2);
  const selected=[];
  function sortedPairs(v){return v.map(x=>JSON.stringify(x)).sort();}
  for(let i=0;i<2;i++){
    stage="NATIVE_FILE";activeOrdinal=i;guard();const n=fixed.native[i],f=files.get(n.path);
    need(f&&f.size===n.bytes&&f.sha256===n.sha256&&f.mode===256);
    const b=fileCheck(n.path,true,32*1024*1024).body;
    stage="NATIVE_ELF";const elf=parseElf(b,guard);
    need(elf.type===n.type&&elf.interp===null&&sameArray(elf.needed,n.needed)&&sameArray(sortedPairs(elf.version_needs),sortedPairs(n.version_needs))&&elf.stack_noexec&&elf.redirect_absent);
    if(i===0)need(elf.dynamic===false&&elf.entry_positive===true);
    else need(elf.dynamic===true);
    selected.push({meta:n,elf});
  }
  // The already-running trusted Node is intentionally the only runtime in
  // this gate. Verify its named image file and own proc executable identity.
  stage="IMAGE_CONTEXT";activeOrdinal=null;guard();
  function trustedDir(p){
    const s=fs.lstatSync(p,{bigint:true});need(s.isDirectory()&&s.uid===0n&&s.gid===0n&&(s.mode&0o22n)===0n);
  }
  for(const p of ["/","/usr","/usr/lib","/usr/lib/x86_64-linux-gnu","/usr/local","/usr/local/bin","/etc"])trustedDir(p);
  function alias(p,expected){
    const l=fs.lstatSync(p,{bigint:true});need(l.uid===0n&&l.gid===0n&&(l.isSymbolicLink()||l.isFile()||l.isDirectory()));
    need(fs.realpathSync(p)===expected);
  }
  alias("/lib","/usr/lib");alias("/lib/x86_64-linux-gnu","/usr/lib/x86_64-linux-gnu");
  need(existsAbsent("/etc/ld.so.preload"));
  for(const p of ["/usr/lib/x86_64-linux-gnu/glibc-hwcaps","/lib/x86_64-linux-gnu/glibc-hwcaps"]){
    if(!existsAbsent(p)){const rp=fs.realpathSync(p);trustedDir(rp);need(fs.readdirSync(rp).length===0);}
  }
  let imageBytes=0;
  function imageFile(p,cap){
    guard();const before=fs.lstatSync(p,{bigint:true});need(before.isFile()&&before.uid===0n&&before.gid===0n&&(before.mode&0o22n)===0n&&before.nlink===1n&&before.size>0n&&before.size<=BigInt(cap)&&imageBytes+Number(before.size)<=fixed.image_total_cap);
    const fd=fs.openSync(p,fs.constants.O_RDONLY|fs.constants.O_NOFOLLOW);
    try{
      need(stable(before,fs.fstatSync(fd,{bigint:true})));const b=Buffer.alloc(Number(before.size));let off=0;
      while(off<b.length){guard();const n=fs.readSync(fd,b,off,Math.min(65536,b.length-off),off);need(n>0);off+=n;}
      need(fs.readSync(fd,Buffer.alloc(1),0,1,off)===0&&stable(before,fs.fstatSync(fd,{bigint:true}))&&stable(before,fs.lstatSync(p,{bigint:true})));
      imageBytes+=b.length;guard();return {bytes:b,sha256:sha(b),stat:before};
    }finally{fs.closeSync(fd);}
  }
  const exe="/usr/local/bin/node";need(fs.realpathSync(exe)===exe&&fs.readlinkSync("/proc/self/exe")===exe);
  stage="NODE_ELF";const nb=imageFile(exe,fixed.image_file_cap);need(stable(nb.stat,fs.statSync("/proc/self/exe",{bigint:true})));
  const node=parseElf(nb.bytes,guard);need(node.dynamic===true&&node.interp==="/lib64/ld-linux-x86-64.so.2"&&node.entry_positive&&node.stack_noexec);
  alias("/lib64/ld-linux-x86-64.so.2","/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2");
  const providerNames=Object.keys(fixed.provider_paths).sort(),providers=[{name:"NODE_EXECUTABLE",elf:node,sha256:nb.sha256,size:nb.bytes.length,path:exe,stat:nb.stat}];
  const by=new Map(),todo=[...node.needed,...selected[1].elf.needed];let cursor=0;
  while(cursor<todo.length){
    guard();need(todo.length<=128);const name=todo[cursor++];if(by.has(name))continue;
    stage="IMAGE_PROVIDER";activeOrdinal=providerNames.indexOf(name);need(activeOrdinal>=0&&by.size<providerNames.length);
    const canonical="/usr/lib/x86_64-linux-gnu/"+fixed.provider_paths[name];
    alias("/usr/lib/x86_64-linux-gnu/"+name,canonical);alias("/lib/x86_64-linux-gnu/"+name,canonical);
    for(const alt of ["/usr/local/lib/"+name,"/usr/lib/"+name,"/lib/"+name])need(existsAbsent(alt));
    const b=imageFile(canonical,64*1024*1024);const elf=parseElf(b.bytes,guard);
    need(elf.dynamic===true&&elf.soname===name&&elf.redirect_absent&&elf.stack_noexec);
    const rec={name,elf,sha256:b.sha256,size:b.bytes.length,path:canonical,stat:b.stat};providers.push(rec);by.set(name,rec);todo.push(...elf.needed);
  }
  stage="IMAGE_MAPS";activeOrdinal=null;
  const maps=procBound("/proc/self/maps",524288);const observed=new Set(),knownPaths=new Map(providers.map(x=>[x.path,x]));
  for(const p of providers){if(p.name!=="NODE_EXECUTABLE"){knownPaths.set("/lib/x86_64-linux-gnu/"+p.name,p);knownPaths.set("/usr/lib/x86_64-linux-gnu/"+p.name,p);if(p.name==="ld-linux-x86-64.so.2")knownPaths.set("/lib64/ld-linux-x86-64.so.2",p);}}
  let unknownSo=0;
  function linuxDev(dev){return [Number(((dev>>8n)&0xfffn)|((dev>>32n)&0xfffff000n)),Number((dev&0xffn)|((dev>>12n)&0xffffff00n))];}
  for(const line of maps.trimEnd().split("\n")){
    guard();const m=line.match(/^[0-9a-f]+-[0-9a-f]+ [rwxps-]{4} [0-9a-f]+ ([0-9a-f]+):([0-9a-f]+) ([0-9]+)\s*(.*)$/);need(m!==null);
    const rec=knownPaths.get(m[4]);if(rec){const [maj,min]=linuxDev(rec.stat.dev);need(maj===parseInt(m[1],16)&&min===parseInt(m[2],16)&&BigInt(m[3])===rec.stat.ino);observed.add(rec.name);}
    else if(m[4].startsWith("/")&&/\.so(?:[. ]|$)/.test(m[4]))unknownSo++;
  }
  need(observed.has("NODE_EXECUTABLE")&&observed.has("ld-linux-x86-64.so.2")&&node.needed.every(n=>observed.has(n)));
  const cache=imageFile("/etc/ld.so.cache",8*1024*1024); // digest only; no actual cache lookup claim
  stage="SYMBOL_MATCH";guard();
  const matches=matchSymbols(selected[1].elf,providers,guard);
  const providerRows=providers.map(p=>({name:p.name,sha256:p.sha256,bytes:p.size,type:p.elf.type,soname:p.elf.soname,needed:p.elf.needed,version_defs:p.elf.version_defs,version_needs:p.elf.version_needs,symbol_count:p.elf.symbols.length,mapped_in_node:observed.has(p.name)}));
  const allProviderVersionMatches=providerRows.every(p=>p.version_needs.every(([lib,v])=>by.has(lib)&&by.get(lib).elf.version_defs.includes(v)));
  const nativeRows=selected.map(x=>({path:x.meta.path,sha256:x.meta.sha256,bytes:x.meta.bytes,type:x.elf.type,entry_positive:x.elf.entry_positive,needed:x.elf.needed,version_needs:x.elf.version_needs,stack_noexec:x.elf.stack_noexec,redirect_absent:x.elf.redirect_absent,dynamic:x.elf.dynamic}));
  stage="OUTPUT";activeOrdinal=null;guard();need(JSON.stringify(mountBefore)===JSON.stringify(mountProof(custody)));
  need(/^[1-9][0-9]{0,5}$/.test(process.versions.napi??"")&&/^[1-9][0-9]{0,5}$/.test(process.versions.modules??""));
  const result={schema:"NODE_NATIVE_STATIC_LINKAGE_OBSERVATION_R001",scope_sha256:SCOPE_SHA,native_static_scope_sha256:NATIVE_SCOPE_SHA,custody_sha256:seal.custody_sha256,tree_receipt_sha256:seal.tree_receipt_sha256,test_scope_sha256:seal.test_scope_sha256,run_sha256:seal.run_sha256,claim_sha256:seal.claim_sha256,node_version:"26.15.1",node_napi:process.versions.napi,node_modules_abi:process.versions.modules,mount_proof:mountBefore,native:nativeRows,provider_rows:providerRows,provider_version_matches:allProviderVersionMatches,requirements:matches.requirements,version_matches:matches.versions,strong_unmatched:matches.strong_unmatched,weak_unmatched:matches.weak_unmatched,napi_register_export:matches.napi_register_export,static_candidate_matches:matches.static_candidate_matches&&allProviderVersionMatches&&unknownSo===0,unknown_mapped_so_count:unknownSo,image_bytes_read:imageBytes,ld_cache_sha256:cache.sha256,ld_cache_bytes:cache.bytes.length,node_maps_sha256:sha(Buffer.from(maps,"ascii")),actual_loader_selection:false,actual_abi:false,package_execution:false,authority:false};
  const raw=JSON.stringify(result);need(Buffer.byteLength(raw)<=262144);process.stdout.write(raw+"\n");
}

if(ACTUAL_SEAL===null){process.stdout.write('{"status":"HOLD_RESOLUTION_UNBOUND","authority":false}\n');process.exitCode=2;}
else{try{need(process.argv.length===3&&hex(process.argv[2]));inspect(readPinned("/review/ROLE_GATE.json",4096,process.argv[2]));}catch{process.stdout.write(JSON.stringify({status:"HOLD_RESOLUTION_NO_RETRY",stage,ordinal:activeOrdinal,authority:false})+"\n");process.exitCode=2;}}
