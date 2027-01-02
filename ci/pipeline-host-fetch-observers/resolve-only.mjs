// Inert selected resolution observation. Only node: builtin imports. No module bodies loaded.
import fs from "node:fs";
import path from "node:path";
import { createRequire, isBuiltin } from "node:module";
import { pathToFileURL, fileURLToPath } from "node:url";
import crypto from "node:crypto";
const ACTUAL_SEAL="0e55f288c60a6ec111f5d87d5b1d7e705c55d0fb58b1924101cb1dbaa159eddb"; // exact static independently reviewed policy hash; current gate separate
const ROOT = "/project/frontend";
const SCOPE_SHA = "fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536";
const SCOPE_PATH = "/review/RESOLUTION_SCOPE.json";
const CUSTODY_PATH = "/review/RESOLUTION_CUSTODY.json";
const USE_SCOPE_SHA="36bfa553a1ff90e173ec1c058db12a4f2a89896b53e5bc2742400479bf1aec12";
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
  keys(seal,["policy_sha256","scope_sha256","use_site_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","nonce","phase_end_ns","wall_end_ms","plan_sha256","inventory_sha256","authority"]);
  need(seal.authority===false&&seal.scope_sha256===SCOPE_SHA&&seal.use_site_scope_sha256===USE_SCOPE_SHA&&[seal.custody_sha256,seal.tree_receipt_sha256,seal.test_scope_sha256,seal.run_sha256,seal.claim_sha256,seal.nonce,seal.plan_sha256,seal.inventory_sha256].every(hex));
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
  // No prior354/77 replay. Exact source leaf bytes retained for current root
  // custody only; new source text limited to the nine pinned importer owners.
  stage="SOURCE_FILES";
  for(const r of scope.source_files){const rp=r.path.slice("frontend/".length);need(r.path.startsWith("frontend/")&&files.get(rp)?.sha256===r.sha256&&files.get(rp)?.size===r.bytes);fileCheck(rp,true);}
  const use=readPinned("/review/USE_SITE_SCOPE.json",32768,USE_SCOPE_SHA);
  const ords=[23,47,95,122,144,146,216,230,280,249];
  need(use.authority===false&&use.historical_source_total_files===748&&use.max_source_files===748&&use.max_source_bytes===33554432&&use.max_source_file_bytes===4194304&&use.max_literal_requests===256&&sameArray(use.rows.map(x=>x.ordinal),ords));
  for(const x of use.rows){const p=scope.probes[x.ordinal],t=scope.paths[p.target_index];need(x.source===p.source&&x.specifier===p.specifier&&x.kind===p.kind&&x.range===p.range&&x.target.path===t.path&&x.target.name===t.name&&x.target.version===t.version);}
  const owners=scope.paths.map(x=>x.path).sort((a,b)=>b.length-a.length);
  function owner(rp){return owners.find(x=>rp.startsWith(x+"/"))??null;}
  function safe(name,spec){if(spec===name)return true;if(name==="punycode"&&spec==="punycode/")return true;if(!spec.startsWith(name+"/")||spec.length>256)return false;return spec.slice(name.length+1).split("/").every(x=>/^[A-Za-z0-9_@+.,~-]+$/.test(x)&&x!=="."&&x!=="..");}
  function literal(body,name){
    const text=new TextDecoder("utf-8",{fatal:true}).decode(body);need(!text.includes("\x00"));
    const found=new Map();let total=0,lookups=0,at=0;
    while(true){
      guard();const i=text.indexOf(name,at);if(i<0)break;at=i+name.length;need(++lookups<=16384);
      const quote=text[i-1];if(quote!=="'"&&quote!=='"')continue;
      const end=i+name.length;let tail="";
      if(text[end]!==quote){
        if(text[end]!=="/")continue;
        const rest=text.slice(end,end+252),close=rest.indexOf(quote);
        if(close<1||close>251)continue;
        tail=rest.slice(0,close);
        if(tail.includes("'")||tail.includes('"')||tail.includes("\\")||tail.includes("\r")||tail.includes("\n"))continue;
      }
      let spec=name+tail,kind;
      if(!safe(name,spec)){spec=null;kind="UNSUPPORTED_LITERAL_TEXT";}
      else{const before=text.slice(Math.max(0,i-1-256),i-1);
        if(/\brequire\s*[.]\s*resolve\s*\(\s*$/.test(before))kind="CJS_RESOLVE_TEXT";
        else if(/\brequire\s*\(\s*$/.test(before))kind="CJS_REQUIRE_TEXT";
        else if(/\bimport\s*\(\s*$/.test(before))kind="ESM_DYNAMIC_TEXT";
        else if(/\b(?:from|import)\s*$/.test(before))kind="ESM_STATIC_TEXT";
        else kind="OTHER_QUOTED_TEXT";
      }
      const key=JSON.stringify([spec,kind]);const old=found.get(key)??{spec,kind,count:0};old.count++;found.set(key,old);total++;need(total<=4096&&found.size<=256);
    }return {found:[...found.values()],seen:text.includes(name)};
  }
  function errorStatus(e){
    if(e?.code==="ERR_PACKAGE_PATH_NOT_EXPORTED")return "EXPORTS_BLOCKED";
    if(e?.code==="MODULE_NOT_FOUND"||e?.code==="ERR_MODULE_NOT_FOUND")return "MODULE_NOT_FOUND_NOT_ABSENCE";
    if(e?.code==="ERR_UNSUPPORTED_DIR_IMPORT")return "DIRECTORY_IMPORT_UNSUPPORTED";
    if(e?.code==="ERR_INVALID_PACKAGE_CONFIG"||e?.code==="ERR_INVALID_PACKAGE_TARGET")return "PACKAGE_CONFIG_REFUSED";
    return "UNCLASSIFIED_LOADER_HOLD";
  }
  function resolveOne(rec,x){
    guard();const from=ROOT+"/"+rec.source_path;fileCheck(rec.source_path);
    const cjs=rec.kind.startsWith("CJS_")||rec.kind==="FIXED_NATIVE_LEAF_RESOLVE_ONLY";
    const req=createRequire(from);let v;
    if(isBuiltin(rec.specifier)){
      need(x.ordinal===280&&rec.specifier==="punycode");
      try{v=cjs?req.resolve(rec.specifier):import.meta.resolve(rec.specifier,pathToFileURL(from).href);}
      catch(e){return {status:errorStatus(e),file_index:null};}
      return {status:(v===(cjs?"punycode":"node:punycode"))?"CORE_BUILTIN_OBSERVED":"OUTSIDE_TARGET_HOLD",file_index:null};
    }
    try{v=cjs?req.resolve(rec.specifier):import.meta.resolve(rec.specifier,pathToFileURL(from).href);}
    catch(e){return {status:errorStatus(e),file_index:null};}
    if(!cjs){try{const u=new URL(v);if(u.protocol!=="file:"||u.search||u.hash)return {status:"NONFILE_RESULT_HOLD",file_index:null};v=fileURLToPath(u);}catch{return {status:"NONFILE_RESULT_HOLD",file_index:null};}}
    if(typeof v!=="string"||!v.startsWith(ROOT+"/"+x.target.path+"/")||path.posix.normalize(v)!==v)return {status:"OUTSIDE_TARGET_HOLD",file_index:null};
    const rp=v.slice(ROOT.length+1);if(owner(rp)!==x.target.path)return {status:"OUTSIDE_TARGET_HOLD",file_index:null};
    if(!files.has(rp))return {status:"RESOLVED_FILE_UNQUALIFIED",file_index:null};
    let index;try{index=fileCheck(rp).index;}catch{return {status:"RESOLVED_FILE_UNQUALIFIED",file_index:null};}
    if(rec.kind==="FIXED_NATIVE_LEAF_RESOLVE_ONLY"&&rp!==x.target.path+"/bin/esbuild")return {status:"OUTSIDE_TARGET_HOLD",file_index:null};
    return {status:"RESOLVED_TARGET_FILE",file_index:index};
  }
  const selected=new Map(Object.keys(use.source_owner_counts).map(x=>[x,[]]));
  for(const [rp,f] of files){const p=owner(rp);if(selected.has(p))selected.get(p).push(f);}
  need(selected.size===9&&[...selected.entries()].every(([k,v])=>v.length===use.source_owner_counts[k].exact_files));
  need([...selected.values()].reduce((n,v)=>n+v.length,0)===748);
  const byOrd=new Map(use.rows.map(x=>[x.ordinal,x])),candidates=[],summary=[];
  let bytesRead=0,filesRead=0;
  for(const x of use.rows.filter(x=>x.ordinal!==249)){
    stage="USE_SITE_TEXT";activeOrdinal=x.ordinal;guard();
    const p=x.source.replace(/\/package\.json$/,""),list=selected.get(p),hits=new Map();
    let unsupported=0,other=0,seen=false,n=0;
    need(list!==undefined);
    for(const f of [...list].sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0)){
      guard();const rp=f.path,l=rp.toLowerCase();
      if(!/\.(?:js|cjs|mjs|jsx|ts|cts|mts|tsx)$/.test(l)||/\.d\.(?:ts|cts|mts)$/.test(l))continue;
      need(f.size<=4194304&&bytesRead+f.size<=33554432);
      const body=fileCheck(rp,true,4194304,true).body;bytesRead+=body.length;filesRead++;n++;
      const found=literal(body,x.specifier);seen||=found.seen;
      for(const z of found.found){
        if(z.spec===null){unsupported+=z.count;continue;}
        if(z.kind==="OTHER_QUOTED_TEXT"){other+=z.count;continue;}
        const key=JSON.stringify([path.posix.dirname(rp),z.spec,z.kind]);
        const prev=hits.get(key)??{ordinal:x.ordinal,source_path:rp,source_sha256:f.sha256,specifier:z.spec,kind:z.kind,occurrences:0};
        prev.occurrences+=z.count;hits.set(key,prev);need(candidates.length+hits.size<256);
      }
    }
    candidates.push(...hits.values());summary.push({ordinal:x.ordinal,owner_file_count:list.length,eligible_text_files_read:n,literal_candidate_count:hits.size,unsupported_text_count:unsupported,other_quoted_text_count:other,target_text_seen:seen,actual_use_site_complete:false});
  }
  stage="NATIVE_LOOKUP";activeOrdinal=146;const native=byOrd.get(146),nl=native.target.path+"/bin/esbuild",nf=files.get(nl);
  need(nf&&nf.mode===256&&nf.size===11427952&&nf.sha256==="e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100");fileCheck(nl);
  candidates.push({ordinal:146,source_path:native.source,source_sha256:files.get(native.source).sha256,specifier:"@esbuild/linux-x64/bin/esbuild",kind:"FIXED_NATIVE_LEAF_RESOLVE_ONLY",occurrences:0});
  need(candidates.length<=256&&filesRead<=748&&bytesRead<=33554432);
  candidates.sort((a,b)=>{const x=[a.source_path,a.specifier,a.kind].join("\x00"),y=[b.source_path,b.specifier,b.kind].join("\x00");return a.ordinal-b.ordinal||(x<y?-1:x>y?1:0);});
  // Independent parser verifies request uniqueness, exact owner, finite forms,
  // target file index and typed result; raw candidate strings stay private.
  for(const rec of candidates){stage="USE_SITE_RESOLVE";activeOrdinal=rec.ordinal;rec.outcome=resolveOne(rec,byOrd.get(rec.ordinal));}
  stage="DECLARATION";activeOrdinal=249;
  const decl=byOrd.get(249),ownerRoot=decl.target.path,manifestPath=ownerRoot+"/package.json";
  const meta=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(fileCheck(manifestPath,true).body));need(meta.name==="ts-interface-checker"&&meta.version==="0.1.13");
  const fieldNames=["types","typings"].filter(k=>Object.hasOwn(meta,k));
  const declaration={ordinal:249,fields:fieldNames,shape:"ABSENT",value_sha256:null,safe_relative:null,exact_file_index:null,extensionless_dts_index:null,extensionless_index_dts_index:null,actual_typescript_resolution:false,authority:false};
  if(fieldNames.length){
    const v=meta[fieldNames[0]];
    if(fieldNames.length===2&&meta.types!==meta.typings)declaration.shape="CONFLICTING";
    else if(typeof v!=="string"||v.length===0||v.length>1024)declaration.shape="NOT_BOUNDED_STRING";
    else{
      declaration.value_sha256=sha(Buffer.from(v,"utf8"));const leaf=v.startsWith("./")?v.slice(2):v;
      let valid=true;try{rel(leaf);need(!leaf.split("/").some(x=>x.toLowerCase()==="node_modules"));}catch{valid=false;}
      if(!valid)declaration.shape="UNSAFE_PATH";
      else{
        declaration.safe_relative=leaf;
        const index=p=>files.has(p)&&owner(p)===ownerRoot?fileCheck(p).index:null;
        const actual=ownerRoot+"/"+leaf;declaration.exact_file_index=index(actual);
        if(/\.d\.(?:ts|cts|mts)$/.test(leaf))declaration.shape="EXPLICIT_DECLARATION_SUFFIX";
        else if(!leaf.split("/").at(-1).includes(".")){declaration.shape="EXTENSIONLESS_TEXT";declaration.extensionless_dts_index=index(actual+".d.ts");declaration.extensionless_index_dts_index=index(actual+"/index.d.ts");}
        else declaration.shape="OTHER_SUFFIX";
      }

    }
  }
  stage="OUTPUT";activeOrdinal=null;guard();need(JSON.stringify(mountBefore)===JSON.stringify(mountProof(custody)));
  const result={schema:"NODE_USE_SITE_OBSERVATION_R001",scope_sha256:SCOPE_SHA,use_site_scope_sha256:USE_SCOPE_SHA,custody_sha256:seal.custody_sha256,tree_receipt_sha256:seal.tree_receipt_sha256,test_scope_sha256:seal.test_scope_sha256,run_sha256:seal.run_sha256,claim_sha256:seal.claim_sha256,node_version:"26.15.1",mount_proof:mountBefore,rows:candidates,summary,declaration,files_read:filesRead,bytes_read:bytesRead,actual_use_site_complete:false,package_execution:false,actual_abi:false,authority:false};
  const raw=JSON.stringify(result);need(Buffer.byteLength(raw)<=262144);process.stdout.write(raw+"\n");
}

if(ACTUAL_SEAL===null){process.stdout.write('{"status":"HOLD_RESOLUTION_UNBOUND","authority":false}\n');process.exitCode=2;}
else{try{need(process.argv.length===3&&hex(process.argv[2]));inspect(readPinned("/review/ROLE_GATE.json",4096,process.argv[2]));}catch{process.stdout.write(JSON.stringify({status:"HOLD_RESOLUTION_NO_RETRY",stage,ordinal:activeOrdinal,authority:false})+"\n");process.exitCode=2;}}
