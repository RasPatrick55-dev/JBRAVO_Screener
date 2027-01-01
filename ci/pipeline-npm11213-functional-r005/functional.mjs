// Functional-only controller; no archive bytes or external registry routes.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
const sha=(alg,b)=>crypto.createHash(alg).update(b).digest('hex');
const root='/tmp/npm-neutral', fixture='/review/fixture', node='/usr/local/bin/node',
  npm='/usr/local/lib/node_modules/npm/bin/npm-cli.js', registry='http://127.0.0.1:18743/';
const start=performance.now(), deadline=start+175000;
const check=(v)=>{if(!v)throw Error('REFUSED');};
const live=new Set();
let stage='PRECHECK', precheck='FIXTURE_LSTAT';
function file(p,cap=65536,mark=null){
  if(mark!==null)precheck=mark+'_LSTAT';
  const s=fs.lstatSync(p);
  if(mark!==null)precheck=mark+'_FILE_TYPE';
  check(s.isFile()&&!s.isSymbolicLink());
  if(mark!==null)precheck=mark+'_LINK_COUNT';
  check(s.nlink===1);
  if(mark!==null)precheck=mark+'_SIZE_LIMIT';
  check(s.size<=cap);
  if(mark!==null)precheck=mark+'_READ';
  const b=fs.readFileSync(p);
  if(mark!==null)precheck=mark+'_READ_SIZE';
  check(b.length===s.size);return b;
}
function json(b){const s=b.toString('utf8');const j=JSON.parse(s);return j;}
let fx;
const env={HOME:root+'/home',TMPDIR:root+'/scratch',PATH:'/usr/local/bin:/usr/bin:/bin',LANG:'C',NODE_DISABLE_COMPILE_CACHE:'1'};
function child(args,cwd,maxMs,ready=null,markVersion=false){
  if(markVersion)precheck='NPM_VERSION_DEADLINE';
  check(performance.now()<deadline&&maxMs>0);let p,stdout=Buffer.alloc(0),stderr=Buffer.alloc(0),bad=false;
  let sig=null,code=null,exited=false,closed=false;
  if(markVersion)precheck='NPM_VERSION_SPAWN';
  const proc=spawn(node,args,{cwd,env,stdio:['ignore','pipe','pipe'],shell:false});p=proc;live.add(p);
  if(markVersion)precheck='NPM_VERSION_WAIT';
  const kill=(kind)=>{if(markVersion&&precheck==='NPM_VERSION_WAIT')precheck=kind;bad=true;try{p.kill('SIGKILL');}catch{}};
  const timer=setTimeout(()=>kill("NPM_VERSION_TIMEOUT"),Math.min(maxMs,Math.max(1,deadline-performance.now())));
  const append=(which,b)=>{const prior=which==='out'?stdout:stderr;
    if(prior.length+b.length>65536){kill("NPM_VERSION_STREAM_CAP");return;}const c=Buffer.concat([prior,b]);
    if(which==='out'){stdout=c;if(ready&&stdout.includes('{"status":"SEED_LISTENING_LOOPBACK_ONLY"}\n'))ready(true);}else stderr=c;
  };
  const done=new Promise((resolve,reject)=>{
    p.stdout.on('data',b=>append('out',b));p.stderr.on('data',b=>append('err',b));
    p.on('error',()=>{if(markVersion&&precheck==='NPM_VERSION_WAIT')precheck='NPM_VERSION_CHILD_ERROR';bad=true;if(ready)ready(false);});
    p.on('exit',(c,s)=>{code=c;sig=s;exited=true;});
    p.on('close',()=>{closed=true;clearTimeout(timer);live.delete(p);
      if(ready)ready(false);
      if(!exited||!closed||bad||sig!==null||!Number.isInteger(code)){if(markVersion&&precheck==='NPM_VERSION_WAIT')precheck='NPM_VERSION_TERMINAL_UNKNOWN';reject(Error('CHILD_UNKNOWN'));}
      else resolve({code,out:stdout,err:stderr});
    });
  });
  // Attach rejection handler while awaiting the separate readiness signal.
  done.catch(()=>{});
  return {done,kill};
}
async function run(args,cwd,maxMs,markVersion=false){return child(args,cwd,maxMs,null,markVersion).done;}
const good=(r)=>{check(r.code===0&&r.err.length===0);return r.out;};
const parseLine=r=>json(good(r));
function inventory(base){
  const rows=[];let sum=0;
  const walk=(dir,rel)=>{for(const n of fs.readdirSync(dir).sort()){
    check(/^[A-Za-z0-9_.-]+$/.test(n)&&n!=='.'&&n!=='..');
    const rp=rel?rel+'/'+n:n,p=dir+'/'+n,s=fs.lstatSync(p);check(!s.isSymbolicLink());
    check(rows.length<512);if(s.isDirectory()){rows.push([rp,'D']);walk(p,rp);}
    else {const b=file(p,131072);sum+=b.length;check(sum<2*1024*1024);rows.push([rp,'F',b.length,sha('sha256',b)]);}
  }};walk(base,'');return rows;
}
const invHash=a=>sha('sha256',Buffer.from(JSON.stringify(a)));
function cache(base,names){
  // Exact ordinary native cache format only: keys SHA256, records SHA1,
  // content-addressed SHA512, full response body exactly server serialization.
  const rows=inventory(base);const content=new Map(), keys=new Map();
  for(const n of names){
    const body=Buffer.from(JSON.stringify(fx.packuments[n]));
    const d=sha('sha512',body),key='make-fetch-happen:request-cache:'+registry+n,k=sha('sha256',key);
    content.set('_cacache/content-v2/sha512/'+d.slice(0,2)+'/'+d.slice(2,4)+'/'+d.slice(4),{body,integrity:'sha512-'+crypto.createHash('sha512').update(body).digest('base64')});
    keys.set('_cacache/index-v5/'+k.slice(0,2)+'/'+k.slice(2,4)+'/'+k.slice(4),{key,body,n});
  }
  const seen=new Set();
  for(const [rp,kind] of rows){
    if(kind==='D'){check(rp==='_cacache'||rp==='_cacache/tmp'||[...content.keys(),...keys.keys()].some(q=>q.startsWith(rp+'/')));continue;}
    if(content.has(rp)){check(file(base+'/'+rp).equals(content.get(rp).body));seen.add(rp);continue;}
    check(keys.has(rp));const expected=keys.get(rp),lines=file(base+'/'+rp).toString('utf8').split('\n').filter(Boolean);
    // Compaction can rewrite index; require every retained entry exact same
    // key/content/representation (no tombstone or alternative identity).
    check(lines.length>=1&&lines.length<=8);
    for(const line of lines){const at=line.indexOf('\t');check(at===40);const body=line.slice(at+1);
      check(sha('sha1',body)===line.slice(0,at));const e=JSON.parse(body);
      check(JSON.stringify(e)===body&&e.key===expected.key&&e.integrity==='sha512-'+crypto.createHash('sha512').update(expected.body).digest('base64'));
      check(e.size===expected.body.length&&e.metadata&&e.metadata.url===registry+expected.n);
      const headers=e.metadata.resHeaders;check(headers&&headers['content-type']==='application/json');
    }seen.add(rp);
  }
  check(seen.size===keys.size+content.size);return rows;
}
function same(a,b){assert.deepEqual(a,b);}
function project(name,rootName){const cwd=root+'/'+name;fs.mkdirSync(cwd,{mode:0o700});
  fs.writeFileSync(cwd+'/package.json',file(fixture+'/'+rootName),{flag:'wx',mode:0o600});return cwd;}
const config=['--userconfig='+root+'/user.npmrc','--globalconfig='+root+'/global.npmrc','--registry='+registry,'--ignore-scripts','--no-audit','--no-fund','--fetch-retries=0','--fetch-timeout=5000','--update-notifier=false','--logs-max=0','--logs-dir='+root+'/logs','--loglevel=error','--no-progress'];
const install=['install','--package-lock-only','--lockfile-version=3','--offline','--include=optional','--allow-git=none','--allow-file=none','--allow-directory=none','--allow-remote=none','--replace-registry-host=never'];
const cmd=(args,cachePath)=>[npm,...args,...config,'--cache='+cachePath];
function strictLock(cwd){const b=file(cwd+'/package-lock.json'),j=json(b);check(b.equals(Buffer.from(JSON.stringify(j,null,2)+'\n')));return j;}
function projectScope(cwd,rootName,lock){
  same(fs.readdirSync(cwd).sort(),lock?['package-lock.json','package.json']:['package.json']);
  check(file(cwd+'/package.json').equals(file(fixture+'/'+rootName)));
}
try{
  const fxRaw=file(fixture+'/PACKUMENTS.json',65536,'FIXTURE');
  precheck='FIXTURE_JSON';
  fx=json(fxRaw);
  precheck='ARGV_SCOPE';
  check(process.argv.length===3&&/^[a-f0-9]{64}$/.test(process.argv[2]));
  precheck='NODE_VERSION';
  check(process.version==='v26.15.1');
  precheck='NODE_ARCH';
  check(process.arch==='x64');
  precheck='NODE_PLATFORM';
  check(process.platform==='linux');
  precheck='NODE_EXEC_PATH';
  check(process.execPath===node);
  precheck='NODE_UID';
  check(process.getuid()===65534);
  precheck='NODE_GID';
  check(process.getgid()===65534);
  precheck='PROC_STATUS_READ';
  const status=fs.readFileSync('/proc/self/status','utf8');
  precheck='PROC_NO_NEW_PRIVS';
  check(/^NoNewPrivs:\s+1$/m.test(status));
  precheck='PROC_SECCOMP';
  check(/^Seccomp:\s+2$/m.test(status));
  precheck='PROC_CAP_EFF';
  check(/^CapEff:\s+0+$/m.test(status));
  precheck='PROC_CAP_BND';
  check(/^CapBnd:\s+0+$/m.test(status));
  precheck='SYSFS_NETWORK_INTERFACES';
  same(fs.readdirSync('/sys/class/net').sort(),['lo']);
  precheck='PROC_IPV4_ROUTE';
  check(fs.readFileSync('/proc/net/route','utf8').trim().split('\n').length===1);
  precheck='SCRATCH_ROOT_CREATE';
  fs.mkdirSync(root,{mode:0o700});
  for(const n of ['home','logs','scratch']){
    precheck={home:'SCRATCH_HOME_CREATE',logs:'SCRATCH_LOGS_CREATE',scratch:'SCRATCH_TMP_CREATE'}[n];
    fs.mkdirSync(root+'/'+n,{mode:0o700});
  }
  for(const n of ['user.npmrc','global.npmrc']){
    precheck={'user.npmrc':'USER_CONFIG_CREATE','global.npmrc':'GLOBAL_CONFIG_CREATE'}[n];
    fs.writeFileSync(root+'/'+n,'',{flag:'wx',mode:0o600});
  }
  const npmRoot='/usr/local/lib/node_modules/npm';
  for(const [n,v,k] of [['','11.21.3','NPM_MANIFEST'],['node_modules/pacote/','21.5.2','PACOTE_MANIFEST'],['node_modules/npm-registry-fetch/','19.1.1','REGISTRY_FETCH_MANIFEST'],['node_modules/make-fetch-happen/','15.0.6','MAKE_FETCH_HAPPEN_MANIFEST']]){
    const raw=file(npmRoot+'/'+n+'package.json',65536,k);
    precheck=k+'_JSON';
    const manifest=json(raw);
    precheck=k+'_VERSION';
    check(manifest.version===v);
  }
  const vr=await run([npm,'--version',...config,'--cache='+root+'/scratch'],root,7000,true);
  precheck='NPM_VERSION_EXIT';
  check(vr.code===0);
  precheck='NPM_VERSION_STDERR';
  check(vr.err.length===0);
  precheck='NPM_VERSION_VALUE';
  check(vr.out.toString().trim()==='11.21.3');
  precheck='NPM_VERSION_SCRATCH_READ';
  const scratch=fs.readdirSync(root+'/scratch');
  precheck='NPM_VERSION_SCRATCH_EMPTY';
  check(scratch.length===0);
  precheck='SCENARIOS_COUNT';
  const scenarios=Object.entries(fx.scenarios);check(scenarios.length===3);
  for(const [n] of scenarios){
    precheck={success:'SEED_SUCCESS_CREATE',missing_optional:'SEED_MISSING_OPTIONAL_CREATE',bundled:'SEED_BUNDLE_CREATE'}[n]??'SEED_DIRECTORY_CREATE';
    fs.mkdirSync(root+'/seed-'+n,{mode:0o700});
  }
  stage='SEED';let resolveReady;
  const ready=new Promise(r=>resolveReady=r);const srv=child([fixture+'/registry-fixture.mjs'],root,90000,resolveReady);
  const rt=setTimeout(()=>resolveReady(false),5000);try{check(await ready);}finally{clearTimeout(rt);}
  for(const [n,names] of scenarios)for(const name of names){
    good(await run(cmd(['view',name+'@1.0.0','--json'],root+'/seed-'+n),root,7000));
  }
  const end=await srv.done;check(end.code===0&&end.err.length===0);
  const lines=end.out.toString().trim().split('\n');check(lines.length===2&&json(lines[0]).status==='SEED_LISTENING_LOOPBACK_ONLY');
  const se=json(lines[1]);check(se.status==='SEED_METADATA_ONLY_COMPLETE'&&se.metadata_responses===7&&se.denied_requests===0&&se.archive_responses===0);
  same(se.served,fx.expectedSeedRequests.map(name=>{const b=Buffer.from(JSON.stringify(fx.packuments[name]));return {name,bytes:b.length,sha256:sha('sha256',b)};}));
  check(live.size===0);
  stage='CACHE';const saved={};
  for(const [n,names] of scenarios){
    const seed=root+'/seed-'+n;const work=root+'/work-'+n;
    saved[n]=cache(seed,names);fs.cpSync(seed,work,{recursive:true,errorOnExist:true,force:false});same(cache(work,names),saved[n]);
  }
  stage='OFFLINE_SUCCESS';const pos=project('positive','ROOT_SUCCESS.json');
  const pre=await run([fixture+'/verify-lock.mjs','--ordinary-preflight'],pos,7000);
  same(parseLine(pre),{status:'ORDINARY_METADATA_PREFLIGHT_OK',shrinkwrap_marker_refused:true});
  good(await run(cmd(install,root+'/work-success'),pos,20000));
  const result=await run([fixture+'/verify-lock.mjs','--verify-lock'],pos,7000);
  same(parseLine(result),{status:'SYNTHETIC_LOCK_EXACT',packages:4,compatible_optional_present:true});
  const posLock=strictLock(pos);projectScope(pos,'ROOT_SUCCESS.json',true);
  cache(root+'/work-success',fx.scenarios.success);
  stage='OFFLINE_NEGATIVE';const neg=project('negative','ROOT_SUCCESS.json');
  same(parseLine(await run([fixture+'/verify-lock.mjs','--ordinary-preflight'],neg,7000)),{status:'ORDINARY_METADATA_PREFLIGHT_OK',shrinkwrap_marker_refused:true});
  const nr=await run(cmd(install,root+'/work-missing_optional'),neg,20000);let negative;
  if(nr.code===0){
    check(nr.err.length===0);const nl=strictLock(neg);const expected=structuredClone(posLock);delete expected.packages['node_modules/paqiyd-neutral-optional'];
    same(nl,expected);const v=await run([fixture+'/verify-lock.mjs','--verify-lock'],neg,7000);
    check(v.code===2&&v.err.length===0);same(json(v.out),{status:'HOLD',reason:'LOCK_OR_SCOPE_MISMATCH'});
    projectScope(neg,'ROOT_SUCCESS.json',true);negative='OPTIONAL_PRUNED_REJECTED';
  }else{
    const e=nr.err.toString();check(nr.code===1&&e.includes('ENOTCACHED')&&e.includes(registry+'paqiyd-neutral-optional'));
    projectScope(neg,'ROOT_SUCCESS.json',false);negative='OPTIONAL_CACHE_MISS';
  }
  cache(root+'/work-missing_optional',fx.scenarios.missing_optional);
  stage='BUNDLE';const bund=project('bundle','ROOT_BUNDLE.json');
  const br=await run([fixture+'/verify-lock.mjs','--bundle-preflight'],bund,7000);
  check(br.code===2&&br.err.length===0);same(json(br.out),{status:'HOLD',reason:'BUNDLED_DECLARATION_PRECHECK'});
  projectScope(bund,'ROOT_BUNDLE.json',false);same(cache(root+'/work-bundled',fx.scenarios.bundled),saved.bundled);
  for(const [n,names] of scenarios)same(cache(root+'/seed-'+n,names),saved[n]);
  check(live.size===0&&performance.now()<deadline);
  for(const n of ['home','logs','scratch'])check(fs.readdirSync(root+'/'+n).length===0);
  same(fs.readdirSync(root).sort(),['bundle','global.npmrc','home','logs','negative','positive','scratch','seed-bundled','seed-missing_optional','seed-success','user.npmrc','work-bundled','work-missing_optional','work-success']);
  console.log(JSON.stringify({status:'FUNCTIONAL_SYNTHETIC_PASS',metadata_responses:7,archive_responses:0,positive_packages:4,negative,bundle_refusal:true,seed_unchanged:true,seed_inventory_sha256:Object.fromEntries(Object.entries(saved).map(([k,v])=>[k,invHash(v)])),node_sha256:sha('sha256',file(node,150*1024*1024)),npm_cli_sha256:sha('sha256',file(npm)),scope_sha256:process.argv[2],syscall_attempt_observation:'UNKNOWN',operational_authority:false}));
}catch(e){
  for(const p of live)try{p.kill('SIGKILL');}catch{}
  console.log(JSON.stringify({status:'HOLD_NO_RETRY',stage,...(stage==='PRECHECK'?{precheck}:{}),syscall_attempt_observation:'UNKNOWN',operational_authority:false}));
  process.exitCode=2;
}
