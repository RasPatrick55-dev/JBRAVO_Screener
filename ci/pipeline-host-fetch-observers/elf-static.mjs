// Trusted static binary data parser. No loader invocation, dlopen, subprocess,
// package code, relocation application or executable mapping.
const U32=0xffffffff,MAX_SAFE=Number.MAX_SAFE_INTEGER;
function need(v){if(!v)throw Error("ELF_STATIC_HOLD");}
function bounds(b,o,n){need(Number.isSafeInteger(o)&&Number.isSafeInteger(n)&&o>=0&&n>=0&&o<=b.length&&n<=b.length-o);}
function u16(b,o){bounds(b,o,2);return b.readUInt16LE(o);}
function u32(b,o){bounds(b,o,4);return b.readUInt32LE(o);}
function u64(b,o){bounds(b,o,8);const v=b.readBigUInt64LE(o);need(v<=BigInt(MAX_SAFE));return Number(v);}
function str(b,o,cap=8192){need(Number.isSafeInteger(o)&&o>=0&&o<b.length);const window=b.subarray(o,Math.min(b.length,o+cap+1)),n=window.indexOf(0);need(n>=0&&n<=cap);const x=window.subarray(0,n);need(x.every(c=>c>=0x21&&c<=0x7e));return x.toString("ascii");}
const LIB=/^[A-Za-z0-9_+.-]+\.so(?:\.[A-Za-z0-9_+.-]+)?$/;
const VER=/^[A-Za-z0-9_+.:-]{1,127}$/;
const BIND=new Set([0,1,2,10]),TYPES=new Set([0,1,2,3,4,5,6,10]);
const SHT_DYN=6,SHT_DYNSYM=11,SHT_VERSYM=0x6fffffff,SHT_VERDEF=0x6ffffffd,SHT_VERNEED=0x6ffffffe;
export function parseElf(b,guard=()=>{}){
  need(Buffer.isBuffer(b)&&b.length>=64&&b.length<=192*1024*1024);guard();
  need(b.subarray(0,7).equals(Buffer.from([127,69,76,70,2,1,1]))&&[0,3].includes(b[7])&&b.subarray(8,16).every(x=>x===0));
  const type=u16(b,16),machine=u16(b,18),version=u32(b,20),entry=u64(b,24),phoff=u64(b,32),shoff=u64(b,40);
  need([2,3].includes(type)&&machine===62&&version===1&&u32(b,48)===0&&u16(b,52)===64&&u16(b,54)===56);
  const phnum=u16(b,56),shents=u16(b,58),shnum=u16(b,60),shstr=u16(b,62);
  need(phnum>=1&&phnum<=128&&phoff>=64&&phoff%8===0);bounds(b,phoff,phnum*56);
  const loads=[];let interp=null,dynamic=null,stack=null;
  for(let i=0;i<phnum;i++){
    guard();const o=phoff+i*56,pt=u32(b,o),fl=u32(b,o+4),off=u64(b,o+8),va=u64(b,o+16),fs=u64(b,o+32),ms=u64(b,o+40);
    need(fs<=ms&&fl<=7&&!(fl&1&&fl&2)&&va+ms<=MAX_SAFE);bounds(b,off,fs);
    if(pt===1){need(ms>0&&off%4096===va%4096);loads.push({off,va,fs,ms,fl});}
    if(pt===3){need(interp===null&&fs===ms&&fs>1&&fs<=128&&b[off+fs-1]===0);interp=b.subarray(off,off+fs-1).toString("ascii");need(interp==="/lib64/ld-linux-x86-64.so.2");}
    if(pt===2){need(dynamic===null&&fs===ms&&fs>=16&&fs<=262144&&fs%16===0&&!(fl&1));dynamic={off,va,fs};}
    if(pt===0x6474e551){need(stack===null&&!(fl&1));stack=fl;}
  }
  need(loads.length>0&&loads.length<=32&&stack!==null);
  function map(addr,n){const hits=loads.filter(x=>addr>=x.va&&n<=x.fs-(addr-x.va));need(hits.length===1);const p=hits[0].off+addr-hits[0].va;bounds(b,p,n);return p;}
  if(type===2||interp!==null)need(entry>0&&loads.some(x=>(x.fl&1)!==0&&entry>=x.va&&entry<x.va+x.fs));
  if(dynamic===null){
    need(interp===null);return {type,entry_positive:entry>0,interp,stack_noexec:true,needed:[],soname:null,version_defs:[],version_needs:[],symbols:[],redirect_absent:true,dynamic:false};
  }
  need(map(dynamic.va,dynamic.fs)===dynamic.off&&shoff>=64&&shents===64&&shnum>=1&&shnum<=8192&&shstr<shnum);
  bounds(b,shoff,shnum*64);
  const secs=[];
  for(let i=0;i<shnum;i++){
    guard();const o=shoff+i*64,typ=u32(b,o+4),addr=u64(b,o+16),off=u64(b,o+24),size=u64(b,o+32),link=u32(b,o+40),info=u32(b,o+44),ents=u64(b,o+56);
    need(link<shnum);if(typ!==8)bounds(b,off,size);secs.push({i,typ,addr,off,size,link,info,ents});
  }
  function one(t,required=true){const x=secs.filter(s=>s.typ===t);need(x.length===1||(!required&&x.length===0));return x[0]??null;}
  const ds=one(SHT_DYNSYM),dy=one(SHT_DYN),vs=one(SHT_VERSYM,false),vd=one(SHT_VERDEF,false),vr=one(SHT_VERNEED,false);
  need(ds.ents===24&&ds.size>=24&&ds.size%24===0&&ds.size/24<=250000&&dy.ents===16&&dy.off===dynamic.off&&dy.size===dynamic.fs&&dy.link===ds.link);
  const ss=secs[ds.link];need(ss.typ===3&&ss.size>=1&&ss.size<=32*1024*1024&&b[ss.off]===0&&map(ss.addr,ss.size)===ss.off&&map(ds.addr,ds.size)===ds.off);
  const strings=b.subarray(ss.off,ss.off+ss.size),tag=new Map(),needed=[];let ended=false;
  for(let o=dy.off;o<dy.off+dy.size;o+=16){
    guard();const t=u64(b,o),v=u64(b,o+8);if(ended){need(t===0&&v===0);continue;}if(t===0){need(v===0);ended=true;continue;}
    if(t===1){const n=str(strings,v,255);need(LIB.test(n)&&!n.includes("..")&&!needed.includes(n)&&needed.length<64);needed.push(n);}
    else{need(!tag.has(t));tag.set(t,v);}
  }
  need(ended&&tag.get(5)===ss.addr&&tag.get(10)===ss.size&&tag.get(6)===ds.addr&&tag.get(11)===24);
  need(![15,29,22,0x6ffffefb,0x6ffffefc,0x7ffffffd,0x7fffffff].some(x=>tag.has(x))&&((tag.get(30)??0)&4)===0&&((tag.get(0x6ffffffb)??0)&0x800)===0);
  let soname=null;if(tag.has(14)){soname=str(strings,tag.get(14),255);need(LIB.test(soname));}
  const defs=new Map(),needs=new Map();
  function insec(s,off,n){need(off>=0&&n>=0&&off<=s.size&&n<=s.size-off);return s.off+off;}
  if(vd!==null){
    need(vd.link===ss.i&&vd.info>=1&&vd.info<=1024&&tag.get(0x6ffffffc)===vd.addr&&tag.get(0x6ffffffd)===vd.info&&map(vd.addr,vd.size)===vd.off);
    let cur=0;
    for(let i=0;i<vd.info;i++){
      guard();const o=insec(vd,cur,20),vv=u16(b,o),flags=u16(b,o+2),ndx=u16(b,o+4)&0x7fff,cnt=u16(b,o+6),aux=u32(b,o+12),next=u32(b,o+16);
      need(vv===1&&ndx>=1&&cnt>=1&&cnt<=128&&aux>=20&&aux%4===0&&!defs.has(ndx));
      let pos=cur+aux,name=null;
      for(let j=0;j<cnt;j++){const x=insec(vd,pos,8),nm=str(strings,u32(b,x),127),n=u32(b,x+4);need(VER.test(nm));if(j===0)name=nm;if(j+1<cnt)need(n>=8&&n%4===0);else need(n===0);pos+=n;}
      defs.set(ndx,{name,flags});if(i+1<vd.info){need(next>=20&&next%4===0);cur+=next;}else need(next===0);
    }
  }else need(!tag.has(0x6ffffffc)&&!tag.has(0x6ffffffd));
  if(vr!==null){
    need(vr.link===ss.i&&vr.info>=1&&vr.info<=128&&tag.get(0x6ffffffe)===vr.addr&&tag.get(0x6fffffff)===vr.info&&map(vr.addr,vr.size)===vr.off);
    let cur=0;
    for(let i=0;i<vr.info;i++){
      guard();const o=insec(vr,cur,16),vv=u16(b,o),cnt=u16(b,o+2),name=str(strings,u32(b,o+4),255),aux=u32(b,o+8),next=u32(b,o+12);
      need(vv===1&&cnt>=1&&cnt<=256&&needed.includes(name)&&aux>=16&&aux%4===0);
      let pos=cur+aux;
      for(let j=0;j<cnt;j++){const x=insec(vr,pos,16),flags=u16(b,x+4),ndx=u16(b,x+6)&0x7fff,nm=str(strings,u32(b,x+8),127),n=u32(b,x+12);need(ndx>=2&&!needs.has(ndx)&&!defs.has(ndx)&&VER.test(nm));needs.set(ndx,{provider:name,name:nm,flags});if(j+1<cnt)need(n>=16&&n%4===0);else need(n===0);pos+=n;}
      if(i+1<vr.info){need(next>=16&&next%4===0);cur+=next;}else need(next===0);
    }
  }else need(!tag.has(0x6ffffffe)&&!tag.has(0x6fffffff));
  const n=ds.size/24;
  if(vs!==null){need(vs.link===ds.i&&vs.ents===2&&vs.size===n*2&&tag.get(0x6ffffff0)===vs.addr&&map(vs.addr,vs.size)===vs.off);}
  else need(!tag.has(0x6ffffff0)&&defs.size===0&&needs.size===0);
  const symbols=[];
  for(let i=0;i<n;i++){
    if(i%256===0)guard();const o=ds.off+i*24;
    const name=str(strings,u32(b,o)),bind=b[o+4]>>4,typ=b[o+4]&15,vis=b[o+5]&3,idx=u16(b,o+6);
    need(BIND.has(bind)&&TYPES.has(typ)&&[0,1,2,3].includes(vis)&&idx!==0xffff&&((idx<shnum)||idx>=0xff00));
    const value=vs===null?1:u16(b,vs.off+i*2),ver=value&0x7fff,hidden=(value&0x8000)!==0;
    let versionName=null,provider=null;
    if(ver>1){
      if(idx===0){const x=needs.get(ver);need(x!==undefined);versionName=x.name;provider=x.provider;}
      else {const x=defs.get(ver);need(x!==undefined||needs.has(ver));if(x){versionName=x.name;}else{const y=needs.get(ver);versionName=y.name;provider=y.provider;}}
    }
    if(name!=="")symbols.push({name,bind,type:typ,visibility:vis,defined:idx!==0,version:versionName,provider,hidden});
  }
  return {type,entry_positive:entry>0,interp,stack_noexec:true,needed,soname,version_defs:[...defs.values()].map(x=>x.name),version_needs:[...needs.values()].map(x=>[x.provider,x.name]),symbols,redirect_absent:true,dynamic:true};
}
export function matchSymbols(addon,providers,guard=()=>{}){
  // providers include running Node executable (global candidate), and complete
  // fixed-path candidate DT_NEEDED closure. This is NOT actual ld.so lookup,
  // GNU hash traversal, relocations, IFUNC, constructors, symbol interposition.
  const definitions=new Map(),by=new Map(providers.map(p=>[p.name,p]));
  const wanted=new Set(addon.symbols.filter(x=>!x.defined&&x.bind!==0).map(x=>x.name));need(wanted.size<=2048);
  for(const p of providers){
    guard();
    let i=0;for(const x of p.elf.symbols){
      if(i++%256===0)guard();
      if(!wanted.has(x.name)||!x.defined||![1,2,10].includes(x.bind)||![0,3].includes(x.visibility)||x.provider!==null)continue;
      const key=x.name;const a=definitions.get(key)??[];a.push({provider:p.name,version:x.version,type:x.type,bind:x.bind,hidden:x.hidden});definitions.set(key,a);
    }
  }
  const versions=addon.version_needs.map(([lib,v])=>({library:lib,version:v,defined:by.has(lib)&&by.get(lib).elf.version_defs.includes(v)}));
  const requirements=[];let strong=0,weak=0;
  for(const x of addon.symbols){
    guard();if(x.defined||x.bind===0)continue;
    need([1,2,10].includes(x.bind)&&x.name.length<=1024&&requirements.length<2048);
    const found=(definitions.get(x.name)??[]).filter(d=>(x.version!==null?d.version===x.version:d.version===null||!d.hidden)&&(x.type===0||x.type===d.type||x.type===2&&d.type===10));
    const hits=[...new Map(found.map(x=>[JSON.stringify(x),x])).values()];need(hits.length<=64);
    if(hits.length===0){if(x.bind===2)weak++;else strong++;}
    requirements.push({name:x.name,version:x.version,version_provider:x.provider,bind:x.bind,type:x.type,matches:hits});
  }
  const init=addon.symbols.filter(x=>x.name==="napi_register_module_v1"&&x.defined&&[1,2].includes(x.bind)&&[0,3].includes(x.visibility)&&x.type===2);
  return {versions,requirements,strong_unmatched:strong,weak_unmatched:weak,napi_register_export:init.length===1,static_candidate_matches:versions.every(v=>v.defined)&&strong===0&&init.length===1};
}
