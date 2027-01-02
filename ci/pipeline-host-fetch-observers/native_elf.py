"""Bounded static ELF shape and file inventory. No loader/process/filesystem use."""
import hashlib
import json
import math
import re
import struct

ACTUAL_ABI_ADMISSION = None
LAYOUT_SHA = "3fce24e82a34a40a76a308eee887727e9289bee1067f1713f677cc767dfb90ef"
GRAPH_SHA = "92d8b8803f1025956219dc275bae37c05f5c9f9533c1cfd25f69bca0e1ae279a"
NATIVE = {
    "node_modules/@esbuild/linux-x64/bin/esbuild": (
        "@esbuild/linux-x64", "0.28.2",
        "sha512-4xTZr1FUmSoQW4XIWmit3tzQrUTZM+N3P0XV8xROKYF50XfI7xeO90+1bZvNwxIufQ9hDQVRJH5YhgPVF8A/HQ==",
        "EXECUTABLE"),
    "node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node": (
        "@rollup/rollup-linux-x64-gnu", "4.59.0",
        "sha512-3AHmtQq/ppNuUspKAlvA8HtLybkDflkMuLK4DPo77DfthRb71V84/c4MlWJXixZz4uruIH4uaa07IqoAkG64fg==",
        "ADDON"),
}
MAX_ELF = 64*1024*1024
MAX_FILES = 30000
MAX_TOTAL = 512*1024*1024
PAGE = 4096 # prospective page overlap conservatism, actual page size unbound
U64 = (1<<64)-1
# Conservative prospective budget, not an actual kernel/loader limit:
MAX_LOAD_MEM = 64*1024*1024
MAX_MAPPED_MEM = 128*1024*1024
MAX_LOAD_SPAN = 256*1024*1024
MAX_ALIGN = 2*1024*1024
MAX_USER_END = 1<<47
# Recognized generic/GNU dynamic tag numbers only, NOT semantic validation.
# Unknown OS/processor extensions and all redirect/audit/textrel tags refuse.
DYN_TAGS = frozenset((1,2,3,4,5,6,7,8,9,10,11,12,13,14,
                      17,18,19,20,21,23,24,25,26,27,28,30,
                      32,33,34,35,36,37,0x6ffffef5,0x6ffffff0,
                      0x6ffffff9,0x6ffffffa,0x6ffffffb,0x6ffffffc,
                      0x6ffffffd,0x6ffffffe,0x6fffffff))
class Hold(ValueError):
    pass
def need(ok, code):
    if not ok:
        raise Hold(code)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def bounds(off,n,size,code):
    need(type(off) is int and type(n) is int and 0<=off<=size and 0<=n<=size-off,code)
def unpack(fmt,b,off,code):
    bounds(off,struct.calcsize(fmt),len(b),code)
    return struct.unpack_from(fmt,b,off)
def elf_projection(b,role):
    # Generic fixture/static API remains strict, not an inspection exception.
    return _elf_projection(b,role,False)

def _elf_projection(b,role,pinned_addon_inspection):
    need(type(b) is bytes and 64<=len(b)<=MAX_ELF,"ELF_SIZE")
    need(role in ("EXECUTABLE","ADDON"),"ROLE")
    ident,typ,mach,ver,entry,phoff,shoff,flags,ehsize,phentsize,phnum,shentsize,shnum,shstrndx=unpack("<16sHHIQQQIHHHHHH",b,0,"HEADER")
    need(ident[:7]==b"\x7fELF\x02\x01\x01" and ident[7] in (0,3) and ident[8:]==bytes(8),"IDENT")
    need(mach==62 and ver==1 and flags==0 and ehsize==64 and phentsize==56 and 1<=phnum<=128,"HEADER")
    need((role=="ADDON" and typ==3 and (entry==0 or pinned_addon_inspection)) or (role=="EXECUTABLE" and typ in (2,3) and entry>0),"ELF_TYPE")
    nonzero_addon=role=="ADDON" and entry>0
    need(phoff>=64 and phoff%8==0,"PH_OFFSET")
    bounds(phoff,phnum*56,len(b),"PH_TABLE")
    if shoff==0:
        need(shnum==0 and shstrndx==0 and shentsize in (0,64),"SH_ABSENCE")
    else:
        need(shoff>=64 and shentsize==64 and 1<=shnum<=8192 and shstrndx<shnum,"SH_HEADER")
        bounds(shoff,shnum*64,len(b),"SH_TABLE")
    loads=[];interp=None;interp_span=None;dynamic=None;stack=None;phdr=None
    for i in range(phnum):
        pt,pf,off,va,pa,fs,ms,align=unpack("<IIQQQQQQ",b,phoff+i*56,"PH")
        need(pt in (0,1,2,3,4,6,7,0x6474e550,0x6474e551,0x6474e552,0x6474e553,0x6474e554),"PH_TYPE")
        need(pf&~7==0 and not (pf&1 and pf&2),"WX")
        need(fs<=ms and va<=U64-ms,"PH_SIZE")
        bounds(off,fs,len(b),"PH_FILE")
        need(align in (0,1) or (align<=MAX_ALIGN and align&(align-1)==0),"ALIGN")
        if pt==1:
            need(ms>0 and off%PAGE==va%PAGE and (align<=1 or off%align==va%align) and (not loads or va>loads[-1][1]),"LOAD_ALIGN")
            need(ms<=MAX_LOAD_MEM and va+ms<=MAX_USER_END,"LOAD_MEMORY")
            loads.append((off,va,fs,ms,pf))
        elif pt==3:
            need(interp is None and not loads and 2<=fs<=128 and fs==ms,"INTERP")
            raw=b[off:off+fs]
            need(raw==b"/lib64/ld-linux-x86-64.so.2\x00","INTERP")
            interp=raw[:-1].decode("ascii");interp_span=(off,va,fs)
        elif pt==2:
            need(dynamic is None and fs%16==0 and 16<=fs<=65536 and fs==ms and pf&1==0,"DYNAMIC")
            dynamic=(off,va,fs)
        elif pt==6:
            need(phdr is None and not loads and off==phoff and fs==ms==phnum*56,"PHDR")
            phdr=(off,va,fs)
        elif pt==0x6474e551:
            need(stack is None and pf&1==0,"STACK")
            stack=pf
    need(loads and len(loads)<=32,"LOADS")
    need(stack is not None and stack&1==0,"STACK_REQUIRED")
    # Sum page-rounded extents conservatively (shared pages may count twice).
    # Bound the entire lowest/highest virtual span separately.
    mapped=sum(((va+ms+PAGE-1)//PAGE-va//PAGE)*PAGE for _,va,_,ms,_ in loads)
    span=((loads[-1][1]+loads[-1][3]+PAGE-1)//PAGE-loads[0][1]//PAGE)*PAGE
    need(mapped<=MAX_MAPPED_MEM and 0<span<=MAX_LOAD_SPAN,"LOAD_MAP_BUDGET")
    # Require no overlapping byte ranges or W/X union on 4KiB shared pages.
    for i,(_,va,_,ms,pf) in enumerate(loads):
        for _,vb,_,ns,qf in loads[i+1:]:
            need(va+ms<=vb or vb+ns<=va,"LOAD_OVERLAP")
            a0,a1=va//PAGE,(va+ms-1)//PAGE
            b0,b1=vb//PAGE,(vb+ns-1)//PAGE
            if a0<=b1 and b0<=a1:
                need(not ((pf|qf)&1 and (pf|qf)&2),"PAGE_WX")
    if role=="EXECUTABLE":
        need(any(pf&1 and va<=entry<va+fs for _,va,fs,_,pf in loads),"ENTRY")
    else:
        need(interp is None and dynamic is not None,"ADDON_DYNAMIC")
        if nonzero_addon:
            # Exact file-backed executable mapping; never transfer control here.
            need(sum(bool(pf&1 and not pf&2 and va<=entry<va+fs) for _,va,fs,_,pf in loads)==1,"ADDON_ENTRY_MAPPING")
    def vaddr(addr,n,code):
        matches=[off+addr-va for off,va,fs,_,_ in loads if va<=addr and n<=fs-(addr-va)]
        need(len(matches)==1,code)
        bounds(matches[0],n,len(b),code)
        return matches[0]
    if phdr is not None:
        off,va,fs=phdr;need(vaddr(va,fs,"PHDR_MAPPING")==off,"PHDR_MAPPING")
    if interp_span is not None:
        off,va,fs=interp_span;need(vaddr(va,fs,"INTERP_MAPPING")==off,"INTERP_MAPPING")
    tags={};needed=[];versions=[]
    if dynamic is not None:
        off,va,fs=dynamic
        need(vaddr(va,fs,"DYNAMIC_MAPPING")==off,"DYNAMIC_MAPPING")
        end=False
        for pos in range(off,off+fs,16):
            tag,value=unpack("<qQ",b,pos,"DYN_ENTRY")
            if end:
                need(tag==0 and value==0,"DYN_TRAILING")
            elif tag==0:
                need(value==0,"DYN_NULL");end=True
            else:
                # No loader search overrides, audit hooks, auxiliary/filter,
                # text relocations, or conflicting singleton tags.
                need(tag not in (15,29,22,0x6ffffefb,0x6ffffefc,0x7ffffffd,0x7fffffff),"DYN_REDIRECT")
                need(tag in DYN_TAGS,"DYN_TAG_UNKNOWN")
                if tag==1:
                    needed.append(value)
                    need(len(needed)<=64,"NEEDED_CAP")
                else:
                    need(tag not in tags,"DYN_DUPLICATE");tags[tag]=value
        need(end and not(tags.get(30,0)&4),"DYN_TERMINATION")
        if nonzero_addon:
            # GNU DF_1_PIE and DF_1_NOOPEN reject dlopen candidates. Absence
            # is not proof of non-executability, ABI, or harmless initializers.
            need(21 not in tags and not(tags.get(0x6ffffffb,0)&(0x08000000|0x40)),"ADDON_EXEC_INTENT")
        need((0x6ffffffe in tags)==(0x6fffffff in tags),"VERNEED_PAIR")
        if needed or 0x6ffffffe in tags or 14 in tags:
            need(5 in tags and 10 in tags and 0<tags[10]<=8*1024*1024,"STRTAB")
            st=vaddr(tags[5],tags[10],"STRTAB")
            strings=b[st:st+tags[10]]
            need(strings[:1]==b"\x00","STRTAB")
            def name(idx,code,lib=False):
                need(0<=idx<len(strings),code)
                stop=strings.find(b"\x00",idx,min(idx+256,len(strings)))
                need(stop>idx,code)
                z=strings[idx:stop]
                pattern=rb"[A-Za-z0-9_+.-]+[.]so(?:[.][A-Za-z0-9_+.-]+)?" if lib else rb"[A-Za-z0-9_.+-]{1,127}"
                need(re.fullmatch(pattern,z) is not None and b".." not in z,code)
                return z.decode("ascii")
            needed=[name(x,"NEEDED_NAME",True) for x in needed]
            need(len(set(needed))==len(needed),"NEEDED_DUP")
            need(role!="EXECUTABLE" or not needed or interp is not None,"NEEDED_INTERP")
            if 14 in tags:name(tags[14],"SONAME")
            have=0x6ffffffe in tags
            need(have==(0x6fffffff in tags),"VERNEED_PAIR")
            if have:
                base=tags[0x6ffffffe]; count=tags[0x6fffffff]
                need(1<=count<=64,"VERNEED_COUNT")
                cur=base
                for i in range(count):
                    vv,cnt,file,aux,nxt=unpack("<HHIII",b,vaddr(cur,16,"VERNEED"),"VERNEED")
                    need(vv==1 and 1<=cnt<=128 and aux>=16 and aux%4==0,"VERNEED")
                    lib=name(file,"VERNEED_FILE",True);need(lib in needed,"VERNEED_LIB")
                    at=cur+aux
                    for j in range(cnt):
                        hv,fl,oth,nm,n=unpack("<IHHII",b,vaddr(at,16,"VERNAUX"),"VERNAUX")
                        need(oth&0x7fff>=2 and fl&~3==0,"VERNAUX")
                        version=name(nm,"VERNEED_NAME")
                        versions.append((lib,version));need(len(versions)<=256,"VERNEED_LIMIT")
                        need((j==cnt-1 and n==0) or (j<cnt-1 and n>=16 and n%4==0),"VERNAUX_NEXT")
                        at+=n
                    need((i==count-1 and nxt==0) or (i<count-1 and nxt>=16 and nxt%4==0),"VERNEED_NEXT")
                    cur+=nxt
                need(len(set(versions))==len(versions),"VERNEED_DUP")
    else:
        need(interp is None,"INTERP_DYNAMIC")
    return {"status":"ELF_SHAPE_ONLY","role":role,"elf_type":typ,"bytes":len(b),
            "sha256":sha(b),"interp":interp,"needed":needed,
            "version_needs":[list(x) for x in versions],"dynamic_tags":sorted(tags),
            "dynamic_flag_values":[tags.get(30,0),tags.get(0x6ffffffb,0)],
            "load_segments":len(loads),"stack_noexec":stack is not None,
            "actual_abi":False,"authority":False,**({"inspection_entry_policy":"PINNED_ADDON_NONZERO_FILE_BACKED_NO_PIE_NOOPEN_DEBUG"} if nonzero_addon else {})}

NATIVE_SHAPE_CHECKS=frozenset(('ADDON_ENTRY_MAPPING', 'ADDON_EXEC_INTENT', 'ADDON_DYNAMIC', 'ALIGN', 'DYNAMIC', 'DYNAMIC_MAPPING', 'DYN_DUPLICATE', 'DYN_ENTRY', 'DYN_NULL', 'DYN_REDIRECT', 'DYN_TAG_UNKNOWN', 'DYN_TERMINATION', 'DYN_TRAILING', 'ELF_SIZE', 'ELF_TYPE', 'ENTRY', 'HEADER', 'IDENT', 'INTERP', 'INTERP_DYNAMIC', 'INTERP_MAPPING', 'LOADS', 'LOAD_ALIGN', 'LOAD_MAP_BUDGET', 'LOAD_MEMORY', 'LOAD_OVERLAP', 'NEEDED_CAP', 'NEEDED_DUP', 'NEEDED_INTERP', 'NEEDED_NAME', 'PAGE_WX', 'PH', 'PHDR', 'PHDR_MAPPING', 'PH_FILE', 'PH_OFFSET', 'PH_SIZE', 'PH_TABLE', 'PH_TYPE', 'ROLE', 'SH_ABSENCE', 'SH_HEADER', 'SH_TABLE', 'SONAME', 'STACK', 'STACK_REQUIRED', 'STRTAB', 'VERNAUX', 'VERNAUX_NEXT', 'VERNEED', 'VERNEED_COUNT', 'VERNEED_DUP', 'VERNEED_FILE', 'VERNEED_LIB', 'VERNEED_LIMIT', 'VERNEED_NAME', 'VERNEED_NEXT', 'VERNEED_PAIR', 'WX'))
def native_failure(body,role,check,pinned_addon_inspection=False):
    # Independent finite header projection only; no later parser steps are run
    # after failure, no address/segment/section contents, no new acceptance.
    q={"role":role,"check":check,"elf_type":None,"entry":None,
       "ident_valid":None,"header_valid":None,"type_entry_valid":None}
    if type(body)is not bytes or len(body)<64:return q
    ident,typ,mach,ver,entry,phoff,shoff,flags,ehsize,phentsize,phnum,shentsize,shnum,shstrndx=struct.unpack_from("<16sHHIQQQIHHHHHH",body)
    q["ident_valid"]=ident[:7]==b"\x7fELF\x02\x01\x01" and ident[7] in (0,3) and ident[8:]==bytes(8)
    if not q["ident_valid"]:return q
    q["header_valid"]=mach==62 and ver==1 and flags==0 and ehsize==64 and phentsize==56 and 1<=phnum<=128
    q["elf_type"]={0:"ET_NONE",1:"ET_REL",2:"ET_EXEC",3:"ET_DYN",4:"ET_CORE"}.get(typ,"OTHER")
    q["entry"]="ZERO" if entry==0 else "NONZERO"
    q["type_entry_valid"]=(role=="ADDON" and typ==3 and (entry==0 or pinned_addon_inspection)) or (role=="EXECUTABLE" and typ in (2,3) and entry>0)
    return q

def native_file(path,body,package,version,integrity):
    return _native_file(path,body,package,version,integrity,False)

def native_inspection_file(path,body,package,version,integrity):
    # Only the one exact selected Rollup archive/physical leaf qualifies for
    # additional shape inspection. Existing actual ABI seal remains None.
    return _native_file(path,body,package,version,integrity,
                        path=="node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node")

def _native_file(path,body,package,version,integrity,pinned_addon_inspection):
    need(type(path) is str and path in NATIVE,"NATIVE_PATH")
    n,v,s,role=NATIVE[path]
    need(all(type(x)is str for x in (package,version,integrity)) and (package,version,integrity)==(n,v,s),"PACKAGE_PIN")
    # SRI is archive identity from metadata; never equates to file digest.
    try:return _elf_projection(body,role,pinned_addon_inspection)
    except Hold as exc:
        if len(exc.args)==1 and exc.args[0] in NATIVE_SHAPE_CHECKS:
            exc.native_failure=native_failure(body,role,exc.args[0],pinned_addon_inspection)
        raise

def package_flags(b):
    need(1<=len(b)<=262144,"PACKAGE_JSON_SIZE")
    def pairs(items):
        o={}
        for k,v in items:
            need(k not in o,"PACKAGE_JSON_DUPLICATE")
            o[k]=v
        return o
    def reject(_):
        raise Hold("PACKAGE_JSON_NUMBER")
    def finite(x):
        f=float(x);need(math.isfinite(f),"PACKAGE_JSON_NUMBER");return f
    try:o=json.loads(b.decode("utf-8","strict"),object_pairs_hook=pairs,parse_constant=reject,parse_float=finite)
    except Hold:raise
    except (ValueError,TypeError,OverflowError,RecursionError) as err:
        exc=Hold("PACKAGE_JSON")
        exc.json_kind=("UTF8" if isinstance(err,UnicodeError) else "SYNTAX" if isinstance(err,json.JSONDecodeError) else "OTHER")
        raise exc from None
    if type(o) is not dict:
        exc=Hold("PACKAGE_JSON");exc.json_kind="NON_OBJECT";raise exc
    scripts=o.get("scripts",{})
    need(type(scripts) is dict and all(type(k)is str and type(v)is str for k,v in scripts.items()),"PACKAGE_SCRIPTS")
    bin_o=o.get("bin",{})
    need(type(bin_o)is str or (type(bin_o)is dict and all(type(k)is str and type(v)is str for k,v in bin_o.items())),"PACKAGE_BIN")
    return bool(scripts or bin_o or any(k in o for k in ("gypfile","binary","config","os","cpu","libc")))
def file_class(path,body,mode):
    need(type(path) is str and 1<=len(path)<=512 and path.startswith("node_modules/") and
         all(re.fullmatch(r"[A-Za-z0-9_@+.,~!#$%&'=() -]{1,255}",p) is not None and p not in (".","..")
             for p in path.split("/")),"PATH")
    need(type(body) is bytes and len(body)<=MAX_ELF and type(mode) is int and 0<=mode<=0o777,"FILE")
    if path in NATIVE:return "EXPECTED_NATIVE"
    leaf=path.rsplit("/",1)[1].lower()
    sig=body[:8]
    if (sig.startswith((b"\x7fELF",b"MZ",b"\x00asm",b"!<arch>\n",b"\xca\xfe\xba\xbe",
                       b"\xfe\xed\xfa\xce",b"\xfe\xed\xfa\xcf",b"\xce\xfa\xed\xfe",b"\xcf\xfa\xed\xfe",b"\xca\xfe\xba\xbf",
                       b"\xbe\xba\xfe\xca",b"\xbf\xba\xfe\xca"))
        or re.search(r"\.(?:node|so(?:\.[0-9]+)*|dll|dylib|exe|wasm|a|o|obj|class|jar|lib|macho|bin)$",leaf)):
        return "UNEXPECTED_NATIVE_OR_LOADABLE_HOLD"
    if sig.startswith((b"PK\x03\x04",b"\x1f\x8b",b"BZh",b"\xfd7zXZ\x00",b"7z\xbc\xaf\x27\x1c")) or re.search(r"\.(?:tar|tgz|zip|gz|bz2|xz|7z)$",leaf):
        return "ARCHIVE_OR_COMPRESSED_REVIEW_HOLD"
    if leaf=="package.json" and package_flags(body):return "PACKAGE_DECLARATION_REVIEW_HOLD"
    if mode&0o111 or body.startswith((b"#!",b"\xef\xbb\xbf#!")) or re.search(r"\.(?:sh|bash|zsh|fish|ksh|cmd|bat|ps1|vbs|py|pl|rb)$",leaf):
        return "DIRECT_SCRIPT_OR_EXEC_MODE_REVIEW_HOLD"
    return "DATA_OR_NODE_SOURCE_NO_NATIVE_SIGNATURE"
def inventory(rows):
    need(type(rows) is list and 1<=len(rows)<=MAX_FILES,"INVENTORY_COUNT")
    seen=set(); native=set(); counts={}; total=0; native_shapes={}
    for row in rows:
        need(type(row) is tuple and len(row)==3,"ROW")
        path,body,mode=row
        c=file_class(path,body,mode)
        need(path not in seen,"DUPLICATE_PATH");seen.add(path)
        total+=len(body);need(total<=MAX_TOTAL,"INVENTORY_SIZE")
        counts[c]=counts.get(c,0)+1
        if c=="EXPECTED_NATIVE":
            native.add(path);n,v,s,_=NATIVE[path]
            native_shapes[path]=native_file(path,body,n,v,s)
    need(native==NATIVE.keys(),"NATIVE_SET")
    # All bytes supplied are fixture input; never a complete actual fs scan.
    return {"status":"INVENTORY_SHAPE_REVIEW_HOLD","counts":counts,"bytes":total,"native_shapes":native_shapes,
            "all_files_actual":False,"actual_abi":False,"authority":False}
def refuse_dispatch(*args,**kwargs):
    raise Hold("ACTUAL_ABI_ADMISSION_UNBOUND")
