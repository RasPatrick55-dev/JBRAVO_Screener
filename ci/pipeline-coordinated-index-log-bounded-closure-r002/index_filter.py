"""Strict subset of npm default range semantics covering the frozen first wave."""
import json,hashlib,re,math
from functools import total_ordering
NUM=r"(?:0|[1-9][0-9]*)"
ID=r"[0-9A-Za-z-]+"
VERSION=re.compile(rf"({NUM})\.({NUM})\.({NUM})(?:-({ID}(?:\.{ID})*))?(?:\+({ID}(?:\.{ID})*))?\Z")
CARET_PART=re.compile(rf"\^({NUM})\.({NUM})\Z")
MAX_SAFE=9007199254740991
class Hold(ValueError):pass
def need(x,k):
    if not x:raise Hold(k)
@total_ordering
class Version:
    def __init__(self,s):
        need(type(s) is str and 0<len(s)<=256,"VERSION_TYPE")
        m=VERSION.fullmatch(s);need(m is not None,"VERSION_GRAMMAR")
        self.core=tuple(int(x) for x in m.group(1,2,3))
        need(all(x<=MAX_SAFE for x in self.core),"VERSION_NUMBER")
        self.pre=tuple(m.group(4).split(".")) if m.group(4) else ()
        need(all(not x.isdigit() or (x=="0" or not x.startswith("0")) and int(x)<=MAX_SAFE for x in self.pre),"PRERELEASE_NUMERIC")
    def __eq__(self,o):return isinstance(o,Version) and self.core==o.core and self.pre==o.pre
    def __lt__(self,o):
        if self.core!=o.core:return self.core<o.core
        if not self.pre:return False
        if not o.pre:return True
        for a,b in zip(self.pre,o.pre):
            if a==b:continue
            if a.isdigit() and b.isdigit():return int(a)<int(b)
            if a.isdigit()!=b.isdigit():return a.isdigit()
            return a<b
        return len(self.pre)<len(o.pre)
class Clause:
    def __init__(self,s):
        self.op="exact";self.upper=None;self.partial=False
        if re.fullmatch(r">=[^ ]+ <"+NUM,s):
            self.op="compound_interval";lo,hi=s.split(" ")
            self.lower=Version(lo[2:]);self.upper=Version(hi[1:]+".0.0-0")
            need(self.lower<self.upper,"RANGE_EMPTY")
        elif " - " in s:
            self.op="hyphen";parts=s.split(" - ");need(len(parts)==2,"RANGE_SUBSET")
            lo,hi=parts
            def endpoint(x):
                # Only observed full exact or bare major endpoints.
                if re.fullmatch(NUM,x):return Version(x+".0.0"),True
                return Version(x),False
            self.lower,_=endpoint(lo);upper,partial=endpoint(hi)
            self.upper=Version(str(upper.core[0]+1)+".0.0-0") if partial else upper
            self.partial=partial
        elif s=="*":
            self.op="any";self.lower=Version("0.0.0")
        elif s.startswith("~"):
            self.op="tilde";self.lower=Version(s[1:]);a,b,c=self.lower.core
            self.upper=Version(str(a)+"."+str(b+1)+".0-0")
        elif s.startswith("^"):
            self.op="caret";body=s[1:];m=CARET_PART.fullmatch(s)
            major_only=re.fullmatch(NUM,body) is not None
            if major_only:
                self.partial=True;body=body+".0.0"
            elif m:
                self.partial=True;body=m.group(1)+"."+m.group(2)+".0"
            self.lower=Version(body);a,b,c=self.lower.core
            if a>0 or major_only:up=(a+1,0,0)
            elif b>0 or self.partial:up=(0,b+1,0)
            else:up=(0,0,c+1)
            self.upper=Version(".".join(map(str,up))+"-0")
        elif s.startswith(">="):
            self.op="gte";self.lower=Version(s[2:])
        else:self.lower=Version(s)
    def matches(self,v):
        # Default node-semver excludes prereleases unless this comparator set
        # explicitly opts into that same major/minor/patch prerelease tuple.
        if v.pre and not (self.lower.pre and self.lower.core==v.core or self.op=="hyphen" and not self.partial and self.upper.pre and self.upper.core==v.core):return False
        if self.op=="hyphen":return v>=self.lower and (v<self.upper if self.partial else v<=self.upper)
        if self.op=="any":return not v.pre
        if self.op=="exact":return v==self.lower
        if self.op=="gte":return v>=self.lower
        return v>=self.lower and v<self.upper
def compile_range(r):
    need(type(r) is str and 0<len(r)<=256 and r.strip()==r,"RANGE_TYPE")
    parts=r.split(" || ");need(len(parts)<=4 and all(x and (" " not in x or re.fullmatch(r"[^ ]+ - [^ ]+",x) or re.fullmatch(r">=[^ ]+ <"+NUM,x)) for x in parts),"RANGE_SUBSET")
    return tuple(Clause(x) for x in parts)
def matches(version,r):return any(c.matches(Version(version)) for c in compile_range(r))
def canonical(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def sha(b):return hashlib.sha256(b).hexdigest()
def parse_index(raw,body_limit=8388608,node_limit=1000000):
    need(type(raw) is bytes and 0<len(raw)<=body_limit,"BODY_CAP")
    def pairs(items):
        d={}
        for k,v in items:
            need(k not in d and len(k)<=4096 and all(not 0xd800<=ord(c)<=0xdfff for c in k),"KEY")
            d[k]=v
        return d
    def nonfinite(x):raise Hold("NONFINITE")
    try:o=json.loads(raw.decode("utf-8"),object_pairs_hook=pairs,parse_constant=nonfinite)
    except Hold:
        raise
    except (ValueError,UnicodeError,RecursionError):
        raise Hold("JSON_INVALID") from None
    todo=[(o,0)];nodes=0
    while todo:
        x,d=todo.pop();nodes+=1;need(d<=32 and nodes<=node_limit,"JSON_COMPLEXITY")
        if type(x) is dict:need(len(x)<=20000,"OBJECT_COUNT");todo.extend((v,d+1) for v in x.values())
        elif type(x) is list:need(len(x)<=20000,"ARRAY_COUNT");todo.extend((v,d+1) for v in x)
        elif type(x) is str:need(len(x)<=262144 and all(not 0xd800<=ord(c)<=0xdfff for c in x),"STRING")
        elif type(x) is float:need(math.isfinite(x),"NONFINITE")
    need(type(o) is dict,"OBJECT")
    return o
def compatible_versions(o,request):
    need(o.get("name")==request["name"] and type(o.get("versions")) is dict and 0<len(o["versions"])<=20000,"INDEX_IDENTITY")
    ranges=sorted(set(e["range"] for e in request["incoming"]))
    need(0<len(ranges)<=128,"RANGE_COUNT")
    compiled=[compile_range(r) for r in ranges]
    result=[]
    for key,v in sorted(o["versions"].items()):
        z=Version(key);need(type(v) is dict and v.get("name")==request["name"] and v.get("version")==key,"VERSION_IDENTITY")
        hits=[i for i,cs in enumerate(compiled) if any(c.matches(z) for c in cs)]
        if hits:result.append((key,hits,v))
    return ranges,result
def project_index(raw,request,project_version,projection_cap=1048576):
    o=parse_index(raw);ranges,eligible=compatible_versions(o,request)
    records=[];used=0
    for v,hits,obj in eligible:
        row=project_version(request["name"],v,obj)
        row["matching_range_ordinals"]=hits
        n=len(canonical(row));used+=n
        need(used<=projection_cap,"PROJECTION_CAP")
        records.append(row)
    out={"name":request["name"],"body_sha256":sha(raw),"body_bytes":len(raw),"catalog_versions":len(o["versions"]),"catalog_keys":sorted(o["versions"]),"catalog_key_sha256":sha(canonical(sorted(o["versions"]))),"ranges":ranges,"compatible_count":len(eligible),"candidates":records,"scope":"RANGE_FILTER_ONLY_NO_SELECTION"}
    need(len(canonical(out))<=projection_cap,"PROJECTION_CAP")
    return out
