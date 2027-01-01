"""Strict pure OSV querybatch receipt projection; NO live transport or authority."""
import json,hashlib,re,datetime
COUNT=216
QUERY_BYTES=15907
QUERY_SHA="7d8eb297d19044ca0ed578e84ce2f54d23c50ea92c1a887e8f8f95acf7b5642e"
MAX_BODY=2097152
MAX_IDS_PER_RESULT=128
MAX_TOTAL_IDS=4096
MAX_RECEIPT=2097152
NAME=re.compile(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z")
VERSION=re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?\Z")
ID=re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
UTC=re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?Z\Z")
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def parse(b,limit):
    need(type(b) is bytes and 0<len(b)<=limit,"BODY_CAP")
    def pairs(p):
        d={}
        for k,v in p:
            need(k not in d and len(k)<=128 and all(not 0xd800<=ord(c)<=0xdfff for c in k),"KEY")
            d[k]=v
        return d
    def deny(x):raise Hold("NUMERIC")
    try:o=json.loads(b.decode("utf-8"),object_pairs_hook=pairs,parse_constant=deny,parse_float=deny)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON_INVALID") from None
    todo=[(o,0)];count=0
    while todo:
        x,depth=todo.pop();count+=1;need(depth<=12 and count<=100000,"COMPLEXITY")
        if type(x) is dict:need(len(x)<=256,"OBJECT_CAP");todo.extend((v,depth+1) for v in x.values())
        elif type(x) is list:need(len(x)<=4096,"ARRAY_CAP");todo.extend((v,depth+1) for v in x)
        elif type(x) is str:need(len(x)<=256 and all(not 0xd800<=ord(c)<=0xdfff for c in x),"STRING")
        else:need(type(x) is type(None),"TYPE")
    return o
def validate_query(raw):
    need(len(raw)==QUERY_BYTES and sha(raw)==QUERY_SHA,"QUERY_PIN")
    o=parse(raw,QUERY_BYTES);need(type(o) is dict and set(o)=={"queries"} and type(o["queries"]) is list and len(o["queries"])==COUNT,"QUERY_SHAPE")
    ordered=[]
    for x in o["queries"]:
        need(type(x) is dict and set(x)=={"package","version"} and type(x["package"]) is dict and set(x["package"])=={"ecosystem","name"},"QUERY_ENTRY")
        n=x["package"]["name"];v=x["version"]
        need(x["package"]["ecosystem"]=="npm" and type(n) is str and len(n)<=214 and NAME.fullmatch(n) and type(v) is str and len(v)<=128 and VERSION.fullmatch(v),"QUERY_IDENTITY")
        ordered.append((n,v))
    need(ordered==sorted(set(ordered)) and canonical(o)+b"\n"==raw,"QUERY_ORDER")
    return ordered
def result_projection(raw,count=COUNT):
    need(type(count) is int and count==COUNT,"RESPONSE_COUNT")
    o=parse(raw,MAX_BODY);need(type(o) is dict and set(o)=={"results"} and type(o["results"]) is list and len(o["results"])==count,"RESPONSE_SHAPE")
    matches=[];total=0
    for i,item in enumerate(o["results"]):
        need(type(item) is dict and set(item)<={"vulns","next_page_token"},"RESULT_SHAPE")
        if "next_page_token" in item:need(item["next_page_token"]=="","PAGINATION_HOLD")
        vs=item.get("vulns",[]);need(type(vs) is list and len(vs)<=MAX_IDS_PER_RESULT,"RESULT_CAP")
        seen=set();advisories=[]
        for v in vs:
            need(type(v) is dict and set(v)=={"id","modified"} and type(v["id"]) is str and ID.fullmatch(v["id"]) and v["id"] not in seen and type(v["modified"]) is str and UTC.fullmatch(v["modified"]),"ADVISORY_FIELDS")
            try:datetime.datetime.fromisoformat(v["modified"][:-1]+"+00:00")
            except ValueError:raise Hold("ADVISORY_DATE") from None
            seen.add(v["id"]);advisories.append(v)
        total+=len(advisories);need(total<=MAX_TOTAL_IDS,"TOTAL_ID_CAP")
        if advisories:matches.append({"ordinal":i,"advisories":sorted(advisories,key=lambda x:x["id"])})
    z={"status":"PROVISIONAL_OSV_OBSERVED_ADVISORY_HOLD","query_sha256":QUERY_SHA,"response_sha256":sha(raw),"response_bytes":len(raw),"ordered_results":count,"matched_coordinates":len(matches),"advisory_records":total,"matches":matches,"raw_published":False,"security_cleared":False,"resolver_authority":False}
    need(len(canonical(z))<=MAX_RECEIPT,"RECEIPT_CAP");return z
