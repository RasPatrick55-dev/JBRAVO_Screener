"""Inert source candidate, no real file materialization or runtime authority."""
import base64, hashlib, json, re, zlib
from dataclasses import dataclass
from types import MappingProxyType

class Hold(ValueError): pass
def need(x, why):
    if not x: raise Hold(why)
def sha(b): return hashlib.sha256(b).hexdigest()
COMPONENT=re.compile(r"[A-Za-z0-9_@.+~-][A-Za-z0-9_@.+~ -]{0,199}\Z")
PACKAGE=re.compile(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z")
VERSION=re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[A-Za-z0-9.-]+)?(?:\+[A-Za-z0-9.-]+)?\Z")
def parts(s):
    need(type(s) is str and 0<len(s)<=512 and s.isascii(),"PATH")
    p=s.split("/")
    need(len(p)<=32 and all(COMPONENT.fullmatch(x) and x not in (".","..") and not x.endswith((".", " ")) for x in p),"PATH")
    return tuple(p)
def location(s):
    p=parts(s);i=0;names=[]
    while i<len(p):
        need(p[i]=="node_modules" and i+1<len(p),"LAYOUT_PATH")
        i+=1;n=p[i];i+=1
        if n.startswith("@"):
            need(i<len(p),"LAYOUT_PATH");n+="/"+p[i];i+=1
        need(PACKAGE.fullmatch(n),"LAYOUT_PACKAGE");names.append(n)
    need(names,"LAYOUT_PATH");return p,tuple(names)
def octal(b,field_name=None,member=None):
    m=re.fullmatch(rb" *([0-7]+)[\x00 ]+",b)
    if m is None:
        # Diagnostic classification only. No alternate numeric interpretation.
        shape=("ALL_NUL" if not any(b) else "ALL_PADDING" if all(x in (0,32) for x in b)
               else "BINARY_MARKER" if b[:1] in (b"\x80",b"\xff")
               else "UNTERMINATED_DIGITS" if re.fullmatch(rb" *[0-7]+",b) else "OTHER")
        exc=Hold("OCTAL");exc.octal_failure={"field":field_name,"member":member,"shape":shape};raise exc
    return int(m[1],8)
def ignored_owner(b,field_name,member):
    # The only newly accepted representation: an entirely omitted fixed-width
    # ownership field. None is distinct from the numeric octal value zero.
    # Ownership is NEVER applied or retained as a materialization instruction.
    need(field_name in ("UID","GID") and type(b)is bytes and len(b)==8,"OCTAL")
    return None if b==bytes(8) else octal(b,field_name,member)

def text_shape(b):
    s,sep,rest=b.partition(b"\0")
    if sep and any(rest):
        if all(x==32 for x in rest):return "TAIL_SPACES_ONLY"
        if all(x in (0,32) for x in rest):return "TAIL_SPACES_NUL"
        if all(x==0 or 32<=x<=126 for x in rest):return "TAIL_OTHER_PRINTABLE"
        return "TAIL_NONASCII_CONTROL"
    high=any(x>=128 for x in s);control=any(x<32 or x==127 for x in s)
    if high or control:return "TEXT_NONASCII_AND_CONTROL" if high and control else "TEXT_NONASCII" if high else "TEXT_CONTROL"
    return "EMPTY_NUL_PADDED" if not s and sep else "ASCII_NUL_PADDED" if sep else "ASCII_UNTERMINATED"

def field(b):
    s,sep,rest=b.partition(b"\0")
    need(not sep or not any(rest),"TEXT_PADDING")
    need(all(32<=x<=126 for x in s),"TEXT_FIELD")
    return s.decode("ascii")

def header_text(h,name,member):
    # Keep exact field grammar and parse order. On a refusal only, classify
    # the other three slices of the same bounded header without accepting them.
    fields={"UNAME":h[265:297],"GNAME":h[297:329],"PREFIX":h[345:500],"NAME":h[:100]}
    try:return field(fields[name])
    except Hold as exc:
        if exc.args in (("TEXT_PADDING",),("TEXT_FIELD",)):
            states={k:text_shape(v) for k,v in fields.items()}
            # Legacy producer layout hypothesis only: no timestamp values,
            # no interpretation or acceptance of this variant.
            legacy={"boundary_nul":h[475]==0,
                    "prefix130_ascii_valid":text_shape(h[345:475]) in ("EMPTY_NUL_PADDED","ASCII_NUL_PADDED","ASCII_UNTERMINATED")}
            for k,v in (("atime",h[476:488]),("ctime",h[488:500])):
                legacy[k+"_absent"]=v==bytes(12)
                legacy[k+"_octal"]=re.fullmatch(rb" *([0-7]+)[\x00 ]+",v) is not None
            exc.text_failure={"field":name,"member":member,"shape":states[name],"field_shapes":states,"legacy_prefix":legacy}
        raise
def canonical_legacy_stamp(b):
    # Node-tar v6.2.1 padOctal for width12: eleven digits + NUL,
    # or ten digits + space + NUL. Presence is mandatory; never parse value.
    return type(b)is bytes and len(b)==12 and re.fullmatch(rb"(?:[0-7]{11}|[0-7]{10} )\x00",b) is not None

def tar_prefix(h,member):
    try:return header_text(h,"PREFIX",member)
    except Hold as exc:
        # A standard valid prefix always wins. Only the exact independently
        # documented old split format may resolve an otherwise refused tail.
        if exc.args!=("TEXT_PADDING",) or h[475]!=0 or not canonical_legacy_stamp(h[476:488]) or not canonical_legacy_stamp(h[488:500]):raise
        if text_shape(h[345:475]) not in ("EMPTY_NUL_PADDED","ASCII_NUL_PADDED","ASCII_UNTERMINATED"):raise
        # Timestamp metadata discarded. All original path checks still apply.
        return field(h[345:475])

@dataclass(frozen=True)
class Limits:
    compressed:int=16*1024*1024
    expanded:int=64*1024*1024
    members:int=4096
    file:int=32*1024*1024
    ratio:int=200
    json:int=65536
def gzip_one(raw,lim):
    need(type(raw) is bytes and 18<=len(raw)<=lim.compressed,"GZIP_CAP")
    need(raw[:4]==b"\x1f\x8b\x08\x00","GZIP_HEADER")
    d=zlib.decompressobj(31)
    try: out=d.decompress(raw,lim.expanded+1)
    except zlib.error: raise Hold("GZIP_FORMAT") from None
    need(len(out)<=lim.expanded and len(out)<=lim.ratio*len(raw),"GZIP_EXPANDED")
    need(d.eof and not d.unconsumed_tail and not d.unused_data,"GZIP_TERMINAL")
    return out
def root_category(p,expected):
    if type(expected)is not str or PACKAGE.fullmatch(expected) is None:return "IDENTITY_UNBOUND"
    ep=expected.split("/")
    if len(ep)==2 and tuple(ep)==p[:2]:return "EXACT_SCOPED_PAIR"
    if p[0]==ep[-1]:return "EXACT_SELECTED_BASENAME" if len(ep)==2 else "EXACT_SELECTED_UNSCOPED"
    if len(ep)==2 and p[0]==ep[0]:return "EXACT_SCOPE_ONLY"
    if p[0].lower()==ep[-1].lower():return "CASEFOLD_BASENAME_ONLY"
    if len(ep)==2 and p[0].lower()==ep[0].lower():return "CASEFOLD_SCOPE_ONLY"
    return "OTHER"

# Exact finite retained ordinal34..52 root candidates; no rule derives a root at runtime.
NAMED_ROOT_PIN=("node_modules/@types/babel__core","@types/babel__core","7.20.5",
    "https://registry.npmjs.org/@types/babel__core/-/babel__core-7.20.5.tgz",
    "sha512-qoQprZvz5wQFJwMDqeseRXWv3rqMvhgpbXFfVyWhbx9X47POIA6i/+dXefEmZKoAgOaTdaIgNSMqMIU61yRyzA==")
NAMED_ROOT_PINS={
    ('node_modules/@types/babel__core', '@types/babel__core', '7.20.5', 'https://registry.npmjs.org/@types/babel__core/-/babel__core-7.20.5.tgz', 'sha512-qoQprZvz5wQFJwMDqeseRXWv3rqMvhgpbXFfVyWhbx9X47POIA6i/+dXefEmZKoAgOaTdaIgNSMqMIU61yRyzA=='): (34, 'babel__core'),
    ('node_modules/@types/babel__generator', '@types/babel__generator', '7.27.1', 'https://registry.npmjs.org/@types/babel__generator/-/babel__generator-7.27.1.tgz', 'sha512-KQmpJ5FrfariHVkTg8oN3AGmEaJLXXLLHain6TMy2Y6P+Lak/Kjro0TZUsclHnNYxZVr9d96aPVJ4dj6nTQh2g=='): (35, 'babel__generator'),
    ('node_modules/@types/babel__template', '@types/babel__template', '7.4.4', 'https://registry.npmjs.org/@types/babel__template/-/babel__template-7.4.4.tgz', 'sha512-h/NUaSyG5EyxBIp8YRxo4RMe2/qQgvyowRwVMzhYhBCONbW8PUsg4lkFMrhgZhUe5z3L3MiLDuvyJ/CaPa2A8A=='): (36, 'babel__template'),
    ('node_modules/@types/babel__traverse', '@types/babel__traverse', '7.28.0', 'https://registry.npmjs.org/@types/babel__traverse/-/babel__traverse-7.28.0.tgz', 'sha512-8PvcXf70gTDZBgt9ptxJ8elBeBjcLOAcOtoO/mPJjtji1+CdGbHgm77om1GrsPxsiE+uXIpNSK64UYaIwQXd4Q=='): (37, 'babel__traverse'),
    ('node_modules/@types/chai', '@types/chai', '5.2.3', 'https://registry.npmjs.org/@types/chai/-/chai-5.2.3.tgz', 'sha512-Mw558oeA9fFbv65/y4mHtXDs9bPnFMZAL/jxdPFUpOHHIXX91mcgEHbS5Lahr+pwZFR8A7GQleRWeI6cGFC2UA=='): (38, 'chai'),
    ('node_modules/@types/d3-array', '@types/d3-array', '3.2.2', 'https://registry.npmjs.org/@types/d3-array/-/d3-array-3.2.2.tgz', 'sha512-hOLWVbm7uRza0BYXpIIW5pxfrKe0W+D5lrFiAEYR+pb6w3N2SwSMaJbXdUfSEv+dT4MfHBLtn5js0LAWaO6otw=='): (39, 'd3-array'),
    ('node_modules/@types/d3-color', '@types/d3-color', '3.1.3', 'https://registry.npmjs.org/@types/d3-color/-/d3-color-3.1.3.tgz', 'sha512-iO90scth9WAbmgv7ogoq57O9YpKmFBbmoEoCHDB2xMBY0+/KVrqAaCDyCE16dUspeOvIxFFRI+0sEtqDqy2b4A=='): (40, 'd3-color'),
    ('node_modules/@types/d3-ease', '@types/d3-ease', '3.0.2', 'https://registry.npmjs.org/@types/d3-ease/-/d3-ease-3.0.2.tgz', 'sha512-NcV1JjO5oDzoK26oMzbILE6HW7uVXOHLQvHshBUW4UMdZGfiY6v5BeQwh9a9tCzv+CeefZQHJt5SRgK154RtiA=='): (41, 'd3-ease'),
    ('node_modules/@types/d3-interpolate', '@types/d3-interpolate', '3.0.4', 'https://registry.npmjs.org/@types/d3-interpolate/-/d3-interpolate-3.0.4.tgz', 'sha512-mgLPETlrpVV1YRJIglr4Ez47g7Yxjl1lj7YKsiMCb27VJH9W8NVM6Bb9d8kkpG/uAQS5AmbA48q2IAolKKo1MA=='): (42, 'd3-interpolate'),
    ('node_modules/@types/d3-path', '@types/d3-path', '3.1.1', 'https://registry.npmjs.org/@types/d3-path/-/d3-path-3.1.1.tgz', 'sha512-VMZBYyQvbGmWyWVea0EHs/BwLgxc+MKi1zLDCONksozI4YJMcTt8ZEuIR4Sb1MMTE8MMW49v0IwI5+b7RmfWlg=='): (43, 'd3-path'),
    ('node_modules/@types/d3-scale', '@types/d3-scale', '4.0.9', 'https://registry.npmjs.org/@types/d3-scale/-/d3-scale-4.0.9.tgz', 'sha512-dLmtwB8zkAeO/juAMfnV+sItKjlsw2lKdZVVy6LRr0cBmegxSABiLEpGVmSJJ8O08i4+sGR6qQtb6WtuwJdvVw=='): (44, 'd3-scale'),
    ('node_modules/@types/d3-shape', '@types/d3-shape', '3.2.0', 'https://registry.npmjs.org/@types/d3-shape/-/d3-shape-3.2.0.tgz', 'sha512-kVd74ta9eof3eJOvbNd1vGKS/XERRyQbT26Og63hIsvDO84cjD5gEOhsXf26w3FSoNlPVz84DOFcKv/oou+fMw=='): (45, 'd3-shape'),
    ('node_modules/@types/d3-time', '@types/d3-time', '3.0.4', 'https://registry.npmjs.org/@types/d3-time/-/d3-time-3.0.4.tgz', 'sha512-yuzZug1nkAAaBlBBikKZTgzCeA+k1uy4ZFwWANOfKw5z5LRhV0gNA7gNkKm7HoK+HRN0wX3EkxGk0fpbWhmB7g=='): (46, 'd3-time'),
    ('node_modules/@types/d3-timer', '@types/d3-timer', '3.0.2', 'https://registry.npmjs.org/@types/d3-timer/-/d3-timer-3.0.2.tgz', 'sha512-Ps3T8E8dZDam6fUyNiMkekK3XUsaUEik+idO9/YjPtfj2qruF8tFBXS7XhtE4iIXBLxhmLjP3SXpLhVf21I9Lw=='): (47, 'd3-timer'),
    ('node_modules/@types/deep-eql', '@types/deep-eql', '4.0.2', 'https://registry.npmjs.org/@types/deep-eql/-/deep-eql-4.0.2.tgz', 'sha512-c9h9dVVMigMPc4bwTvC5dxqtqJZwQPePsWjPlpSOnojbor6pGqdk541lfA7AqFQr5pB1BRdq0juY9db81BwyFw=='): (48, 'deep-eql'),
    ('node_modules/@types/estree', '@types/estree', '1.0.8', 'https://registry.npmjs.org/@types/estree/-/estree-1.0.8.tgz', 'sha512-dWHzHa2WqEXI/O1E9OjrocMTKJl2mSrEolh1Iomrv6U+JuNwaHXsXx9bLu5gG7BUWFIN0skIQJQ/L1rIex4X6w=='): (49, 'estree'),
    ('node_modules/@types/prop-types', '@types/prop-types', '15.7.15', 'https://registry.npmjs.org/@types/prop-types/-/prop-types-15.7.15.tgz', 'sha512-F6bEyamV9jKGAFBEmlQnesRPGOQqS2+Uwi0Em15xenOxHaf2hv6L8YCVn3rPdPJOiJfPiCnLIRyvwVaqMY3MIw=='): (50, 'prop-types'),
    ('node_modules/@types/react', '@types/react', '18.3.27', 'https://registry.npmjs.org/@types/react/-/react-18.3.27.tgz', 'sha512-cisd7gxkzjBKU2GgdYrTdtQx1SORymWyaAFhaxQPK9bYO9ot3Y5OikQRvY0VYQtvwjeQnizCINJAenh/V7MK2w=='): (51, 'react v18.3'),
    ('node_modules/@types/react-dom', '@types/react-dom', '18.3.7', 'https://registry.npmjs.org/@types/react-dom/-/react-dom-18.3.7.tgz', 'sha512-MEe3UeoENYVFXzoXEWsvcpg6ZvlrFNlOQ7EOsvhI3CfAXwzPfO8Qwuxd40nepsYKqyyVQnTdEfv68q91yLcKrQ=='): (52, 'react-dom v18.3'),
}
def selected_basename(location,name,version,resolved,integrity):
    # Historical name retained: exact tuple lookup may yield the two observed
    # versioned roots as well, never a runtime-derived/wildcard root.
    if not all(type(v)is str for v in (location,name,version,resolved,integrity)):return None
    row=NAMED_ROOT_PINS.get((location,name,version,resolved,integrity))
    return None if row is None else row[1]

# This table is documentary Git tree metadata only. The original selected
# archive SHA512 remains mandatory; Git SHA1 compares source identity only.
RESOLVE_TREE_SHA="aa0d9e573c347ba035a9e6315fcf69747fe33f99"
RESOLVE_TABLE_SHA="bc41fa7537793a38ebc57c3733125166a9bbd6e64f0a5547c84ecfa063fef2d5"
RESOLVE_PIN=('node_modules/resolve', 'resolve', '1.22.14', 'https://registry.npmjs.org/resolve/-/resolve-1.22.14.tgz', 'sha512-1ZjYvR9sbkiwC5+9QHetqW5HmA2pHRMaoupD01t2HlYnV/vydC2zPwLixhsMieSWVZt0JJRg5LVIk0Ow1D/TrA==')
RESOLVE_QUARANTINE_ROWS=MappingProxyType({'test/pathfilter/deep_ref/node_modules': ('040000', None, '01c9f71036f4fbc9b9e8c6f035a4ab9a38011afc'), 'test/pathfilter/deep_ref/node_modules/deep': ('040000', None, 'b6f4b7ca054b9d671ea32e73b434a9228d3df941'), 'test/pathfilter/deep_ref/node_modules/deep/alt.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/pathfilter/deep_ref/node_modules/deep/deeper': ('040000', None, 'a25e5941d8b2d7a9c94e8dee1449ef66740c24d6'), 'test/pathfilter/deep_ref/node_modules/deep/deeper/ref.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/pathfilter/deep_ref/node_modules/deep/package.json': ('100644', 43, 'fe4b408a06d41ac99d0887eab24a84c4d6e3bf3b'), 'test/pathfilter/deep_ref/node_modules/deep/ref.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/resolver/bar/node_modules': ('040000', None, 'a71db98d4e9cd54b73748f6c3e16a77925fde7d9'), 'test/resolver/bar/node_modules/foo': ('040000', None, 'b94d2d7ec9156addc1588c69f8cf867dd609b009'), 'test/resolver/bar/node_modules/foo/index.js': ('100644', 20, 'bd816eaba4ca3be8e4d68cfc0ae9f64b5aa712cc'), 'test/resolver/biz/node_modules': ('040000', None, 'c014e28c2f33748690fc398452a89180fd1ae3cf'), 'test/resolver/biz/node_modules/garply': ('040000', None, '5bae3def526ca3c03e3a2e80ecb0741919678cd2'), 'test/resolver/biz/node_modules/garply/lib': ('040000', None, '2fb79aa5fee69cffaa1590ce4f05bffc180708ef'), 'test/resolver/biz/node_modules/garply/lib/index.js': ('100644', 33, '0379e29f701f9204caf9f7d4c4884ef30834acba'), 'test/resolver/biz/node_modules/garply/package.json': ('100644', 25, 'babaac58fddb1b7efea440a2b462215c52a7287d'), 'test/resolver/biz/node_modules/grux': ('040000', None, '7f1b2b46e292ce87268aad17f9d0a0a5f492442a'), 'test/resolver/biz/node_modules/grux/index.js': ('100644', 39, '49960555ab4cf8b45024719682810731fde04af2'), 'test/resolver/biz/node_modules/tiv': ('040000', None, '88ef278514ae0d0b4d18b7b63abb8ebd6c68df77'), 'test/resolver/biz/node_modules/tiv/index.js': ('100644', 20, '690aad34a46dc93c1dd9d876aa7201a2f317f62b'), 'test/resolver/nested_symlinks/common/node_modules': ('040000', None, 'bb33266466444a4d49a82f53dc6952ce74c42195'), 'test/resolver/nested_symlinks/common/node_modules/buffer': ('040000', None, 'da3fd5ca93fe8bc0283f905eacd18400c41ca462'), 'test/resolver/nested_symlinks/common/node_modules/buffer/index.js': ('100644', 25, '66c989cbccb4c8404bec74ad3c46d33de6d6ab2e'), 'test/resolver/nested_symlinks/common/node_modules/buffer/package.json': ('100644', 123, '79ff3830908b764ace0a3d7b3f815fa12c1bdf01'), 'test/resolver/nested_symlinks/mylib/node_modules': ('040000', None, '5e64ae0446c02baf01fa0ecf974bb0d3cb0c54c2'), 'test/resolver/nested_symlinks/mylib/node_modules/buffer': ('120000', 32, 'b46997bbc06c3654931c0ff1c5dfb963fbc61f01'), 'test/resolver/nested_symlinks/mylib/node_modules/resolve': ('120000', 14, '59307833b4fee92520a7dbee9f94551732e57895'), 'test/resolver/punycode/node_modules': ('040000', None, '5ee92d6ec73aa3860550d394f5843a6d4bbd8c65'), 'test/resolver/punycode/node_modules/punycode': ('040000', None, 'b0d4a6557ac193f35307a77ee4a6ed14bebbe028'), 'test/resolver/punycode/node_modules/punycode/index.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/resolver/symlinked/_/node_modules': ('040000', None, '094b6663aad48339078d8acfeed35e3a878e6e8f'), 'test/resolver/symlinked/_/node_modules/foo.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/resolver/without_basedir/node_modules': ('040000', None, 'f66c81d0ac3c46bf698ec7c9109568ad0af0f737'), 'test/resolver/without_basedir/node_modules/mymodule.js': ('100644', 157, '2b58aa4087d7587a579b0a8490c6b83d4ef43164'), 'test/shadowed_core/node_modules': ('040000', None, '02e09ca16043da349f6a22fb775ab800f3c6f218'), 'test/shadowed_core/node_modules/util': ('040000', None, 'b0d4a6557ac193f35307a77ee4a6ed14bebbe028'), 'test/shadowed_core/node_modules/util/index.js': ('100644', 0, 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'), 'test/subdirs/node_modules': ('040000', None, '15f63cfed1bdc9bd8116df59e77207d92a35e18f'), 'test/subdirs/node_modules/a': ('040000', None, '898675254ed8c705023e955a9419b5d19c24e582'), 'test/subdirs/node_modules/a/b': ('040000', None, 'c79540f56687e427dbb6238abf4bb27e9a998247'), 'test/subdirs/node_modules/a/b/c': ('040000', None, '03c8d39f771c1667eea91f0cff26a1ebb05eeeef'), 'test/subdirs/node_modules/a/b/c/x.json': ('100644', 8, '3cc0ecbedfe42f9ca4737af946f47fde683ac8ec'), 'test/subdirs/node_modules/a/package.json': ('100644', 3, '0967ef424bce6791893e9a57bb952f80fd536e93'), 'test/symlinks/dest/node_modules': ('040000', None, 'ea7aa1f6306a778a832968553b2f4b363aba679e'), 'test/symlinks/dest/node_modules/mod-a': ('120000', 31, 'dbf0742416c874757e3f57d2e47bae1c12352892'), 'test/symlinks/source/node_modules': ('040000', None, '05821de54326b442e843974a67f407a637b68516'), 'test/symlinks/source/node_modules/mod-a': ('040000', None, '509520dfc9a62931e10aaceee729dfa79d151b1c'), 'test/symlinks/source/node_modules/mod-a/index.js': ('100644', 36, '542c52db62c17682031ba9bb896f3801dd81210b'), 'test/symlinks/source/node_modules/mod-a/package.json': ('100644', 4, '2c63c0851048d8f7bff41ecf0f8cee05f52fd120')})

RESOLVE_EXACT_PAIR=('test/resolver/symlinked/_/node_modules/foo.js', 'test/shadowed_core/node_modules/util/index.js')
RESOLVE_PAIR_DIGEST="5bd33cf21e41b9cf929b2a5301fba66d80d210d13ea76670edea90302f2557ba"
EXEC_MANIFEST_PINS=MappingProxyType({96: ('node_modules/didyoumean', 'didyoumean', '1.2.2', 'https://registry.npmjs.org/didyoumean/-/didyoumean-1.2.2.tgz', 'sha512-gxtyfqMg7GKyhQmb056K7M3xszy/myH8w+B4RT+QXBQsvAOdc3XymqDDPHx1BgPgsdAA5SIifona89YtRATDzw=='), 102: ('node_modules/es-module-lexer', 'es-module-lexer', '2.3.2', 'https://registry.npmjs.org/es-module-lexer/-/es-module-lexer-2.3.2.tgz', 'sha512-poHGpORABojJJucnV9KbOavETW8lBVnphkW77ER5/BQ5Fz7oXSoCNek7IH3vR5nRjdsEz926ibFYX8KtLQmdyw==')})

class _ResolveQuarantine:
    def __init__(self,guard,budget=(512*1024*1024,80000,160000,32*1024*1024),json_evaluator=None):
        need(type(budget)is tuple and len(budget)==4 and all(type(x)is int and x>=0 for x in budget),"QUARANTINE_PIN")
        self.guard=guard;self.rows=[];self.first=None;self.refused=None;self.reason="HARD_GUARD";self.complete=False
        need(json_evaluator is None or callable(json_evaluator),"QUARANTINE_PIN")
        self.json_evaluator=json_evaluator;self.budget=budget;self.bytes=0;self.files=0;self.nodes=set();self.chars=0
    def account(self,key,size):
        self.bytes+=size;self.files+=1
        need(self.bytes<=self.budget[0] and self.files<=self.budget[1],"PHYSICAL_CAP")
        p=(RESOLVE_PIN[0]+"/"+key).split("/")
        for i in range(1,len(p)+1):
            q="/".join(p[:i])
            if q not in self.nodes:self.nodes.add(q);self.chars+=len(q)
            need(len(self.nodes)<=self.budget[2] and self.chars<=self.budget[3],"PATH_CAP")
    def start(self,key,kind,count):
        rec=RESOLVE_QUARANTINE_ROWS.get(key)
        if self.first is None:self.first={"member":count,"kind":1 if kind==b"5" else 2,"source_member":rec is not None,"source_link":rec is not None and rec[0]=="120000","test_root":key.split("/")[0]=="test"}
        self.refused=count
        if rec is None or (self.json_evaluator is not None and key not in RESOLVE_EXACT_PAIR):self.reason="UNKNOWN_PATH";raise Hold("EMBEDDED_NODE_MODULES")
        if rec[0]=="120000":self.reason="SOURCE_LINK";raise Hold("EMBEDDED_NODE_MODULES")
        return rec
    def matched(self,key,rec,kind,mode,size,data,offset):
        self.guard()
        if (rec[0]=="040000")!=(kind==b"5"):self.reason="KIND";raise Hold("EMBEDDED_NODE_MODULES")
        if kind==b"5":
            if size!=0:self.reason="SIZE";raise Hold("EMBEDDED_NODE_MODULES")
        else:
            if rec[0] not in ("100644","100755"):self.reason="KIND";raise Hold("EMBEDDED_NODE_MODULES")
            if rec[1]!=size:self.reason="SIZE";raise Hold("EMBEDDED_NODE_MODULES")
            if bool(mode&0o111)!=(rec[0]=="100755"):self.reason="EXEC_MODE";raise Hold("EMBEDDED_NODE_MODULES")
            # Caller has already checked structural framing and padding.
            h=hashlib.sha1();h.update(("blob "+str(size)).encode("ascii")+bytes([0]));h.update(memoryview(data)[offset:offset+size])
            if h.hexdigest()!=rec[2]:self.reason="BLOB_SHA";raise Hold("EMBEDDED_NODE_MODULES")
        self.rows.append((key,*rec));self.refused=None
    def projection(self):
        matched=sorted(self.rows);body=json.dumps(matched,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")
        return {"ordinal":181,"tree_sha256":RESOLVE_TABLE_SHA,"source_tree":RESOLVE_TREE_SHA,
                "matched_files":sum(r[1]!="040000" for r in matched),"matched_dirs":sum(r[1]=="040000" for r in matched),
                "matched_sha256":sha(body),"first":self.first,"refused_member":self.refused,
                "reason":self.reason,"complete":self.complete,"authority":False}
def resolve_quarantine(raw,lim,location,name,version,resolved,integrity,guard,budget):
    # Exact selected tuple only, separate diagnostic path. Never returns a
    # package mapping, even when all source-pinned members match.
    need((location,name,version,resolved,integrity)==RESOLVE_PIN,"QUARANTINE_PIN")
    need(type(raw)is bytes and 18<=len(raw)<=lim.compressed,"ARCHIVE_CAP")
    need("sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==integrity,"ARCHIVE_SRI")
    q=_ResolveQuarantine(guard,budget)
    try:
        guard();_tar_one(gzip_one(raw,lim),lim,name,None,q)
        raise Hold("EMBEDDED_NODE_MODULES")
    except Hold as exc:
        exc.resolve_quarantine=q.projection();raise

class _ManifestDiagnostic:
    def __init__(self,ordinal,evaluator):
        need(type(ordinal)is int and ordinal in EXEC_MANIFEST_PINS and callable(evaluator),"QUARANTINE_PIN")
        self.ordinal=ordinal;self.evaluator=evaluator;self.mode=None
    def finish(self,files):
        need("package.json" in files and type(self.mode)is int and 0<=self.mode<=0o777 and bool(self.mode&0o111),"PACKAGE_JSON")
        body,orig_exec=files["package.json"];need(orig_exec is True,"PACKAGE_JSON")
        masks=self.evaluator(MappingProxyType(files),())
        need(type(masks)is tuple and masks==(2,0),"PACKAGE_JSON")
        return {"ordinal":self.ordinal,"mode":self.mode,"sha256":sha(body),"masks":"00020000"}

def exec_manifest_diagnostic(raw,lim,ordinal,location,name,version,resolved,integrity,evaluator):
    need(type(ordinal)is int and EXEC_MANIFEST_PINS.get(ordinal)==(location,name,version,resolved,integrity),"QUARANTINE_PIN")
    need(type(raw)is bytes and 18<=len(raw)<=lim.compressed,"ARCHIVE_CAP")
    need("sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==integrity,"ARCHIVE_SRI")
    return _tar_one(gzip_one(raw,lim),lim,name,None,None,_ManifestDiagnostic(ordinal,evaluator))

def resolve_json_diagnostic(raw,lim,location,name,version,resolved,integrity,guard,budget,evaluator):
    need((location,name,version,resolved,integrity)==RESOLVE_PIN and callable(evaluator),"QUARANTINE_PIN")
    need(type(raw)is bytes and 18<=len(raw)<=lim.compressed,"ARCHIVE_CAP")
    need("sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==integrity,"ARCHIVE_SRI")
    q=_ResolveQuarantine(guard,budget,evaluator)
    try:
        guard();masks=_tar_one(gzip_one(raw,lim),lim,name,None,q)
        need(type(masks)is tuple and len(masks)==2 and all(type(x)is int and 0<=x<=0x3fff for x in masks),"SURVEY_INPUT")
        return masks,q.projection()
    except Hold as exc:
        exc.resolve_quarantine=q.projection();raise

def tar_selected(raw,lim,location,name,version,resolved,integrity):
    # Both observer and replay independently recompute the held compressed SRI.
    need(type(raw)is bytes and 18<=len(raw)<=lim.compressed,"ARCHIVE_CAP")
    need("sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==integrity,"ARCHIVE_SRI")
    return _tar_one(gzip_one(raw,lim),lim,name,selected_basename(location,name,version,resolved,integrity))

def tar_one(data,lim,expected_name=None):
    # Generic parser remains strict; exact named-root path is held-archive only.
    return _tar_one(data,lim,expected_name,None)

def _tar_one(data,lim,expected_name,named_root,quarantine=None,manifest_probe=None):
    need(quarantine is None or type(quarantine)is _ResolveQuarantine and expected_name=="resolve" and named_root is None,"QUARANTINE_PIN")
    need(manifest_probe is None or type(manifest_probe)is _ManifestDiagnostic and quarantine is None and named_root is None and EXEC_MANIFEST_PINS[manifest_probe.ordinal][1]==expected_name,"QUARANTINE_PIN")
    need(named_root is None or any(k[1]==expected_name and v[1]==named_root for k,v in NAMED_ROOT_PINS.items()),"PACKAGE_PREFIX")
    need(type(data) is bytes and len(data)<=lim.expanded and len(data)%512==0 and len(data)>=1024,"TAR_BLOCK")
    offset=0;files={};dirs=set();implicit=set();spell={};count=0;chars=0;root="package"
    def register(p):
        nonlocal chars
        for j in range(1,len(p)+1):
            q="/".join(p[:j]); k=q.lower()
            need(k not in spell or spell[k]==q,"CASE_COLLISION")
            if k not in spell:spell[k]=q;chars+=len(q);need(len(spell)<=32768 and chars<=4*1024*1024,"PATH_TABLE_CAP")
    while offset+512<=len(data):
        if quarantine is not None:quarantine.guard()
        h=data[offset:offset+512];offset+=512
        if not any(h):
            need(offset+512<=len(data) and not any(memoryview(data)[offset:]),"TAR_EOF")
            need(files,"TAR_EMPTY")
            if quarantine is not None:
                quarantine.guard()
                if quarantine.json_evaluator is not None:
                    projection=quarantine.projection()
                    need(tuple(sorted(r[0] for r in quarantine.rows))==tuple(sorted(RESOLVE_EXACT_PAIR)) and projection["matched_sha256"]==RESOLVE_PAIR_DIGEST and projection["matched_files"]==2 and projection["matched_dirs"]==0,"EMBEDDED_NODE_MODULES")
                    need(all(k in files and len(files[k][0])==0 and files[k][1] is False for k in RESOLVE_EXACT_PAIR),"EMBEDDED_NODE_MODULES")
                    # Original mapping remains inside parser/evaluator only. The
                    # evaluator accounts all original paths, masks a private
                    # two-leaf nonemission view and returns finite numeric bits.
                    masks=quarantine.json_evaluator(MappingProxyType(files),RESOLVE_EXACT_PAIR)
                    need(type(masks)is tuple and len(masks)==2 and all(type(x)is int and 0<=x<=0x3fff for x in masks),"SURVEY_INPUT")
                    quarantine.guard();quarantine.complete=True;quarantine.reason="COMPLETE_HOLD";return masks
                quarantine.complete=True;quarantine.reason="COMPLETE_HOLD" if quarantine.rows else "NO_EMBEDDED_FOUND";raise Hold("EMBEDDED_NODE_MODULES")
            if manifest_probe is not None:return manifest_probe.finish(files)
            return MappingProxyType(files)
        count+=1;need(count<=lim.members,"MEMBER_CAP")
        need(h[257:265]==b"ustar\x0000" and not any(h[500:]),"USTAR_ONLY")
        need(octal(h[148:156],"CHECKSUM",count)==sum(h[:148])+8*32+sum(h[156:]),"CHECKSUM")
        mode=octal(h[100:108],"MODE",count);ignored_owner(h[108:116],"UID",count);ignored_owner(h[116:124],"GID",count)
        size=octal(h[124:136],"SIZE",count);octal(h[136:148],"MTIME",count)
        need(mode<=0o777 and not any(h[157:257]),"METADATA")
        header_text(h,"UNAME",count);header_text(h,"GNAME",count)
        for field_name,x in (("DEVMAJOR",h[329:337]),("DEVMINOR",h[337:345])):need(not any(x) or octal(x,field_name,count)==0,"DEVICE")
        prefix=tar_prefix(h,count);name=header_text(h,"NAME",count);name=(prefix+"/" if prefix else "")+name
        kind=h[156:157];need(kind in (b"0",b"\0",b"5"),"ENTRY_TYPE")
        if kind==b"5" and name.endswith("/"):name=name[:-1]
        p=parts(name)
        if count==1 and named_root is not None and p==(named_root,) and kind==b"5" and size==0:
            root=named_root
        if p[0]!=root:
            # Classify only this already parsed path against the selected
            # identity, never emit root, path or package name.
            exc=Hold("PACKAGE_PREFIX");exc.prefix_failure={"member":count,"root_category":root_category(p,expected_name),
                "member_kind":"DIRECTORY" if kind==b"5" else "REGULAR","component_count":len(p),"root_only":len(p)==1}
            raise exc
        embedded="node_modules" in (c.lower() for c in p[1:])
        need(not embedded or quarantine is not None,"EMBEDDED_NODE_MODULES")
        key="/".join(p[1:]);source_row=quarantine.start(key,kind,count) if embedded else None
        register(p);parents=tuple("/".join(p[1:j]) for j in range(2,len(p)))
        need(all(q not in files for q in parents),"PATH_OVERLAP");implicit.update(parents)
        if kind==b"5":
            need(size==0 and key not in files and key not in dirs,"DUPLICATE");dirs.add(key)
            if source_row is not None:quarantine.matched(key,source_row,kind,mode,size,data,offset)
        else:
            need(key and key not in files and key not in dirs and key not in implicit,"PATH_OVERLAP")
            need(size<=lim.file,"FILE_CAP")
            padded=(size+511)//512*512
            need(offset+padded<=len(data) and not any(data[offset+size:offset+padded]),"ENTRY_FRAMING")
            if quarantine is not None:quarantine.account(key,size)
            if source_row is not None:quarantine.matched(key,source_row,kind,mode,size,data,offset)
            if manifest_probe is not None and key=="package.json":manifest_probe.mode=mode
            files[key]=(memoryview(data)[offset:offset+size],bool(mode&0o111));offset+=padded
    raise Hold("TAR_EOF")
def strict_json(raw,cap):
    need(type(raw) is bytes and len(raw)<=cap,"JSON_CAP")
    def pairs(items):
        d={}
        for k,v in items:need(k not in d,"JSON_DUPLICATE");d[k]=v
        return d
    def nonfinite(_):raise Hold("JSON_NUMBER")
    def number(s):
        need(len(s)<=100,"JSON_NUMBER");v=float(s)
        need(v==v and abs(v)!=float("inf"),"JSON_NUMBER");return v
    try:obj=json.loads(raw.decode("utf-8",errors="strict"),object_pairs_hook=pairs,parse_constant=nonfinite,parse_float=number)
    except (UnicodeError,ValueError,RecursionError) as e:
        if isinstance(e,Hold):raise
        raise Hold("JSON_INVALID") from None
    need(type(obj) is dict,"JSON_OBJECT");return obj
def normal_bin(p,n):
    x=p.get("bin",{})
    if type(x) is str:x={n.split("/")[-1]:x}
    need(type(x) is dict and len(x)<=32,"BIN_TYPE");ret={}
    for k,v in x.items():
        need(type(k) is str and len(parts(k))==1 and type(v) is str,"BIN")
        if v.startswith("./"):v=v[2:]
        parts(v);ret[k]=v
    return ret
def package_review(raw,record,lim=Limits()):
    need(type(record) is dict and set(record)=={"location","name","version","resolved","integrity","compressed_bytes","relations","bin","native"},"RECORD")
    n=record["name"];v=record["version"]
    need(type(n) is str and PACKAGE.fullmatch(n) and type(v) is str and VERSION.fullmatch(v),"IDENTITY")
    _,names=location(record["location"]);need(names[-1]==n,"LAYOUT_IDENTITY")
    url="https://registry.npmjs.org/"+n+"/-/"+n.split("/")[-1]+"-"+v+".tgz"
    need(record["resolved"]==url,"RESOLVED")
    need(type(raw) is bytes and 18<=len(raw)<=lim.compressed,"GZIP_CAP")
    sri="sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")
    need(type(record["compressed_bytes"]) is int and record["compressed_bytes"]==len(raw) and record["integrity"]==sri,"ARCHIVE_IDENTITY")
    files=tar_selected(raw,lim,record["location"],n,v,record["resolved"],record["integrity"])
    need("package.json" in files and not files["package.json"][1],"PACKAGE_JSON")
    need(len(files["package.json"][0])<=lim.json,"JSON_CAP");obj=strict_json(bytes(files["package.json"][0]),lim.json)
    need(obj.get("name")==n and obj.get("version")==v,"PACKAGE_JSON_IDENTITY")
    need(not any(k in obj for k in ("workspaces","bundleDependencies","bundledDependencies")) and not any(k in files for k in ("npm-shrinkwrap.json","package-lock.json")),"BUNDLE_OR_WORKSPACE")
    keys=("dependencies","optionalDependencies","peerDependencies","peerDependenciesMeta")
    need(type(record["relations"]) is dict and set(record["relations"])==set(keys),"RELATIONS")
    def relation_type(k,x):
        if x is None:return
        need(type(x) is dict and len(x)<=512,"RELATION_TYPE")
        for n,v in x.items():
            need(type(n) is str and PACKAGE.fullmatch(n),"RELATION_TYPE")
            if k=="peerDependenciesMeta":need(type(v) is dict and set(v)=={"optional"} and type(v["optional"]) is bool,"RELATION_TYPE")
            else:need(type(v) is str and 0<len(v)<=256,"RELATION_TYPE")
    for k in keys:
        need(k not in obj or obj[k] is not None,"RELATION_TYPE")
        relation_type(k,obj.get(k));relation_type(k,record["relations"][k])
    need(all(obj.get(k)==record["relations"][k] for k in keys),"RELATION_DRIFT")
    bins=normal_bin(obj,n)
    need(type(record["bin"]) is dict and all(type(k) is str and type(v) is str for k,v in record["bin"].items()),"BIN_TYPE")
    need(bins==record["bin"] and all(t in files for t in bins.values()),"BIN_TARGET")
    native=record["native"]
    need(type(native) is dict and all(type(h) is str and re.fullmatch("[0-9a-f]{64}",h) for h in native.values()),"NATIVE_EXPECTATION")
    found={k:sha(b) for k,(b,x) in files.items() if b[:4]==b"\x7fELF" or k.endswith((".node",".so",".dll",".exe"))}
    need(found==native,"NATIVE_IDENTITY")
    for k in found:
        b=files[k][0]
        need(len(b)>=64 and b[:7]==b"\x7fELF\x02\x01\x01" and b[18:20]==b"\x3e\x00","NATIVE_ELF_X64")
    return files,{"location":record["location"],"name":n,"version":v,"archive_sha256":sha(raw),"files":tuple((k,len(b),sha(b),x) for k,(b,x) in sorted(files.items())),"bins":bins,"native":dict(native),"scripts_executed":False,"abi_qualified":False,"materialized":False}
@dataclass(frozen=True)
class BatchLimits:
    locations:int=225
    unique_compressed:int=256*1024*1024
    physical:int=512*1024*1024
    files:int=80000
    path_nodes:int=160000
    path_chars:int=32*1024*1024
    receipt_chars:int=48*1024*1024
def archive_key(record):
    need(type(record) is dict and type(record.get("name")) is str and type(record.get("version")) is str and type(record.get("integrity")) is str and type(record.get("resolved")) is str and type(record.get("compressed_bytes")) is int,"RECORD")
    return (record["name"],record["version"],record["integrity"],record["resolved"],record["compressed_bytes"])
def validate_receipt_shape(receipt,lim):
    keys={"location","name","version","archive_sha256","files","bins","native","scripts_executed","abi_qualified","materialized"}
    need(type(receipt) is dict and set(receipt)==keys,"RECEIPT_SCHEMA")
    need(all(type(receipt[k]) is str for k in ("location","name","version","archive_sha256")) and re.fullmatch("[0-9a-f]{64}",receipt["archive_sha256"]),"RECEIPT_TYPE")
    need(type(receipt["files"]) is tuple and len(receipt["files"])<=lim.members and type(receipt["bins"]) is dict and type(receipt["native"]) is dict and len(receipt["bins"])<=32 and len(receipt["native"])<=lim.members,"RECEIPT_TYPE")
    for entry in receipt["files"]:
        need(type(entry) is tuple and len(entry)==4,"RECEIPT_FILE")
        f,size,digest,x=entry
        need(type(f) is str and type(size) is int and 0<=size<=lim.file and type(digest) is str and re.fullmatch("[0-9a-f]{64}",digest) and type(x) is bool,"RECEIPT_FILE")
        parts(f)
    need(all(type(k) is str and type(v) is str and 0<len(k)<=512 and 0<len(v)<=512 for field in ("bins","native") for k,v in receipt[field].items()),"RECEIPT_TYPE")
    need(all(receipt[k] is False for k in ("scripts_executed","abi_qualified","materialized")),"RECEIPT_AUTHORITY")
def replay_one(record,raw,receipt,lim=Limits()):
    """One independently pinned archive replay. Returned readonly file views
    retain the ONE expanded buffer; caller must finish/release before next read."""
    validate_receipt_shape(receipt,lim)
    files,expected=package_review(raw,record,lim)
    need(receipt==expected,"RECEIPT_BIND")
    return files
def layout_review(records,archive_reader,receipts,lim=Limits(),batch=BatchLimits(),admission=None):
    """Sequential immutable archive replay. archive_reader is an external exact
    verified private receipt/FD source, never a network callback or payload list.
    Do not retain returned raw or expanded bytes beyond one location.
    """
    need(type(records) in (list,tuple) and type(receipts) in (list,tuple) and callable(archive_reader) and 0<len(records)==len(receipts)<=batch.locations,"LAYOUT_COUNT")
    locations={};seen={};spelling={};total=0;compressed_total=0;ancestors=[]
    identities={};path_chars=0;receipt_chars=0
    # Bound metadata before reading any archive; serialized loader bytes and
    # process cgroup/RLIMIT are still separate mandatory actual controls.
    for record,receipt in zip(records,receipts):
        key=archive_key(record);tag=key[:2];p=record.get("location")
        a,_=location(p);need(p.lower() not in locations,"LAYOUT_DUPLICATE");locations[p.lower()]=p
        need(0<key[4]<=lim.compressed,"ARCHIVE_CAP")
        if tag in identities:need(identities[tag]==key,"ARCHIVE_IDENTITY_DRIFT")
        else:
            identities[tag]=key;compressed_total+=key[4];need(compressed_total<=batch.unique_compressed,"LAYOUT_COMPRESSED_CAP")
        validate_receipt_shape(receipt,lim)
        need((receipt["location"],receipt["name"],receipt["version"])==(p,key[0],key[1]),"RECEIPT_BIND")
        receipt_chars+=sum(len(f)+len(h)+32 for f,_,h,_ in receipt["files"])+sum(len(k)+len(v)+16 for field in ("bins","native") for k,v in receipt[field].items())+1024
        need(receipt_chars<=batch.receipt_chars,"LAYOUT_RECEIPT_CAP")
        ancestors.extend("/".join(a[:j]) for j in range(1,len(a)) if a[j]=="node_modules")
        for f,size,digest,x in receipt["files"]:
            q=p+"/"+f;components=q.split("/")
            need("node_modules" not in (c.lower() for c in parts(f)),"EMBEDDED_NODE_MODULES")
            for j in range(1,len(components)+1):
                t="/".join(components[:j]);k=t.lower()
                if k not in spelling:
                    spelling[k]=t;path_chars+=len(t)
                    need(len(spelling)<=batch.path_nodes and path_chars<=batch.path_chars,"LAYOUT_PATH_CAP")
                else:need(spelling[k]==t,"LAYOUT_CASE_COLLISION")
            k=q.lower();need(k not in seen,"LAYOUT_COLLISION");seen[k]=q
            total+=size;need(total<=batch.physical and len(seen)<=batch.files,"LAYOUT_CAP")
    need(all(locations.get(p.lower())==p for p in ancestors),"LAYOUT_MISSING_PARENT")
    for k in seen:
        a=k.split("/");need(not any("/".join(a[:j]) in seen for j in range(1,len(a))),"LAYOUT_OVERLAP")
    # No full archive list or expanded plan retained. Recompute exact full proof
    # for every physical location, including replay of deduplicated archives.
    for record,receipt in zip(records,receipts):
        raw=archive_reader(archive_key(record))
        need(type(raw) is bytes,"ARCHIVE_TYPE")
        files=replay_one(record,raw,receipt,lim)
        if admission is not None:admission.observe_preflight(record,receipt,files)
        del files,raw
    return {"packages":len(records),"unique_identities":len(identities),"unique_compressed_bytes":compressed_total,"files":len(seen),"bytes":total,"peer_placement_qualified":False,"materialized":False}
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY_NO_AUTHORITY")
