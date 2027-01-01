"""Native mount-info policy seam; no actual proc read, OS mount or launcher."""
import re
from handoff_contract import need
MAX_TABLE=65536
def parse(table,fdinfo,expected_path,device,readonly,expected_root):
    need(type(table)is bytes and 0<len(table)<=MAX_TABLE and table.endswith(b"\n"))
    need(type(fdinfo)is bytes and 0<len(fdinfo)<=1024 and fdinfo.endswith(b"\n"))
    need(type(readonly)is bool and type(expected_path)is bytes and re.fullmatch(rb"/[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)*",expected_path) is not None and all(c not in (b".",b"..") for c in expected_path.split(b"/")[1:]))
    need(type(device)is tuple and len(device)==2 and all(type(v)is int and v>=0 for v in device))
    need(type(expected_root)is bytes and (expected_root==b"/" or re.fullmatch(rb"/jbravo-handoff-[a-f0-9]{64}",expected_root) is not None))
    rows=[x[len(b"mnt_id:"):].strip() for x in fdinfo.splitlines() if x.startswith(b"mnt_id:")]
    need(len(rows)==1 and re.fullmatch(rb"[1-9][0-9]*",rows[0]) is not None)
    mid=int(rows[0])
    matches=[];dest_count=0
    for line in table.splitlines():
        fields=line.split(b" ");need(b"" not in fields and b"-" in fields)
        pos=fields.index(b"-");need(pos>=6 and len(fields)==pos+4)
        if fields[4]==expected_path:dest_count+=1
        if fields[0]==rows[0]:matches.append((fields,pos))
    need(len(matches)==1 and dest_count==1)
    f,pos=matches[0]
    need(f[4]==expected_path and f[3]==expected_root and f[2]==("%d:%d"%device).encode("ascii"))
    need(f[pos+1]==b"tmpfs" and f[pos+2]==b"tmpfs")
    # No propagation relationship or unreviewed optional mount field.
    need(pos==6)
    v=f[5].split(b",");need(len(v)==len(set(v)) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",x) is not None for x in v))
    need({b"nodev",b"nosuid",b"noexec"}<=set(v) and not {b"dev",b"suid",b"exec"}&set(v))
    need((b"ro" if readonly else b"rw") in v and (b"rw" if readonly else b"ro") not in v)
    # Superblock remains RW while the reader's particular bind is RO.
    sup=f[pos+3].split(b",");need(len(sup)==len(set(sup)) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",x) is not None for x in sup) and b"rw" in sup and b"ro" not in sup and not {b"dev",b"suid",b"exec"}&set(sup))
    return mid
