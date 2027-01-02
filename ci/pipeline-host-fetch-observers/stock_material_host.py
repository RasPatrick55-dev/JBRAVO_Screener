"""Prospective narrow independent host readback of private writer metadata only."""
import os,stat,hashlib
import host_readback as host
import held_archive_reader as ar
import stock_work_lane as work
import stock_material_role as material
import noexec_controller as c
ACTUAL_MATERIAL_HOST_SEAL="024def13a87ed18f82b9b02c516b0c2cf7b764052aab2a1d1390c341a14347af"
def need(x,k):
    if not x:raise ValueError(k)
def read_writer_metadata(roots,pin,g,child,*,internal=False,native_copy=False):
    need(ACTUAL_MATERIAL_HOST_SEAL is not None,"ACTUAL_MATERIAL_HOST_UNBOUND")
    need(type(roots)is host.Roots and child["role"]=="WRITER" and child["authority"] is False and child["result_pin"]==pin,"WRITER_CHILD")
    rootname="jbravo-qa-"+g["nonce"][:32];need(type(native_copy)is bool and (not native_copy or internal is True),"WRITER_INTERNAL");extra=("native-copy-"+g["nonce"][32:],) if native_copy else ();roots.inventory(1,(*work.PRIOR,work.WRITER_RECEIPT,rootname,*extra))
    for n,p in g["prior"].items():roots.read_result(n,p)
    work.pin_shape(pin,roots.keys[1][0],work.CAP+128)
    fd0=roots.fds[1];roots.guard();s=os.stat(work.WRITER_RECEIPT,dir_fd=fd0,follow_symlinks=False);key=(pin["device"],pin["inode"])
    need(ar.file_shape(s,key,pin["size"]),"WRITER_RECEIPT_NAMED")
    fd=os.open(work.WRITER_RECEIPT,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd0)
    try:
        st=os.fstat(fd);need(ar.same_stat(s)==ar.same_stat(st) and ar.mount_id(fd)==roots.mids[1] and os.fstatvfs(fd).f_flag==roots.flags[1],"WRITER_RECEIPT_FD")
        b=bytearray();left=pin["size"]
        while left:
            roots.guard();q=os.read(fd,min(65536,left));roots.guard();need(0<len(q)<=left,"WRITER_RECEIPT_SHORT");b.extend(q);left-=len(q)
        need(os.read(fd,1)==b"" and ar.same_stat(os.fstat(fd))==ar.same_stat(st)==ar.same_stat(os.stat(work.WRITER_RECEIPT,dir_fd=fd0,follow_symlinks=False)) and ar.mount_id(fd)==roots.mids[1],"WRITER_RECEIPT_DRIFT")
        raw=bytes(b);need(hashlib.sha256(raw).hexdigest()==pin["sha256"],"WRITER_RECEIPT_SHA")
    finally:os.close(fd)
    p,snap,binding=material.decode_writer(raw,{**g,"writer_plan_sha256":child["plan_sha"]})
    need(child["binding"]==binding and child["plan_sha"]==c.plan_sha(p),"WRITER_PLAN")
    # Backing root directory exists at current expected sealed identity; no
    # host package content reading. Two RO roles verify complete actual tree.
    root=os.stat(rootname,dir_fd=fd0,follow_symlinks=False);expected=dict(snap[3])[()]
    need(stat.S_ISDIR(root.st_mode) and (root.st_dev,root.st_ino)==expected and root.st_uid==root.st_gid==65532 and stat.S_IMODE(root.st_mode)==0o500,"WRITER_ROOT")
    roots.inventory(1,(*work.PRIOR,work.WRITER_RECEIPT,rootname,*extra));roots.guard()
    out={"binding":binding,"plan_sha":c.plan_sha(p),"snapshot_sha":c.digest(snap),"inventory_sha":c.inventory_sha(p,True),"files":len(p["files"]),"dirs":len(p["dirs"])+1,"bytes":p["bytes"],"omitted":len(p["omitted"]),"result_pin":pin,"authority":False}
    need(type(internal)is bool,"WRITER_INTERNAL")
    return (out,p,snap) if internal else out
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_MATERIAL_HOST_UNBOUND")
