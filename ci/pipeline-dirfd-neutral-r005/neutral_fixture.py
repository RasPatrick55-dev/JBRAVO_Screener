"""Inactive, fixed fictional fixture proposal. No standalone admission/launch.
A future independently reviewed binder supplies exact corrected module/factory and
an owned private /work child fd; never set the old unbound module global here.
No package archive, executable child, credential, network or app.
"""
import os, stat, hashlib

def demand(v):
    if not v: raise RuntimeError("HOLD_NEUTRAL_FIXTURE")

def run_fixture(w, factory, parent_fd, nonce, mark):
    # The caller must first establish the exact mount, runtime, OCI and sole-writer
    # premises. Six distinct exclusive roots under that one trusted parent.
    mark("FIXTURE_INPUT")
    demand(type(nonce) is str and len(nonce)==32 and all(c in "0123456789abcdef" for c in nonce))
    mark("PARENT_EMPTY")
    demand(len(os.listdir(parent_fd))==0)
    names=["jbravo-qa-"+nonce[:-1]+c for c in "012345"]
    passed=[]
    def leaf(path,body,mode=0o400): return w.File(path,body,hashlib.sha256(body).hexdigest(),mode)
    def reject(fn,code):
        try: fn()
        except w.Hold as e: demand(str(e)==code)
        except OSError as e: demand(type(e) is FileExistsError)
        else: raise RuntimeError("HOLD_UNEXPECTED_ACCEPT")
    def mk(i): return factory(parent_fd,names[i])
    f=leaf(("data","one"),b"fictional alpha\n")
    g=leaf(("data","two"),b"fictional inert mode test\n",0o500)
    plan=w.Plan((("data",),),(f,g),2,len(f.body)+len(g.body))
    mark("EXACT_CONTROLLER")
    a=mk(0);result=w.run_controller(plan,a)
    demand(result["files"]==2 and result["readback"] is True and result["immutable_mount"] is False)
    mark("INDEPENDENT_READBACK")
    root=os.open(names[0],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=parent_fd)
    def mount(fd):
        p=os.open("/proc/self/fdinfo/"+str(fd),os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:raw=os.read(p,1025);demand(os.read(p,1)==b"");return w.parse_fdinfo(raw)
        finally:os.close(p)
    mid=mount(parent_fd)
    try:
        demand(mount(root)==mid and stat.S_IMODE(os.fstat(root).st_mode)==0o500 and set(os.listdir(root))=={"data"})
        d=os.open("data",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root)
        try:
            demand(mount(d)==mid and stat.S_IMODE(os.fstat(d).st_mode)==0o500 and set(os.listdir(d))=={"one","two"})
            for z in (f,g):
                fd=os.open(z.path[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=d)
                try:
                    s=os.fstat(fd);demand(mount(fd)==mid and s.st_nlink==1 and stat.S_IMODE(s.st_mode)==z.mode and os.read(fd,len(z.body)+1)==z.body and os.read(fd,1)==b"")
                finally: os.close(fd)
        finally: os.close(d)
    finally: os.close(root)
    passed.append("EXACT_SEALED_READBACK")
    mark("EXCLUSIVE_ROOT")
    a=mk(0)
    try: reject(a.begin,"ROOT_EXISTS")
    finally: a.close()
    passed.append("EXCLUSIVE_ROOT")
    mark("DUPLICATE_FILE")
    a=mk(1)
    try:
        a.begin();a.create_dir(("data",));a.create_file(f)
        reject(lambda:a.create_file(f),"FILE_DUPLICATE")
    finally:a.close()
    passed.append("DUPLICATE_FILE_PARTIAL_RETAINED")
    mark("SYMLINK_ANCESTOR")
    a=mk(2)
    try:
        a.begin();os.symlink("missing", "data",dir_fd=a.root)
        reject(lambda:a.create_dir(("data",)),"DIR_EXISTS")
    finally:a.close()
    passed.append("SYMLINK_ANCESTOR_EXCLUSIVE_REFUSAL")
    mark("SYMLINK_LEAF")
    a=mk(3)
    try:
        a.begin();a.create_dir(("data",));d=a.open_dir(("data",))
        try:os.symlink("missing","one",dir_fd=d)
        finally:os.close(d)
        reject(lambda:a.create_file(f),"FILE_EXISTS")
    finally:a.close()
    passed.append("SYMLINK_LEAF_EXCLUSIVE_REFUSAL")
    mark("EXTRA_FILE")
    a=mk(4)
    try:
        a.begin();a.create_dir(("data",));a.create_file(f);a.create_file(g)
        a.seal_dir(("data",));a.seal_dir(())
        reject(lambda:a.verify_dir(("data",),{"one"}),"DIR_EXTRA_OR_MISSING")
    finally:a.close()
    passed.append("EXTRA_FILE_REFUSAL")
    # No fabricated kernel write fault: deliberate post-create fixture rejection,
    # then check partial root retained. Actual short-write/fsync failure untested.
    mark("PARTIAL_RETAINED")
    a=mk(5)
    try:
        a.begin();a.create_dir(("data",));a.create_file(f);reject(lambda:a.create_dir(("data",)),"DIR_DUPLICATE")
    finally:a.close()
    passed.append("PARTIAL_RETAINED_NO_CLEANUP")
    mark("FINAL_ROOT_SET")
    demand(set(os.listdir(parent_fd))==set(names))
    return {"tests":passed,"root_count":6,"package_payloads":0,"native_exec":False,"app":False,"scope":"FICTIONAL_NEUTRAL_ONLY"}

if __name__=="__main__":raise SystemExit("HOLD_INACTIVE_FIXTURE_NO_BINDER")
