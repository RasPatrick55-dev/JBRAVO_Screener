"""Bounded direct local root CLI. Actual external owner/observer gate unbound."""
import os,subprocess,selectors,time
from handoff_contract import need,Hold
ACTUAL_SEAL=None
ENV={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"}
def command(args,deadline,cap=32768,diag=None):
    need(ACTUAL_SEAL is not None and os.geteuid()==0)
    need(type(args)is list and 0<len(args)<=128 and all(type(v)is str and 0<len(v)<=32768 and "\x00" not in v for v in args))
    need(args[0] in ("/usr/bin/env","/usr/bin/dpkg-query","/usr/bin/dpkg","/usr/bin/mount","/usr/bin/umount") and 0<cap<=131072)
    d={} if diag is None else diag
    d.update(result="DEADLINE_BEFORE_COMMAND",returncode=None,stdout_bytes=None,stderr_bytes=None,output_cap_ok=None)
    need(time.monotonic()<deadline)
    p=None;sel=None;out=bytearray();err=bytearray()
    try:
        d["result"]="CLIENT_OS_ERROR"
        p=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env=ENV,close_fds=True,start_new_session=True)
        sel=selectors.DefaultSelector()
        for stream,buf in ((p.stdout,out),(p.stderr,err)):
            os.set_blocking(stream.fileno(),False);sel.register(stream,selectors.EVENT_READ,buf)
        while sel.get_map():
            left=deadline-time.monotonic()
            if left<=0:d["result"]="CLIENT_TIMEOUT";raise Hold("HOLD_CLI_TIMEOUT")
            for key,_ in sel.select(min(left,0.25)):
                try:b=os.read(key.fileobj.fileno(),min(4096,cap-len(key.data)+1))
                except BlockingIOError:continue
                if not b:sel.unregister(key.fileobj)
                else:
                    key.data.extend(b)
                    if len(key.data)>cap:d["result"]="CLIENT_UNCLASSIFIED";raise Hold("HOLD_CLI_CAP")
        left=deadline-time.monotonic()
        if left<=0:d["result"]="CLIENT_TIMEOUT";raise Hold("HOLD_CLI_TIMEOUT")
        try:r=p.wait(timeout=left)
        except subprocess.TimeoutExpired:d["result"]="CLIENT_TIMEOUT";raise Hold("HOLD_CLI_TIMEOUT")
        d["returncode"]=r;d["result"]="RETURNED_ZERO" if r==0 else "RETURNED_NONZERO"
        need(r==0 and time.monotonic()<=deadline)
        return bytes(out)
    finally:
        d["stdout_bytes"]=len(out);d["stderr_bytes"]=len(err);d["output_cap_ok"]=len(out)<=cap and len(err)<=cap
        if sel is not None:sel.close()
        if p is not None:
            # Only exact own direct child. Never signal arbitrary group/PID,
            # never infer escaped descendants closed. External observer required.
            if p.poll() is None:
                p.kill()
                try:p.wait(timeout=max(0,min(1,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:pass
            p.stdout.close();p.stderr.close()
