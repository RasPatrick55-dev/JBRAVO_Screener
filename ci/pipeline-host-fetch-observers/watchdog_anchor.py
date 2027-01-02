"""Conservative Linux timeout parent-start anchor; no runtime invocation here."""
import os,time,select,re
OUTER_NS=1980*10**9
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def require_group(actual,expected):
    need(type(actual)is int and type(expected)is int and expected>0 and actual==expected,"DETACHED_GROUP")
    return actual
def deadline_from_ticks(ticks,hz,before,boot,after):
    need(all(type(x)is int for x in (ticks,hz,before,boot,after)) and ticks>0 and 0<hz<=10000 and 0<=before<=after and boot>=before and after-before<=100000000,"CLOCK_SAMPLE")
    # /proc start ticks after boot, floor to a conservative value and subtract
    # one extra tick plus upper sampled BOOTTIME-minus-MONOTONIC offset.
    tick_ns=(10**9+hz-1)//hz
    anchor=ticks*10**9//hz-(boot-before)-tick_ns
    need(0<anchor<=before,"TIMEOUT_START")
    return anchor,anchor+OUTER_NS
def proc_stat(pid):
    need(type(pid)is int and pid>0,"PID")
    with open(f"/proc/{pid}/stat","rb") as f:raw=f.read(8193)
    need(0<len(raw)<=8192 and raw.startswith(str(pid).encode()+b" ("),"PROC_STAT")
    x=raw.rsplit(b") ",1)[1].split()
    need(len(x)>=20 and re.fullmatch(rb"[1-9][0-9]*",x[2]) and re.fullmatch(rb"[1-9][0-9]*",x[19]) and x[0] not in (b"Z",b"X"),"PROC_STAT")
    return int(x[2]),int(x[19])
def current_sample():
    before=time.monotonic_ns();boot=time.clock_gettime_ns(time.CLOCK_BOOTTIME);after=time.monotonic_ns()
    return before,boot,after
def live_parent(pid):
    fd=os.pidfd_open(pid,0)
    try:
        p=select.poll();p.register(fd,select.POLLIN);need(not p.poll(0),"TIMEOUT_EXIT")
        pgrp,ticks=proc_stat(pid);require_group(pgrp,pid);require_group(os.getpgid(pid),pid)
        need(proc_stat(pid)==(pgrp,ticks) and not p.poll(0),"TIMEOUT_DRIFT")
        return ticks
    finally:os.close(fd)
def capture():
    pid=os.getppid();require_group(os.getpgrp(),pid);ticks=live_parent(pid)
    hz=os.sysconf("SC_CLK_TCK");before,boot,after=current_sample()
    anchor,end=deadline_from_ticks(ticks,hz,before,boot,after)
    need(after<end and os.getppid()==pid and live_parent(pid)==ticks,"TIMEOUT_LATE")
    return {"pid":pid,"group":pid,"start_ticks":ticks,"hz":hz,"mono_before_ns":before,"boottime_ns":boot,"mono_after_ns":after,"anchor_ns":anchor,"deadline_ns":end}
def verify(a):
    need(type(a)is dict and set(a)=={"pid","group","start_ticks","hz","mono_before_ns","boottime_ns","mono_after_ns","anchor_ns","deadline_ns"},"ANCHOR")
    require_group(a["group"],a["pid"]);require_group(os.getpgrp(),a["group"])
    need(live_parent(a["pid"])==a["start_ticks"] and os.sysconf("SC_CLK_TCK")==a["hz"],"TIMEOUT_ID")
    anchor,end=deadline_from_ticks(a["start_ticks"],a["hz"],a["mono_before_ns"],a["boottime_ns"],a["mono_after_ns"])
    need((anchor,end)==(a["anchor_ns"],a["deadline_ns"]),"ANCHOR_BIND")
    b,bt,t=current_sample();need(a["mono_after_ns"]<=b<=t<end and t-b<=100000000 and abs((bt-b)-(a["boottime_ns"]-a["mono_before_ns"]))<=2*10**9,"ANCHOR_DRIFT")
    return end
