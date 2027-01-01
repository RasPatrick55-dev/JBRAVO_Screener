"""Pure exact template binder. No authority inferred from source or template."""
import ast,base64,hashlib,json,re
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_BIND")
def h(v):return type(v)is str and re.fullmatch(r"[a-f0-9]{64}",v) is not None
def sha(v):return hashlib.sha256(v).hexdigest()
def canon(v):return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def names(raw):
    t=ast.parse(raw);a=[n for n in t.body if type(n)is ast.Assign and len(n.targets)==1 and type(n.targets[0])is ast.Name and n.targets[0].id=="NAMES"]
    need(len(a)==1);x=ast.literal_eval(a[0].value);need(type(x)is tuple and len(x)==len(set(x)) and all(type(n)is str and re.fullmatch(r"[a-z_][a-z_0-9]*",n) for n in x));return x
def literal(v):
    if type(v)is dict:return "{"+",".join(repr(k)+":"+literal(v[k]) for k in sorted(v))+"}"
    if type(v)is tuple:return "("+",".join(literal(x) for x in v)+("," if len(v)==1 else "")+")"
    need(type(v) in (str,int,bool) and (type(v)is not str or v.isascii()));return repr(v)
def bind(raw,key,v):
    need(type(raw)is bytes and type(key)is str and re.fullmatch(r"ACTUAL_[A-Z_]+",key))
    pattern=rb"(?m)^"+key.encode()+rb"=None(?=\r?$)"
    need(len(re.findall(pattern,raw))==1);out=re.sub(pattern,lambda _:(key+"="+literal(v)).encode("ascii"),raw);ast.parse(out);return out
def class_bind(raw,key,module,name):
    # Fixed class substitutions only; no dynamically supplied import name.
    allowed={("ACTUAL_PORT_TYPE","root_port","RootPort"),("ACTUAL_OBSERVER_TYPE","external_observer_client","ObserverClient"),("ACTUAL_ADAPTER_TYPE","preflight_port","PreflightPort")}
    need((key,module,name) in allowed)
    pat=rb"(?m)^"+key.encode()+rb"=None(?=\r?$)";need(len(re.findall(pat,raw))==1)
    out=re.sub(pat,lambda _:(f"from {module} import {name}\n{key}={name}").encode("ascii"),raw);ast.parse(out);return out
def many(raw,values):
    for k,v in values.items():raw=bind(raw,k,v)
    return raw
def row(name,raw):return dict(name=name,bytes=len(raw),sha256=sha(raw),b64=base64.b64encode(raw).decode("ascii"))
def module_rows(template,mods):
    order=names(template);need(all(n in mods for n in order));return [row(n,mods[n]) for n in order]
def make(source,owner_gate_sha,g,observer_binding):
    need(h(owner_gate_sha) and g["scope_sha256"]==owner_gate_sha and sha(canon(observer_binding))==g["observer_binding_sha256"])
    scope=owner_gate_sha;gate=sha(canon(g))
    templates={k[:-3]:v for k,v in source.items() if k.endswith(".py")}
    common=dict(templates)
    for n,key in (("native_host_bound","ACTUAL_HOST_SEAL"),("cgroup_parent","ACTUAL_SEAL"),("pid_cgroup_policy","ACTUAL_SEAL"),("pidfd_observation","ACTUAL_SEAL"),("observer_cli","ACTUAL_SEAL"),("ready_transport","ACTUAL_SCOPE")):
        common[n]=bind(common[n],key,scope)
    common["native_child_bound"]=bind(common["native_child_bound"],"ACTUAL_OWNER_SCOPE_SHA",scope)
    child_mods=("handoff_contract","native_mount_policy","native_child_bound")
    common["child_loader"]=many(common["child_loader"],dict(ACTUAL_OWNER_SCOPE_SHA=scope,ACTUAL_MODULE_PINS={n:(len(common[n]),sha(common[n])) for n in child_mods}))
    child_pins={n+".py":sha(common[n]) for n in (*child_mods,"child_loader")}
    controller=dict(common);observer=dict(common);outer=dict(common)
    controller["root_route"]=bind(controller["root_route"],"ACTUAL_SEAL",scope)
    controller["external_observer_client"]=bind(controller["external_observer_client"],"ACTUAL_SEAL",scope)
    controller["root_port"]=class_bind(bind(controller["root_port"],"ACTUAL_SEAL",scope),"ACTUAL_OBSERVER_TYPE","external_observer_client","ObserverClient")
    controller["role_operator"]=class_bind(bind(controller["role_operator"],"ACTUAL_SEAL",scope),"ACTUAL_PORT_TYPE","root_port","RootPort")
    controller["root_entry"]=class_bind(many(controller["root_entry"],dict(ACTUAL_SEAL=scope,ACTUAL_CHILD_SOURCE_PINS=child_pins)),"ACTUAL_OBSERVER_TYPE","external_observer_client","ObserverClient")
    observer["observer_worker"]=many(observer["observer_worker"],dict(ACTUAL_SEAL=scope,ACTUAL_TRUST_SHA=observer_binding["trust_sha256"],ACTUAL_CHILD_PINS=child_pins,ACTUAL_ROOT_TOOL_RECEIPT_SHA=observer_binding["tool_receipt_sha256"]))
    profile=source["seccomp-upstream-v0.57.4.json"]
    cb=canon(dict(schema="CROSS_CONTAINER_ROOT_BUNDLE_R002",gate=g,modules=module_rows(templates["root_loader"],controller),profile=row("seccomp-upstream-v0.57.4.json",profile)))
    ob=canon(dict(schema="OBSERVER_BUNDLE_R001",gate=g,binding=observer_binding,modules=module_rows(templates["observer_loader"],observer)))
    need(len(cb)<=384*1024 and len(ob)<=384*1024)
    csource=many(templates["root_loader"],dict(ACTUAL_GATE_SHA=gate,ACTUAL_OWNER_SCOPE_SHA=scope,ACTUAL_BUNDLE_SHA=sha(cb),ACTUAL_SOURCE_PINS={n:sha(controller[n]) for n in names(templates["root_loader"])},ACTUAL_PROFILE_SHA=sha(profile)))
    osource=many(templates["observer_loader"],dict(ACTUAL_GATE_SHA=gate,ACTUAL_BUNDLE_SHA=sha(ob),ACTUAL_SOURCE_PINS={n:sha(observer[n]) for n in names(templates["observer_loader"])}))
    outer["outer_observer_supervisor"]=many(outer["outer_observer_supervisor"],dict(ACTUAL_GATE=gate,ACTUAL_OBSERVER_LOADER_SHA=sha(osource),ACTUAL_CONTROLLER_LOADER_SHA=sha(csource),ACTUAL_OWNER_EXPIRY_WALL_NS=observer_binding["expiry_wall_ns"],ACTUAL_WALL_ORIGIN_NS=observer_binding["wall_anchor_ns"]))
    children=dict(observer_loader=osource,observer_bundle=ob,controller_loader=csource,controller_bundle=cb)
    bundle=canon(dict(schema="OUTER_OBSERVER_BUNDLE_R001",gate=g,modules=module_rows(templates["outer_loader"],outer),children=[row(n,children[n]) for n in ("observer_loader","observer_bundle","controller_loader","controller_bundle")]))
    need(len(bundle)<=2*1024*1024)
    loader=many(templates["outer_loader"],dict(ACTUAL_GATE_SHA=gate,ACTUAL_BUNDLE_SHA=sha(bundle),ACTUAL_SOURCE_PINS={n:sha(outer[n]) for n in names(templates["outer_loader"])},ACTUAL_CHILD_PINS={n:sha(v) for n,v in children.items()}))
    bootstrap=many(templates["root_bootstrap"],dict(ACTUAL_GATE=gate,ACTUAL_BUNDLE_SHA=sha(bundle),ACTUAL_LOADER_SHA=sha(loader)))
    return dict(gate_sha256=gate,bundle=bundle,loader=loader,bootstrap=bootstrap,ready=common["ready_transport"],child_source_pins=child_pins,controller_bundle_sha256=sha(cb),observer_bundle_sha256=sha(ob))
