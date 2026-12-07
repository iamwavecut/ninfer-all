"""Matched, bounded tool-use coding evaluation. Never executes generated code."""
import argparse, ast, hashlib, json, os, pathlib, re, subprocess, time, urllib.request, urllib.error
P=pathlib.Path
ap=argparse.ArgumentParser()
ap.add_argument("--runtime",required=True)
ap.add_argument("--model",required=True)
ap.add_argument("--ngram",required=True)
ap.add_argument("--tasks",required=True)
ap.add_argument("--output",required=True)
ap.add_argument("--count",type=int,default=12)
ap.add_argument("--mode",choices=["base","exact"],required=True)
ap.add_argument("--chunk",type=int,default=4096)
args=ap.parse_args()
out=P(args.output);out.mkdir(parents=True,exist_ok=True)
tasks=json.loads(P(args.tasks).read_text(encoding="utf-8-sig"))[:args.count]
mode=args.mode
port=18081
base=f"http://127.0.0.1:{port}"
names=["UNLOCK_LT","MMQ_TUNE","MOE_TUNE","FIXED_TUNE","SPARSE_TUNE","SPARSE_STREAM_TUNE","HC_TUNE","HC_FUSE"]
enabled={"FIXED_TUNE","SPARSE_TUNE","SPARSE_STREAM_TUNE","HC_TUNE","HC_FUSE"} if mode=="exact" else set()
env=dict(os.environ)
for n in names:env["NINFER_SM89_"+n]="1" if n in enabled else "0"
def post(path,body=None,timeout=120):
    req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
def ensure_idle():
    names=subprocess.check_output(["tasklist","/FO","CSV","/NH"],text=True,errors="replace")
    if re.search(r'^"ninfer(?:-serve|-perplexity(?:-[^"]+)?)?\.exe"',names,re.M|re.I):raise RuntimeError("Other NInfer instance active")
    try:post("/health",timeout=1)
    except (OSError,urllib.error.URLError):pass
    else:raise RuntimeError("Benchmark port occupied")
def tool(name,desc,props,required):
    return {"type":"function","function":{"name":name,"description":desc,"parameters":{"type":"object","properties":props,"required":required,"additionalProperties":False}}}
path={"type":"string","description":"Exact mock repository file path"}
tools=[
 tool("read_file","Read one mock repository file.",{"path":path},["path"]),
 tool("write_file","Replace implementation.py with a complete Python module.",{"path":path,"content":{"type":"string"}},["path","content"]),
 tool("check_syntax","Parse the edited implementation and check entry point; no code is executed.",{},[]),
 tool("submit","Submit the currently edited implementation after syntax check.",{},[])
]
system="You are a coding agent working in a simulated Python repository. Use tools, not prose, to read issue.md and implementation.py, then write the full corrected implementation.py, call check_syntax, and submit. Only modify implementation.py. Use standard library only. Never read arbitrary paths, run shell commands or invoke external services. Hidden functional tests are unavailable. A syntax pass is not a functional pass."
# Deterministic unrelated repository-like context, not hidden cases. Long enough to reach a full 4096 prefill chunk.
fixture="\n".join(f"def fixture_{i}(value): return (value * {i%97+1} + {i%123}) % 65521 # unchanged helper {i}" for i in range(600))
cmd=[str(P(args.runtime).resolve()),args.model,"--ngram-table",args.ngram,"--model-id","qwen4-35b-a3b","--host","127.0.0.1","--port",str(port),"--device","0","--max-context","204800","--max-concurrency","1","--prefill-chunk",str(args.chunk),"--kv-dtype","int8","--kv-resident","32768","--expert-residency","device","--ngram-residency","ram","--host-cache-mib","20480","--device-profile","auto","--spec","dflash2","--draft-tokens","6","--draft-min-p","0.6","--cuda-graph","--default-reasoning-effort","none","--log-level","info","--log-colours","off","--log-stats-panel","off"]
ensure_idle()
path_out=out/f"{mode}.jsonl"
if path_out.exists():raise FileExistsError(path_out)
(out/f"{mode}.manifest.json").write_text(json.dumps({"command":cmd,"flags":{n:env["NINFER_SM89_"+n] for n in names},"task_ids":[t["id"] for t in tasks],"tasks_sha256":hashlib.sha256(P(args.tasks).read_bytes()).hexdigest(),"fixture_sha256":hashlib.sha256(fixture.encode()).hexdigest(),"protocol":"simulated repository, real OpenAI function calls, syntax only, no candidate execution"},indent=2),encoding="utf-8")
with (out/f"{mode}.server.log").open("wb") as log:
    p=subprocess.Popen(cmd,cwd=P(args.runtime).resolve().parent,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        for i in range(150):
            if p.poll() is not None:raise RuntimeError(f"server exited {p.returncode}")
            try:
                if post("/health",timeout=2).get("status")=="ok":break
            except (OSError,urllib.error.URLError):pass
            time.sleep(1)
        else:raise RuntimeError("server readiness timeout")
        with path_out.open("x",encoding="utf-8") as f:
            for task in tasks:
                start=time.monotonic();entry=task["entrypoint"]
                files={"issue.md":task["prompt"],"implementation.py":f"def {entry}(*args, **kwargs):\n    raise NotImplementedError\n"}
                calls=[];transcript=[];read=set();written=False;syntax=False;submitted=False;usage=[]
                messages=[{"role":"system","content":system},{"role":"user","content":"Repository snapshot (unrelated read-only helper module for project context):\n"+fixture+"\n\nFix the issue in issue.md. The only writable file is implementation.py. Use the tools to inspect both files, implement the function, check syntax and submit."}]
                error=None
                for step in range(10):
                    try:
                        result=post("/v1/chat/completions",{"model":"qwen4-35b-a3b","messages":messages,"tools":tools,"tool_choice":"auto","temperature":0,"seed":123,"max_tokens":2048,"reasoning_effort":"none","stream":False},120)
                        usage.append({"usage":result.get("usage"),"timings":result.get("timings")})
                        msg=result["choices"][0]["message"]
                        tc=msg.get("tool_calls") or []
                        if not tc:
                            transcript.append({"assistant":msg.get("content")})
                            error="no_tool_call";break
                        messages.append({"role":"assistant","content":msg.get("content") or "", "tool_calls":tc})
                        for c in tc:
                            fn=c["function"]["name"]; raw=c["function"]["arguments"]; a=raw
                            try:
                                a=json.loads(raw) if isinstance(raw,str) else raw
                                if not isinstance(a,dict):raise ValueError("arguments must be object")
                                if fn=="read_file" and a.get("path") in files:
                                    read.add(a["path"]);reply={"content":files[a["path"]]}
                                elif fn=="write_file" and a.get("path")=="implementation.py" and isinstance(a.get("content"),str) and len(a["content"])<=20000:
                                    files["implementation.py"]=a["content"];written=True;syntax=False;reply={"ok":True}
                                elif fn=="check_syntax":
                                    try:
                                        tree=ast.parse(files["implementation.py"])
                                        syntax=written and any(isinstance(n,ast.FunctionDef) and n.name==entry for n in tree.body)
                                        reply={"ok":syntax,"message":"syntax and entry point only; no functional tests run"}
                                    except SyntaxError as e:syntax=False;reply={"ok":False,"error":str(e)}
                                elif fn=="submit":
                                    submitted=written and syntax and read=={"implementation.py","issue.md"}
                                    reply={"ok":submitted,"message":"submitted" if submitted else "read both files, write, then check syntax before submit"}
                                else:reply={"ok":False,"error":"unknown or invalid tool call"}
                            except Exception as e:reply={"ok":False,"error":type(e).__name__+": "+str(e)}
                            calls.append({"name":fn,"args":a,"ok":reply.get("ok",True)})
                            transcript.append({"call":c,"result":reply})
                            messages.append({"role":"tool","tool_call_id":c["id"],"content":json.dumps(reply)})
                        if submitted:break
                    except Exception as e:error=repr(e);break
                row={"mode":mode,"task_id":task["id"],"entrypoint":entry,"submitted":submitted,"syntax":syntax,"candidate":files["implementation.py"] if written else "","calls":calls,"transcript":transcript,"usage":usage,"wall_seconds":time.monotonic()-start,"error":error}
                f.write(json.dumps(row,ensure_ascii=True)+"\n");f.flush()
                print(mode,task["id"],"submitted",submitted,"tools",len(calls),"seconds",round(row["wall_seconds"],2),"error",error,flush=True)
                if p.poll() is not None:raise RuntimeError("server died")
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=20)
