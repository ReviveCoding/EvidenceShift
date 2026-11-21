import os,socket,subprocess,json,time,urllib.request,contextlib
from pathlib import Path
@contextlib.contextmanager
def runtime(raw,modelpath,log):
    bind=socket.socket();bind.bind(('127.0.0.1',0));port=bind.getsockname()[1];bind.close()
    binary=Path(os.environ.get('LLAMA_BIN',raw/'llama_native/llama-server'))
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(binary.parent)+':'+env.get('LD_LIBRARY_PATH','')
    slots=int(os.environ.get('ES_NATIVE_SLOTS','6'));threads=str(min(6,len(os.sched_getaffinity(0))))
    cmd=[str(binary),'-m',str(modelpath),'--host','127.0.0.1','--port',str(port),'-t',threads,'-tb',threads,'-c',str(384*slots),'-b','384','-ub','64','-np',str(slots),'-ngl','0','--no-warmup','--no-repack']
    with log.open('w') as f:
        srv=subprocess.Popen(cmd,env=env,stdout=f,stderr=f)
        try:
            url=f'http://127.0.0.1:{port}'
            for _ in range(180):
                if srv.poll() is not None:raise RuntimeError(f'Native model runner exited {srv.returncode}; inspect server.log')
                try:
                    with urllib.request.urlopen(url+'/health',timeout=2) as res:
                        if res.status==200:break
                except OSError:time.sleep(.5)
            def generate(text):
                request=urllib.request.Request(url+'/completion',data=json.dumps(dict(prompt=text,n_predict=64,temperature=0,seed=1213,cache_prompt=True,stop=['<|im_end|>'])).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=3600) as resp:return json.load(resp)['content']
            yield generate
        finally:
            srv.terminate()
            try:srv.wait(timeout=10)
            except subprocess.TimeoutExpired:srv.kill();srv.wait()
