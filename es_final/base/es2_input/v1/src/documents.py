"""Frozen technical contract benchmark, matching source-backed facts to provider output."""
import ast, concurrent.futures, hashlib, html, json, random, re, tarfile, time, unicodedata, urllib.request as u
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
import pandas as pd
from common import RAW, WORK, RESULT, write_json
REPOS=[('progpy','nasa/progpy','69d625fff76f554f83b43f4f3cc55d6b59eb0f0f'),('pybamm','pybamm-team/PyBaMM','1b00b5a069909995a560b0a1f571073180892dea')]
D=RESULT/'documents';D.mkdir(exist_ok=True)
CACHE=WORK/'doc_responses';CACHE.mkdir(exist_ok=True)
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def norm(s):
    s=html.unescape(s).replace('&#39;',"'").replace('’',"'").replace('’',"'").replace('″','"')
    s=re.sub(r'\\([_\[\]()#*])',r'\1',s)
    return ''.join(unicodedata.normalize('NFKC',s).lower().split()).replace('"',"'")
def facts(source):
    tree=ast.parse(source); groups=defaultdict(list); normalized_source=norm(source)
    for node in ast.walk(tree):
        typ=None;snippet=None;answer=None
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('Parameter','Variable','FunctionParameter') and node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str):
            v=node.args[0].value
            if 4<=len(v)<=115:
                typ='named_physical_quantity';snippet=f'{node.func.attr}("{v}"';answer=v
        elif isinstance(node,ast.ClassDef) and node.bases:
            b=ast.unparse(node.bases[0]);typ='class_base';snippet=f'class {node.name}({b}';answer=b
        elif isinstance(node,ast.FunctionDef) and (not node.name.startswith('_') or node.name=='__init__'):
            a=ast.unparse(node.args)
            if 4<=len(a)<=160:
                typ='call_signature';snippet=f'def {node.name}({a})';answer=a
        elif isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.value,ast.Constant) and isinstance(node.value.value,(bool,int,float,str)) and len(str(node.value.value))<65:
            lhs=ast.unparse(node.targets[0])
            if len(lhs)>=3:
                typ='default_or_constant';v=ast.unparse(node.value);snippet=f'{lhs}={v}';answer=v
        if typ and norm(snippet) in normalized_source:
            groups[typ].append((typ,snippet,str(answer),int(node.lineno)))
    result=[];seen=set()
    for q in zip_longest(*(sorted(v,key=lambda x:sha(x[1])) for v in groups.values())):
        for f in q:
            if f and norm(f[1]) not in seen:
                seen.add(norm(f[1]));result.append(f)
                if len(result)==5:return result
    return result
def build():
    candidates=defaultdict(list)
    for pkg,repo,rev in REPOS:
        with tarfile.open(RAW/(pkg+'.tgz')) as tar:
            for member in tar.getmembers():
                p=member.name.split('/',1)[-1]
                if not member.isfile() or not p.endswith('.py') or p.endswith('__init__.py') or member.size>75000 or member.size<650:continue
                valid=(p.startswith('src/progpy/') and any('/'+g in p for g in ('models/','predictors/','state_estimators/','uncertain_data/','data_models/'))) if pkg=='progpy' else (('src/pybamm/' in p or p.startswith('src/pybamm/')) and any('/'+g in p for g in ('models/','parameters/','solvers/','input/parameters/','spatial_methods/')))
                if not valid:continue
                txt=tar.extractfile(member).read().decode('utf-8');fs=facts(txt)
                if len(fs)<4:continue
                parent=p.rsplit('/',1)[0];family=repo+'/'+parent
                candidates[family].append(dict(repo=repo,rev=rev,path=p,family=family,facts=fs,source_sha256=sha(txt)))
    for v in candidates.values():v.sort(key=lambda x:sha(x['path']))
    pool=[]
    for batch in zip_longest(*(candidates[k] for k in sorted(candidates,key=sha))):
        pool.extend(x for x in batch if x)
    docs=pool[:120]; groups=defaultdict(list)
    for d in docs: groups[d['family']].append(d)
    targets={'DEV':60,'CAL':20,'TEST':40};sizes=dict.fromkeys(targets,0)
    for fam,arr in sorted(groups.items(),key=lambda item:(-len(item[1]),sha(item[0]))):
        s=max(targets,key=lambda g:(targets[g]-sizes[g])/targets[g]);sizes[s]+=len(arr)
        for d in arr:d['split']=s
    labels=[];heads=[]
    for n,d in enumerate(docs):
        ident=f'D{n:03}';kind='raw' if int(sha(d['path'])[:6],16)%2==0 else 'html'
        url=f"https://raw.githubusercontent.com/{d['repo']}/{d['rev']}/{d['path']}" if kind=='raw' else f"https://github.com/{d['repo']}/blob/{d['rev']}/{d['path']}"
        for j,(typ,query,value,lineno) in enumerate(d.pop('facts')):
            labels.append(dict(doc=ident,fact=j,type=typ,expected=value,signature=query,line=lineno,locator=f"https://github.com/{d['repo']}/blob/{d['rev']}/{d['path']}#L{lineno}"))
        heads.append(dict(doc=ident,format=kind,url=url,**d))
    pd.DataFrame(heads).to_csv(D/'manifest.csv',index=False);pd.DataFrame(labels).to_csv(D/'gold.csv',index=False)
    print('manifest',len(heads),'facts',len(labels),'families',len(groups),'splits',sizes,flush=True)
def fetch(doc,provider):
    name=doc.doc;url=doc.url if provider=='http' else 'https://r.jina.ai/'+doc.url
    stem=CACHE/(provider+'_'+name);meta=stem.with_suffix('.json');txt=stem.with_suffix('.txt')
    if meta.exists():return
    start=time.monotonic();status=None;code=None;body='';failed=None
    try:
        req=u.Request(url,headers={'User-Agent':'EvidenceShift/1.0 public research','Accept':'text/plain' if provider=='jina' else '*/*'})
        with u.urlopen(req,timeout=20) as resp:
            code=resp.status;data=resp.read(4_000_000);body=data.decode('utf-8','replace')
        if doc.format=='html' and provider=='http':
            from bs4 import BeautifulSoup
            soup=BeautifulSoup(body,'html.parser')
            # GitHub's published HTML sometimes transports source lines as embedded JSON.
            embed=soup.find('script',attrs={'data-target':'react-app.embeddedData'})
            parsed=json.loads(embed.string) if embed and embed.string else {}
            obj=parsed.get('payload',{}).get('blob',{})
            if isinstance(obj.get('rawLines'),list):body='\n'.join(obj['rawLines'])
            else:body=soup.get_text(' ',strip=True)
        status='ok'
    except Exception as exc:
        code=getattr(exc,'code',None);status='error';failed=type(exc).__name__
    elapsed=time.monotonic()-start
    txt.write_text(body,encoding='utf-8')
    write_json(meta,dict(doc=name,provider=provider,status=status,http_status=code,error_type=failed,latency_s=elapsed,sha256=sha(body),size=len(body.encode()),credits=None))
    return code
def run_http(provider):
    docs=list(pd.read_csv(D/'manifest.csv').itertuples(index=False));random.Random(4971).shuffle(docs)
    if provider=='http':
        with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(lambda d:fetch(d,provider),docs))
    else:
        # Public endpoint. Respect quota signals; do not issue further calls after an explicit rate refusal.
        for d in docs:
            result=fetch(d,provider)
            if result in (402,429):print("provider rate/quota",result,flush=True);break
            time.sleep(3.1)
def score():
    m=pd.read_csv(D/'manifest.csv');g=pd.read_csv(D/'gold.csv');out=[]
    for d in m.itertuples(index=False):
        for provider in ('http','jina','firecrawl'):
            path=CACHE/f'{provider}_{d.doc}.json'
            if not path.exists():continue
            log=json.loads(path.read_text());plain=norm((path.with_suffix('.txt')).read_text())
            for f in g[g.doc==d.doc].itertuples(index=False):
                hit=bool(plain and norm(f.signature) in plain)
                out.append(dict(doc=d.doc,split=d.split,format=d.format,provider=provider,fact=f.fact,hit=int(hit),**{k:v for k,v in log.items() if k not in ('doc','provider')}))
    rows=pd.DataFrame(out);rows.to_csv(D/'fact_scores.csv.gz',index=False)
    if rows.empty:return
    result=[]
    for (s,p),x in rows.groupby(['split','provider']):
        per=x.drop_duplicates('doc')
        result.append(dict(split=s,provider=p,attempted_docs=x.doc.nunique(),facts=len(x),correct=int(x.hit.sum()),accuracy=x.hit.mean(),available=per.status.eq('ok').mean(),p50_s=per.latency_s.median(),p95_s=per.latency_s.quantile(.95)))
    pd.DataFrame(result).to_csv(D/'provider_metrics.csv',index=False)
if __name__=='__main__':
    import sys
    {'build':build,'http':lambda:run_http('http'),'jina':lambda:run_http('jina'),'score':score}[sys.argv[1]]()
