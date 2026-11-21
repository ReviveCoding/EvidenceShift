"""Pinned version discrimination for source-backed API changes. Not a live update latency measurement."""
import ast,json,tarfile
from collections import defaultdict
import pandas as pd
from common import RAW,WORK,RESULT
from documents import D,CACHE,norm,REPOS
def signatures(s):
    tree=ast.parse(s);out={}
    def visit(items,prefix=''):
        for x in items:
            if isinstance(x,ast.ClassDef):visit(x.body,prefix+x.name+'.')
            elif isinstance(x,ast.FunctionDef):
                args=ast.unparse(x.args);snippet='def '+x.name+'('+args+')'
                if len(snippet)<=260 and norm(snippet) in norm(s):out[prefix+x.name]=(snippet,x.lineno)
    visit(tree.body);return out
def read_map(arch):
    return {'/'.join(k.split('/')[1:]):k for k in arch.getnames()}
def main():
    man=pd.read_csv(D/'manifest.csv');rows=[];gold=[]
    for pkg,repo,rev in REPOS:
        with tarfile.open(RAW/(pkg+'.tgz')) as current,tarfile.open(RAW/(pkg+'_previous.tgz')) as past:
            ca,pa=read_map(current),read_map(past)
            for d in man[man.repo==repo].itertuples(index=False):
                if d.path not in pa:continue
                ct=current.extractfile(ca[d.path]).read().decode();ot=past.extractfile(pa[d.path]).read().decode()
                if ct==ot:continue
                cn=norm(ct);on=norm(ot);cs=signatures(ct);older=signatures(ot)
                for key in sorted(cs.keys()&older.keys()):
                    new,line=cs[key];old,_=older[key]
                    if norm(new) in on or norm(old) in cn:continue
                    gold.append(dict(doc=d.doc,symbol=key,new=new,old=old,new_line=line))
                    for provider in ['http','firecrawl','jina']:
                        response=CACHE/(provider+'_'+d.doc+'.txt')
                        if not response.exists():continue
                        v=norm(response.read_text());hit=norm(new) in v;stale=norm(old) in v
                        rows.append(dict(doc=d.doc,split=d.split,provider=provider,symbol=key,current_signature=int(hit),superseded_signature=int(stale),correct_version=int(hit and not stale)))
    pd.DataFrame(gold,columns=['doc','symbol','new','old','new_line']).to_csv(D/'version_gold.csv',index=False)
    o=pd.DataFrame(rows,columns=['doc','split','provider','symbol','current_signature','superseded_signature','correct_version'])
    o.to_csv(D/'version_scores.csv',index=False)
    if len(o):print(o.groupby('provider').correct_version.agg(['sum','count']).to_string())
if __name__=='__main__':main()
