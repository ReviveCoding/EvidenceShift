"""Independent real-line verification and a separately labelled unit-change stress test."""
import ast, json,re,tarfile,tokenize,io
from decimal import Decimal
from common_io import ROOT,persist,save
import pandas as pd
X={'A':('mA',1000),'m':('mm',1000),'mol.m-3':('mol.L-1',.001),'m2.s-1':('cm2.s-1',10000),'V':('mV',1000),'s':('ms',1000),'A.h':('mA.h',1000)}
def verify():
    d=json.loads((ROOT/'work/doc_canonical/inputs.json').read_text());q=d['queries']
    meta=json.loads((ROOT/'inputs/pypi_manifest.json').read_text())
    records={};pattern=re.compile(r"""^\s*["'](.+)\s+\[([^\]]+)\]["']\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*,?\s*(?:#.*)?$""")
    byver={}
    for item in q:
        for r in item['chunks']:byver.setdefault(r['version'],{})[(r['path'],r['line'])]=r
    for ver,these in byver.items():
        with tarfile.open(ROOT/'inputs'/meta[ver]['filename']) as tar:
            for (p,j),r in these.items():
                lines=tar.extractfile(p).read().decode().splitlines()[j-1:r['end_line']]
                fragment='{'+ ' '.join(x.strip() for x in lines)+'\n}'
                tokens=list(tokenize.generate_tokens(io.StringIO(fragment).readline));sep=next(i for i,x in enumerate(tokens) if x.string==':')
                key=''.join(ast.literal_eval(x.string) for x in tokens[:sep] if x.type==tokenize.STRING)
                nums=[x.string for x in tokens[sep+1:] if x.type==tokenize.NUMBER or x.string in ('-','+')]
                assert key==r['field']+' ['+r['unit']+']' and float(''.join(nums))==r['value'],(p,j,fragment)
                records[(ver,p,j)]=True
    rows=[]
    for item in q:
        if item['mode'] not in ['old','current'] or not item['changed']:continue
        g=item['gold'];target=g['unit']
        if target not in X:continue
        new,factor=X[target];factor=Decimal(str(factor));val=Decimal(str(g['value']))
        for case in ['scaled_unit','incompatible_unit']:
            txt=str(val*factor)+' '+(new if case=='scaled_unit' else 'kg')
            requested=target;expected=val if case=='scaled_unit' else None
            v,u=txt.split();v=Decimal(v)
            aware=(v/Decimal(str(X[requested][1]))) if u==X[requested][0] else None
            for arm,pred in [('ignore_unit',v),('require_literal',None if u!=requested else v),('dimension_checked',aware)]:
                rows.append(dict(module=item['module'],field=item['field'],mode=item['mode'],case=case,arm=arm,requested=target,provided=u,expected=str(expected),pred=str(pred),correct=pred==expected))
    f=pd.DataFrame(rows);persist(f,'documents/unit_stress.csv')
    save(dict(source_lines_verified=len(records),modes=len(q),synthetic_query_count=len(f)//3,converted_fields=f.field.nunique()),'results/documents/line_verification.json')
if __name__=='__main__':verify()
