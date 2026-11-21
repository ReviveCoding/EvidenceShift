"""Verify speculative JSON proposals from visible records against every BF16 model token."""
from pathlib import Path
from collections import Counter
import sys, os, json, re
root=Path(__file__).resolve().parents[1]
prior=Path(os.environ.get('ES_PRIOR',root.parent/'es_final')).resolve()
os.environ.update(ES_BASE=str(prior/'base'),ES_TEXT_WORK=os.environ.get('ES_VERSION_DOC_WORK',str(root/'work/doc_canonical')),EVIDENCESHIFT_RAW=str(prior/'raw'))
sys.path.insert(0,str(prior/'study/src'))
import checked_generation, spec_decode
def visible_proposals(tok, queries, previous_records):
    all_candidates=[]
    for q in queries:
        patterns=Counter()
        entries=[dict(value=None,unit=None,source=None)]
        for r in q['chunks']:
            for value in [r['value'],float(r['value'])]:
                for unit in [r['unit'],'['+r['unit']+']']:
                    entries.append(dict(value=value,unit=unit,source=r['label']))
        for d in entries:
            for indent,weight in [(None,5),(2,2),(4,1)]:
                text=json.dumps(d,indent=indent);patterns[text]+=weight
                if indent is None:patterns[json.dumps(d,separators=(',',':'))]+=1
        texts=list(patterns);encoded=tok(texts,add_special_tokens=False)['input_ids']
        all_candidates.append([(v+[151645],patterns[s]) for s,v in zip(texts,encoded)])
    return all_candidates
spec_decode.drafts=visible_proposals
if __name__=='__main__':checked_generation.main()
