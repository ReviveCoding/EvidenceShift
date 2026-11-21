"""Replay only prompts whose source lines changed before their generations were scored."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False))
def paths(name,f):return ROOT/'work'/name/f
def main(stage):
    old=json.loads(paths('doc','inputs.json').read_text());new=json.loads(paths('doc_canonical','inputs.json').read_text())
    changed=[j for j,(a,b) in enumerate(zip(old['texts'],new['texts'])) if a!=b]; assert changed==[36,37,38,39]
    if stage=='prepare':
        sub={k:[new[k][j] for j in changed] for k in new}
        write(paths('doc_fix','inputs.json'),sub)
        audit={'reason':'The value of a multiline Python dictionary key occupies a different physical source line. Capture the entire key through the value, independently verified from the source archive. Detected before model scoring.','changed_indices':changed,'unique_prompts':48,'unchanged_reused':44,'changed_redecoded':4,'source_before':old['queries'][36]['chunks'],'source_after':new['queries'][36]['chunks']}
        write(ROOT/'results/documents/input_correction.json',audit)
    else:
        a=json.loads(paths('doc','greedy.json').read_text());b=json.loads(paths('doc_fix','greedy.json').read_text());assert all(a['done']) and all(b['done'])
        t=a['generated'].copy()
        for j,s in zip(changed,b['generated']):t[j]=s
        write(paths('doc_canonical','greedy.json'),dict(generated=t,done=[True]*len(t),trace=[{'batch':'original48','scored':44,'rounds':a['trace']},{'batch':'corrected4','scored':4,'rounds':b['trace']}]))
if __name__=='__main__':main(sys.argv[1])
