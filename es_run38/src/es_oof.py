from data import *
from battery_model import build,apply_gate
import joblib
w=joblib.load(BASE/'es_standard/inputs/es_aug_last.joblib')
raw=pd.concat([pd.read_pickle(BASE/'es_improve/work/battery'/(c+'.pkl')) for c in F],ignore_index=True).sort_values(KEY).reset_index(drop=True)
out=[]
for c in F:
 q=raw.copy();q['source_part']=np.where(q.cell==c,'validation','fit')
 pr,_=build(q,F,'last');combined=pd.concat([q,pr],axis=1);gate=apply_gate(combined,w['routing'])
 sub=q.cell==c;z=q.loc[sub,KEY].copy();z['es_oof']=gate[sub];out.append(z)
pd.concat(out).to_pickle(HERE/'out/es_oof.pkl')
