from data import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
import joblib
O=HERE/'out';L=HERE/'locks'
def get(cells):return pd.concat([pd.read_pickle(HERE/'cache'/c/'start.pkl') for c in cells],ignore_index=True)
def xmat(d,med):return np.column_stack([d.v,d.i,d.temp.fillna(med),d.temp.isna(),d.previous_cap,d.variable,d.aging])
def fit():
 d=get(F);med=d[d.temp.between(-40,100)].temp.median();x=xmat(d,med);mods={}
 for T in [300,900]:
  sel=d.event|(d.target_s>=T);y=d.target_s<T;w=1/d.loc[sel].groupby('cell').id.transform('size');w=w/w.mean()
  mods[T]=[np.average(y[sel],weights=w),make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=300)).fit(x[sel],y[sel],logisticregression__sample_weight=w),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=18,l2_regularization=1,early_stopping=False,random_state=17).fit(x[sel],y[sel],sample_weight=w)]
 joblib.dump((mods,med),L/'onset.joblib')
def apply(cells,tag):
 d=get(cells);mods,med=joblib.load(L/'onset.joblib');x=xmat(d,med);data=[]
 for T in [300,900]:
  y=d.target_s<T;known=d.event|~y;base,lr,gb=mods[T]
  cross=(d.v.to_numpy()<=3.2);lp=lr.predict_proba(x)[:,1];gp=gb.predict_proba(x)[:,1]
  for name,p in [('prior',np.full(len(d),base)),('logistic_raw',lp),('hgb_raw',gp),('logistic',np.where(cross,1.,lp)),('hgb',np.where(cross,1.,gp)),('voltage_rule',(d.v<=3.2).astype(float)),('capacity_rule',((d.v<=3.2)|(3600*d.previous_cap/np.maximum(.15,d.i)<T)).astype(float))]:
   d[name+str(T)]=p
   for (panel,c),g in d.groupby(['panel','cell']):
    ix=g.index[known[g.index]];yy=y[ix].to_numpy();pi=np.asarray(p)[ix];a=pi>=.5
    data.append([T,name,panel,c,len(g),len(ix),int(yy.sum()),np.mean((pi-yy)**2) if len(ix) else np.nan, average_precision_score(yy,pi) if len(np.unique(yy))==2 else np.nan,np.sum(a&yy)/yy.sum() if yy.any() else np.nan,np.sum(a&~yy)/(~yy).sum() if (~yy).any() else np.nan,int((g.nland==0).sum())])
 d.to_csv(O/(tag+'_onset_rows.csv.gz'),index=False)
 pd.DataFrame(data,columns=['seconds','model','panel','cell','n','known','early','brier','pr_auc','sensitivity','fpr','before_landmark']).to_csv(O/(tag+'_onset_metrics.csv'),index=False)
if __name__=='__main__':
 if sys.argv[1]=='nasa':fit();apply(list(PANELS),'nasa')
 else:
  cells=sorted(p.name for p in (HERE/'cache').iterdir() if p.name.startswith(('CS2-','SP2_')) and (p/'start.pkl').is_file());apply(cells,'external')
