import sys
from itertools import product
import numpy as np
import joblib
from shared import *
def fit_family(name):
    if name=='xgb':
        from xgboost import XGBRegressor as Model
        specs=[{}]+[dict(objective=obj,max_depth=depth,n_estimators=k,learning_rate=.05) for obj,depth,k in product(['reg:squarederror','reg:absoluteerror'],[3,6],[100,300])]
    else:
        from sklearn.ensemble import RandomForestRegressor as Model
        specs=[{}]+[dict(max_depth=h,min_samples_leaf=leaf,n_estimators=200) for leaf,h in product([2,8],[8,None])]
    d=panel();X,temp=matrices(d);train=(d.split=='train')&d.event;dev=(d.split=='dev')&d.event
    best=None; best_score=np.inf; scores=[];default=None
    for j,params in enumerate(specs):
        mdl=Model(n_jobs=1,random_state=42,**params)
        mdl.fit(X[train],d.loc[train,'target_s'])
        sc=dev_mae(d.loc[dev],np.clip(mdl.predict(X[dev]),0,20000))
        scores.append(dict(family=name,candidate=j,dev_mae=sc,configuration=json.dumps(params,sort_keys=True)))
        if j==0:default=mdl
        if sc<best_score:best,best_score=mdl,sc;bestidx=j
        print(name,j,round(sc,3),flush=True)
    lock=dict(family=name,index=bestidx,parameters=specs[bestidx],dev_mae=best_score,training_rows=int(train.sum()),training_temp_median=temp)
    put_json(lock,RESULT/(name+'_lock.json'));write_table(pd.DataFrame(scores),RESULT/(name+'_selection.csv'))
    pred=d[KEY].copy();pred[name+'_default']=np.clip(default.predict(X),0,20000);pred[name]=np.clip(best.predict(X),0,20000)
    write_table(pred,RESULT/(name+'_predictions.csv.gz'))
    if name=='xgb':best.get_booster().save_model(RESULT/'xgb_selected.ubj')
    else:joblib.dump(best,RESULT/'rf_selected.joblib',compress=3)
if __name__=='__main__':fit_family(sys.argv[1])
