import sys
from shared import *
def main(family):
    if family=='xgb':from xgboost import XGBRegressor as Regressor
    else:from sklearn.ensemble import RandomForestRegressor as Regressor
    params=json.loads((RESULT/(family+'_lock.json')).read_text())['parameters']
    d=panel();x,_=matrices(d);features=read_table(RESULT/'matched_features.csv.gz')
    assert d[KEY].equals(features[KEY])
    ph=features.drop(columns=KEY).to_numpy()
    train=((d.split=='train')&d.event).to_numpy();dev=((d.split=='dev')&d.event).to_numpy()
    y=d.target_s.to_numpy();ref=ph[:,0];out=d[KEY].copy();scores=[]
    for setting in ['physics','pht','residual']:
        xx=np.column_stack([x,ph[:,:4] if setting=='physics' else ph])
        res=setting=='residual';m=Regressor(n_jobs=1,random_state=42,**params)
        m.fit(xx[train],(y-ref if res else y)[train]);p=m.predict(xx)
        if res:p=p+ref
        name=family+'_'+setting;out[name]=np.clip(p,0,20000)
        scores.append(dict(model=name,features=xx.shape[1],dev_mae=dev_mae(d[dev],out[name].to_numpy()[dev])))
    write_table(out,RESULT/(family+'_matched_predictions.csv.gz'))
    write_table(pd.DataFrame(scores),RESULT/(family+'_matched_development.csv'))
if __name__=='__main__':main(sys.argv[1])
