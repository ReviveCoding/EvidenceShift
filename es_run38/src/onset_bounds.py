from data import *
O=HERE/'out';csv=O/'tables'
def main(tag):
 d=pd.read_csv(O/(tag+'_onset_rows.csv.gz'));rr=[];ops=[]
 for (panel,cell),g in d.groupby(['panel','cell']):
  for t in [300,900]:
   y=g.target_s.to_numpy()<t;known=g.event.to_numpy()|~y
   for arm in ['prior','logistic','hgb','voltage_rule','capacity_rule']:
    p=g[arm+str(t)].to_numpy();miss=~known;err=(p-y)**2;lb=(err[known].sum()+np.minimum(p[miss]**2,(1-p[miss])**2).sum())/len(y);ub=(err[known].sum()+np.maximum(p[miss]**2,(1-p[miss])**2).sum())/len(y)
    rr.append([panel,cell,t,arm,len(y),miss.sum(),lb,ub])
    if t==900:
     acc=p<.5;ops.append([panel,cell,arm,len(y),acc.sum(),(acc&known&y).sum(),(acc&y).sum(),(acc&~y).sum(),(acc&(~y|miss)).sum()])
 pd.DataFrame(rr,columns=['panel','cell','seconds','method','assigned','unknown','brier_lower','brier_upper']).to_csv(csv/(tag+'_onset_bounds.csv'),index=False)
 pd.DataFrame(ops,columns=['panel','cell','method','assigned','accepted','EOD_lower','EOD_upper','complete_lower','complete_upper']).to_csv(csv/(tag+'_onset_service.csv'),index=False)
if __name__=='__main__':main(sys.argv[1])
