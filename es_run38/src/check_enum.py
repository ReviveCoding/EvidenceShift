from typed_policy import *
rows=[]
for h in [1,3,6]:
 a,j=policy(h,600,271002,DEFAULT,['D07','D07enum'],'test',True)
 g=j[j.arm=='D07'].sort_values(['asset','job']);v=j[j.arm=='D07enum'].sort_values(['asset','job'])
 rows.append(dict(h=h,actions=len(g),action_disagreements=(g.action.to_numpy()!=v.action.to_numpy()).sum(),query_disagreements=(g['query'].to_numpy()!=v['query'].to_numpy()).sum(),cost_max_diff=np.max(np.abs(a[a.arm=='D07'].cost.to_numpy()-a[a.arm=='D07enum'].cost.to_numpy()))))
pd.DataFrame(rows).to_csv(OUT/'independent_enumeration.csv',index=False)
