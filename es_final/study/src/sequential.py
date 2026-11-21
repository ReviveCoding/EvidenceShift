"""Exact finite posterior policy evaluation, with separate assumed and true observation laws."""
import itertools,functools
from paths_es import *
def law(doc_error,shared,independent,world):
    vals=[];mass=[]
    for u,z,b,d,e1,e2 in itertools.product([0,1],repeat=6):
        p=lambda x,q:q if x else 1-q
        # In the encoding case the unit/version key flips the sign convention for interpreting the sensor.
        ok=(u==z) if world=='encoding' else (u+z>=1)
        vals.append((int(ok),u^d,z^b^e1,z^b^e2))
        mass.append(.25*p(b,shared)*p(d,doc_error)*p(e1,independent)*p(e2,independent))
    return np.array(vals),np.array(mass)
def solve(world,de,bias,white,arm,fee):
    modes={'no_info':(), 'doc':(1,), 'sensor':(2,), 'sensor_twice':(2,3),'doc_then_sensor':(1,2),'sensor_then_doc':(2,1),'adaptive':(1,2,3),'myopic':(1,2,3),'naive_independence':(1,2,3),'mandatory_both':(1,2)}
    sets=modes[arm];data,truth=law(de,bias,white,world)
    if arm=='naive_independence':
        _,m=law(de,0,bias+white-2*bias*white,world)
    else:m=truth
    acq={1:.06,2:fee,3:fee};max_steps=3 if arm in ('adaptive','naive_independence','myopic') else len(sets)
    # Completing the job after two observations close to its deadline can also be penalized.
    def nodes(path,field=None):
        take=np.ones(len(data),bool)
        for k,v in path:take&=data[:,k]==v
        return take
    def stop(path):
        take=nodes(path);wt=m[take].sum();risk=m[take & (data[:,0]==0)].sum()/wt if wt else 1.
        delay=sum(.015 if k==1 else .18 for k,v in path)
        go=100*risk+delay
        return (go,'go') if risk<=.065 and go<20 else (20.,'hold')
    policy={}
    @functools.cache
    def opt(path):
        s,which=stop(path);avail=[]
        used=[k for k,v in path]
        if len(path)<max_steps:
            if arm in ('adaptive','naive_independence','myopic'):
                avail=[k for k in sets if k not in used and (k!=3 or 2 in used)]
            elif len(path)<len(sets):avail=[sets[len(path)]]
        pick=which;cost=s
        if arm=='mandatory_both' and avail:cost=float('inf')
        for k in avail:
            mask=nodes(path);w=m[mask].sum();v=acq[k]
            for bit in [0,1]:
                branch=path+((k,bit),);prob=m[nodes(branch)].sum()/w if w else 0
                if prob:v+=prob*(stop(branch)[0] if arm=='myopic' else opt(branch))
            if v<cost-1e-10:pick=k;cost=v
        policy[path]=pick;return cost
    opt(())
    total=np.zeros(6)
    for state,wt in zip(data,truth):
        if wt==0:continue
        path=();spend=0.
        while True:
            if path not in policy:opt(path)
            a=policy[path]
            if isinstance(a,str):break
            spend+=acq[a];path+=((a,int(state[a])),)
        go=a=='go';fault=int(go and not state[0]);done=int(go and state[0])
        lag=sum(.015 if k==1 else .18 for k,v in path)
        total+=wt*np.array([spend+(100*fault+lag if go else 20),fault,done,len(path),spend,go])
    return dict(zip(('expected_cost','fail','complete','reads','acquisition_cost','go'),total))
def main():
    dest=out('sequential');rows=[]
    for world,de,bias,fee,arm in itertools.product(['encoding','monotone'],[.005,.04,.14],[0.,.04,.15],[.08,.6,1.2],['no_info','doc','sensor','sensor_twice','doc_then_sensor','sensor_then_doc','adaptive','myopic','naive_independence','mandatory_both']):
        record=dict(world=world,doc_error=de,shared_bias=bias,independent_error=.025,sensor_fee=fee,arm=arm)
        rows.append({**record,**solve(world,de,bias,.025,arm,fee)})
    df=pd.DataFrame(rows);output(df,dest/'enumerated.csv')
    output(df.groupby(['world','arm']).mean(numeric_only=True).reset_index(),dest/'summary.csv')
if __name__=='__main__':main()
