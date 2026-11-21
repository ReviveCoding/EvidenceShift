"""ProgPy supplies initialization, calibrated state candidates, parameters and a reference integrator."""
import ctypes as ct
import subprocess
from functools import lru_cache
from progpy.models import BatteryElectroChemEOD
from progpy.models.battery_electrochem import R,F,mC,tau
from shared import *
NAMES=['phys_q','phys_qv','phys_past_qv']
LABEL=['crossing','initial_below','horizon_cap','coulomb_fallback']
G=np.linspace(.004,.996,81)
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
iptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
@lru_cache(maxsize=1)
def fast():
    WORK.mkdir(exist_ok=True,parents=True)
    path=WORK/'progpy_euler.so'
    subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'src/progpy_euler.cpp'),'-o',str(path)],check=True)
    lib=ct.CDLL(str(path))
    f=lib.run_euler
    f.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,ptr,ct.c_int,ct.c_int,ptr,iptr]
    f.restype=None
    return f
@lru_cache(maxsize=15)
def nasa(cap):
    return BatteryElectroChemEOD(qMobile=float(cap), VEOD=3.2,process_noise=0,measurement_noise=0)
def states(model,z,amps,temp):
    p=model.parameters
    n=p['xnMin']+(p['xnMax']-p['xnMin'])*z
    b=p['xpMax']-(p['xpMax']-p['xpMin'])*z
    zero=np.zeros_like(n)
    d=dict(tb=temp+273.15,Vo=zero,Vsn=zero,Vsp=zero,qnB=p['qBMax']*n,qnS=p['qSMax']*n,qpB=p['qBMax']*b,qpS=p['qSMax']*b)
    u=model.InputContainer({'i':amps}); deriv=model.dx(model.StateContainer(d),u).matrix
    for key,rate,tc in [('Vo',1,'to'),('Vsn',2,'tsn'),('Vsp',3,'tsp')]: d[key]=deriv[rate]*p[tc]
    return model.StateContainer(d)
def initial(model,q,amps,temp,v,with_voltage):
    if not with_voltage:return states(model,q,amps,temp)
    picked=np.empty_like(q)
    for start in range(0,len(q),256):
        part=slice(start,start+256);n=len(q[part])
        grid=np.tile(G,n)
        x=states(model,grid,np.repeat(amps[part],len(G)),np.repeat(temp[part],len(G)))
        vgrid=np.asarray(model.output(x)['v']).reshape(n,len(G))
        score=((vgrid-v[part,None])/.08)**2+((G[None,:]-q[part,None])/.22)**2
        picked[part]=G[np.argmin(score,axis=1)]
    return states(model,picked,amps,temp)
def simulate(model,x,amps,step,official=False):
    P=model.parameters
    horizon=CFG['electrochem']['horizon_s']
    if official:
        amps=np.asarray(amps);u=model.InputContainer({'i':amps})
        with np.errstate(all='ignore'):
            prior=np.atleast_1d(model.output(x)['v']).copy()
            status=np.where(prior<=3.2,1,np.where(np.isfinite(prior),2,3)).astype('int32')
            t=np.where(status==1,0.,float(horizon))
            for time in range(0,horizon,step):
                if (status!=2).all():break
                x=model.next_state(x,u,float(step))
                v=np.atleast_1d(model.output(x)['v'])
                invalid=(status==2)&~np.isfinite(v);status[invalid]=3
                crossed=(status==2)&(v<=3.2);status[crossed]=0
                t[crossed]=time+step*(prior[crossed]-3.2)/(prior[crossed]-v[crossed])
                prior=v.copy()
        return t,status
    names=['VolB','VolS','tDiffusion','qSMax','alpha','Sn','Sp','kn','kp','Ro','to','tsn','tsp']
    params=np.array([P[n] for n in names]+[P['x0']['tb'],P['U0n'],P['U0p'],R,F,mC,tau,P['VEOD']],dtype='float64')
    times=np.empty(len(amps));status=np.empty(len(amps),dtype='int32')
    fast()(len(amps),np.ascontiguousarray(x.matrix.T),np.ascontiguousarray(amps),params,np.array(P['An'],dtype=float),np.array(P['Ap'],dtype=float),step,horizon,times,status)
    return times,status
def main():
    d=panel();_,tm=matrices(d)
    use=d[d.split!='train'].copy()
    audit=[];selections=[];scopes=[];selection=None
    for phase,sub in [('dev',use[use.split=='dev']),('evaluation',use[use.split!='dev'])]:
        pframe=sub[KEY].copy()
        for j,name in enumerate(NAMES):
            caps=np.asarray(np.round(sub.previous_cap.to_numpy()*4).clip(2,10)*900 if j==2 else np.full(len(sub),7600.))
            forecast=np.empty(len(sub));statuses=np.empty(len(sub),dtype='int32');fb=coulomb(sub)
            q=np.clip(1-sub.ah.to_numpy()/sub.previous_cap.to_numpy(),.004,.996)
            amps=sub.i300.to_numpy().clip(.25); celsius=sub.last_temp.fillna(tm).to_numpy();v=sub.v.to_numpy()
            for cap in np.unique(caps):
                ix=np.flatnonzero(caps==cap);mdl=nasa(float(cap))
                x=initial(mdl,q[ix],amps[ix],celsius[ix],v[ix],j>0)
                vals,st=simulate(mdl,x,amps[ix],4);forecast[ix]=np.where(st==3,fb[ix],vals);statuses[ix]=st
                # Check independently chosen indices within each phase, split and capacity band.
                for split in sub.iloc[ix].split.unique():
                    bucket=np.where(sub.iloc[ix].split.to_numpy()==split)[0]
                    take=bucket[np.linspace(0,len(bucket)-1,min(len(bucket),5),dtype=int)]
                    local=ix[take]
                    sample=mdl.StateContainer(x.matrix[:,take].copy())
                    ref,rs=simulate(mdl,sample,amps[local],4,official=True)
                    steep,ss=simulate(mdl,sample,amps[local],2)
                    ref=np.where(rs==3,fb[local],ref);steep=np.where(ss==3,fb[local],steep)
                    for k,pos in enumerate(local):
                        rec=dict(zip(KEY,sub.iloc[pos][KEY],strict=True))
                        audit.append(dict(**rec,split=split,model=name,capacity_c=cap,dt4=forecast[pos],official_dt4=ref[k],reference_abs=abs(forecast[pos]-ref[k]),dt2=steep[k],step_abs=abs(forecast[pos]-steep[k]),status=LABEL[statuses[pos]],official_status=LABEL[rs[k]],dt2_status=LABEL[ss[k]]))
            pframe[name]=forecast;pframe[name+'_status']=np.array(LABEL)[statuses]
            if phase=='dev':
                valid=sub.event.to_numpy();selections.append(dict(model=name,dev_mae=dev_mae(sub[valid],forecast[valid])))
            print(phase,name,len(sub),dict(zip(*np.unique(statuses,return_counts=True))),flush=True)
        if phase=='dev':
            selection=min(selections,key=lambda v:v['dev_mae'])
            put_json(selection,RESULT/'electrochem_lock.json');write_table(pd.DataFrame(selections),RESULT/'electrochem_selection.csv')
        scopes.append(pframe)
    out=pd.concat(scopes).sort_values(KEY).reset_index(drop=True)
    out['electrochem']=out[selection['model']]
    write_table(out,RESULT/'electrochem_predictions.csv.gz')
    checks=pd.DataFrame(audit);write_table(checks,RESULT/'electrochem_integration_checks.csv')
    assert checks.reference_abs.max()<1.e-5 and (checks.status==checks.official_status).all()
    counts=[]
    for group,z in out.merge(use[KEY+['split']],on=KEY,validate='one_to_one').groupby('split'):
        for name in NAMES:
            for st,n in z[name+'_status'].value_counts().items():counts.append(dict(split=group,model=name,status=st,n=n))
    write_table(pd.DataFrame(counts),RESULT/'electrochem_status_counts.csv')
if __name__=='__main__':main()
