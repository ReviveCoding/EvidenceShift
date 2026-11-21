from data import *
from datetime import datetime
import io,re,concurrent.futures
from python_calamine import CalamineWorkbook
DOWNLOAD=Path('/tmp/evidence38_external')
X8=[8,21,33,34,35,36,37,38]
def datefile(n):
 m=re.search(r'CS2_\d+_(\d{1,2})_(\d{1,2})_(\d{2,4})',n.upper())
 if not m:return datetime(1990,1,1)
 a,b,c=map(int,m.groups())
 try:return datetime(2000+c if c<100 else c,a,b)
 except ValueError:return datetime(1990,1,1)
def contiguous(mask,scale=1):
 ix=np.flatnonzero(mask)
 if not len(ix):return []
 return np.split(ix,np.where(np.diff(ix)>scale)[0]+1)
def xls(raw):
 wb=CalamineWorkbook.from_filelike(io.BytesIO(raw))
 sheets=[s for s in wb.sheet_names if s.lower().startswith('channel') and 'chart' not in s.lower()]
 for s in sheets:
  tab=wb.get_sheet_by_name(s).to_python()
  if len(tab)<3:continue
  cols=[str(x).strip() for x in tab[0]]
  if 'Current(A)' not in cols or 'Voltage(V)' not in cols:continue
  yield pd.DataFrame.from_records(tab[1:],columns=cols)
def archives(name):
 ar=DOWNLOAD/(name+'.zip');dyn=name.startswith('SP2');ID=name.replace('CS2_','CS2-')
 panel='XD' if dyn else ('X8' if int(ID[4:]) in X8 else ('X2' if int(ID[4:]) in (3,9) else ('X1' if ID=='CS2-7' else 'P4')))
 amb=(re.search(r'(\d+)C',name).group(1)+'C') if dyn else 'unspecified'
 audit=[];seen=set()
 def traces(files):
  for n in files:
   raw=arzip.read(n);stamp=datefile(n).timestamp()
   if n.lower().endswith('.txt'):
    frame=pd.read_csv(io.BytesIO(raw),sep='\t',encoding='latin1')
    for ix in contiguous((pd.to_numeric(frame['mA'],errors='coerce')< -30).to_numpy()):
     if len(ix)<3:continue
     g=frame.iloc[ix];t=g.Time.to_numpy(float)*60;i=-g.mA.to_numpy(float)/1000;v=g.mV.to_numpy(float)/1000;T=g.Temperature.to_numpy(float)
     yield n,stamp+t[0],t,i,v,T,'constant'
   else:
    for frame in xls(raw):
     cur=pd.to_numeric(frame['Current(A)'],errors='coerce').to_numpy(float);vol=pd.to_numeric(frame['Voltage(V)'],errors='coerce').to_numpy(float);t=pd.to_numeric(frame['Test_Time(s)'],errors='coerce').to_numpy(float)
     temp=next((x for x in frame if 'Temperature' in x and str(x).lower().endswith(('(c)','_1','(celsius)'))),None)
     T=pd.to_numeric(frame[temp],errors='coerce').to_numpy(float) if temp else np.full(len(t),np.nan)
     if dyn:
      seq=pd.to_numeric(frame['Cycle_Index'],errors='coerce').fillna(-1).to_numpy()
      # Dynamic portions have at least two distinct nonzero discharge levels. Drop preceding charge/constant-current conditioning blocks.
      for cyc in np.split(np.arange(len(t)),np.flatnonzero(np.diff(seq)!=0)+1):
       if len(cyc)<3:continue
       step=pd.to_numeric(frame['Step_Index'].iloc[cyc],errors='coerce').to_numpy()
       blocks=np.split(cyc,np.flatnonzero(np.diff(step)!=0)+1)
       for ix in blocks:
        load= -cur[ix];dis=load[load>.15]
        if len(dis)<12 or np.quantile(dis,.9)-np.quantile(dis,.1)<.13:continue
        yield n,stamp+t[ix[0]],t[ix],load,vol[ix],T[ix],'dynamic'
     else:
      for ix in contiguous(cur<-.03):
       if len(ix)<3:continue
       dt=frame['Date_Time'].iloc[ix[0]] if 'Date_Time' in frame else None
       ts=dt.timestamp() if isinstance(dt,datetime) else stamp+t[ix[0]]
       yield n,ts,t[ix],-cur[ix],vol[ix],T[ix],'constant'
 def cases(files):
  collected=[]
  for n,ts,t,i,v,T,p in traces(files):
   sig=hashlib.sha256(np.round(np.column_stack([t-t[0],i,v]),7).tobytes()).hexdigest()
   if sig in seen:continue
   seen.add(sig);audit.append((n,float(ts),sig,len(t)))
   collected.append((ts,n,sig,p,t.copy(),i.copy(),v.copy(),T.copy()))
  for ts,n,sig,p,t,i,v,T in sorted(collected,key=lambda a:(a[0],a[1],a[2])):
   yield p,t,i,v,T,ts
 with zipfile.ZipFile(ar) as arzip:
  files=[n for n in arzip.namelist() if n.lower().endswith(('.txt','.xls','.xlsx')) and not ('__MACOSX' in n or '/~$' in n)]
  files=sorted(files,key=lambda n:(datefile(n),n))
  if dyn:
   for n in files:
    ds=name+'_'+('50' if '50SOC' in n.upper() else ('80' if '80SOC' in n.upper() else str(files.index(n))))
    bundle(ds,amb,cases([n]),panel,2.0,False)
  else:bundle(ID,amb,cases(files),panel,1.1,True)
 path=HERE/'cache'/'calce_metadata';path.mkdir(exist_ok=True)
 pd.DataFrame(audit,columns=['file','cycle_start','trace_hash','samples']).to_csv(path/(name+'.csv.gz'),index=False)
 print(name,'parsed',flush=True)
if __name__=='__main__':
 from download import NAMES
 names=sys.argv[1:] or NAMES
 with concurrent.futures.ProcessPoolExecutor(3) as ex:list(ex.map(archives,names))
