from pathlib import Path
import pandas as pd,numpy as np,json,sys
DIR=Path(__file__).parent;ROOT=Path.cwd();H=ROOT/'es_run38';O=H/'out';R=O/'tables'
panels=['X8','N30','NR4','NH8','X2','X1','P4','XD'];test=panels[:4]
def both(s):return pd.concat([pd.read_csv(R/(t+'_'+s)) for t in ['nasa','external']],ignore_index=True)
def dfcsv(s):return pd.read_csv(R/s)
def sflag(d,m,k):return d[(d.panel==m)&(d.model==k)].iloc[0]
def summary():return both('point_scores.csv.gz').query("scope=='all'")
def short(d,c):return d.loc[:,c].copy()
def setup():
 out={}
 scores=summary();pairs=both('pairs.csv');p=pairs.query("candidate=='P1' and reference in ['xgb_residual__full','e12','e06','e07','P1_RC','free'] and panel in @test").copy();p['order']=p.reference.map({'xgb_residual__full':1,'e12':2,'e06':3,'e07':4,'P1_RC':5,'free':6});p['panelord']=p.panel.map(lambda v:test.index(v));p=p.sort_values(['panelord','order']).drop(columns=['order','panelord'])
 intervals=both('interval_summary.csv.gz');ii=intervals.query("scope=='all' and point=='P1' and panel in @test")
 pc=dfcsv('policy_summary.csv');pol=pc[(pc.phase=='test')&(pc.condition=='base')]
 st=both('stress_summary.csv');on=pd.concat([pd.read_csv(O/(t+'_onset_metrics.csv')) for t in ['nasa','external']]);on=on[on.panel.isin(panels)].groupby(['panel','seconds','model'],as_index=False).agg(assigned=('n','sum'),known=('known','sum'),early=('early','sum'),brier=('brier','mean'),pr_auc=('pr_auc','mean'),sensitivity=('sensitivity','mean'),fpr=('fpr','mean'))
 den=both('denominators.csv').groupby('panel',as_index=False).agg(units=('cell','nunique'),starts=('starts','sum'),no_landmark=('no_landmark','sum'),landmarks=('landmarks','sum'),observed=('observed','sum'),censored=('censored','sum'))
 svc=both('service_cells.csv');archived=both('historical_service.csv');archived['point']='P1';archived['rule']='archive_'+archived.rule;svc=pd.concat([svc,archived],ignore_index=True);svc=svc[svc.panel.isin(panels)&(svc.point=='P1')].groupby(['panel','rule'],as_index=False)[['assigned','accepted','fail_lo','fail_hi','complete_lo','complete_hi','unknown_accepted']].sum()
 svc['accept_pct']=100*svc.accepted/svc.assigned;svc['risk_lo_pct']=100*svc.fail_lo/svc.accepted.replace(0,np.nan);svc['risk_hi_pct']=100*svc.fail_hi/svc.accepted.replace(0,np.nan)
 cond=both('common_history.csv');cond=cond.query("panel in @test").groupby(['panel','scope','method'],as_index=False).agg(cells=('cell','size'),obs=('n','sum'),mae=('mae','mean'))
 xt=dfcsv('X8_each_cell.csv');ptfile=xt.pivot(index=['cell','load','observed'],columns='model',values='mae').reset_index()
 desc=pd.DataFrame([['X8','CALCE CS2 정전류 외부 8셀, 동일 부하 4셀씩','주 비교는 셀 균등 MAE(초). Δ는 후보−기준'],['N30 / NR4 / NH8','NASA 노화 30 / 실온 무작위 4 / 고온 무작위 8셀','기존 설계와 성과 분석에 이미 사용한 패널'],['E01–E30','실측 전압 및 전류에서 추출한 방전 접두부','E28은 첫 부하 전수, E29는 기록 부하에서의 판단'],['D01–D08','공통 난수를 쓴 독립 모의 환경','비용은 시뮬레이터 단위, 완료·EOD는 작업당 비율'],['X2 / X1 / P4 / XD','보조 외부 패널','XD는 원시 운전 파일 단위. 누락 가능한 결과는 빈 셀'],['coverage / miss / eod','단위는 비율 0~1','열 이름이 pct인 경우만 퍼센트 단위'],['P1','두 성분 회귀와 조건부 과거 근거 및 PHT 상태','e12는 같은 알고리즘의 Ah 거리 대조'],['xgb_residual__full','물리 잔차 XGBoost에 완료 이력 중앙잔차를 전량 반영','개별 모델·시드·세부 예측은 재현 ZIP에 수록']],columns=['기호','의미','해석'])
 xs=scores[(scores.panel=='X8')].set_index('model');qs=ii[ii.panel=='X8'].set_index('arm')
 methods=['e01','e02','e03','e04','e05','e06','e07','e08','e09','e10','e11','e12','e13','state14','P1','xgb_residual__full','rf_physics__full','lstm','dense_direct','tcn_direct']
 nxs=scores[scores.panel=='N30'].set_index('model');pol6=pol[pol.h==6].set_index('arm');p0=pc[(pc.phase=='stress')&(pc.arm=='D05')&(pc.h==6)]
 reg=[];spec=json.loads((DIR/'registry.json').read_text())
 for lab,cat,title,_,ref,*_ in spec:
  n=int(lab[1:]);unit='초, 셀 균등 MAE';a=b=None;context='X8 / N30';used=''
  if lab[0]=='E' and n<=20:
   used=methods[n-1];a=float(xs.loc[used,'mae']);b=float(nxs.loc[used,'mae'])
  elif lab[0]=='E' and n<=25:
   used=['e21','e22self','cqr_asym_rich','e24','e25_separate'][n-21];v=qs.loc[used];a=v.coverage*100;b=v.width;unit='관측 포함률(%) / 평균 폭(초)';context='X8, 공통 P1'
  elif lab=='E26':
   used='cap0 / P1';a=xs.loc['cap0','mae'];b=xs.loc['P1','mae'];context='X8, 동일 행, 이력 0 / 최대 64'
  elif lab=='E27':
   used='grid_clean / missing_I';v=st[(st.panel=='X8')&(st.model=='P1')].set_index('condition');a=v.loc['grid_clean','mae'];b=v.loc['missing_I','mae'];context='X8, 10초 격자 정상 / 전류 결측'
  elif lab=='E28':
   used='hgb / logistic';v=on[(on.panel=='X8')&(on.seconds==300)].set_index('model');a=v.loc['hgb','brier'];b=v.loc['logistic','brier'];unit='Brier';context='X8, 300초 전 EOD'
  elif lab=='E29':
   used='lower_ABC / lower_CQR';v=svc[svc.panel=='X8'].set_index('rule');a=v.loc['lower_ABC','accept_pct'];b=v.loc['lower_CQR','accept_pct'];unit='배정당 수락률(%)';context='X8, 기록된 부하에서 900초 지속'
  elif lab=='E30':
   used='P1 / xgb_residual__full';a=xs.loc['P1','mae'];b=xs.loc['xgb_residual__full','mae'];context='X8 주 비교'
  elif lab=='D08':
   used='D05';a=p0.cost.min();b=p0.cost.max();unit='작업당 비용, 최솟값 / 최댓값';context='H=6, 360 가상 자산, 17조건'
  else:
   used='D01adaptive' if n==1 else lab;v=pol6.loc[used];a=v.cost;b=100*v.complete;unit='비용 / 작업 완료율(%)';context='H=6, 600 가상 자산'
  reg.append([lab,cat,title,used,context,unit,a,b,ref])
 out['안내']=desc;out['38개 실험']=pd.DataFrame(reg,columns=['ID','계열','실험','결과에 쓴 팔','패널과 값 순서','지표와 단위','측정 A','측정 B','설계 대조군'])
 out['주 비교']=p;out['X8 셀별']=ptfile;out['X8 장비·이력']=dfcsv('X8_instrument_history.csv');out['패널 분모']=den;out['점예측']=scores[(scores.panel.isin(panels))&~scores.model.str.startswith('perm')].sort_values(['panel','mae']);out['구간']=ii.sort_values(['panel','score']);out['900초 판단']=svc;out['출발 EOD']=on;out['센서 스트레스']=st[st.panel.isin(test)&st.model.isin(['P1','e12','xgb_residual__full'])];out['이력 상한']=cond;out['상호작용']=both('interactions.csv');out['배차 정책']=pol;out['배차 스트레스']=pc[(pc.phase=='stress')&pc.arm.isin(['D02','D05','D07'])];out['연산']=dfcsv('model_costs.csv');out['트리 연산']=dfcsv('HGB_fit_cost.csv');out['보정 목표']=dfcsv('C4_calibration_decisions.csv')
 for name,df in out.items():
  assert df.size>0,(name,df.shape)
 serial={k:{'columns':list(v.columns),'rows':json.loads(v.to_json(orient='values',double_precision=12,force_ascii=False))} for k,v in out.items()}
 (DIR/'tables.json').write_text(json.dumps(serial,ensure_ascii=False,allow_nan=False));out['38개 실험'].to_csv(R/'experiment_registry.csv',index=False)
 print('registry rows',len(reg),'tabs',len(serial))
 return out
if __name__=='__main__':setup()
