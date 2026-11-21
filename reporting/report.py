from prepare_tables import *
from datetime import datetime
from zoneinfo import ZoneInfo
def fmt(v,n=2):return '산출 불가' if pd.isna(v) else f'{v:,.{n}f}'
def ie(v):return f'{int(v):,}'
def tab(headers,rows):
 def val(o):return str(o).replace('|',' / ').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(map(val,headers))+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(val,row))+' |' for row in rows]])
def doc():
 o=setup();txt=[]
 def add(*s):txt.extend(s)
 s=summary();p=both('pairs.csv');smap=s.set_index(['panel','model']).mae
 def mae(panel,m):return smap.get((panel,m),np.nan)
 def pair(panel,ref,can='P1'):return p[(p.panel==panel)&(p.candidate==can)&(p.reference==ref)].iloc[0]
 def cistr(lo,hi):return f'[{fmt(lo)}, {fmt(hi)}]'
 def perc(v):return fmt(100*v,1)+'%'
 def gate(x):return x.hi95<0
 refs=['xgb_residual__full','e12','e06','e07'];h=[pair('X8',k) for k in refs];has=[gate(z) for z in h]
 lab=['물리 잔차 XGBoost + 전량 이력','P1-Ah, 누적 전하 정렬','직전 관측 잔여시간','같은 부하 최근 5회 중앙값']
 lock=json.loads((H/'external_lock.json').read_text())
 data=both('denominators.csv');den=o['패널 분모'].set_index('panel');N=den.loc['X8'];pr=h[0]
 add('# EvidenceShift 실험 결과','2026년 11월 20일 | 실측 방전 실험 E01~E30 및 가상 자산 실험 D01~D08','## 주 결과')
 add(f"NASA에서 학습하고 동결한 P1의 외부 CALCE 정전류 8셀 잔여시간 MAE는 {fmt(pr.candidate_mae)}초였다. 사전에 지정한 물리 잔차 XGBoost의 MAE는 {fmt(pr.reference_mae)}초였다. P1−XGBoost의 셀 균등 차이는 {fmt(pr.delta_s)}초, 95% 구간은 {cistr(pr.lo95,pr.hi95)}초였다. 외부 8셀 중 {int(pr.wins)}셀에서 P1의 오차가 작았다.")
 stage=['주 비교 통과' if has[0] else '주 비교 우월성 미충족','정렬 기여 통과' if all(has[:2]) else ('정렬 기여 미충족' if has[0] else '탐색 비교'),'단순 이력 동시 우월' if all(has) else ('두 단순 이력 동시 우월성 미충족' if all(has[:2]) else '탐색 비교')]
 add(f"등록 순서에 따른 판정은 ‘{stage[0]}’, ‘{stage[1]}’, ‘{stage[2]}’였다. 첫 번째 대비의 상대 MAE 감소율은 {fmt(pr.reduction_pct)}%다. 감소율이 음수이면 기준 모델의 오차가 더 작다.")
 add(tab(['비교 기준','기준 MAE(초)','P1−기준(초)','상대 감소율','짝 95% 구간(초)','개선한 셀','정확 부호검정 p'],[[name,fmt(z.reference_mae),fmt(z.delta_s),fmt(z.reduction_pct)+'%',cistr(z.lo95,z.hi95),f'{int(z.wins)}/8',fmt(z.sign_p,4)] for name,z in zip(lab,h)]))
 add(f"같은 셀의 방전과 관측시점을 함께 묶었다. 4개 0.5C 셀과 4개 1C 셀 안에서 각각 복원추출한 10,000회 짝부트스트랩이다. 한 셀씩 제외한 주 비교 평균 차이는 {fmt(pr.loo_min)}~{fmt(pr.loo_max)}초였다. {ie(N.landmarks)}개 예측시점 중 3.2 V 종료를 관측한 {ie(N.observed)}개를 주 MAE에 썼고 {ie(N.censored)}개에 대해서는 우측 검열로 기록했다. 독립 표본은 8셀이다.")
 add('## 외부 셀별 결과')
 w=o['X8 셀별'].copy();w['delta']=w.P1-w.xgb_residual__full
 add(tab(['셀','부하','종료 관측행','P1(초)','XGBoost(초)','차이(초)','P1-Ah(초)','직전값(초)'],[[j.cell,j.load,ie(j.observed),fmt(j.P1),fmt(j.xgb_residual__full),fmt(j.delta),fmt(j.e12),fmt(j.e06)] for j in w.itertuples()]))
 los=w[w.delta>0].sort_values('delta',ascending=False);win=w[w.delta<0].sort_values('delta')
 if not los.empty and not win.empty:
  worst=los.iloc[0];best=win.iloc[0];add(f"셀 수와 평균 오차가 다른 방향으로 보이는 이유는 차이의 크기다. P1의 손해가 가장 큰 {worst.cell}에서는 XGBoost보다 {fmt(worst.delta)}초 컸고, 이득이 가장 큰 {best.cell}에서는 {fmt(-best.delta)}초 작았다. 각 셀은 주 평균에서 똑같이 1/8의 가중치를 갖는다.")
 for c,g in w.groupby('load'):
  add(f'{c} 4셀에서 P1은 {fmt(g.P1.mean())}초, XGBoost는 {fmt(g.xgb_residual__full.mean())}초, 직전값은 {fmt(g.e06.mean())}초였다.')
 inst=o['X8 장비·이력'];aw=inst[inst.history=='all'].set_index('instrument_load');long=inst[inst.history=='19+'].set_index('instrument_load')
 add('사후 진단에서 장비와 방전율로 나누면 손해가 두 CADEX 셀에 집중된다. 아래는 각 조건 안에서 셀을 등가중한 값이다.')
 add(tab(['장비·부하','셀','P1(초)','XGBoost(초)','중앙값(초)','이력 19회 이상 P1 / XGBoost(초)','온도 결측률'],[[k,int(v.cells),fmt(v.P1),fmt(v.xgb_residual__full),fmt(v.e07),fmt(long.loc[k,'P1'])+' / '+fmt(long.loc[k,'xgb_residual__full']),perc(v.source_missing_T)] for k,v in aw.iterrows()]))
 add('CADEX 두 셀은 CS2-8과 CS2-21이다. 0.5C Arbin 두 셀에서는 P1과 XGBoost 평균이 비슷했고 1C Arbin 네 셀에서는 P1이 모두 이겼다. 장비, 온도 기록 유무, 셀과 부하의 조합이 함께 달라 어느 한 요인이 성능 차이를 일으켰는지는 식별할 수 없다. 장비별 최적 모델을 이 8셀의 점수로 골라 다시 성능을 주장하지 않았다.')
 add('## 기준 모델과 패널')
 add('예측 대상은 첫 부하부터 300·900·1,500·2,100초 명목 시점까지 살아 있고 관측치가 충분한 방전의 3.2 V 도달 잔여시간이다. 현재 시점까지의 전압·전류·온도만 입력으로 쓰고 과거 방전의 라벨은 해당 기록이 끝난 뒤에만 이력에 들어간다. P1은 남은 전하와 평균 부하를 따로 추정하고 완료된 과거 방전의 잔차를 결합한다. 세 시드의 PHT-LSTM 상태는 그 이력을 정렬하는 데 쓰인다.')
 add('기존 고정 모델은 aug_last__gate다. 부하 조건에 따라 진행도 회귀와 회로 잔차 회귀를 선택한 뒤 직접 회귀와 혼합한다. 주 비교 XGBoost는 회로시간에 대한 잔차를 학습하고 같은 셀의 완료 이력을 사용한다. 단순 직전값과 중앙값에도 같은 종류의 과거 정보를 허용했다.')
 add(tab(['패널','종료 관측 / 시점 수','P1','P1-Ah','XGBoost+이력','직전값','중앙값','고정 모델','ProgPy'],[[pan,ie(den.loc[pan,'observed'])+' / '+ie(den.loc[pan,'landmarks']),*[fmt(mae(pan,k)) for k in ['P1','e12','xgb_residual__full','e06','e07','es','phys_past_qv']]] for pan in panels if pan in den.index]))
 if 'XD' in den.index:
  xd=s[(s.panel=='XD')&(s.model=='P1')];dc=int(xd.iloc[0].cells) if len(xd) else 0
  add(f"동적 시험 파일 {int(den.loc['XD','units'])}개 중 종료가 관측된 예측을 점수화할 수 있었던 파일은 {dc}개였다. 부분 방전과 동적 파일의 검열 비중을 함께 보려면 ‘패널 분모’를 참조할 수 있다.")
 add('모든 오차의 단위는 초다. N30은 과거 연구에서 분석한 NASA 노화 30셀, NR4는 실온 무작위부하 4셀, NH8은 고온 무작위부하 8셀이다. X2는 변동 전류 2셀, X1은 방전 종지 조건이 달라지는 1셀, P4는 부분 방전 4셀이다. XD는 동적 시험 파일 단위 기술통계다. 동일 셀인지 확인되지 않은 파일에서 셀 단위 신뢰구간을 산출하지 않았다. 사건이 없는 단위의 MAE는 산출 불가로 처리했다.')
 add('NASA 노화 셀에서는 이력 XGBoost 대비 P1이 개선됐지만 직전값의 오차가 더 작았다. 실온·고온 무작위부하에서는 P1이 직전값보다 양호했다. 노화·운전 패턴에 따라 적합한 기준이 달라진다. NASA 결과는 기존 설계에 이용한 자료의 재분석이며 CALCE 결과와 다른 증거다.')
 add('## 성분별 이득')
 methods=[('e01','HGB 직접 100트리'),('e02','HGB 직접 200트리'),('e03','잔여전하만 학습'),('e04','평균전류만 학습'),('e05','두 출력, 이력 없음'),('e08','같은 이웃에서 두 성분'),('e09','성분별 독립 이웃'),('e10','부하 조건부 이웃'),('e11','시간으로 정렬'),('e12','Ah로 정렬'),('e13','기존 PHT로 정렬'),('state14','두 시간척도 상태'),('aux','종료량 보조학습만'),('moment','평균 예측수정 제약만'),('P1','종료량·수정 제약 결합'),('free','자유로운 학습 상태'),('P1_RC','Ah와 1차 RC 물리 좌표'),('dense_hgb','파형 요약 HGB'),('lstm','기존 희소 LSTM'),('dense_direct','고밀도 직접 LSTM'),('tcn_direct','고밀도 직접 TCN'),('rf_physics__full','물리 특징 RF+이력')]
 add(tab(['조작','외부 X8 MAE','노화 N30 MAE','실온 NR4 MAE','고온 NH8 MAE'],[[name,*[fmt(mae(pan,m)) for pan in test]] for m,name in methods]))
 for can,ref,name in [('e05','e02','같은 수의 트리에서 두 물리 출력을 학습한 효과'),('e10','e09','독립 이웃에 부하 조건을 추가한 효과'),('P1','state14','두 상태에 종료량·수정 손실을 함께 추가한 효과'),('shuffled_L_direct','dense_direct','LSTM의 관측 구간 안 순서를 섞은 효과'),('shuffled_tcn_direct','tcn_direct','TCN의 관측 구간 안 순서를 섞은 효과')]:
  rr=pair('X8',ref,can);add(f"{name}는 X8에서 {fmt(rr.delta_s)}초였다. 짝 95% 구간은 {cistr(rr.lo95,rr.hi95)}초다. 음수는 첫 번째 방법의 오차 감소를 뜻한다.")
 c30=pair('N30','xgb_residual__full');add(f"노화 30셀에서 P1−XGBoost의 셀 단위 95% 구간은 {cistr(c30.lo95,c30.hi95)}초, 원 시험군 8개를 다시 뽑은 구간은 {cistr(c30.cohort_lo,c30.cohort_hi)}초였다.")
 for k,display in [('e12','누적 Ah'),('free','동일 입력의 자유 상태'),('P1_RC','Ah·RC 물리 좌표')]:
  z=pair('X8',k);add(f'{display} 대조와 비교한 P1의 X8 평균 차이는 {fmt(z.delta_s)}초, 95% 구간 {cistr(z.lo95,z.hi95)}초였다.')
 ah=pair('X8','e12');add(f"동일 이력에서 학습한 두 상태를 누적 전하 한 축으로 바꾼 P1-Ah가 외부 {int(ah.cells-ah.wins)}개 셀에서 P1보다 같거나 정확했다. 주 비교가 실패했으므로 이 차이는 모델 선택을 위한 탐색 근거다.")
 component=both('components.csv');gx=component[component.panel=='X8']
 if not gx.empty:
  rc=gx.iloc[0];add(f"X8 정전류에서 기본 두 출력의 셀 균등 절대오차는 전하 {fmt(rc.Q_mae_Ah,4)} Ah, 평균 부하 {fmt(rc.I_mae_A,4)} A였다. 같은 행에서 로그 시간 오차는 로그 전하 오차에서 로그 부하 오차를 뺀 값과 최대 {rc.max_log_identity:.2e} 차이로 일치했다. 이 항등식은 모델이 두 성분을 얼마나 정확하게 추정했는지와 별개의 수치 검증이다.")
 add('같은 이웃을 이용하면 전하 잔차와 부하 잔차가 만드는 시간비는 직접 시간비와 대수적으로 같다. 기계 정밀도 검사를 통과한 이 결과는 두 성분으로 표기한 것만으로 생기는 효과를 배제한다. 두 출력, 이웃 분리, 조건부 짝짓기, 상태 거리 효과는 표에서 앞 단계와 차례로 비교할 수 있다. PHT의 상태를 실제 SOC나 분극의 참값으로 채점할 독립 측정은 없다.')
 cond=o['이력 상한'];co=cond[(cond.panel=='X8')&(cond.scope=='at_least_19')].set_index('method');add('원래 이력이 19회 이상인 외부 관측행에 같은 상한을 강제한 비교다.')
 add(tab(['허용 이력','0회','1회','4회','19회','최대 64회','라벨 1회 지연','라벨 3회 지연'],[['X8 MAE(초)',*[fmt(co.loc[m,'mae']) if m in co.index else '산출 불가' for m in ['cap0','cap1','cap4','cap19','P1','delay1','delay3']]]]))
 add('기증 방전이 4개에 못 미치면 사전에 정한 두 출력 HGB로 돌아간다. 그래서 이력 0회와 1회는 같은 예측이 된다. 동일 프로토콜의 과거 후보에서 부하와 전하의 연결을 순환 치환한 20개 음성대조, 구성별·시드별 점수와 상호작용은 첨부 표와 재현 묶음에 저장했다.')
 add('## 구간 예측과 기록된 부하에서의 판단')
 i=o['구간'];x=i[i.panel=='X8'].set_index('arm')
 arms=['e21','e22self','cqr_sym_rich','cqr_asym_rich','e24','e25_shared','e25_shared_offsets','e25_separate','e25_matchedwidth_separate']
 add(tab(['같은 P1에서의 규칙','관측 포함률','하한 미달','상한 초과','전체 평균 폭(초)','관측 구간점수(초)'],[[k,perc(x.loc[k,'coverage']),perc(x.loc[k,'lower_miss']),perc(x.loc[k,'upper_miss']),fmt(x.loc[k,'width']),fmt(x.loc[k,'score'])] for k in arms]))
 zz=x.loc['e25_separate'];q=x.loc['cqr_asym_rich'];ideal=lambda v:v.coverage>=.9 and v.lower_miss<=.05 and v.upper_miss<=.05
 def status(v):return '충족' if ideal(v) else '미충족'
 cc=o['보정 목표'];c=cc[(cc.center=='P1')&(cc.arm=='e25_matchedwidth_separate')].iloc[0]
 add(f"CALCE에서 ABC는 양쪽 꼬리 5% 기준을 {status(zz)}했고 비대칭 CQR은 {status(q)}했다. 두 방법의 평균 폭 차이(ABC−CQR)는 {fmt(zz.width-q.width)}초, 구간점수 차이는 {fmt(zz.score-q.score)}초다. 점수가 낮을수록 폭과 미포함 오차를 함께 고려한 결과가 좋다. NASA C4의 공통 폭 대조에서 가장 가까운 ABC 설정의 실제 폭 차이는 {fmt(100*c.width_gap_frac)}%였다. 2% 허용 범위 {'안' if c.within2pct else '밖'}이었다.")
 good=ideal(zz) and ideal(q);ez=x.loc['e24']
 if not good:add('공통 꼬리 목표를 양쪽 방식이 동시에 달성하지 못해 더 좁다는 사실만으로 ABC의 우월성을 채택할 수 없다.')
 else:add('양쪽 방식이 공통 꼬리 목표를 충족했다. 폭·구간점수의 짝차이와 불확실성은 interval_pairs.csv에 실었다.')
 cal=o['보정 목표'];dcal=cal[(cal.center=='P1')&(cal.arm=='e25_separate')].iloc[0]
 add(f"NASA 보정 셀에서 선택된 ABC의 하한·상한 미포함률은 {perc(dcal.lower_miss)}와 {perc(dcal.upper_miss)}였다. 외부 X8에서 완전 확장(E24)과 비교해 제한 수축(E25)이 바꾼 폭은 {fmt(zz.width-ez.width)}초, 포함률은 {fmt(100*(zz.coverage-ez.coverage))}%p였다.")
 add(f"주 ABC의 전체 행 포함률 식별 범위는 {perc(zz.coverage_lo)}~{perc(zz.coverage_hi)}였다. 검열행은 실제 이후 종료가 구간 안에 들었는지에 따라 가능한 양끝을 계산했다. C4의 보정 셀은 네 개이며, 외부 분포에서 90% 포함을 보장하지 않는다.")
 v=o['900초 판단'];xx=v[v.panel=='X8'];add(tab(['판단 규칙','배정 수','수락 수','수락률','수락 중 실패 하한~상한'],[[j.rule,ie(j.assigned),ie(j.accepted),fmt(j.accept_pct,1)+'%',('산출 불가' if not j.accepted else fmt(j.risk_lo_pct,1)+'~'+fmt(j.risk_hi_pct,1)+'%')] for j in xx.itertuples()]))
 on=o['출발 EOD'];oz=on[(on.panel.isin(['X8','N30']))&(on.seconds==300)&on.model.isin(['prior','logistic','hgb','voltage_rule'])];add(tab(['300초 이전 종료','모델','출발 수','확정 결과','조기 종료','Brier','셀 평균 PR-AUC'],[[r.panel,r.model,ie(r.assigned),ie(r.known),ie(r.early),fmt(r.brier,4),fmt(r.pr_auc,4)] for r in oz.itertuples()]))
 add(f"NASA 노화 30셀의 {ie(den.loc['N30','starts'])}번의 출발 중 일반 관측행이 없던 방전은 {ie(den.loc['N30','no_landmark'])}개였다. 일반 시점 이전에 빠진 수와 300초 이전 EOD가 확인된 수는 서로 다르다.")
 add('archive_same_risk와 archive_same_completion은 보관된 EvidenceShift의 경로별 점예측과 기준 구간 하한을 원 가중치와 임계값으로 조합한 서비스 규칙이다.')
 add('출발 예측에는 첫 일반 예측시각 전에 끝난 방전도 들어간다. PR-AUC는 양성과 음성이 함께 있는 셀에서만 계산했다. 15분 판단 결과는 기록된 부하에서 계산했으며 배차 행동을 바꿨을 때의 실제 효과는 관측할 수 없다.')
 add('## 센서 열화 및 측정 선택')
 st=o['센서 스트레스'];w=st[(st.panel=='X8')&(st.model=='P1')].set_index('condition');clean=w.loc['grid_clean','mae']
 add(tab(['X8의 10초 격자 입력','P1 MAE(초)','같은 격자 대비 Δ(초)','ABC 포함률','CQR 포함률'],[[k,fmt(v.mae),fmt(v.mae-clean),perc(v.ABCcoverage),perc(v.CQRcoverage)] for k,v in w.iterrows()]))
 add('스트레스에서는 같은 원본의 완료 라벨을 유지하고 센서 접두부만 바꿨다. 격자에서 다시 계산한 정상 입력은 원 측정 간격에서 만든 주점수와 달라질 수 있다. 고립 이상치와 지속 편향은 파형과 필터가 달라 따로 비교한다.')
 pol=o['배차 정책'];ph=pol[pol.h==6];bp=dfcsv('policy_paired.csv');pc=bp[(bp.phase=='test')&(bp.h==6)&(bp.candidate=='D05')&(bp.reference=='D02')].set_index('metric');j=pc.loc['cost'];a=pc.loc['complete']
 add(tab(['H=6 가상 정책','작업당 비용','완료율','총 3,600작업의 EOD','자산당 측정 수'],[[m.arm,fmt(m.cost,3),perc(m.complete),ie(round(m.eod*3600)),fmt(m.reads,3)] for m in ph.itertuples()]))
 add(f"주 비교에서 자산 600개를 동일 난수로 짝지었다. D05−D02 비용 차이는 {fmt(j.delta,3)}, 95% 구간 [{fmt(j.lo,3)}, {fmt(j.hi,3)}]였다. 완료율 차이는 {fmt(100*a.delta,2)}%p였고 EOD는 {int(j.candidate_eod_jobs)}건과 {int(j.reference_eod_jobs)}건이었다. 같은 예산에서 정보가치로 신호 종류를 고르는 D05는 전하만 읽는 D02보다 비용이 높았다. 작업당 EOD 위험차의 보수적 상한은 +{fmt(100*j.conservative_delta_upper,2)}%p여서 사전 위험 비열등 허용치 +0.5%p도 충족하지 못했다.")
 dp=dfcsv('finite_tree_and_continuous.csv');add(tab(['작업 지평','유한 트리의 근시 선택 평균 후회비용','연속 환경 DP 비용','연속 환경 D07 비용','DP EOD','D07 EOD'],[[int(r.h),fmt(r.finite_myopic_regret,3),fmt(r.continuous_cost_DP,3),fmt(r.continuous_cost_D07,3),perc(r.continuous_eod_DP),perc(r.continuous_eod_D07)] for r in dp.itertuples()]))
 qs=dfcsv('policy_summary.csv');sw=qs[qs.phase=='stress'].pivot(index='condition',columns='arm',values='cost');dc=sw.D05-sw.D02
 add(f"D08의 17조건 중 D05의 평균비용이 D02보다 낮은 조건은 {int((dc<0).sum())}개였다. 조건별 D05−D02의 범위는 {fmt(dc.min(),3)}~{fmt(dc.max(),3)}였으며, 동일 자산을 조건마다 재사용했다.")
 add('D08은 독립 가상 자산 360개에서 측정 지연·대기전류, 요금, 잡음, 응답 누락, 다음 부하 신호의 정보량을 17조건으로 바꿨다. D07의 1단계 유한 열거는 6,000개 선택에서 독립 구현과 일치했다. 세 구간으로 이산화한 작은 트리에서의 최적값과 연속 환경에서의 결과는 별개다. 이 수치는 실제 배터리 배차 이력이 아니다.')
 add('## 재현성, 해석 범위와 다음 검증')
 for tag in ['nasa','external']:
  a=json.loads((R/(tag+'_audit.json')).read_text());add(f"{tag.upper()}에서 {ie(a['point_prediction_rows'])}개 행, {ie(a['source_id_checks'])}개 기증 ID 참조를 검사했다. 현재 또는 이후 미완료 방전이 선택된 사례는 0건이었다. 과거 예측에 대한 미래 라벨 변조의 최대 변화는 {fmt(a['prefix_borrow_delta'],7)}초였다. 두 성분의 같은 이웃 시간비 항등식 최대 상대오차는 {a['same_donor_max_relative_error']:.2e}였다.")
 tm=datetime.fromisoformat(lock['signed_at_utc']).astimezone(ZoneInfo('America/New_York'));add(f"외부 모델·설정 잠금 시각은 뉴욕 현지 {tm:%Y-%m-%d %H:%M:%S}다. 27개 CALCE 원본 ZIP의 URL과 SHA-256을 저장했다. NASA 학습 6셀·개발 2셀·구간 보정 4셀·서비스 선택 2셀은 분리했다. P1은 시드 17·42·97 각각 12/36 epoch를 비교하고 V2 평균 MAE 264.52초와 264.86초 중 12 epoch를 고른 뒤 잠갔다. 신경망 17구성에 3시드씩 학습한 51개 모델과 PHT용 6폴드·3시드 18개 모델을 사용했다. 12·36 epoch 체크포인트를 별개 모델 수로 세지 않았다. 외부 정전류·보조 패널에 대한 재학습은 0회다.")
 add('보관 XGBoost의 입력과 가중치로 40,769행을 재생했을 때 원 예측과 최대 차이는 0초였다. 기존 배차 결과 5,040행의 최대 수치 차이는 5.0×10⁻¹¹이었고, 기존 Exact31의 24,000개 행동이 모두 원본과 일치했다. 기간이 다른 프로젝트의 성과 수치는 이 비교에 합산하지 않았다.')
 add('외부 실행 첫 시도는 0°C DST 파일 두 개에 적격 관측시점이 없어 빈 표의 숫자 열을 object로 읽는 과정에서 중단됐다. 외부 예측을 기록하기 전에 빈 표의 자료형을 수정하고 동일한 모델·설정 해시로 다시 실행했다. 대상 셀·방전·관측행·라벨의 변경은 0개다. 전후 입력 해시는 schema_repair.json에 보존했다.')
 add('파형 음성대조의 초기 구현은 나중 시점의 값을 앞선 시점과 함께 섞을 수 있어 폐기했다. 보고한 LSTM·TCN 음성대조는 각 관측시점 사이의 구간을 넘지 않게 센서 묶음을 섞어 다시 학습했다. 운영 시간은 공용 CPU에서 측정했다. 짧은 지연 차이는 실제 배포 환경의 지연으로 해석하기 어렵다.')
 add('이 실험은 PHT 상태 정렬, 종료량·평균 예측수정 보조학습, 증거 구간의 양측 확장·수축이 각각 얼마만큼 기존 기준에 더하는지 검증한다. 독창성에 관한 결론은 이 구성과 대조 실험의 결합에 한정한다. 고정된 3.2 V 기준, 개발 셀 2개, 전류 등급과 장비가 일부 함께 바뀌는 외부 8셀로 배터리 전체에 일반화하기 어렵다.')
 if pr.delta_s>=0:
  add('다음 검증에서는 P1과 이력 XGBoost·직전값의 차이를 부하 변화 직후와 안정 구간에서 분해하고, 개발 데이터만으로 언제 단순 이력을 쓸지 결정하는 규칙을 잠근 뒤 새로운 셀에서 평가하는 편이 타당하다.')
 else:add('다음 검증에서는 확보한 외부 MAE 차이가 다른 전류 프로필과 독립 셀 집단에서도 유지되는지 검증할 수 있다. 구성 효과가 작은 비교는 가장 단순한 물리 정렬과 동일 이력에서 직접 대조할 필요가 있다.')
 add('ABC의 적용 조건은 독립 보정 셀에서 양쪽 꼬리 목표를 달성하는지로 정할 수 있다. 측정 정책은 남은 작업과 희귀 EOD 비용을 반영한 장기 가치를 개선한 뒤, D02와 같은 슬롯·예산으로 다른 난수와 다른 시뮬레이터에서 재검증할 수 있다. 이 제안들의 개선량은 아직 측정하지 않았다.')
 add('## 자료','[NASA 배터리 노화 데이터](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [NASA 무작위 부하 원자료 및 메타데이터](https://zenodo.org/records/15277374) · [메릴랜드대 CALCE 배터리 데이터와 시험 조건](https://calce.umd.edu/battery-data).','[사전 실험 설계](https://chatgpt.com/library?file_id=libfile_fde3_f-3d8a16e2f2b48191a254cab95959a79c_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal) · [기존 기준 재현 묶음](https://chatgpt.com/library?file_id=libfile_fde3_f-6a8c23e94b4c819194e83d996a9ca5f6_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal).')
 f=ROOT/'outputs/es38_results_20261120/EvidenceShift_38_Experiment_Results_KO.md';f.parent.mkdir(parents=True,exist_ok=True);f.write_text('\n\n'.join(txt)+'\n')
if __name__=='__main__':doc()
