from shared import *
def main():
    metrics=read_table(RESULT/'metrics.csv')
    pairs=read_table(RESULT/'paired_comparisons.csv.gz').set_index(['split','model','reference'])
    all_scores=metrics[metrics.scope=='all'].pivot(index='model',columns='split',values='mae')
    panels=['aging30','room_rw4','hot_rw8']
    def cells_table(names):
        lines=['| 예측 방법 | 노화 30셀 | 실온 무작위 부하 4셀 | 고온 무작위 부하 8셀 |','|---|---:|---:|---:|']
        for row,name in names:lines.append('| '+row+' | '+' | '.join(f'{all_scores.loc[name,p]:,.2f}' for p in panels)+' |')
        return '\n'.join(lines)
    def pair_table(keys):
        lines=['| 비교 대상 | 오차 차이(초) | 상대 감소율 | 셀 기준 95% 구간(초) | 시험군 기준 95% 구간(초) | EvidenceShift 우세 셀 |','|---|---:|---:|---:|---:|---:|']
        for row,m,q in keys:
            z=pairs.loc['aging30',m,q]
            lines.append(f'| {row} | {z.delta_s:+,.2f} | {z.mae_reduction_percent:+.2f}% | {z.cell_ci_low:+,.2f} ~ {z.cell_ci_high:+,.2f} | {z.source_ci_low:+,.2f} ~ {z.source_ci_high:+,.2f} | {int(z.wins)}/30 |')
        return '\n'.join(lines)
    fixed=cells_table([('EvidenceShift 고정 혼합','es'),('XGBoost','xgb'),('Random Forest','rf'),('일반 LSTM, 3개 시드 평균','lstm'),('NASA BatteryElectroChemEOD','electrochem'),('전하량 적산(Coulomb counting)','coulomb')])
    mainpairs=pair_table([('XGBoost','es','xgb'),('Random Forest','es','rf'),('일반 LSTM','es','lstm'),('NASA 전기화학 모델','es','electrochem'),('전하량 적산','es','coulomb')])
    change=cells_table([('직전 방전값','last'),('최근 5회 중앙값','median5'),('동일 시험 유형의 직전값','protocol_last'),('동일 시험 유형의 최근 5회 중앙값','protocol_median5'),('EvidenceShift, 축소 보정','es__shrink'),('EvidenceShift, 전량 보정','es__full'),('XGBoost, 전량 보정','xgb__full'),('Random Forest, 전량 보정','rf__full'),('일반 LSTM, 전량 보정','lstm__full'),('NASA 전기화학 모델, 전량 보정','electrochem__full'),('전하량 적산, 전량 보정','coulomb__full')])
    adapted_pairs=pair_table([('직전 방전값','es__full','last'),('전하량 적산 + 동일 보정','es__full','coulomb__full'),('XGBoost + 동일 보정','es__full','xgb__full'),('Random Forest + 동일 보정','es__full','rf__full'),('일반 LSTM + 동일 보정','es__full','lstm__full'),('NASA 전기화학 모델 + 동일 보정','es__full','electrochem__full')])
    feature=cells_table([('XGBoost, 센서·기본 특징 14개','xgb'),('XGBoost, 물리 특징 추가','xgb_physics'),('XGBoost, 물리·진행도 특징 추가','xgb_pht'),('XGBoost, 물리·진행도 + 회로 잔차 학습','xgb_residual'),('Random Forest, 센서·기본 특징 14개','rf'),('Random Forest, 물리 특징 추가','rf_physics'),('Random Forest, 물리·진행도 특징 추가','rf_pht'),('Random Forest, 물리·진행도 + 회로 잔차 학습','rf_residual')])
    checkpoint=cells_table([('XGBoost 기본 설정','xgb_default'),('Random Forest 기본 설정','rf_default'),('LSTM 시드 17','lstm_seed17'),('LSTM 시드 42','lstm_seed42'),('LSTM 시드 97','lstm_seed97'),('전기화학, 명목용량·전하 SOC','phys_q'),('전기화학, 명목용량·전하와 전압 SOC','phys_qv'),('전기화학, 과거용량·전하와 전압 SOC','phys_past_qv')])
    service=read_table(RESULT/'service_900.csv');service=service[service.split=='aging30'].set_index('model')
    svc=['| 방법 | 승인 | 승인 후 15분 전 종료 | 승인 후 15분 지속 |','|---|---:|---:|---:|']
    for row,tag in [('EvidenceShift 고정','es'),('XGBoost 고정','xgb'),('전하량 적산','coulomb'),('EvidenceShift 축소 보정','es__shrink'),('EvidenceShift 전량 보정','es__full'),('직전값','last')]:
        v=service.loc[tag];svc.append(f'| {row} | {v.accept*100:.2f}% | {v.fail_low*100:.2f} ~ {v.fail_high*100:.2f}% | {v.complete_low*100:.2f} ~ {v.complete_high*100:.2f}% |')
    svc='\n'.join(svc)
    report=f"""# EvidenceShift와 표준 배터리 예측 방법의 실측 비교

2026년 11월 20일 | NASA 배터리 방전 중 3.2 V까지 남은 시간

## 어떤 기준선을 이겼는가

노화 30셀에서 고정 EvidenceShift의 셀별 평균 절대오차(MAE)는 270.01초였다. 같은 원시 관측에서 학습한 XGBoost보다 200.81초(42.65%), Random Forest보다 235.94초(46.63%) 작았다. XGBoost에 EvidenceShift의 물리·방전 진행도 특징을 주고 회로 모델의 잔차까지 학습시키면 차이는 90.13초(25.03%)로 줄었다. 전하량 적산과의 차이는 12.11초(4.29%)였고 30셀 중 19셀에서는 전하량 적산이 앞섰다.

과거 종료 시각이 제때 돌아오는 노화 30셀에서는 직전 방전값 재사용이 139.67초로 평균 MAE가 가장 낮았다. EvidenceShift는 기존 축소 보정으로 184.07초, 과거 잔차를 전량 반영하면 150.42초였다. 직전값과 전량 보정 간 차이의 셀 기준 95% 구간은 −13.55~+43.27초였다(EvidenceShift에서 직전값을 뺀 값). 평균 순위와 셀 간 불확실성을 함께 고려해야 한다.

실온 무작위 부하 4셀에서는 고정 XGBoost가 424.32초로 EvidenceShift 440.68초를 네 셀 모두에서 앞섰다. 고온 무작위 부하 8셀에서는 고정 EvidenceShift가 429.94초로 XGBoost 507.80초보다 여덟 셀 모두에서 앞섰다. 고온에서 과거 잔차를 전량 반영하고 물리 특징을 공유하면 Random Forest가 309.64초, EvidenceShift가 315.17초였다. 온도와 부하 조건이 함께 달라져 이 순위 차이를 온도 하나의 효과로 분해할 수는 없다.

## 1. 평가 대상과 분모

목표는 방전 중 마지막으로 관측한 표본에서 부하 전류가 0.15 A를 넘고 전압이 처음 3.2 V에 도달할 때까지의 초 수다. 명목 시점은 방전 시작 후 5·15·25·35분이다. 해당 명목 시점 이전의 마지막 측정값을 사용했다. 평가는 각 방전 안에서 남은 시간에 한정했다. [NASA 노화 데이터](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [NASA 무작위 부하 데이터](https://zenodo.org/records/15277374)

| 용도 | 셀 수 | 시점을 제공한 방전 수 | 예측 시점 | 3.2 V 관측 | 우측 검열 |
|---|---:|---:|---:|---:|---:|
| 학습 | 6 | 3,483 | 9,699 | 9,638 | 61 |
| 모델 설정 선택 | 2 | 1,522 | 3,356 | 3,278 | 78 |
| 주 평가, 노화 | 30 | 1,653 | 4,941 | 4,907 | 34 |
| 실온 무작위 부하 | 4 | 4,529 | 11,870 | 11,869 | 1 |
| 고온 무작위 부하 | 8 | 4,489 | 10,903 | 10,901 | 2 |

학습 셀은 B0005, B0006, RW3, RW4, RW13, RW17이고 설정 선택은 RW14와 RW18에서 했다. 전체 평가 42셀과 중복이 없다. 실온 평가는 RW1·2·7·8, 고온 평가는 RW21~28이다. 각 무작위 부하 데이터에는 주기적으로 시행한 기준 방전도 포함된다. 노화 30셀의 적격 방전은 총 2,131회였다. 478회는 첫 평가 시점 전에 끝나거나 기록이 종료됐고, 그중 474회에서 3.2 V 도달을 관측했다. 여기 제시한 오차는 예측 가능한 시점까지 지속한 방전에 적용된다.

각 셀에서 관측된 종료 시점의 절대오차를 평균한 뒤 셀들을 동일하게 평균했다. 42셀에 걸친 27,714개 예측 중 27,677개가 이 지표에 들어갔다. 과거 EvidenceShift 연구에서 세 평가 패널의 결과를 이미 열람했다. 이번 비교에서는 일반 모델을 학습·선택할 때 해당 패널을 제외했다. 결과의 성격은 동일 자료 후향 재평가다.

## 2. 고정 모델의 정체와 성능

EvidenceShift의 고정 예측기는 프로젝트의 `aug_last__gate` 구성이다. 장치·부하 정보로 회로 기반 잔차 회귀와 LSTM 진행도 기반 회귀 중 하나를 고르고, 부하별 가중치로 직접 회귀와 결합한다. 트리 회귀기는 scikit-learn의 중앙값 손실 HistGradientBoostingRegressor다. 계수와 분기 규칙은 평가 중 고정했다. 센서 특징에는 해당 시점까지 적격 방전에서 얻은 직전 측정용량이 들어간다. 이전 방전의 관측 잔여시간으로 예측 오차를 갱신하는 연산은 3절에서 추가한다.

다음 표의 수치는 셀 동일 가중 MAE(초)이며 작을수록 좋다. XGBoost, Random Forest, LSTM, 전기화학 모델은 개발 2셀에서 선택한 설정을 사용했다.

{fixed}

노화 30셀의 쌍대 차이는 같은 셀에서 EvidenceShift MAE에서 비교 대상 MAE를 뺀 값이다. 표의 상대 감소율은 비교 대상 MAE를 분모로 계산했다. 셀 30개 전체 또는 원천 시험군 8개 전체를 단위로 10,000회 재표집한 백분위 구간이다. 다중 비교에 대해 보정하지 않았다.

{mainpairs}

프로젝트 내부의 과거 분기 모델은 같은 30셀에서 341.94초였다. 새 학습자료를 사용한 고정 분기만으로도 267.27초였다. 270.01초인 혼합 모델과 26셀에서 예측 오차가 같았다. 외부 모델과의 차이에는 학습자료, 입력 표현, 물리식, 잔차·진행도 학습이 함께 작용한다. 이번 결과로 마지막 혼합 단계의 고유 이득을 주장하기는 어렵다.

## 3. 과거 방전 결과를 각 방법에 동일하게 허용한 비교

직전값은 같은 셀·같은 명목 시점에서 마지막으로 실제 관측한 잔여시간을 재사용한다. 아직 관측 이력이 없으면 전하량 적산으로 시작한다. 최근 5회 중앙값도 같은 방식으로 시작한다. 각 예측기의 잔차 보정에는 같은 셀·시점에서 최근 최대 64개 선행 방전을 사용한다. 현재와 1 A 이내인 선행 기록이 8개 이상이면 그 기록으로 제한한다. 관측 정답이 4개 이상일 때 과거의 ‘실측 − 당시 원예측’ 중앙값을 현재 원예측에 더했다. 축소 보정은 그 값에 n/(n+8)을 곱한다. 전량 보정은 가중치 1을 쓴다. 한 방전의 예측을 모두 끝낸 뒤에만 해당 방전의 정답을 이력에 반영했다.

{change}

{adapted_pairs}

노화 데이터의 정전류 26셀에서는 전하량 적산 131.99초, 고정 EvidenceShift 153.24초였다. 펄스 4셀에서는 고정 EvidenceShift 1,029.01초, 전량 보정 261.30초, 직전값 92.82초였다. 같은 셀에서 시험 유형이 일정한 노화 데이터와, 같은 셀에서 기준 방전과 무작위 방전이 교대하는 데이터는 직전값의 의미가 다르다. 실온 무작위 부하 데이터의 기준 방전만 보면 무조건 직전값 1,703.90초가 같은 시험 유형의 직전값을 쓰자 118.69초로 줄었다. 고온 기준 방전에서는 3,484.73초에서 192.18초로 줄었다. 시험 유형은 예측 당시 알 수 있다는 가정이다.

노화 데이터에서 같은 시점의 관측 이력이 전혀 없는 99개 예측에서는 전기화학 모델 347.91초, Random Forest 629.50초, EvidenceShift 1,328.36초였다. 이력이 19개 이상인 3,200개 시점(28셀)에서는 전하량 적산 전량 보정 45.83초, EvidenceShift 전량 보정 53.93초, 직전값 67.37초였다. 이력이 쌓인 조건과 전체 모집단의 조성이 달라 해당 차이 전부를 이력 개수의 효과로 볼 수는 없다.

## 4. 같은 물리 정보와 진행도를 제공한 추가 비교

주 비교 결과를 본 뒤 ‘EvidenceShift만 물리 특징을 제공받은 차이가 얼마나 큰가’를 검사했다. 기본 성능 실험과 구분한 탐색 분석이다. XGBoost와 Random Forest의 하이퍼파라미터는 2절의 개발 선택을 유지했다. 14개 기본 특징에 NASA 회로 예측과 감마 부하 분포 기반 잔여시간 세 개를 더했다. 다음 단계에서 EvidenceShift의 PHT 방전 진행도 하나를 추가했다. 평가 시에는 기존 인코더를 그대로 사용했고, 학습에 넣는 진행도는 해당 셀을 제외하고 만든 값이었다. 마지막 행의 잔차 학습은 회로 예측과 실측의 차이를 목표로 학습한 뒤 회로 예측에 되더했다.

{feature}

노화 조건에서 XGBoost는 같은 19개 입력으로 직접 초를 학습하면 477.80초, 회로 잔차를 학습하면 360.14초였다. Random Forest는 18개 물리 포함 입력에서 365.49초였지만 19개 입력으로 잔차를 학습하면 633.97초로 커졌다. 상대 성능은 예측기에 따라 달라졌다. EvidenceShift가 XGBoost 잔차 모델을 앞선 차이 90.13초의 95% 구간은 셀 기준 29.48~142.72초, 시험군 기준 41.52~148.65초였다. 양쪽 모두에 같은 전량 보정을 적용하면 150.42초 대 166.02초로 차이가 15.61초(9.40%)까지 줄었다. 시험군 기준 구간은 5.69~27.28초였다.

고온에서는 물리 특징을 쓴 Random Forest에 전량 보정을 적용한 309.64초가 EvidenceShift 전량 보정 315.17초를 5.53초 앞섰다. 셀 기준 95% 구간은 2.18~9.35초였다. 실온 4셀에서는 기본 특징만 쓴 축소 보정 Random Forest 417.09초와 EvidenceShift 418.67초의 차이 1.59초에 대한 셀 기준 구간이 −1.11~+4.28초였다. 평가 결과를 보고 데이터별로 최저 방법을 고른 점수는 배치 가능한 단일 예측기의 성능으로 집계하지 않았다.

## 5. 오차와 15분 지속 판단

노화 30셀에서 직전값은 MAE가 가장 낮았지만 셀별 RMSE 평균은 364.58초였다. 전량 보정 EvidenceShift는 MAE 150.42초, RMSE 325.13초였다. 기본 XGBoost에 전량 보정을 적용한 RMSE는 314.87초였다. 또 셀의 크기에 비례해 모든 시점을 한데 평균하면 고정 전하량 적산 163.19초, 고정 EvidenceShift 169.28초로 셀 균등 MAE와 순위가 달라진다.

예측 잔여시간이 900초 이상일 때 15분 운행을 승인한다고 가정했다. 아래 백분율의 분모는 각 셀의 모든 평가 시점이다. 15분 전에 기록이 끊겨 결과를 알 수 없는 13개 시점을 가능한 양쪽에 배치한 식별 범위이며 양쪽 끝은 통계적 신뢰한계와 별개다. 판단 결과는 당시 기록된 부하에서 계산한 것이다.

{svc}

직전값은 기존 축소 보정 EvidenceShift와 비교해 승인 뒤 조기종료 비율을 1.00%p 줄이고 승인 뒤 지속 비율을 0.14%p 높였다. 전량 보정 EvidenceShift 역시 조기종료는 약 1.00%p 줄였지만 승인 뒤 지속도 0.59%p 줄었다. MAE 개선에서 곧바로 운행 정책의 우열을 결론내릴 수 없는 사례다.

## 6. 모델 설정과 검산

| 방법 | 실행 설정 |
|---|---|
| XGBoost | CPU 3.0.5, 기본값 포함 9개 설정. 개발에서 절대오차 목적, 깊이 6, 300개 트리, 학습률 0.05 선택. 기본값도 별도 보존. |
| Random Forest | scikit-learn 1.8.0, 5개 설정. 개발에서 트리 200개, 잎당 최소 8개, 최대 깊이 무제한 선택. |
| 일반 LSTM | PyTorch 2.9.1 CPU, 단층. 한 방전의 최근 측정 시점 최대 4개를 순서대로 입력. 은닉 크기 2개, 목표 변환 2개, 체크포인트 3개, 각 3시드로 총 36개 체크포인트. 개발에서는 은닉 48, log1p 잔여시간, 12에폭, 3시드 산술평균을 선택. 이 비교의 적용 범위는 해당 시점 해상도의 LSTM이다. |
| 전하량 적산 | 이전 적격 용량에서 현재까지 적산한 Ah를 빼고 최근 300초 평균 전류로 나눠 초로 환산. 전류 하한 0.25 A, 출력 0~14,400초. 셀 초기 용량은 2 Ah, 종료가 관측된 적격 기준·정전류 방전 후에만 용량을 갱신. |
| NASA 전기화학 모델 | ProgPy 1.9.0 BatteryElectroChemEOD. 최근 측정 전류가 계속된다고 가정해 3.2 V까지 4초 Euler 적분. 전하량 기반 SOC, 관측 전압을 더한 SOC, 과거 용량을 반영한 모델의 3개 설정. 개발에서 마지막 설정 선택. |
| 학습 입력 | 시각, 누적 Ah, 전압, 두 전류 시간창, 온도와 유효성·경과시간, 전압 기울기, 이전 용량, 임계전압, 부하·데이터 유형, 초기 전압 등 14개. 셀 ID는 모델의 입력에 사용하지 않았다. |

{checkpoint}

일반 LSTM은 개발 MAE 286.76초로 XGBoost의 292.23초보다 작았지만 노화 30셀에서는 세 시드 모두 780초 이상이었다. 개발 2셀이 실온 무작위 부하 계열에 속한다는 점이 모델 설정 선택의 한계다. 노화 30셀에서 2.5 A 이상인 475개 시점(8셀)만 보면 일반 LSTM은 154.1초, 고정 EvidenceShift는 234.2초였다. 이 제한된 비교로 고전류에서 LSTM이 일반적으로 우수하다고 판단하기는 이르다.

전기화학 모델은 최근 관측한 전류가 계속된다고 가정했다. 열 방정식의 기준 온도는 ProgPy 기본값인 292.1 K를 유지했다. 실제 고온 운전과 열경계 조건의 차이가 예측에 영향을 줄 수 있다. 81개 SOC 후보에서 현재 측정 전압과 전하량 기반 SOC의 차이를 가중해 초기 상태를 추정했다. 과거 용량은 0.25 Ah 단위로 반올림해 0.5~2.5 Ah로 제한했다. 선택한 설정에서 평가 27,714개 중 125개는 초기화한 모델 전압이 이미 3.2 V 이하라 0초를 출력했다. 수치 오류 대체나 6시간 상한에 도달한 경우는 0개였다. 149개 설정·시점 조합에서 공식 ProgPy 적분기와 대조한 최대 차이는 0.000001초 미만, 4초와 2초 간격 차이는 최대 1.18초였다.

기존 가중치로 42셀의 고정 예측을 재생성했을 때 시점당 최대 차이는 0.000001초 미만이었다. XGBoost·Random Forest·일반 LSTM 가중치도 다시 읽어 461개 시점을 검사했다. 현재 및 미래 정답을 바꾼 9개 시험에서는 변경 시점까지의 모든 과거 보정 예측이 같았다. 준비된 자료, 원래 가중치, 새로운 설정, 시점별 예측과 셀별 지표를 재현 패키지에 포함했다.

### 이 결과가 지지하는 비교 기준

이 자료에서 ‘고정 모델 하나 대비 개선’만 제시하면 어느 조건에서 이득이 생기는지 구별하기 어렵다. 종료 이력을 갱신하지 않는 조건의 주 기준은 XGBoost와 전하량 적산, 갱신하는 조건의 주 기준은 직전값과 전량 보정 전하량 적산이다. 물리 정보를 쓰는 모델 간 차이에는 같은 특징을 받은 XGBoost 잔차 회귀와 Random Forest가 직접적인 대조군이다. 향후 일반화를 확인하려면 이번 수치를 보지 않은 셀에서 시험 유형, 미래 부하의 가용성, 정답이 돌아오는 시점을 먼저 고정할 필요가 있다.

### 자료와 방법 출처

- NASA 노화 및 무작위 부하 원자료. [NASA Open Data](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [NASA PCoE, Zenodo](https://zenodo.org/records/15277374)
- 비교 모델 원리와 사용한 구현. [Chen·Guestrin, XGBoost](https://doi.org/10.1145/2939672.2939785) · [XGBoost 3.0.5](https://xgboost.readthedocs.io/en/release_3.0.0/python/python_api.html) · [scikit-learn RandomForestRegressor 1.8](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html) · [PyTorch LSTM 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTM.html)
- 물리 모델과 단순 기준의 원리. 과거 전류를 유지하는 가정과 구체적인 초기화는 본 연구의 설정이다. [NASA ProgPy 내장 모델](https://nasa.github.io/progpy/api_ref/progpy/IncludedModels.html) · [전하량 적산 오차 분석](https://www.mdpi.com/1996-1073/14/14/4074) · [Hyndman·Athanasopoulos, 단순 예측법](https://otexts.com/fpp3/simple-methods.html)
- 이전 연구에서 보존한 예측과 원자료 해시는 재현 패키지의 `inputs/provenance.json`에 있다. 이번 보고서의 성능 수치는 동일 방전 기록에서 실행한 평가 결과다.
"""
    delivery=ROOT/'delivery';delivery.mkdir(exist_ok=True)
    (delivery/'EvidenceShift_Standard_Baseline_Results_KO.md').write_text(report,encoding='utf-8')
if __name__=='__main__':main()
