# EvidenceShift 개선 실험 재현

이 묶음은 2026년 11월 20일 실제 실행에서 나온 표, 원본 모델 응답, 맞춤 프로토콜, 재실행 코드를 포함한다. 파일을 풀면 es_improve와 upstream이 같은 경로에 생긴다. 전체 과거 패키지는 upstream에 한 부 보존했다. 현재 결과를 읽는 데 모델이나 NASA 원본의 다운로드는 필요하지 않다.

## 먼저 볼 파일

| 경로 | 내용 |
|---|---|
| es_improve/EvidenceShift_Improvement_Results_KO.md | 기준선과의 차이, 실패 사례, 불확실성, 적용 판단 |
| es_improve/EvidenceShift_Improvement_Protocol_KO.md | 초기 설계, 결과를 본 후 추가한 설계, 훈련·보정·평가 분할 |
| es_improve/config | 실험별 설정과 원본 SHA-256. 추가 단계는 각각 별도 파일 |
| es_improve/results/battery | 30셀 점예측·구간·복구·동일 부하 의사결정. prepared_landmarks.csv.gz는 46셀 특징, predictions.csv.gz는 관측 시점별 모든 구성의 결과. fitted에는 주 모델 |
| es_improve/results/adaptation, tails, thermal, onset | 과거 이력 순차 사용, 구간 재설계, 고온 재평가, 첫 부하 시점 서비스 실험 |
| es_improve/results/selector, cache | 짝지은 개별 작업·행동, 독립 시간측정, 세션 재계산과 재사용 기준 |
| es_improve/results/dispatch, dispatch_stress | 자산별 정규화 운행 성과. cost/eod/complete는 자산의 작업당 값, reads는 자산당 측정 횟수 |
| es_improve/results/documents | 원문 변경 목록, 최종 48개 원문/질의/출력/토큰, 7개 방법 채점, 단위 스트레스, 제외된 최초 4개 |
| es_improve/results/quality_report.json, environment.json | 결과 검증 항목과 실제 실행 환경 |
| es_improve/inputs | PyBaMM 원본 배포 파일 6개와 배포자 메타데이터 및 해시 |
| upstream/EvidenceShift_Experiment_Code_and_Results.zip | 기존 결과, 원래 설계, 시뮬레이터, 이전 연구 패키지와 모델 데이터 |
| SHA256SUMS | 이 ZIP 안의 결과·소스·문서별 해시 |

## 보관된 결과 확인

압축을 푼 디렉터리에서 아래를 실행한다. verify.py는 해시, 새 셀 분리, 42가지 점예측의 원래 행부터 계산한 MAE, 구간 교차, 시나리오 수, 측정 보호, 캐시 점수 일치, 문서·센서·초기 이력 분모를 대조한다. 이 단계에는 pandas와 NumPy만 필요하다.

```bash
sha256sum -c SHA256SUMS
python es_improve/verify.py
```

## 원본을 받아 재학습·재평가

Linux x86-64와 Python 3.12에서 실행했다. 원본 실행에서 설치된 주요 버전은 requirements.txt에 기록했다. 소스가 있는 모든 파일은 입력 해시와 맞춘다. 아래 과정은 NASA ZIP과 공식 약 3.8 GB 모델, 임시 텐서 등 여러 GB의 디스크 공간을 사용한다. 무작위 시드, 피처, 비교군, 임계값과 모델 리비전은 코드와 설정에 있다. CPU 시간·벽시계 시간은 머신 및 부하에 따라 달라지며 그 시간을 이용한 자동 선택도 바뀔 수 있다. 원래 실행의 수치는 results에 들어 있다. 재실행은 별도로 푼 사본에서 한다.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r es_improve/requirements.txt
.venv/bin/python es_improve/prepare_inputs.py --with-model
.venv/bin/python es_improve/run_all.py
.venv/bin/python es_improve/verify.py
```

prepare_inputs.py --code-only는 포함된 과거 코드를 es_final과 es_final/base에 복원한다. 옵션 없이 호출하면 코드와 NASA 자료를 준비한다. --with-model은 고정된 Qwen 공식 파일도 준비한다. run_all.py의 기본 순서는 배터리, 순차 보정, 고온 전이, 꼬리, 초기 시점, 단일 업무, 그 독립 반복, 캐시, 연속 운행, 지연 실험, 문서, 진단표다. 각 패널은 별도 프로세스에서 실행한다. 예를 들어 캐시와 단일 작업만 새로 실행하려면 --panels selector replication cache를 쓴다. tails는 battery·thermal의 모델과 원시 특징, delay는 dispatch·cache의 원래 표, tables는 배터리·적응·고온·문서 결과를 사용한다. 소스와 이전 물리 모델만 필요한 패널은 --code-only로 준비할 수 있다.

문서 실험은 정확한 원문을 포함한 48개 프롬프트를 처음부터 다시 생성한다. 당시 실험의 초기 4개 분리·교체 이력은 비교 보존용이다. 수정 전 감사를 재연하려면 results/documents/input_correction.json 및 superseded_inputs_outputs.jsonl을 사용한다. 모델의 숫자·단위 후보는 보이는 문서에서만 구성하며, 후보 토큰은 원본 BF16 최댓값과 일치할 때만 채택한다. 원래 생성 토큰은 responses.jsonl에 포함했다.

## 열 정의와 평가 단위

point_cell.csv의 mae, bias, rmse는 셀 내부 통계다. summary의 배터리 값은 셀 평균이다. 모델 이름의 historic은 기존 등록 정답으로 재학습, core_raw는 4셀·3.2 V로 재학습, aug는 6셀 훈련, route는 고정 분기, gate는 전류·부하별 혼합을 뜻한다. target_s는 정상 종료 때 실제 잔여시간, 검열 시점에서는 확인 가능한 하한이다. EOD는 부하에서 정의한 종료 전압에 도달한 사건이다.

적응 표의 all30은 전체 신규 셀, target22는 같은 시험군의 보정용 셀을 뺀 22개다. maturity 하위집단의 셀 수는 해당 구간에 관측 시점이 남은 셀 수다. interval_score와 score의 단위는 초다. EOD_lo 및 EOD_hi처럼 쌍으로 기록한 값은 검열 식별 범위다. 표본 불확실성은 lo/hi, sample_low/sample_high, 보고서의 95% 구간으로 따로 표시했다. fresh_splits_disjoint는 새 셀과 훈련·보정 셀의 교집합이 비었을 때 true다.

단일 정책의 root 번호는 각 seed 안에서의 식별자이며 서로 다른 seed의 번호끼리 짝짓지 않는다. 문서의 false_assertion은 잘못된 비어 있지 않은 값을 구조화된 출력으로 단정한 경우다. 단위 스트레스는 synthetic_query_count에 분리했다. 모의 운행 조건과 실제 NASA 관측치는 결합해 사고율을 계산할 수 없다.
