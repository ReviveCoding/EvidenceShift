# EvidenceShift 배터리 기준선 재현

NASA 측정 자료에서 추출한 예측 시점, 기존 EvidenceShift 가중치, 새 기준선, 행별 예측과 통계 검산을 담았다. 실험 단위는 셀이고 예측 목표는 부하 중 3.2 V까지 남은 초다. 보고서 첫 부분에 주요 수치와 적용 범위가 있다.

## 결과 확인

| 파일 | 내용 |
|---|---|
| EvidenceShift_Standard_Baseline_Results_KO.md | 한국어 비교 결과와 해석 |
| results/metrics.csv | 패널·부하·이력 수·온도·예측 시점별 MAE, RMSE, 부호오차, 90백분위 절대오차, 시점 가중 MAE |
| results/paired_comparisons.csv.gz | 두 방법의 셀별 짝비교. delta_s는 model에서 reference를 뺀 값. mae_reduction_percent는 reference 대비 model의 감소율 |
| results/all_predictions.csv.gz | 42셀에서 산출한 27,714개 행. event가 참이면 3.2 V 도달을 관측했고 거짓이면 target_s는 관측한 하한 |
| results/cell_metrics.csv.gz | 셀 단위 지표, 성능이 다른 셀 추적 가능 |
| results/service_900.csv | 모든 평가 시점을 분모로 한 15분 승인, 승인 후 종료·완료 경계와 각 기준 대비 짝비교 경계 |
| results/*_lock.json, results/*_selection.csv | 개발 셀에서 확정한 설정, 후보별 개발 성능 |
| results/electrochem_integration_checks.csv | 참조 ProgPy 적분과 4초 및 2초 간격 대조. 초기 상태 산출과 SOC 역산에 공식 ProgPy 사용 |
| results/verification.json | 셀 분리, 가중치 재로딩, 시점별 정답 변경, 물리 적분 검산 |
| results/clean_rebuild.json | 결과 파일을 지운 독립 작업 폴더에서 모든 새 모델을 재학습한 뒤 원예측·집계·보고서를 비교한 검산 |
| inputs/provenance.json | 이전 연구 재현 ZIP과 원본 표의 해시, 300초에 도달하지 않은 노화 기록 수 |
| config/study.json, config/matched_extension.json | 주 비교와 결과 열람 뒤 추가한 특징 공유·시험 유형 일치 대조의 범위 |

## 실행

Linux x86-64에서 Python 3.12.14, C++17 컴파일러, PyTorch 2.9.1 CPU를 사용했다. 저장된 표만 읽을 때는 컴파일러와 학습 라이브러리가 필요하지 않다. 전체 실행은 압축을 푼 디렉터리 안에서 진행한다. 같은 이름의 결과를 그 디렉터리에 다시 쓴다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python reproduce.py
```

저장된 원예측에서 통계만 다시 계산할 때는 다음 명령을 사용한다.

```bash
OPENBLAS_NUM_THREADS=1 python src/compare.py
OPENBLAS_NUM_THREADS=1 python src/verify.py
python src/make_report.py
```

새로 계산한 보고서는 delivery 디렉터리에 생성된다. 시간 제한이나 GPU 연결을 설정할 필요가 없다. Linux용 공식 XGBoost 3.0.5 CPU 패키지는 PyPI에서 설치한다. 사용한 정확한 라이브러리 버전은 results/verification.json에 기록했다.

## 열 이름과 데이터 정밀도

- es는 과거 연구의 aug_last__gate 고정 예측, es_route는 같은 자료의 고정 분기, old_route는 과거 자료를 쓴 분기다. 뒤의 두 예측은 기존에 보존된 노화 30셀에서만 제공한다.
- xgb, rf, lstm, electrochem은 개발 셀에서 선택한 모델이다. coulomb은 전하량 적산, last와 median5는 같은 셀·경과시점의 관측 잔여시간이다. protocol_last와 protocol_median5는 같은 시험 유형을 추가로 요구한다.
- 이름 끝의 __shrink와 __full은 동일한 과거 잔차 중앙값에 각각 n/(n+8) 또는 1을 곱한다. n_prior는 최근 64개 중 전류 조건까지 적용한 관측 정답 수다. 운영시 예측과 완료 보고가 같은 차례로 들어온다고 가정한다.
- _physics는 회로와 감마 기반 세 분위 특징, _pht는 여기에 PHT 진행도, _residual은 같은 입력에서 회로 예측의 잔차를 대상으로 쓴다. matched_features.csv.gz에서 학습 셀의 진행도는 해당 셀을 뺀 교차적합 값이다.
- 전기화학 모델의 phys_q, phys_qv, phys_past_qv는 각각 전하 SOC, 전하와 전압을 맞춘 SOC, 직전 용량까지 반영한 SOC 설정이다. electrochem_predictions.csv.gz에는 개발 및 평가 예측이 들어 있다.
- 학습·개발의 공통 비교 입력은 기존 표에 저장한 소수 정밀도를 사용한다. 기존 트리에서 일부 학습·개발 사례가 정확히 분기 경계에 놓여 같은 수치를 반올림하면 경로가 달라졌다. original_fit_dev_covariates.csv.gz에는 원래 정밀도를 보존했다. frozen_weight_replay.csv는 공통 입력, original_precision_weight_replay.csv는 원래 정밀도에서 이전 가중치를 재실행한 결과다. 원래 정밀도에서는 50셀 모두에서 최대 차이가 0.000001초 미만이다. 평가 패널의 비교 결과는 공통 입력에서도 이 허용오차 안에 들어온다.
- 51개 노화 결과 열에는 서로 값이 같은 선택 모델과 하위 설정, 추가 대조가 포함된다. 셀 수와 독립 실험 수를 이 열 수로 환산하지 않는다. 4셀 및 8셀에서는 이전 분기 2개를 제외한 49개 열을 제공한다.
- 건강상태나 열화 수명, 안전 인증을 평가하려면 각각 다른 목표와 데이터가 필요하다. 여기에 담은 15분 결과는 기록 당시 부하 조건에서 예측을 결정으로 바꿔 계산한 값이다.

## 출처

가공 입력을 사용하면 전체 기준선 비교를 실행할 수 있다. 원자료에서 예측 시점을 추출할 때 사용한 기존 묶음과 교차 대조 절차는 assemble_inputs.py에 보존했다. 이 스크립트는 선택 사항이며 기존 EvidenceShift 개선 연구의 원자료 작업 디렉터리를 전제로 한다. [이전 개선 연구 재현 묶음](https://chatgpt.com/library?file_id=libfile_fde3_f-c9c76750ca548191bffc605652bfa6c4_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)

NASA PCoE의 배터리 노화·무작위 부하 자료와 NASA ProgPy 전기화학 구현을 사용했다. 공개 방법의 원문과 패키지 문서는 한국어 보고서 끝에 있다. [NASA 노화 데이터](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [NASA PCoE 무작위 부하 자료](https://zenodo.org/records/15277374) · [NASA ProgPy](https://nasa.github.io/progpy/api_ref/progpy/IncludedModels.html)
