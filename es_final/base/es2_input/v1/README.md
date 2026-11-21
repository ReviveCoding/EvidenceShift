# EvidenceShift 실험 재현 패키지

2026년 11월 19일 실행한 E1~E7의 코드, 최종 관측 행, 실제 웹 응답, 모델 식별자와 체크포인트를 담았다. `EvidenceShift_Experiment_Report_KO.md`에 채택 기준, 결과표, 데이터와 해석 범위가 있다.

## 오프라인 결과 검산

압축을 푼 폴더에서 아래 명령을 실행한다. Python 표준 라이브러리만 필요하며 다운로드나 API 호출이 없다.

```sh
python src/replay_results.py
```

이 명령은 FINAL 에피소드의 원시 비용과 이벤트를 다시 집계하고 E1과 E4~E7의 쌍별 차이, E2의 문서별 점수, E3의 선택 규칙별 결과를 확인한다. 실제 공급자 응답 360개의 해시, 학습 반사실 행 48,000개, GRPO 궤적 3,072개도 대조한다. `SHA256SUMS`는 배포한 파일의 해시 목록이다. `operator_replay.html`은 네트워크 없이 FINAL 2,000개 작업의 비교 결과를 표시하는 선택형 화면이다.

## 파일과 관측 단위

| 경로 | 내용 |
|---|---|
| `config/protocol.json`, `config/source_manifest.json` | 집합별 시드·혼합 비율·단가·판정 경계, 원자료의 고정 URL·길이·SHA-256 |
| `results/real_discharge_inventory.csv.gz`, `results/real_predictions.csv.gz` | 셀·사이클당 방전 사건과 관측 시점별 예측·정답 |
| `results/real_metrics.csv`, `results/within_cell_forecast_intervals.csv` | 셀·부하별 점수, 같은 셀 안에서 사이클을 재표집한 구간 |
| `results/train_counterfactuals.parquet`, `results/final_episodes.parquet` | TRAIN 시나리오·미래·행동별 결과, FINAL 시나리오·수치 정책별 결과. 같은 행을 담은 CSV도 제공 |
| `results/calibration_lock.json`, `results/final_decision.json` | CAL_A에서 고정한 비교 대상·모델 해시와 FINAL 네 기준의 단측 판정 |
| `models/`, `results/qwen_states.npz` | 실제 사용한 수치 모델·물리 격자, 204개 관측의 공식 Qwen 본체 출력 캐시 |
| `results/posttraining/` | D0·D1 시범, 보상별 실제 GRPO 궤적, 12개 어댑터, 시드별 원시 도구 궤적·쌍별 비교 |
| `results/documents/`, `snapshots/provider_responses.tar.gz` | 120개 문서와 신구 버전, 정답·원문 줄, 요청별 지연·비용 단위·응답 해시, 회수 점수와 실제 응답 |
| `results/human_panel/` | 개발 20건, 블라인드 평가 80건, 비어 있는 채점표와 평가자와 분리할 정답 키 |
| `results/verification.json`, `results/http_local_roundtrip.json`, `results/mlflow_runs.json` | 환경·원장 검증, 실제 로컬 HTTP 응답 기록, 로컬 MLflow에서 조회한 7개 실행 ID와 지표 |
| `results/operations_denominators.csv`, `results/paired_by_condition.csv` | 배정·실행·보류 분모와 집단별 쌍차이 |

수치 정책 행의 `action`은 0 재사용, 1 빠른 재계산, 2 물리 재계산, 3 재측정 후 물리 재계산이다. `plan`은 0 표준, 1 저부하, 2 보류다. `condition`의 0·1·2·3은 각각 일반, 수치 조건 변화, 문서 적용 조건 변화, 두 조건 동시 변화를 뜻한다. Qwen 궤적의 A~D는 네 정보 행동, E는 계약 조회, F~H는 세 최종 계획이다. 에너지 열 `energy`는 단가 적용 후 비용이다. 비율 열은 0에서 1 사이다.

## 고정 모델로 재실행

아래 명령은 Python 3.12 Linux CPU에서 사용한 순서다. 재실행은 결과 파일을 쓰므로 원 측정값을 보존하려면 복사본에서 실행한다. `requirements.txt`는 실행 당시 핵심 패키지를 고정한다.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export ES_WORK="$PWD/work"
export ES_RAW="$PWD/raw"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python src/prepare_replay.py
python src/run_policy.py CAL_B
python src/run_policy.py FINAL
python src/posttrain.py CAL_B
python src/posttrain.py FINAL
python src/documents.py score
python src/routing.py
python src/independent_audit.py
python src/verify_run.py
python src/extra_checks.py
python src/supplement.py
python src/operator_replay.py
python src/track_runs.py
```

로컬 상태 API는 `python src/service.py`로 실행한다. 포트 8769를 사용한다. 고정 수치 모델 파일은 이 패키지에서 실행한 scikit-learn 체크포인트다. `prepare_replay.py`가 원래의 잠금 해시를 검사한다.

## 공개 원자료에서 다시 학습

아래 순서는 BASE 가중치와 측정 원문을 처음부터 복원한다. `fetch_sources.py`는 매 다운로드의 SHA-256을 대조한다. 모델 파일·NASA 원자료 약 4.4GB 및 과학 계산용 메모리가 필요하다. 실측 단위는 초, 예측 의사결정 환경의 시각은 분이다.

```sh
python src/fetch_sources.py all
python src/grid.py
python src/real_data.py
python src/run_policy.py lock
python src/run_policy.py CAL_B
python src/run_policy.py FINAL
python src/embeddings.py
python src/posttrain.py train
python src/posttrain.py CAL_B
python src/posttrain.py FINAL
python src/documents.py build
python src/documents.py score
python src/versions.py
python src/routing.py
python src/diagnostics.py
python src/verify_run.py
python src/extra_checks.py
python src/independent_audit.py
python src/supplement.py
python src/explain_panel.py
python src/operator_replay.py
python src/track_runs.py
```

문서 점수에는 앞 단계에서 복원한 응답을 사용한다. 새 라이브 측정을 따로 실행하려면 새 작업 경로에서 `documents.py http`, `documents.py jina`, `firecrawl_api.py`를 실행한다. 최초 Firecrawl 측정은 Scrape 커넥터를 사용했다. 재실행용 API 어댑터는 사용자 키를 `FIRECRAWL_API_KEY`에서 읽는다. 새 측정에는 공급자 지연·요금·응답 변화가 반영될 수 있다. 당시 응답과 공식 릴리스의 식별자·근거 줄을 패키지에 보존했다. NASA ProgPy, PyBaMM 및 Qwen의 제공 고지를 `notices/`에 포함했다.

신뢰구간은 E1·E4~E7의 같은 작업 쌍을 유지하는 10,000회 부트스트랩을 사용한다. 절대 방전율은 정확 이항 상한, 방전율·완료율 차이는 짝자료 점수 구간을 사용했다. 후속 설명용 조건별 비교와 운영 원인 재생은 FINAL 이후의 사후 분석이다. 원본 테이블의 CSV 반올림, 압축 메타데이터, MLflow 실행 ID 및 시각은 별도 실행에서 바뀔 수 있다.
