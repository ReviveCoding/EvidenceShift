# EvidenceShift 재현 자료

재현 ZIP에는 코드·학습 가중치·적격 입력·결과표가, 행별 예측 ZIP에는 Parquet와 기증 방전 ID·가중치가 들어 있다. 두 ZIP을 같은 폴더에 풀면 아래 경로를 그대로 사용할 수 있다.

2026년 11월 20일 실행한 E01~E30, D01~D08 결과다. 표의 MAE는 한 셀 안의 종료 관측행을 평균한 뒤 셀에 같은 가중치를 준 값이다. 모델과 조건을 비교할 때는 같은 행을 사용한다. 예측 대상의 단위는 초다.

## 파일 찾기

| 경로 | 내용 |
|---|---|
| es_run38/out/tables/experiment_registry.csv | 등록 실험 38개와 측정 결과가 있는 표 |
| es_run38/out/tables/ | 셀·패널·부분군별 MAE, 짝부트스트랩, 구간·운영·스트레스·상호작용·감사 결과 |
| predictions/ | 전체 입력 키와 모델별 행 단위 점예측, 상태·시드별 출력, 구간 하한·상한, 과거 근거 변형, 센서 주입 결과. DuckDB에서 직접 읽을 수 있는 Parquet |
| es_run38/out/net/ | 시드별 신경망 출력. 첫 차원은 17, 42, 97 순, 두 번째 차원은 같은 패널의 point 파일 순서. 직접 출력·종료 Ah·선택 모델의 두 상태와 재구성 전압을 포함 |
| es_run38/out/이름_donors.npz | 세 시드 각각의 행·후보 64개 기준. ids의 마지막 두 값은 전하 기증 행과 부하 기증 행의 0 기반 source_row, weight는 해당 시드 내 구간 후보 가중치다. 음수는 빈 자리다. F6_oof는 F6 전용 데이터 순서 |
| es_run38/out/policy/ | 자산별 평균비용·완료·EOD, 작업별 행동·정보 구입 기록, 독립 열거·유한 트리·수치 근사 검증 |
| es_run38/out/*onset* | 일반 관측시점 도달 전의 방전도 포함한 출발 평가. 300·900초 전 종료 라벨과 비교할 예측확률·분모 |
| es_run38/src/ 및 es_run38/locks/ | 이번 실행의 코드, 동결 모델, 시드별 가중치, 교정 설정과 개발 선택 기록 |
| es_run38/external_lock.json | 외부 결과 산출 전 등록한 비교 순서, 잠금 시각 및 소스·모델 해시 |
| es_run38/cache/ | 보존된 방전별 접두부 파형, 관측시점·출발 자료, 읽기 검증, CALCE 원본 파일·시각·추출 파형 지문 |
| es_run38/source_versions.json 및 es_run38/out/sources_calce.json | 사용한 패키지 버전, NASA 원본과 CALCE ZIP별 SHA-256 및 URL |
| es_standard/, es_improve/, es_final/ | 참가한 기존 기준, 원 예측 파일, 고정 가중치·기존 시뮬레이터와 그 설정 |
| outputs/es_protocol_20261120/ | 결과 측정 전 실험 설계와 등록표 |
| artifact_index.json 및 prediction_index.json | 각 ZIP 보관 파일별 바이트 수와 CRC32 |
| reporting/ | 보고서와 통합표를 만드는 코드 및 자료 검증 절차 |

## 행 단위 검산

아래 쿼리는 CALCE 외부 8셀에서 P1과 이력 XGBoost의 셀 균등 MAE와 짝 차이를 다시 계산한다. 입력의 event=false이면 target_s는 관측 종료까지의 하한이다.

```sql
WITH cell_scores AS (
  SELECT cell,
         avg(abs(P1 - target_s)) AS p1,
         avg(abs(xgb_residual__full - target_s)) AS xgb
  FROM read_parquet('predictions/external_point.parquet')
  WHERE panel = 'X8' AND event
  GROUP BY cell
)
SELECT count(*) AS cells,
       avg(p1) AS p1_seconds,
       avg(xgb) AS xgb_seconds,
       avg(p1-xgb) AS paired_seconds
FROM cell_scores;
```

부트스트랩은 0.5C와 1C에서 각각 4셀을 복원추출한다. 동일 자산의 여러 방전, 한 방전의 네 시점, 세 학습 시드는 반복 측정이다. NR4·NH8, 보조 외부 데이터 및 부분군은 탐색 결과로 해석한다.

## 다시 실행하기

ZIP을 빈 디렉터리에 풀고 C++17 컴파일러와 Python 3.12를 사용한다. es_standard/requirements.txt와 es_run38/source_versions.json에서 NumPy·pandas·SciPy·scikit-learn·PyTorch·ProgPy·XGBoost·DuckDB·python-calamine 버전을 확인할 수 있다. CPU용 PyTorch를 사용했다. source_versions.json의 실제 패키지 버전을 우선한다.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python reporting/rebuild_ready.py --jobs 2
```

이 경로는 동봉한 센서 접두부를 사용하며 원본 ZIP을 다시 받을 필요가 없다. 기존 가중치가 있는 학습은 해당 체크포인트를 재사용한다. 처음부터 학습하려면 별도로 푼 사본에서 es_run38/locks 디렉터리와 es_run38/out의 계산 결과를 새 빈 디렉터리로 대체한 뒤 같은 명령을 사용한다. 원본 기반의 이전 기준 재학습에는 함께 제공한 es_standard·es_improve·es_final 입력도 필요하다.

최초 외부 실행에서는 0°C DST의 두 입력 파일에 관측시점이 없어서 비어 있는 pandas 표의 object 형식이 기준 모델 호출을 중단시켰다. 비어 있는 표만 비어 있지 않은 CS2 입력의 열 형식으로 선언한 뒤 같은 잠금으로 다시 시작했다. 변경한 관측행은 0개이며 es_run38/out/schema_repair.json에 형식 변경 전후의 해시가 있다.

원본 센서 아카이브에서 다시 추출할 경우 es_run38/source_versions.json에 표시된 상대 경로에 NASA ZIP을 배치하고 reporting/rebuild_ready.py에 --raw를 추가한다. CALCE 웹 경로와 해시는 es_run38/out/sources_calce.json에 있다. 원본 ZIP에서 동일한 traces를 생성하는 경로와 숫자 검산 경로는 별도다.

## 주요 필드

| 필드 | 뜻 |
|---|---|
| cell, id, landmark, t | 셀 또는 파일 ID, 방전 ID, 명목 시점, 실제 마지막 관측 경과 초 |
| event, target_s, Q, Ibar | 목표 전압 도달 관측 여부, 잔여 초 또는 검열 하한, 남은 Ah, 해당 미래 구간의 평균 부하 A. 뒤의 두 값은 학습 라벨·이미 끝난 과거 방전에만 사용 |
| previous_cap, qhat, ihat | 현재까지 허용된 이전 방전 용량, 두 회귀기가 추정한 잔여 Ah와 부하 A |
| P1, e12, xgb_residual__full, e06, e07 | 학습 상태를 이용한 최종 후보, 동일 알고리즘 Ah 정렬, 물리 잔차 XGB+이력, 직전값, 같은 프로토콜 최대 5회 중앙값 |
| history, unique_support, effective_support | 허용된 과거 방전 수, 실제 사용한 서로 다른 기증 방전 수, 역제곱합으로 구한 유효 후보 쌍 수 |
| candidate_sd, zlo, zhi | 기증 방전별 가중치를 정규화하고 시드를 등가중 혼합한 후보시간 표준편차 및 10·90분위 |
| coverage, coverage_lo, coverage_hi, width | 종료 관측행의 포함률, 전체 행 포함률 식별 하한·상한, 전체 행 평균 폭 |
| fail_lo / hi, complete_lo / hi | 기록된 부하에서 수락 후 실패·완료의 확인된 하한과 검열 반영 상한 |
| phase, h, asset, arm, cost, complete, eod, reads | 정책 개발·시험·스트레스 구분, 작업 지평, 자산·정책, 작업당 비용·완료·종료 비율, 자산당 측정 수 |

NASA 원본 점예측 표의 electrochem 열에 과거 예측이 없던 개발·보정 셀은 nasa_electro.parquet에 저장한 동일 물리 모델 재생값을 사용했다. historical_service 표에는 과거 서비스 규칙을 원 설정으로 적용한 수락·실패·완료 집계가 있다.

방전별 상태 추정치는 실제 SOC나 분극의 직접 측정값이 아니다. 시뮬레이션의 비용과 EOD를 현장 배차 기록과 혼용하지 않는다. 성능이 낮은 팔·확인 불가한 결과도 결과 표에 남아 있다.
