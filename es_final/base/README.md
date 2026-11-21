# EvidenceShift research transfer study

한국어 보고서는 `es3_run/EvidenceShift_Research_Transfer_Report_KO.md`에 있다. 실측 방전, 가상 작업, 실제 문서 조회, 언어모델 결과는 서로 다른 평가 단위를 쓴다. 각 실험의 비교군과 원시 기록은 아래 표에서 찾을 수 있다.

| 질문 | 설계 또는 집계 | 개별 기록 |
|---|---|---|
| 최초 정책, 마감, 계산비, 미래 표본 배분 | `es3_run/results/numeric_lock.json`, `numeric_decision.json`, `numeric_metrics.csv`, `numeric_sensitivity.csv`, `compute_tariff_sensitivity.csv` | `es3_run/results/numeric_episodes.csv.gz`, `timing.json` |
| 물리 건강시간·물리 잔차·예측구간 | `forecast_point.csv`, `forecast_interval.csv`, `summary_real_cells.csv`, `paired_real_cells.csv`, `censoring.csv` | `forecast_predictions.csv.gz`, `external_inventory.csv.gz`, `es3_work/external.pkl` |
| 센서 이상과 복구·결정 환산 | `factorial_repair.csv`, `observed_EOD_job_replay.csv` | `forecast_predictions.csv.gz`의 D 열, 하한·상한과 목표시간 |
| GP 기반 연속 작업 | `dispatch_metrics.csv`, `dispatch_pairs.csv`, `dispatch_MILP_checks.csv` | `dispatch_assets.csv.gz` |
| 측정 슬롯 시장 | `game_lock.json`, `game_metrics.csv`, `game_contrasts.csv` | `game_pairs.csv.gz`, `game_CAL_candidates.csv` |
| 두 버전의 소스와 용량 명세 | `documents/version_metrics.csv`, `capacity_metrics.csv`, `summary.json` | `documents/source_groups.json`, `capacity_sources.json`, `version_observations.csv.gz`, `capacity_operations.csv.gz` |
| Qwen 정책·데이터·GRPO | `qwen/training_lock.json`, `agent_metrics.csv`, `cross_metrics.csv`, `paired.csv` | `qwen/agent_episodes.csv.gz`, `cross_episodes.csv.gz`, `rollouts.csv.gz`, 어댑터 NPZ |
| Qwen JSON과 출처 | `documents/qwen_json_metrics.csv`, `qwen_json_scoring_replay.csv` | `documents/qwen_json_records.jsonl`에 입력·원응답·정답 |
| 독립 후속 네 실험 | `followup/tree_results.json`, `runtime.json`, `hot_forecast_metrics.csv`, `screen_metrics.csv`, `budget_metrics.csv` | `followup`의 tree, runtime, hot, screen, budget 행 기록 |

별도로 표시하지 않은 파일명은 `es3_run/results` 아래에 있다. 표에서 하위 폴더가 지정된 행은 같은 하위 폴더 안의 파일들을 가리킨다. 연구 첨부 원본 7편의 서지 식별은 `es3_run/config/paper_identities.json`에 있다. NASA 원본은 공개 아카이브에서, Qwen 원본은 고정된 공식 리비전에서 다시 내려받을 수 있다. 공식 모델 가중치와 첨부 논문 전문은 ZIP에서 제외했다. 실측 예측기와 가격 반응 모형을 재학습하는 코드, 최초 수치 정책 체크포인트, Qwen 상태 임베딩과 어댑터는 패키지에 있다.

## 데이터 단위와 결과 파일 읽기

- EXT3는 초기 주 평가 4셀, EXT1은 양방향 스트레스 4셀, HOT4·HOT6은 후속 고온 8셀이다. TEST는 앞선 연구에서 이미 열어 본 2셀이다. 센서·경과시간 기준선은 출력에서 `clock_only` 또는 `clock`이다. `cell=all`은 시점 가중 평균이고, `summary_real_cells.csv`의 `cell_equal_mae`는 독립 셀에 같은 비중을 준 값이다.
- `event=False`인 시점의 `target_s`는 마지막 관측까지의 시간이다. 확정 방전시각으로 사용하지 않는다. `id`는 사이클 또는 노출 구간이고, `landmark`는 해당 구간의 예정 관측 초다. 초와 분은 원시표 열 이름과 코드에 구분돼 있다.
- 최초와 후속 시뮬레이션의 `root` 정수는 각 세대에서 0으로 다시 시작한다. 서로 다른 세대의 행을 단순 병합해 짝지으면 안 된다. GRPO 롤아웃과 시드별 점수는 같은 환경을 반복 사용하므로 독립 실물 작업으로 합산하지 않는다.
- W의 시각은 커밋 아카이브 시각이다. 구조화 필드 정답은 AST에서 추출했다. 운영 과제의 실제 용량명세와 가상 작업을 구분해야 한다. Qwen 자유 응답의 1차 채점은 숫자·단위·출처 모두 정확해야 한다. 대괄호만 정규화한 진단 채점도 함께 제공한다.
- 주 실험의 비교군 선택에는 CAL_A 전반부 1,000개를 사용했다. 나머지 1,000개에서 후보 설정을 잠갔다. 후속 실험은 최초 결과를 본 뒤 별도 사전 설계와 새 시드·셀을 썼다. CPU 비용표와 구간은 해당 실행 기기에서 측정한 값을 기준으로 한다.

## 빠른 검증

Linux, Python 3.12, 단일 스레드 수치 라이브러리로 실행했다. 파일 검증에는 표준 `sha256sum`만 필요하다. 아래 명령은 압축을 푼 디렉터리에서 실행한다.

```sh
sha256sum -c SHA256SUMS --quiet
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python es3_run/src/replay_numeric.py
python es3_run/src/audit.py
```

`replay_numeric.py`는 보정 시점에 고정한 체크포인트에서 11,000개 작업과 15개 정책을 다시 실행해 행동, 운행 계획, 방전, 완료 및 비용을 기존 행과 대조한다. `audit.py`는 셀별·작업별 지표와 검수 결과를 다시 쓴다. 원본 NASA ZIP이 있으면 바이트 해시도 검사한다. 원본이 없는 빠른 검증에서는 그 항목을 건너뛰고 `original_NASA_bytes_locally_hashed=false`를 남긴다. 보관본을 그대로 유지하려면 복사한 디렉터리에서 재실행한다.

## 데이터와 모델부터 전체 재실행

`es2_input/v1`에 이 연구가 사용한 상위 프로젝트의 고정 코드와 기준 입력을 넣었다. 앞선 v2 설계는 `parent_design`에 있다. 입력의 전체 URL·리비전·해시는 `es2_input/v1/config/source_manifest.json`과 `es3_run/config/nasa_index.json`에 있다. `fetch_external.py`는 NASA 기록의 MD5와 크기를 검사하고, 연구 결과에서 SHA-256을 별도로 계산했다.

```sh
export ES_RAW="$PWD/es_raw"
python es2_input/v1/src/fetch_sources.py docs
python es2_input/v1/src/fetch_sources.py qwen
python es3_run/src/fetch_external.py 1 3 4 6
python es3_run/src/external_data.py
python es3_run/src/forecast.py
python es3_run/src/numeric.py
python es3_run/src/dispatch.py
python es3_run/src/game.py
python es3_run/src/documents.py
python es3_run/src/risk_grammar.py
python es3_run/src/agent.py
python es3_run/src/grounded_json.py
python es3_run/src/hot_cells.py
python es3_run/src/followup_policy.py
python es3_run/src/followup_dispatch.py
python es3_run/src/runtime_replay.py
python es3_run/src/replay_numeric.py
python es3_run/src/audit.py
```

기본 입력은 보관한 최초 연구의 NASA 특징과 ProgPy 모형 표다. 최초의 특징·모형 표까지 다시 생성하려면 `fetch_sources.py nasa`로 당시 원본을 가져와 상위 프로젝트 `grid.py`와 `real_data.py`를 실행할 수 있다. 상위 프로젝트의 두 모듈은 `ES_WORK`를 `$PWD/es2_input/v1/models`로 설정해 실행한다. 현재 실험의 각 진입점은 이 경로를 자동으로 맞춘다.

통계적 재실행은 난수와 구획을 고정한다. CPU 시간 요금까지 새로 측정하는 전체 재실행에서는 요금·소수점 이하 비용과 이에 영향을 받는 보정 선택이 달라질 수 있다. 보관된 연구 수치를 검증할 때는 먼저 고정 체크포인트를 쓰는 빠른 검증을 이용한다. 최종 수치의 근거가 되는 확인 결과는 `es3_run/results/numeric_replay.json`과 `audit.json`에 있다.
