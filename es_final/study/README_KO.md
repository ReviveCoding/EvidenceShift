# EvidenceShift 실험과 재현 자료

study에는 전체 실험 설계·결과 보고서, 실행 코드, 실험별 원자료가 있다. upstream에는 이전 실험의 고정 코드·수치 모델·물리 격자·고정 상태표현을 담은 원본 ZIP과 연구 문서가 있다. 같은 작업이 여러 정책에 반복 등장하므로 CSV 행 수를 독립 표본 수로 해석할 때 각 표의 root, cell, asset, stream 식별자를 확인한다.

## 순서

1. 패키지 루트에서 sha256sum -c SHA256SUMS로 보관본을 검증한다. 실제 실행본은 Python 3.12, CPU PyTorch 2.9.1, scikit-learn 1.8.0을 사용했다. 전체 의존성 버전은 upstream ZIP의 requirements.txt에 있다.
2. python study/fetch_inputs.py --with-qwen을 실행하면 원래 프로젝트 파일을 base에 풀고 NASA 두 아카이브, 두 프로젝트의 소스 네 벌, Qwen의 고정 리비전 파일을 raw에 내려받아 체크섬을 검증한다. 언어모델 생성만 제외하려면 --with-qwen을 생략할 수 있다. 패키지에는 모든 실제 예측 및 원문·생성 응답이 이미 포함돼 있다.
3. uv venv --python 3.12 .venv 뒤 uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r base/requirements.txt로 환경을 만든다. 숫자 재현만 할 때 단일 코어와 OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1을 사용한다.
4. .venv/bin/python study/run_all.py로 모든 실험을 순서대로 실행한다. --panels battery 또는 --panels policy cache queue처럼 일부 패널만 실행할 수도 있다. 이미 저장된 결과를 그대로 확인하려면 원본 ZIP을 base에 풀고 python study/validate_results.py를 실행한다. 재실행 시 results를 새로 쓰므로 새 디렉터리에서 실행하는 편이 과거 실측 시간과 비교하기 쉽다.
5. CPU의 세대·시스템 부하·수치 라이브러리가 달라지면 실행시간과 환산 단가가 달라진다. 학습 분기는 선택용 비용을 이용하기 때문에 다른 CPU에서 다른 잎 설정이 선택될 수 있다. 동일 요청을 묶어 계산한 시간은 배포 시스템의 응답시간과 다를 수 있다. 원래 단가·선택과 실제 결과는 results/policy/lock.json과 원자료에 보존했다.

## 결과 파일 길잡이

| 확인하려는 질문 | 파일 |
|---|---|
| 새 NASA 자료, 같은 셀 위의 모델 차이, 검열된 서비스 | results/battery/archives.json, cell_paired.csv, new_predictions.csv.gz, stop_policy_bounds.csv |
| 정책별 비용과 그 차이의 불확실성 | results/policy/arms.csv, paired.csv, episode_choices_outcomes.csv.gz, selection_grid.csv |
| 이전 알고리즘을 새 평가에 놓으면 어떻게 되는가 | results/legacy_numeric/summary.csv, original_replay.json |
| 캐시에서 결론이 바뀐 요청, 실제 구현의 벽시계 | results/systems/cache_trace.csv.gz, cache_paired.csv, results/verification/direct_routing_times.csv.gz |
| 센서·문서 방향, 반복 센서 오차의 상관 | results/sequential/enumerated.csv |
| 출처 검증과 Qwen의 원문 출력 | results/released_sources/verified.json, results/documents/prompts_responses.jsonl, scoring.csv |
| 학습 정책의 역할과 운전 결정의 기여 | results/agent/qwen/training_lock.json, rollouts.csv.gz, agent_metrics.csv, cross_metrics.csv |
| 연속 작업과 시장 | results/dispatch/dispatch_assets.csv.gz, screen_assets.csv.gz, results/market/pairs.csv.gz |
| 분포·가격·지연·표집 예산 | results/robustness/mixture_vertices.csv, sampling_repeats.csv.gz, results/sensitivity/price_delay_roots.csv.gz |
| 혼합 정책·마감 차감·관측 만료·기회비용 | results/operations/fractional.csv, clock_summary.csv, asset_summary.csv, slot_summary.csv |
| 품질검사와 버전 | results/validation/checks.json, SOURCE_MANIFEST.json, config/design.json, config/additional_validation.json |

문서 생성은 공식 모델 원본 BF16 가중치를 층별로 읽는다. 임시 텐서를 위한 디스크 위치는 ES_TEXT_WORK로 지정할 수 있고 기본값은 study와 같은 상위 디렉터리의 text_work다. 중단되면 같은 입력과 같은 디렉터리에서 완료한 층 또는 생성 라운드부터 재개한다. 전체 재실행을 원하면 새 디렉터리를 사용한다.

원본 NASA 아카이브와 모델 전체 가중치는 공개 배포처에서 해시로 검증해 가져온다. 계산하는 경로는 저장된 정답·최종 평가지표를 읽어 행동을 고르지 않는다. CPU 시간표와 모의 운행·학습 시나리오는 현장 장비 계측을 대신하지 않는다.
