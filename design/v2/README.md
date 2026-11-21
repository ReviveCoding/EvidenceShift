# EvidenceShift v2 결과 분석 재현

`EvidenceShift_v2_Analysis_and_Design_KO.md`는 연구 판단과 설계 문서다. `v2_protocol.json`은 신규 정책의 비교군, 계산 예산, 비용 청구, 누출 방지, 최종 채택 기준을 담은 설계안이다. 이 패키지에서 산출한 수치는 기존 v1 자료의 사후 재분석이며 새 정책의 확인적 평가 결과는 후속 실험 대상이다.

## 재현

v1 재현 ZIP의 SHA-256은 `cde9fbbf94af79e27f274b32a7833d6803b44f1b4a6be2d4c97c659b5e820570`이다. 아래의 v1 폴더에는 원본의 `src/`, `results/`, `models/`, `SHA256SUMS`가 있어야 한다. [v1 원 재현 패키지](https://chatgpt.com/library?file_id=libfile_fde3_f-afed32e76b4c81918e5dd8975d2c306c_ff6a3d996f2c8191b0fad313f27925d8&account_id=personal)

```sh
unzip EvidenceShift_Experiment_Reproduction.zip -d v1
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.8.0 progpy==1.9.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis/analyze_v1.py v1 outputs_local
python analysis/terminal_resolution.py v1 outputs_local
```

검증 환경은 Python 3.12.14 Linux CPU였다. 두 스크립트는 v1 FINAL 에피소드, 고정 수치 모델과 기존 어댑터가 기록한 행동을 재사용한다. 다운로드 당시의 모델·데이터 파일을 대조한 뒤 실행한다. 두 번째 명령은 고정 수치 모델 체크포인트를 사용한다. CSV를 재생성하면 gzip 메타데이터는 달라질 수 있다.

| 결과 파일 | 행의 의미 |
|---|---|
| `numeric_cost_components.csv` | CAL_B·FINAL에서 여섯 손실 항목의 정책별 평균과 쌍별 차이 |
| `paired_binary_endpoints.csv` | 완료·방전의 두 정책 간 2×2 짝표. McNemar p값은 탐색적 동률 검정 |
| `paired_actions.csv`, `paired_conditions.csv` | 정보 행동의 조합 또는 사전 정의한 조건별 비용과 사건 수 |
| `acquisition_vs_final_decision.csv`, `completion_shortfalls.csv` | 최종 계획까지 같았던 사례의 비용·완료 차이, 완료가 엇갈린 사례의 미수행량 |
| `first_same_plan_deadline_loss.json` | 기록 순서에서 최초로 같은 계획·다른 정보 행동을 골라 기준선만 완료한 사례 |
| `forecast_routing_and_interval_misses.csv` | DEV에서만 예측기를 선택한 후 기존 TEST에서 얻은 MAE와 원래 GBDT 예측구간의 상·하 이탈 |
| `terminal_resolution.json`, `terminal_resolution_rows.csv.gz` | R1 시드 17에 대한 수치 규칙 모방의 표본 내 최소 불일치와 2,000개 작업의 근거 |
| `terminal_plan_transitions.csv` | 같은 정보 선택에서 Qwen의 최종 계획을 수치 규칙으로 바꾼 작업별 방향 |
| `document_evidence.json`, `numerical_summary.json` | 문서 조회·공급자 간 회수 차이 및 수치 정책의 요약 |
| `design_sample_size.json` | 비용·서비스·위험 차이의 검정력 기획값 및 역사적 분산 민감도 |

입력 해상도의 경험적 하한은 동일한 최종 프롬프트별로 `사례 수 − 가장 흔한 수치 계획의 사례 수`를 합해 구했다. 비용 차이는 학습 후보에서 기준선을 뺀 값이며, MAE는 같은 관측 시점끼리 비교했다. v1의 케이스별 순번·관측과 집단 기준을 그대로 유지했다.
