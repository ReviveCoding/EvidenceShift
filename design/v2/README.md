# Reproduce the EvidenceShift v2 analysis

The original study package describes the design in `EvidenceShift_v2_Analysis_and_Design_KO.md`. The [proposed protocol](v2_protocol.json) defines the comparators, compute budget, cost accounting, leakage controls and adoption criteria. The numbers here come from a post hoc analysis of v1. Confirmatory testing of the new policy is a separate experiment.

## Reproduce the tables

Obtain the original v1 reproduction ZIP separately. Its SHA-256 is `cde9fbbf94af79e27f274b32a7833d6803b44f1b4a6be2d4c97c659b5e820570`. After extraction, check that `v1/` contains `src/`, `results/`, `models/` and `SHA256SUMS`.

```sh
unzip EvidenceShift_Experiment_Reproduction.zip -d v1
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.8.0 progpy==1.9.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis/analyze_v1.py v1 outputs_local
python analysis/terminal_resolution.py v1 outputs_local
```

The reference run used Python 3.12.14 on a Linux CPU. Verify the original model and data files before running either script. Both scripts reuse the FINAL episodes, the frozen numerical model and recorded adapter actions. The second script reads the fixed model checkpoint. Regenerated CSV files can differ in gzip metadata.

| Output | Interpretation |
|---|---|
| `numeric_cost_components.csv` | Policy means and paired differences for six loss components on CAL_B and FINAL |
| `paired_binary_endpoints.csv` | Paired 2 × 2 counts for completion and discharge, with exploratory McNemar tests |
| `paired_actions.csv`, `paired_conditions.csv` | Costs and event counts by information action pair or prespecified condition |
| `acquisition_vs_final_decision.csv`, `completion_shortfalls.csv` | Costs and completions for identical final plans, and unfinished work when completion differs |
| `first_same_plan_deadline_loss.json` | First recorded case with the same final plan and different information actions in which only the baseline finished |
| `forecast_routing_and_interval_misses.csv` | TEST MAE after selecting a forecaster on DEV alone and misses above and below the original GBDT intervals |
| `terminal_resolution.json`, `terminal_resolution_rows.csv.gz` | Minimum in-sample disagreement when imitating the numerical rule for R1, seed 17, and the 2,000 supporting task records |
| `terminal_plan_transitions.csv` | Direction of each plan change when replacing the Qwen decision with the numerical rule at the same information choice |
| `document_evidence.json`, `numerical_summary.json` | Document lookups, differences in retrieval across providers and a summary of the numerical policy |
| `design_sample_size.json` | Power calculations for cost, service and risk differences and sensitivity to historical variance |

To compute the empirical lower bound on errors from limited input resolution, group identical final prompts. For each group, subtract the count of its most frequent numerical plan from the group size, then sum the differences. Costs are the learned candidate minus the baseline. MAE comparisons use matched observation times. Case order, observations and group definitions follow v1.
