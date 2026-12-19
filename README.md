# EvidenceShift

EvidenceShift studies how historical battery discharges inform a remaining-time forecast, and when a dispatch policy should pay for a new measurement. The repository contains the Python experiments, C++17 kernels, frozen result tables and an independently runnable replay of the primary external comparison.

## Choose a replay

| Question | What to run | Required inputs |
|---|---|---|
| Do the forecasts and paired comparisons match on eight external cells? | [`make check`](#reproduce-the-external-forecast) | Stored features, fitted outputs and reference predictions included here |
| Does the current code pass the regression suite and forecast replay? | [`make ci`](#continuous-integration) | This checkout and the build environment below |
| Can I audit the [38 registered experiments](es_run38/out/tables/experiment_registry.csv) or compare the [CPU pipeline](#cpu-pipeline-checks) with its original implementation? | [Restore the two study archives](#restore-the-full-archived-experiment) | Original experiment and row-prediction ZIP files |

## Reproduce the external forecast

Use Linux, Python 3.12, Make and a C++17 compiler. Run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
make check
```

The replay starts from stored prefix features, fitted model-head outputs and the two inferred state coordinates per seed. It executes the C++ donor search for all 25,375 observation times on the eight external CALCE cells and then recomputes the paired comparisons. Seeds 17, 42 and 97 each have their own expected forecast. No data download or model training is needed for this check.

The scoring rule averages absolute error within each cell over its observed endpoints, then weights the eight cells equally. The 95% intervals use 10,000 paired bootstrap draws, stratified by discharge rate.

| Model | Equal-cell MAE on 25,305 observed endpoints |
|---|---:|
| Learned-state charge and load donor model | 89.20 s |
| History-adjusted physical-residual XGBoost | 76.04 s |
| Median of up to five recent same-protocol discharges | 50.46 s |

The learned-state model won on five of eight cells against XGBoost. Its mean paired error difference was +13.16 s, with a 95% interval from −6.73 to +33.18 s. The [technical report](docs/technical-report.pdf) covers the other panels, intervals and simulated dispatch policies.

## Continuous integration

GitHub Actions runs `make ci` for pull requests, pushes to `main`, and manual runs. It tests Python 3.12 with pandas 2.2.3 and pandas 3.x on Linux. Each job builds all three C++ kernels, runs the regression tests and the 25,375-row replay, and compiles the tracked Python files. The full archive comparison uses the separate study archives described below.

## Donor-search optimization

The kernel now reuses work buffers across forecast rows, computes each donor's charge and load ratios once per query, and ranks only the distances required by the selected method. The Python wrapper reads the release and issue arrays once per call. The eligibility rule, tie order, weighted median and candidate weights are preserved.

On the included 25,375-row panel, one pass each of the joint, independent and conditional donor modes took a median of 0.681 s with the frozen code and 0.520 s with the optimized code (23.7% less elapsed time). Each measurement includes the Python wrapper. Seven paired repetitions followed one warm-up, alternating which implementation ran first, on one Linux host. The timing covers these three inference calls. Replaying the three study seeds with donor export enabled also matched the frozen IDs, values, weights, support statistics and forecasts exactly on this host. Across the full NASA and external exports (50,310 and 96,652 rows), every per-seed forecast and ensemble forecast matched the archived output.

## CPU pipeline checks

| Operation | Scope | Frozen | Optimized | Repetitions |
|---|---|---:|---:|---:|
| Assemble four-step LSTM input histories | 146,962 NASA and external rows | 0.609 s | 0.073 s | 5 |
| Extract 45 waveform statistics from causal prefixes | 25,375 rows on the eight primary CALCE cells | 2.643 s | 1.119 s | 3 |
| Compute paired dispatch comparisons and intervals | 51,600 policy records, 400 comparisons | 5.045 s | 2.179 s | 3 |

Each pair measures the same operation on the same host and input. The optimized code groups waveform windows by landmark, reuses the seeded bootstrap draws across comparisons of equal size, and loads each alternative model's calibration inputs once across seeds. Neural ablations skip the charge or polarization calculation when the mode discards that output. A sequence row with a missing cell or discharge ID uses only its own features for padding.

The parity check covers all 146,962 feature rows, the six alternative state forecasts on both panels, and both policy result tables. For each of 17 neural modes and three seeds it also compares forward outputs, loss, gradients and parameters after one Adam update from the archived epoch-12 checkpoint on 48 input sequences.

## Study inventory

| Location | Contents |
|---|---|
| [es_run38/src](es_run38/src) | Forecasts, neural components, uncertainty intervals, sensor stress, information acquisition, audits and native kernels |
| [es_run38/out/tables](es_run38/out/tables) | Results for 30 forecasting experiments and eight dispatch experiments, including the [registry](es_run38/out/tables/experiment_registry.csv) and [locked primary comparisons](es_run38/out/tables/locked_primary_first.csv) |
| [es_final](es_final), [es_improve](es_improve), [es_standard](es_standard) | Earlier implementations and configurations for document evidence, simulated dispatch, battery forecasting and matched baselines |
| [design/v2](design/v2), [outputs](outputs) | Historical analysis and registered protocol |
| [data/calce_replay](data/calce_replay) | Row-keyed primary replay data, recorded model inputs and archived reference predictions. Exogenous outcomes enter donor selection only after their historical release |
| [reporting](reporting) | Full-study rebuild, report tables and archive verification |
| [es_run38/source_versions.json](es_run38/source_versions.json) | NASA and CALCE source locations, original dataset hashes and full-study software versions |

## Restore the full archived experiment

The two original archives hold the trained weights, sensor prefixes, all prediction panels and historical output files. Place both ZIPs in an archive directory. The restoration command verifies their SHA-256 digests and creates a new directory. The full-study audit also needs SciPy.

```sh
python -m pip install scipy
python tools/prepare_study.py /path/to/archives ../study-replay
(cd ../study-replay && python reporting/verify_measurements.py)
make es_run38/cache/borrow.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/compare_kernel.py ../study-replay
```

Use the original filenames `EvidenceShift_38_Experiment_Reproduction.zip` and `EvidenceShift_38_Row_Predictions.zip`. The default restoration preserves the frozen training and source hashes. To run the experimental pipeline using the current optimized implementation, create a second working copy with `tools/prepare_study.py --optimized /path/to/archives ../study-replay-optimized`. For full rebuilding with checkpoints, install the full-study dependencies in [the environment record](es_run38/source_versions.json) and follow the [original rebuild instructions](README_KO.md) inside that working copy. With both restored directories available, run the pipeline comparison in a Python 3.12 environment with NumPy, pandas, DuckDB, SciPy, scikit-learn and CPU PyTorch:

```sh
python tools/compare_pipeline.py ../study-replay ../study-replay-optimized
```

Earlier studies have their own input bundles and requirements.

The published optimization was checked by replaying saved inputs and auditing stored outputs. Full retraining of the 38 registered experiments was outside this validation.
