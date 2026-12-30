# Code and data provenance

## Implementation

- [DAJax](https://github.com/leducvn/dajax) provides Lorenz96, SHQG, Ensemble and the SHQG input fields. Obtain the source and data separately as described in the README. The two stores are `external/dajax/data/shqg/data_t63.zarr` and `external/dajax/data/shqg/test_t21_t31.zarr`. Preserve the Zarr metadata.
- The IDA update follows [Duc, Hiura, and Sawada (2026)](https://doi.org/10.1029/2026MS005839). The AQD-IDA scripts select queries and implement the mixed-observation experiments.
- `experiments/lorenz96/run_final_alpha.py` runs the two main configurations and calls `run_dependent_alpha.py` for correlated errors. The dependent worker permits the parent launcher's log and manifest while protecting existing results. `aqd_design.py` implements selection and `paired_copula.py` handles dependent pairs.
- `experiments/shqg/run_shqg_both.py` combines both main configurations with the budget and noise study. Its fixed-target selector is `fixed_panel` in `shqg_source/AQD_IDA/examples/shqg/shqg_mixed.py`. For budgets 32 and 64 the level and position are held fixed and the component index is floor(position / 4) modulo 2, with zero-based positions. The full catalogue has 768 targets and 6,912 candidate pairs. The file `fixed_u_m10_30_v_m10_10_N9.npz` supplies the nine thresholds per component.
- Some modules retain historical names because their model, initialization or update functions are imported by the current entry points. Use the root launcher to reproduce the manuscript settings.
- Short tests used Python 3.12 on Linux, JAX/JAXlib 0.12.2, NumPy 2.6.0, SciPy 1.18.1, pandas 2.2.3, xarray 2025.1.2, Zarr 2.18.7, numcodecs 0.15.2 and pyshtools 4.14.1. These describe the verification environment. Original experiment environments may differ. Timing depends on hardware, threading and load.

## Reference files under results_snapshots

| Location | Data and use |
| --- | --- |
| lorenz96/INDEPENDENT_* | 720 seed records and 72 means |
| lorenz96/DEPENDENT_* | 300 correlated runs, 180 references drawn from the independent runs, summary statistics and paired differences |
| lorenz96/inflation_* | 840 multiplicative inflation records. |
| shqg/results_shqg_final_alpha101/ | 100 nonlocalized seed records and 20 means |
| shqg/LOCAL_ROUNDED.csv | Localized means transcribed at published precision. The missing numerical-only 1% result is blank. No seed-level values or uncertainty estimates were reconstructed. |
| shqg/results_budget_noise_alpha101/ | 125 distinct trials. Twenty replacement records for fixed targets at budgets 32 and 64 were checked against the complete cycle traces and included before reaggregation. Shared baselines occur in multiple panels. |
| shqg/archived_ensemble_inflation/ | 300 seed records across ensemble sizes and inflation factors. The figures compute mean spread divided by mean RMSE. |

The archived records retain their original model identifiers and source hashes. A new run computes its own source identity. Snapshot CSVs do not act as simulation checkpoints. The archive excludes logs, runtime caches and full trajectories. The tests in `tools/verify_results.py` recompute means from the stored seed-level data. The separately transcribed localized SHQG summary is excluded from this test.

## Attribution

See CITATION.cff for the study authors and repository. For the separately obtained DAJax software and data, consult the upstream terms and citation guidance.
