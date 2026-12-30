# Running AQD-IDA experiments

Follow the [setup instructions](README.md#quick-start) and use the repository root as the working directory. All commands use the Python interpreter from that environment.

## External models

The archive export commands work without DAJax. Before running checks or model integrations, install Git and obtain DAJax once from the project root.

```bash
git clone https://github.com/leducvn/dajax.git external/dajax
git -C external/dajax rev-parse HEAD
```

Record the printed commit with your results. The original upstream commit for the archived experiments is unknown. The launcher sets the import path for child processes. Use a fresh working directory when switching DAJax versions, as the experiment caches do not track changes in the external checkout. The expected data paths are listed in [PROVENANCE.md](PROVENANCE.md).

## Checks

```bash
python run.py check
python run.py smoke --workers 2
```

The first command checks the archived means, selection calculations and fixed-target allocation. The second runs short integrations of both models. Smoke outputs are separate from full runs.

## Experiment commands

Use `plan` to count pending trials. Replace it with `run` to integrate or `collect` to rebuild summaries from existing trials. Each command below starts a full experiment.

| Command | Trials from an empty directory |
| --- | ---: |
| `python run.py run --experiment l96-main --workers 2` | 720 |
| `python run.py run --experiment l96-dependent --workers 2` | 360 including 60 independent references |
| `python run.py run --experiment l96-inflation --workers 2` | 840 |
| `python run.py run --experiment shqg-main --workers 2` | 200 |
| `python run.py run --experiment shqg-budget --workers 2` | 85 |
| `python run.py run --experiment shqg-noise --workers 2` | 65 |
| `python run.py run --experiment shqg-ensemble --workers 2` | 75 |
| `python run.py run --experiment shqg-inflation --workers 2` | 300 |

Omitting `--experiment` selects all experiments. A full run is computationally expensive. Counts overlap because compatible independent references and SHQG baselines are shared. The Lorenz–96 inflation sweep uses separate storage. Some launchers report the size of the entire grid alongside the selected count. The pending count applies to the selection. Plans do not run the models.

## Experimental settings

- **Lorenz–96.** Seeds 100–109, 14,600 cycles, final 7,300 evaluated, budget 12. Numerical coverage ranges from 50% to 100%. Without localization, K = 50 and inflation = 1.020. With localization, K = 20, R = 4 and inflation = 1.015. The dependent experiments use 50% and 70% coverage without localization. The zero-correlation reference reuses independent runs.
- **SHQG.** Seeds 0–4, 3,650 cycles, final 1,825 evaluated. Numerical coverage is 1%, 4%, 16% or 32%. The main budget is 128. Without localization, K = 50 and inflation = 1.010. With localization, K = 20, R = 4,000 km and inflation = 1.020. The logistic scale is stored as 2.2053 m/s for the nominal 4 m/s standard deviation.
- **SHQG budget sweep.** Both fixed-target methods use equal counts of zonal and meridional wind targets at budgets 32, 64, 128 and 256. A target includes component, layer and horizontal location. The 256-query configuration revisits horizontal locations using distinct targets.
- **SHQG ensemble sweep.** The ensemble-size comparison uses (K, inflation) = (20, 1.020), (50, 1.010), (100, 1.005). The inflation sweep uses the ratio of mean spread to mean RMSE.


The Lorenz–96 inflation grid runs from 1.000 to 1.030 in steps of 0.005 at 50% numerical coverage. The four SHQG sensitivity experiments use 4% numerical coverage without localization. The inflation sweep uses 1.005, 1.010, 1.015 and 1.020. The noise sweep varies the logistic scale by factors of 0.5, 1 and 2. Exported noise summaries give both the scale and the corresponding standard deviation in m/s.

## Collect and export

```bash
python run.py collect --experiment l96-main
python run.py tables --experiment l96-main --source fresh
python run.py figures --experiment l96-main --source fresh
```

A run also updates its summaries. Shared summaries may include other completed groups. The export commands select only the requested experiment. The default source is `archive` under `results_snapshots/`. Choose `fresh` to read only your generated summaries. Outputs are named by experiment under `tables_generated/<source>/` and `figures_generated/<source>/`. CSV summaries use one row per condition and method. Blank fields indicate unavailable statistics.

Bulk exports skip unavailable fresh experiments and report skips. An explicit incomplete selection fails except for the documented localized SHQG group at 1% coverage. Check the console for the files written by the current invocation. Previous exports can remain on disk.

## Restart and numerical variation

`results_snapshots/` contains the reference CSVs. Generated results go under `experiments/<model>/results*/`. Rerunning the same command reuses compatible completed trials there. If interrupted, check that all workers have stopped before removing any stale RUNNING.lock. A partially completed trial may restart from the beginning. The launchers validate configurations and reject incompatible results.

Use one launcher at a time in each working directory. The default is one worker. Increase the number only if sufficient memory is available. After an incomplete SHQG run, inspect the failure reports and individual logs. Keep checkpoints from different source versions in separate extractions. Archived summaries are for analysis and cannot resume integrations.

Roundoff differences may accumulate during sequential assimilation. Compare aggregate statistics across seeds and check the settings, completion counts and software environment when investigating differences. Runtime depends on hardware and system load.
