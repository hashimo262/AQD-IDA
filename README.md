# AQD-IDA

**Forecast-Ensemble-Based Active Binary-Threshold Query Design for Interval Data Assimilation**  
Wataru Hashimoto, Kazumune Hashimoto, and Haru Kuroki

Active Query Design for Interval Data Assimilation (AQD-IDA) uses a forecast ensemble to select observation targets and thresholds before binary responses are acquired. The experiments use Interval Data Assimilation (IDA), introduced by [Duc, Hiura, and Sawada (2026)](https://doi.org/10.1029/2026MS005839), to assimilate the responses together with numerical observations.

The experiments use the Lorenz–96 and three-level spherical quasi-geostrophic (SHQG) models. [DAJax](https://github.com/leducvn/dajax) provides the dynamical models, ensemble utilities and SHQG input data. These components are distributed separately. You can explore the archived results without downloading DAJax.

## Quick start

Use a fresh environment. The short integration tests were performed with Python 3.12 on Linux, CPU only. Run the commands below from the folder containing `run.py`. On Windows, use a short working path such as `C:\AQD` to allow room for nested output folders.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py tables
.\.venv\Scripts\python.exe run.py figures
```

### Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py tables
python run.py figures
```

Below, `python` denotes the environment's interpreter. In PowerShell, use `.\.venv\Scripts\python.exe` if the environment is inactive.

## Explore the archived results

These commands export CSV summaries and PDF plots without running the models.

```bash
python run.py tables
python run.py figures
```

Each experiment has a named output in `tables_generated/archive/` and `figures_generated/archive/`. To select one, add `--experiment` followed by its name.

| Experiment | Description |
| --- | --- |
| `l96-main` | Comparison of assimilation accuracy across different numerical observation coverages, with and without localization |
| `l96-dependent` | Effect of accounting for conditional dependence between binary observations in query design |
| `l96-inflation` | Sensitivity to multiplicative inflation with and without localization |
| `shqg-main` | Comparison of assimilation accuracy across different numerical observation coverages, with and without localization |
| `shqg-budget` | Sensitivity to the binary query budget |
| `shqg-noise` | Sensitivity to binary observation noise |
| `shqg-ensemble` | Sensitivity to ensemble size |
| `shqg-inflation` | Sensitivity to multiplicative inflation at different ensemble sizes |

The localized SHQG archive contains rounded means only. Confidence intervals are unavailable for this subset. The incomplete numerical-only group at 1% coverage is omitted.

## Run a simulation

From the repository root, clone DAJax once and run the checks. The launcher loads DAJax from `external/dajax`.

```bash
git clone https://github.com/leducvn/dajax.git external/dajax
python run.py check
```

Preview the workload before starting a long run. The example uses two workers.

```bash
python run.py plan --experiment shqg-budget
python run.py run --experiment shqg-budget --workers 2
python run.py figures --source fresh --experiment shqg-budget
```

Numerical results may vary across computing environments due to differences in floating-point arithmetic, numerical libraries and hardware.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for experiment settings, restart instructions and output conventions. [PROVENANCE.md](PROVENANCE.md) describes the source code, reference data and verification environment. Citation metadata is in [CITATION.cff](CITATION.cff).

## Acknowledgments

Please acknowledge [DAJax](https://github.com/leducvn/dajax) and follow its citation guidance when using its models and utilities. For the IDA method, see Duc, L., N. Hiura, and Y. Sawada (2026), [Interval data assimilation: A data assimilation scheme where all observations are intervals](https://doi.org/10.1029/2026MS005839), *Journal of Advances in Modeling Earth Systems*.
