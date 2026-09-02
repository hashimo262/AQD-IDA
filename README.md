# AQD-IDA experiments: Lorenz--96 and SHQG

This repository contains the AQD-IDA-specific experiment code for the
Lorenz--96 and spherical quasi-geostrophic (SHQG) experiments reported in the
accompanying paper.

The dynamical models and ensemble utilities are provided by the external
**DAJax: Data Assimilation with JAX** project:

- DAJax repository: https://github.com/leducvn/dajax

DAJax source code and model data are **not redistributed in this repository**.
Clone DAJax separately as described below. The AQD-IDA scripts automatically
use a checkout located at `external/dajax`.

The main experiment scripts are

```text
examples/lorenz96/active_query_ida_with_full_expected_gain.py
examples/shqg/shqg_aqd_ida.py
```

## 1. Installation

### 1.1 Clone DAJax

From the AQD-IDA repository root, clone DAJax into `external/dajax`:

```powershell
git clone https://github.com/leducvn/dajax.git external/dajax
```

The current DAJax documentation describes the project as research software
under active development, so its API may change. For long-term reproducibility,
record the DAJax commit used for a completed experiment and check out that same
revision when rerunning it.

### 1.2 Python environment

The current DAJax documentation lists Python 3.12+ and requires JAX, NumPy,
SciPy, xarray, netCDF4, and matplotlib. The AQD-IDA scripts additionally use
pandas and, for SHQG, `pyshtools` and Zarr. A combined dependency list is
provided in `requirements.txt`.

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

The requirements use CPU JAX by default. If GPU-enabled JAX is desired, follow
the installation instructions for the appropriate platform in the JAX/DAJax
documentation.

Check that DAJax and the required model classes are importable:

```powershell
python -c "import sys; sys.path.insert(0, 'external'); from dajax.models.lorenz96 import Lorenz96; from dajax.models.shqg import SHQG; from dajax.utils.ensemble import Ensemble; print('DAJax import OK')"
```

### 1.3 SHQG data

The SHQG model loads its static and initial-condition data from the DAJax
checkout. Before running the SHQG experiments, confirm that the following
upstream data directories are present:

```text
external/dajax/data/shqg/data_t63.zarr
external/dajax/data/shqg/test_t21_t31.zarr
```

These data are provided by the DAJax repository and are intentionally omitted
from this AQD-IDA archive.

### 1.4 External software attribution

This repository does not contain a copy of DAJax. The Lorenz--96 and SHQG
forecast models and the SHQG `Ensemble` utility are imported from DAJax. Please
acknowledge the DAJax project and follow its upstream citation guidance when
using these components:

https://github.com/leducvn/dajax

At the time this public package was prepared, the DAJax README stated that a
formal citation entry was still to be added. No third-party citation is
invented here.

Long-running experiments can be resumed without repeating completed runs. The
PowerShell loops below skip an experiment when `summary.csv` already exists in
its target output directory. If a run is interrupted before `summary.csv` is
written, remove the incomplete output directory before rerunning it.

---

## 2. General continuation rule

All long loops below use this pattern.

```powershell
$summary = Join-Path $outdir "summary.csv"
if (Test-Path $summary) {
 Write-Host "Skipping: summary already exists"
} else {
 Write-Host "Running experiment"
 python ... --output-dir $outdir
}
```

To continue after an interruption:

1. Open PowerShell.
2. Activate the correct environment.
3. Rerun the common-variable block.
4. Rerun the same loop.

Completed output directories will be skipped. Incomplete output directories should be deleted before rerunning.

---

## Part A. Lorenz--96 experiments

### A1. Lorenz--96 common variables

Activate the Lorenz environment and define the common variables.

```powershell
.\.venv\Scripts\Activate.ps1
$l96_script = ".\examples\lorenz96\active_query_ida_with_full_expected_gain.py"
$l96_methods = "fixed_threshold,random_threshold,median_threshold,curvature_threshold,active_query_curvature,active_query_logdet_greedy,active_query_logdet_greedy_nodup,active_query_expected_gain"
$l96_seeds = 10
$l96_seed_start = 0
$l96_ncycles = 14600
$l96_nspinup = 1460
$l96_nx = 40
$l96_nmember = 16
$l96_B = 12
$l96_sigma = "1.0"
$l96_forcing = "8.0"
$l96_dt = "0.05"
$l96_init_spread = "1.0"
$l96_abs_threshold = "1.0"
$l96_fixed_threshold = "1.0"
$l96_root = "results\lorenz96_b12"
$l96_inflations = @("1.00", "1.04", "1.08", "1.10", "1.12", "1.14", "1.16")
```

This block only assigns variables and finishes immediately. It is safe to rerun.

### A2. Lorenz--96 smoke test

Run a short test before launching the full sweeps.

```powershell
$outdir = "results\lorenz96_b12_smoke"
python $l96_script `
 --seeds 1 `
 --seed-start 0 `
 --ncycles 200 `
 --nspinup 200 `
 --nx $l96_nx `
 --nmember $l96_nmember `
 --obs-count $l96_B `
 --obs-sigma $l96_sigma `
 --inflation 1.08 `
 --methods $l96_methods `
 --absolute-thresholds $l96_abs_threshold `
 --fixed-threshold $l96_fixed_threshold `
 --forcing $l96_forcing `
 --dt $l96_dt `
 --init-spread $l96_init_spread `
 --output-dir $outdir
```

With `--seeds 1`, standard deviations can be `NaN`. This is expected.

### A3. Lorenz--96 inflation sweep

This run reproduces the main Lorenz--96 inflation tables for the fixed-threshold reference with `theta=1.0`, fixed-location adaptive-threshold variants, and lightweight AQD criteria.

```powershell
foreach ($inf in $l96_inflations) {
 $infTag = $inf.Replace(".", "p")
 $outdir = "$l96_root\inflation_alpha_$infTag"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping Lorenz inflation alpha=$inf : summary already exists"
 } else {
  Write-Host "Running Lorenz inflation alpha=$inf"
  python $l96_script `
   --seeds $l96_seeds `
   --seed-start $l96_seed_start `
   --ncycles $l96_ncycles `
   --nspinup $l96_nspinup `
   --nx $l96_nx `
   --nmember $l96_nmember `
   --obs-count $l96_B `
   --obs-sigma $l96_sigma `
   --inflation $inf `
   --methods $l96_methods `
   --absolute-thresholds $l96_abs_threshold `
   --fixed-threshold $l96_fixed_threshold `
   --forcing $l96_forcing `
   --dt $l96_dt `
   --init-spread $l96_init_spread `
   --output-dir $outdir
 }
}
```

Reported values are taken from `summary.csv` in each `inflation_alpha_\*` directory. The primary columns are `analysis_rmse_mean` and `analysis_spread_over_rmse_mean` or the corresponding spread/RMSE column in the generated summaries.

### A4. Lorenz--96 fixed-threshold sweep

This sweep evaluates the constant-threshold reference over

```text
theta in {-4, -2, 0, 1, 2, 4, 6}
```

and over the same inflation values. The paper reports, for each threshold, the best result over the tested inflation values.

```powershell
$l96_fixed_thresholds = @("-4", "-2", "0", "1", "2", "4", "6")
foreach ($theta in $l96_fixed_thresholds) {
 $thetaTag = $theta.Replace("-", "m").Replace(".", "p")
 foreach ($inf in $l96_inflations) {
  $infTag = $inf.Replace(".", "p")
  $outdir = "$l96_root\fixed_threshold_sweep\theta_$thetaTag\alpha_$infTag"
  $summary = Join-Path $outdir "summary.csv"
  if (Test-Path $summary) {
   Write-Host "Skipping Lorenz fixed threshold theta=$theta alpha=$inf : summary already exists"
  } else {
   Write-Host "Running Lorenz fixed threshold theta=$theta alpha=$inf"
   python $l96_script `
    --seeds $l96_seeds `
    --seed-start $l96_seed_start `
    --ncycles $l96_ncycles `
    --nspinup $l96_nspinup `
    --nx $l96_nx `
    --nmember $l96_nmember `
    --obs-count $l96_B `
    --obs-sigma $l96_sigma `
    --inflation $inf `
    --methods fixed_threshold `
    --fixed-threshold $theta `
    --forcing $l96_forcing `
    --dt $l96_dt `
    --init-spread $l96_init_spread `
    --output-dir $outdir
  }
 }
}
```

The best fixed-threshold reference reported for Lorenz--96 is obtained from this sweep.

### A5. Lorenz--96 full expected-gain validation

The full expected-gain criterion is much more expensive than the proxy. The paper evaluates it only at the high-performing inflation values

```text
alpha in {1.12, 1.14, 1.16}
```

Run both the proxy and the full criterion in the same output directories.

```powershell
$l96_full_eg_inflations = @("1.12", "1.14", "1.16")
$l96_eg_methods = "active_query_expected_gain,active_query_expected_gain_full"
foreach ($inf in $l96_full_eg_inflations) {
 $infTag = $inf.Replace(".", "p")
 $outdir = "$l96_root\expected_gain_full\alpha_$infTag"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping Lorenz full expected-gain alpha=$inf : summary already exists"
 } else {
  Write-Host "Running Lorenz full expected-gain alpha=$inf"
  python $l96_script `
   --seeds $l96_seeds `
   --seed-start $l96_seed_start `
   --ncycles $l96_ncycles `
   --nspinup $l96_nspinup `
   --nx $l96_nx `
   --nmember $l96_nmember `
   --obs-count $l96_B `
   --obs-sigma $l96_sigma `
   --inflation $inf `
   --methods $l96_eg_methods `
   --absolute-thresholds $l96_abs_threshold `
   --fixed-threshold $l96_fixed_threshold `
   --forcing $l96_forcing `
   --dt $l96_dt `
   --init-spread $l96_init_spread `
   --expected-gain-newton-iter 10 `
   --output-dir $outdir
 }
}
```

### A6. Lorenz--96 reference results

The completed Lorenz--96 runs should reproduce the following representative results:

- Best fixed-threshold reference: `theta=1.0`, `alpha=1.08`, analysis RMSE about `3.732`.
- Best fixed-location adaptive-threshold result: `Median-threshold`, `alpha=1.10`, analysis RMSE about `3.450`.
- Best lightweight AQD result: `AQD-EG proxy`, `alpha=1.16`, analysis RMSE about `2.110`.
- Full expected-gain validation: `AQD-EG full`, `alpha=1.16`, analysis RMSE about `2.097`, with much larger selection time than the proxy.

Small numerical differences can occur if the code, package versions, or random seed handling have changed.

---

## Part B. SHQG experiments

### B1. SHQG common variables

Activate the SHQG environment and define the common variables.

```powershell
.\.venv\Scripts\Activate.ps1
$shqg_script = ".\examples\shqg\shqg_aqd_ida.py"
$shqg_methods = "fixed_threshold,median_threshold,active_query_curvature,active_query_logdet_greedy,active_query_expected_gain"
$shqg_seeds = 5
$shqg_cycles = 3650
$shqg_spinup = 1460
$shqg_dawindow = 1
$shqg_base_nmember = 50
$shqg_base_B = 128
$shqg_base_sigma = "2.2053155816871683"
$shqg_base_inflation = "1.02"
$shqg_lat_stride = 4
$shqg_lon_stride = 4
$shqg_max_candidates = 2000
$shqg_root = "results\shqg"
```

This block only assigns variables and is safe to rerun.

### B2. SHQG smoke test

```powershell
python $shqg_script `
 --seeds 1 `
 --cycles 100 `
 --spinup-steps 200 `
 --dawindow 1 `
 --nmember 50 `
 --obs-count 128 `
 --obs-sigma 2.2053155816871683 `
 --inflation 1.02 `
 --methods $shqg_methods `
 --lat-stride 4 `
 --lon-stride 4 `
 --max-candidates 2000 `
 --output-dir $shqg_root\smoke
```

### B3. SHQG main representative run

The representative SHQG setting is

- seeds: 5, seeds `0,...,4`
- cycles: 3650
- spin-up steps: 1460
- DA window: 1 model step
- ensemble size: `N_e=50`
- query budget: `B=128`
- logistic noise scale: `sigma_o=2.2053155816871683`
- multiplicative inflation: `alpha=1.02`
- latitude/longitude stride: 4/4
- maximum candidate queries per cycle: 2000
```powershell
$outdir = "$shqg_root\main"
$summary = Join-Path $outdir "summary.csv"
if (Test-Path $summary) {
 Write-Host "Skipping SHQG main run: summary already exists"
} else {
 Write-Host "Running SHQG main run"
 python $shqg_script `
  --seeds $shqg_seeds `
  --cycles $shqg_cycles `
  --spinup-steps $shqg_spinup `
  --dawindow $shqg_dawindow `
  --nmember $shqg_base_nmember `
  --obs-count $shqg_base_B `
  --obs-sigma $shqg_base_sigma `
  --inflation $shqg_base_inflation `
  --methods $shqg_methods `
  --lat-stride $shqg_lat_stride `
  --lon-stride $shqg_lon_stride `
  --max-candidates $shqg_max_candidates `
  --output-dir $outdir
}
```

The `main/summary.csv` file contains the representative median-threshold and AQD entries. In the paper, the SHQG main fixed-threshold entry is taken from the fixed-threshold sweep below, not necessarily from the `fixed_threshold` row in `main/summary.csv`.

### B4. SHQG fixed-threshold sweep

The SHQG fixed-threshold reference is checked over

```text
theta in {-4, -2, 0, 2, 4}
```

under the representative configuration.

```powershell
$shqg_thresholds = @("-4", "-2", "0", "2", "4")
foreach ($theta in $shqg_thresholds) {
 $thetaTag = $theta.Replace("-", "m").Replace(".", "p")
 $outdir = "$shqg_root\fixed_threshold_sweep_theta_$thetaTag"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping SHQG fixed-threshold theta=$theta : summary already exists"
 } else {
  Write-Host "Running SHQG fixed-threshold theta=$theta"
  python $shqg_script `
   --seeds $shqg_seeds `
   --cycles $shqg_cycles `
   --spinup-steps $shqg_spinup `
   --dawindow $shqg_dawindow `
   --nmember $shqg_base_nmember `
   --obs-count $shqg_base_B `
   --obs-sigma $shqg_base_sigma `
   --inflation $shqg_base_inflation `
   --methods fixed_threshold `
   --fixed-threshold $theta `
   --lat-stride $shqg_lat_stride `
   --lon-stride $shqg_lon_stride `
   --max-candidates $shqg_max_candidates `
   --output-dir $outdir
 }
}
```

The main comparison in the paper uses the best fixed-threshold result from this sweep.

### B5. SHQG query-budget ablation

The budget ablation varies the number of binary threshold queries per assimilation cycle. The representative value `B=128` is already included in the main run, so the additional values are `32`, `64`, and `256`.

```powershell
$shqg_budgets = @("32", "64", "256")
foreach ($B in $shqg_budgets) {
 $outdir = "$shqg_root\ablation_budget_B_$B"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping SHQG budget B=$B : summary already exists"
 } else {
  Write-Host "Running SHQG budget B=$B"
  python $shqg_script `
   --seeds $shqg_seeds `
   --cycles $shqg_cycles `
   --spinup-steps $shqg_spinup `
   --dawindow $shqg_dawindow `
   --nmember $shqg_base_nmember `
   --obs-count $B `
   --obs-sigma $shqg_base_sigma `
   --inflation $shqg_base_inflation `
   --methods $shqg_methods `
   --lat-stride $shqg_lat_stride `
   --lon-stride $shqg_lon_stride `
   --max-candidates $shqg_max_candidates `
   --output-dir $outdir
 }
}
```

### B6. SHQG logistic-noise ablation

The logistic noise scale ablation varies `sigma_o`. The representative value `2.2053155816871683` is already included in the main run. The additional values are half and double of this value.

```powershell
$shqg_sigmas = @(
 "1.1026577908435842",
 "4.410631163374337"
)
foreach ($sigma in $shqg_sigmas) {
 $sigmaTag = $sigma.Replace(".", "p")
 $outdir = "$shqg_root\ablation_sigma_$sigmaTag"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping SHQG sigma=$sigma : summary already exists"
 } else {
  Write-Host "Running SHQG sigma=$sigma"
  python $shqg_script `
   --seeds $shqg_seeds `
   --cycles $shqg_cycles `
   --spinup-steps $shqg_spinup `
   --dawindow $shqg_dawindow `
   --nmember $shqg_base_nmember `
   --obs-count $shqg_base_B `
   --obs-sigma $sigma `
   --inflation $shqg_base_inflation `
   --methods $shqg_methods `
   --lat-stride $shqg_lat_stride `
   --lon-stride $shqg_lon_stride `
   --max-candidates $shqg_max_candidates `
   --output-dir $outdir
 }
}
```

### B7. SHQG ensemble-size ablation

The ensemble-size ablation varies `N_e`. The representative value `N_e=50` is already included in the main run, so the additional values are `25` and `100`.

```powershell
$shqg_members = @("25", "100")
foreach ($K in $shqg_members) {
 $outdir = "$shqg_root\ablation_nmember_$K"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping SHQG nmember=$K : summary already exists"
 } else {
  Write-Host "Running SHQG nmember=$K"
  python $shqg_script `
   --seeds $shqg_seeds `
   --cycles $shqg_cycles `
   --spinup-steps $shqg_spinup `
   --dawindow $shqg_dawindow `
   --nmember $K `
   --obs-count $shqg_base_B `
   --obs-sigma $shqg_base_sigma `
   --inflation $shqg_base_inflation `
   --methods $shqg_methods `
   --lat-stride $shqg_lat_stride `
   --lon-stride $shqg_lon_stride `
   --max-candidates $shqg_max_candidates `
   --output-dir $outdir
 }
}
```

### B8. Optional SHQG inflation ablation

The paper reports ablations for query budget, ensemble size, and logistic noise scale. The following inflation ablation is optional and is not included in the main reported results.

```powershell
$shqg_inflations = @("1.00", "1.05", "1.08")
foreach ($inf in $shqg_inflations) {
 $outdir = "$shqg_root\ablation_inflation_$inf"
 $summary = Join-Path $outdir "summary.csv"
 if (Test-Path $summary) {
  Write-Host "Skipping SHQG inflation alpha=$inf : summary already exists"
 } else {
  Write-Host "Running SHQG inflation alpha=$inf"
  python $shqg_script `
   --seeds $shqg_seeds `
   --cycles $shqg_cycles `
   --spinup-steps $shqg_spinup `
   --dawindow $shqg_dawindow `
   --nmember $shqg_base_nmember `
   --obs-count $shqg_base_B `
   --obs-sigma $shqg_base_sigma `
   --inflation $inf `
   --methods $shqg_methods `
   --lat-stride $shqg_lat_stride `
   --lon-stride $shqg_lon_stride `
   --max-candidates $shqg_max_candidates `
   --output-dir $outdir
 }
}
```

### B9. SHQG reference results

The completed SHQG runs should reproduce the following representative results:

- Best fixed-threshold reference: analysis RMSE about `0.9255` in the representative setting.
- Median-threshold: analysis RMSE about `0.4178`.
- AQD-EG proxy: analysis RMSE about `0.2669`.
- AQD-curvature: analysis RMSE about `0.1937`.
- AQD-log-det: analysis RMSE about `0.1945`.

For the budget ablation, the paper also reports query-selection times. In the completed runs, AQD-log-det selection time grows strongly with `B`, while AQD-curvature remains nearly constant over the tested budgets.

---

## 3. Method names used in the paper

The paper uses the following compact names:

- `Fixed-threshold`: fixed-location, constant-threshold reference.
- `Median-threshold`: fixed-location threshold adaptation using the forecast median.
- `AQD-curvature`: AQD using the curvature--variance proxy.
- `AQD-log-det`: AQD using the log-det greedy criterion.
- `AQD-log-det-no-dup`: no-duplicate variant of AQD-log-det used in the Lorenz--96 study.
- `AQD-EG proxy`: AQD using the lightweight expected-gain proxy.
- `AQD-EG full`: full expected-gain criterion, used only where explicitly evaluated.

The corresponding script method names are:

| Paper name | Script method name |
|---|---|
| Fixed-threshold | `fixed_threshold` |
| Random-threshold | `random_threshold` |
| Median-threshold | `median_threshold` |
| Curvature-threshold | `curvature_threshold` |
| AQD-curvature | `active_query_curvature` |
| AQD-log-det | `active_query_logdet_greedy` |
| AQD-log-det-no-dup | `active_query_logdet_greedy_nodup` |
| AQD-EG proxy | `active_query_expected_gain` |
| AQD-EG full | `active_query_expected_gain_full` |
---

## 4. Output interpretation

Each run writes files such as

```text
summary.csv
per_seed_summary.csv
summary.json
run_info.json
```

Some scripts also write time-series arrays and diagnostic figures. Common summary columns include:

- `forecast_rmse_mean`: mean forecast RMSE over seeds.
- `forecast_rmse_std`: standard deviation of forecast RMSE across seeds.
- `analysis_rmse_mean`: mean analysis RMSE over seeds; this is the primary accuracy metric.
- `analysis_rmse_std`: standard deviation of analysis RMSE across seeds.
- `analysis_spread_over_rmse_mean`: spread/RMSE calibration diagnostic, when reported.
- `improvement_mean`: forecast-to-analysis improvement within a method, not cross-method improvement over a baseline.
- `selection_time_ms_mean`: average query-selection or query-assembly time per assimilation cycle.
- `unique_locations_mean`: average number of unique selected locations, when reported.
- `seeds`: number of seeds included in the summary.

When a mean looks unusual, inspect `per_seed_summary.csv`. This is useful for diagnosing unstable seeds or outliers.

---

## 5. Recommended run order

A practical run order is:

1. Lorenz--96 smoke test.
2. Lorenz--96 inflation sweep.
3. Lorenz--96 fixed-threshold sweep.
4. Lorenz--96 full expected-gain validation.
5. SHQG smoke test.
6. SHQG main representative run.
7. SHQG fixed-threshold sweep.
8. SHQG budget ablation.
9. SHQG logistic-noise ablation.
10. SHQG ensemble-size ablation.
11. Optional SHQG inflation ablation.

If computation time is limited, prioritize the main representative runs, the fixed-threshold sweeps, and the ablations and tables reported in the paper.
