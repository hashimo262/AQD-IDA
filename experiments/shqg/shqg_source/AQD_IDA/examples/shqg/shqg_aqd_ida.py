#!/usr/bin/env python3
"""Active Query Design for Interval Data Assimilation on the DAJax SHQG model.

The experiment applies binary-threshold query selection to physical SHQG wind
fields (u, v). Query selection, the ensemble-subspace logistic IDA update, and
diagnostics are implemented in this file, while SHQG time integration and
model-to-physical transformations are handled by the repository model code.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# Make source tree importable as `dajax` when not installed.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dajax.models.shqg import SHQG, Config, State, Param
from dajax.utils.ensemble import Ensemble


@dataclass
class QueryBatch:
    var: np.ndarray        # 0 = u, 1 = v
    lev: np.ndarray        # level index
    lat: np.ndarray        # latitude index
    lon: np.ndarray        # longitude index
    thresholds: np.ndarray # threshold for each query
    name: str


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_noise(rng, shape, scale):
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=shape)
    return scale * np.log(u / (1.0 - u))


def tree_flatten_q(state: State) -> np.ndarray:
    return np.asarray(state.q).reshape(state.q.shape[0], -1)


def tree_from_flat_q(q_flat: np.ndarray, shape) -> State:
    return State(q=jnp.asarray(q_flat.reshape(shape)))


def ensemble_mean_X_q(state: State) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    q = np.asarray(state.q)
    shape = q.shape
    K = q.shape[0]
    q_flat = q.reshape(K, -1)
    mean = q_flat.mean(axis=0)
    X = ((q_flat - mean) / math.sqrt(K - 1)).T  # D x K
    return mean, X, shape


def sym_inv_sqrt(A, jitter=1e-8):
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, jitter)
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def get_uv_arrays(phy) -> Tuple[np.ndarray, np.ndarray]:
    return np.asarray(phy.u), np.asarray(phy.v)


def obs_values_from_phy(phy, q: QueryBatch) -> np.ndarray:
    u, v = get_uv_arrays(phy)
    vals = np.empty(len(q.thresholds), dtype=float)
    for j in range(len(vals)):
        arr = u if q.var[j] == 0 else v
        vals[j] = arr[q.lev[j], q.lat[j], q.lon[j]]
    return vals


def obs_values_ens_from_phy(phy, q: QueryBatch) -> np.ndarray:
    u, v = get_uv_arrays(phy)  # K x nlev x nlat x nlon
    K = u.shape[0]
    vals = np.empty((K, len(q.thresholds)), dtype=float)
    for j in range(len(q.thresholds)):
        arr = u if q.var[j] == 0 else v
        vals[:, j] = arr[:, q.lev[j], q.lat[j], q.lon[j]]
    return vals


def build_candidate_table(phy_ens, lat_stride=4, lon_stride=4, levels=(0, 1, 2), quantiles=(0.25, 0.5, 0.75), max_candidates=None, rng=None):
    """Build candidate queries from forecast physical ensemble."""
    u, v = get_uv_arrays(phy_ens)  # K,nlev,nlat,nlon
    K, nlev, nlat, nlon = u.shape
    rows = []
    vals_list = []
    for var_id, arr in [(0, u), (1, v)]:
        for lev in levels:
            if lev >= nlev:
                continue
            for la in range(0, nlat, lat_stride):
                for lo in range(0, nlon, lon_stride):
                    vals = arr[:, lev, la, lo]
                    qs = np.quantile(vals, quantiles)
                    for theta in qs:
                        rows.append((var_id, lev, la, lo, float(theta)))
                        vals_list.append(vals)
    if max_candidates is not None and len(rows) > max_candidates:
        assert rng is not None
        idx = rng.choice(len(rows), size=max_candidates, replace=False)
        rows = [rows[i] for i in idx]
        vals_list = [vals_list[i] for i in idx]
    table = np.asarray(rows, dtype=float)
    vals = np.stack(vals_list, axis=1) if vals_list else np.zeros((K, 0))
    return table, vals


def query_from_rows(rows, name):
    rows = np.asarray(rows)
    return QueryBatch(
        var=rows[:, 0].astype(int),
        lev=rows[:, 1].astype(int),
        lat=rows[:, 2].astype(int),
        lon=rows[:, 3].astype(int),
        thresholds=rows[:, 4].astype(float),
        name=name,
    )


def fixed_locations(phy_ens, obs_count, threshold=0.0):
    u, _ = get_uv_arrays(phy_ens)
    _, nlev, nlat, nlon = u.shape
    # Spread fixed observations over u/v, levels, and grid.
    rows = []
    grid_lats = np.linspace(0, nlat - 1, int(np.ceil(np.sqrt(obs_count))), dtype=int)
    grid_lons = np.linspace(0, nlon - 1, int(np.ceil(np.sqrt(obs_count))), dtype=int)
    for la in grid_lats:
        for lo in grid_lons:
            var_id = len(rows) % 2
            lev = (len(rows) // 2) % nlev
            rows.append((var_id, lev, la, lo, threshold))
            if len(rows) >= obs_count:
                break
        if len(rows) >= obs_count:
            break
    return query_from_rows(rows, "fixed_threshold")


def select_queries(method, phy_ens, state_f: State, obs_count, obs_sigma, rng, lat_stride, lon_stride, quantiles, max_candidates, fixed_threshold=0.0):
    cand_rows, cand_vals = build_candidate_table(
        phy_ens, lat_stride=lat_stride, lon_stride=lon_stride, quantiles=quantiles,
        max_candidates=max_candidates, rng=rng
    )
    C = len(cand_rows)

    if method == "fixed_threshold":
        return fixed_locations(phy_ens, obs_count, threshold=fixed_threshold)
    if method == "median_threshold":
        q = fixed_locations(phy_ens, obs_count, threshold=0.0)
        vals = obs_values_ens_from_phy(phy_ens, q)
        q.thresholds[:] = np.median(vals, axis=0)
        q.name = "median_threshold"
        return q
    if method == "random_threshold":
        idx = rng.choice(C, size=obs_count, replace=False)
        return query_from_rows(cand_rows[idx], "random_threshold")

    z = (cand_vals - cand_rows[:, 4][None, :]) / obs_sigma
    curv = (sigmoid(z) * (1 - sigmoid(z))).mean(axis=0)
    var = cand_vals.var(axis=0, ddof=1)
    score = var * curv / (obs_sigma ** 2)

    if method == "active_query_curvature":
        idx = np.argsort(score)[-obs_count:][::-1]
        return query_from_rows(cand_rows[idx], "active_query_curvature")

    # Build ensemble-space sensitivities from observation anomalies.
    K = cand_vals.shape[0]
    H_anom = ((cand_vals - cand_vals.mean(axis=0, keepdims=True)) / math.sqrt(K - 1)).T  # C x K
    A_dirs = H_anom / obs_sigma
    weights = curv  # without sigma^{-2}; A_dirs already contains sigma^{-1}
    _, Xq, _ = ensemble_mean_X_q(state_f)
    G = Xq.T @ Xq

    if method == "active_query_expected_gain":
        y_norm = np.sum(A_dirs * A_dirs, axis=1)
        gy = np.einsum("ci,ij,cj->c", A_dirs, G, A_dirs)
        gain = weights * gy / (1.0 + weights * y_norm + 1e-12)
        idx = np.argsort(gain)[-obs_count:][::-1]
        return query_from_rows(cand_rows[idx], "active_query_expected_gain")

    if method in ("active_query_logdet_greedy", "active_query_logdet_greedy_nodup"):
        no_dup = method.endswith("_nodup")
        Ainv = np.eye(K)
        remaining = np.ones(C, dtype=bool)
        chosen = []
        used_loc = set()
        for _ in range(obs_count):
            VA = A_dirs @ Ainv
            quad = np.sum(VA * A_dirs, axis=1)
            gain = np.log1p(np.maximum(weights, 0.0) * np.maximum(quad, 0.0))
            gain[~remaining] = -np.inf
            if no_dup:
                for j in range(C):
                    loc = tuple(cand_rows[j, :4].astype(int))
                    if loc in used_loc:
                        gain[j] = -np.inf
            j = int(np.argmax(gain))
            if not np.isfinite(gain[j]):
                break
            chosen.append(j)
            remaining[j] = False
            used_loc.add(tuple(cand_rows[j, :4].astype(int)))
            a = A_dirs[j]
            w = max(float(weights[j]), 0.0)
            denom = 1.0 + w * (a @ Ainv @ a)
            if denom > 1e-12 and w > 0:
                Ainv = Ainv - (w * (Ainv @ np.outer(a, a) @ Ainv)) / denom
        return query_from_rows(cand_rows[np.asarray(chosen)], method)

    raise ValueError(f"Unknown method {method}")


def ida_binary_update_model_space(state_f: State, phy_f, q: QueryBatch, signs, obs_sigma, inflation=1.02, newton_iter=8) -> State:
    K = state_f.q.shape[0]
    mean_q, Xq, shape = ensemble_mean_X_q(state_f)
    h_vals = obs_values_ens_from_phy(phy_f, q)  # K x m
    h_mean = h_vals.mean(axis=0)
    H_anom = ((h_vals - h_mean[None, :]) / math.sqrt(K - 1)).T  # m x K

    Y = (signs[:, None] * H_anom) / obs_sigma
    c = signs * (h_mean - q.thresholds) / obs_sigma

    w = np.zeros(K)
    for _ in range(newton_iter):
        z = Y @ w + c
        s = sigmoid(z)
        grad = w - Y.T @ (1.0 - s)
        D = s * (1.0 - s)
        H = np.eye(K) + Y.T @ (D[:, None] * Y)
        step = np.linalg.solve(H + 1e-8 * np.eye(K), grad)
        w = w - step
        if np.linalg.norm(step) < 1e-5:
            break

    z = Y @ w + c
    s = sigmoid(z)
    D = s * (1.0 - s)
    H = np.eye(K) + Y.T @ (D[:, None] * Y)

    mean_a = mean_q + Xq @ w
    Tmat = sym_inv_sqrt(H) * inflation
    X_a = Xq @ Tmat
    q_members = mean_a[None, :] + math.sqrt(K - 1) * X_a.T
    # recentre to avoid small numerical shifts
    q_members = q_members - q_members.mean(axis=0, keepdims=True) + mean_a[None, :]
    return tree_from_flat_q(q_members, shape)


def physical_rmse(phy_mean, phy_truth) -> float:
    du = np.asarray(phy_mean.u) - np.asarray(phy_truth.u)
    dv = np.asarray(phy_mean.v) - np.asarray(phy_truth.v)
    return float(np.sqrt(0.5 * (np.mean(du ** 2) + np.mean(dv ** 2))))


def phy_mean(phy_ens):
    return type(phy_ens)(u=jnp.asarray(np.asarray(phy_ens.u).mean(axis=0)),
                         v=jnp.asarray(np.asarray(phy_ens.v).mean(axis=0)))


def run_one(method, seed, args, nature, model, ensemble, law, outdir=None):
    rng = np.random.default_rng(seed + 1000)
    key = jax.random.PRNGKey(seed)
    key, key0, key1, key2 = jax.random.split(key, 4)

    # Parameter ensemble with no additional model-error perturbation.
    param = ensemble.random_param(key0, law, noise_scale=0.0)

    truth = nature.default_state(law)
    truth = nature.random_state(key1, law, truth, noise_scale=args.truth_noise)
    if args.spinup_steps > 0:
        truth, _ = nature.integrate(truth, law, args.spinup_steps)

    ens = ensemble.random_state(key2, param, truth, noise_scale=args.init_noise)

    records = []
    selected_counts = None
    fixed_location_mask = None

    for cycle in range(args.cycles):
        truth, _ = nature.integrate(truth, law, args.dawindow)
        ens_f, _ = ensemble.integrate(ens, param, args.dawindow)

        phy_truth = nature.mod2phy(truth, law)
        phy_f = ensemble.mod2phy(ens_f, param)
        forecast_rmse = physical_rmse(phy_mean(phy_f), phy_truth)

        if args.save_spatial_diagnostics and selected_counts is None:
            u_f, _ = get_uv_arrays(phy_f)
            _, nlev, nlat, nlon = u_f.shape
            selected_counts = np.zeros((2, nlev, nlat, nlon), dtype=np.int64)
            fixed_location_mask = np.zeros((2, nlev, nlat, nlon), dtype=np.int64)

        t0 = time.perf_counter()
        q = select_queries(
            method, phy_f, ens_f, args.obs_count, args.obs_sigma, rng,
            args.lat_stride, args.lon_stride, args.quantiles, args.max_candidates,
            fixed_threshold=args.fixed_threshold
        )
        selection_ms = 1000.0 * (time.perf_counter() - t0)

        if args.save_spatial_diagnostics:
            for var_id, lev, la, lo in zip(q.var, q.lev, q.lat, q.lon):
                var_id = int(var_id)
                lev = int(lev)
                la = int(la)
                lo = int(lo)
                selected_counts[var_id, lev, la, lo] += 1
                if method in ("fixed_threshold", "median_threshold", "random_threshold"):
                    fixed_location_mask[var_id, lev, la, lo] = 1

        truth_vals = obs_values_from_phy(phy_truth, q)
        noisy = truth_vals + logistic_noise(rng, truth_vals.shape, args.obs_sigma)
        signs = np.where(noisy >= q.thresholds, 1.0, -1.0)

        ens = ida_binary_update_model_space(ens_f, phy_f, q, signs, args.obs_sigma,
                                            inflation=args.inflation, newton_iter=args.newton_iter)

        phy_a = ensemble.mod2phy(ens, param)
        analysis_rmse = physical_rmse(phy_mean(phy_a), phy_truth)

        records.append({
            "method": method,
            "seed": seed,
            "cycle": cycle,
            "forecast_rmse": forecast_rmse,
            "analysis_rmse": analysis_rmse,
            "improvement": forecast_rmse - analysis_rmse,
            "selection_time_ms": selection_ms,
            "threshold_mean": float(np.mean(q.thresholds)) if len(q.thresholds) else np.nan,
            "outcome_true_rate": float(np.mean(signs > 0)) if len(signs) else np.nan,
            "n_queries": int(len(q.thresholds)),
            "unique_locations": int(len(set(zip(q.var, q.lev, q.lat, q.lon)))),
        })
    if args.save_spatial_diagnostics and outdir is not None and selected_counts is not None:
        total = int(selected_counts.sum())
        if total > 0:
            selected_frequency = selected_counts.astype(float) / float(total)
        else:
            selected_frequency = selected_counts.astype(float)
        np.savez(
            Path(outdir) / f"spatial_{method}_seed{seed}.npz",
            selected_counts=selected_counts,
            selected_frequency=selected_frequency,
            fixed_location_mask=fixed_location_mask,
            method=method,
            seed=seed,
            total_queries=total,
        )

    return pd.DataFrame(records)


def summarize(df):
    rows = []
    for method, g in df.groupby("method"):
        ncycles = int(g["cycle"].max()) + 1
        last = g[g["cycle"] >= ncycles // 2]
        per_seed = last.groupby("seed").agg(
            forecast_rmse=("forecast_rmse", "mean"),
            analysis_rmse=("analysis_rmse", "mean"),
            improvement=("improvement", "mean"),
            selection_time_ms=("selection_time_ms", "mean"),
            unique_locations=("unique_locations", "mean"),
        ).reset_index()
        rows.append({
            "method": method,
            "forecast_rmse_mean": per_seed["forecast_rmse"].mean(),
            "forecast_rmse_std": per_seed["forecast_rmse"].std(ddof=1),
            "analysis_rmse_mean": per_seed["analysis_rmse"].mean(),
            "analysis_rmse_std": per_seed["analysis_rmse"].std(ddof=1),
            "improvement_mean": per_seed["improvement"].mean(),
            "improvement_std": per_seed["improvement"].std(ddof=1),
            "selection_time_ms_mean": per_seed["selection_time_ms"].mean(),
            "unique_locations_mean": per_seed["unique_locations"].mean(),
            "seeds": int(per_seed["seed"].nunique()),
        })
    return pd.DataFrame(rows).sort_values("analysis_rmse_mean")


def make_plots(df, summary, outdir):
    outdir = Path(outdir)
    methods = list(summary["method"])
    # RMSE cycle plot
    plt.figure(figsize=(10, 5.5))
    for method in methods:
        g = df[df.method == method]
        piv = g.pivot(index="seed", columns="cycle", values="analysis_rmse")
        mean = piv.mean(axis=0)
        std = piv.std(axis=0)
        x = mean.index.values
        plt.plot(x, mean.values, label=method)
        plt.fill_between(x, mean.values - std.values, mean.values + std.values, alpha=0.15)
    plt.xlabel("DA cycle")
    plt.ylabel("physical wind analysis RMSE")
    plt.title("SHQG AQD-IDA: analysis RMSE over cycles")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "analysis_rmse_over_cycles.png", dpi=200)
    plt.close()

    # bar
    plt.figure(figsize=(9, 4.8))
    x = np.arange(len(summary))
    plt.bar(x, summary["analysis_rmse_mean"], yerr=summary["analysis_rmse_std"], capsize=4)
    plt.xticks(x, summary["method"], rotation=25, ha="right")
    plt.ylabel("last-half analysis RMSE")
    plt.title("SHQG AQD-IDA: last-half RMSE")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "summary_rmse_bar.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    plt.bar(x, summary["selection_time_ms_mean"])
    plt.xticks(x, summary["method"], rotation=25, ha="right")
    plt.ylabel("query selection time [ms]")
    plt.title("SHQG AQD-IDA: selection time")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "selection_time_bar.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-list", type=int, nargs="*", default=None,
                        help="Optional explicit seed list, e.g., --seed-list 5 6 7 8 9. Overrides --seeds when provided.")
    parser.add_argument("--methods", type=str, default="fixed_threshold,median_threshold,active_query_curvature,active_query_logdet_greedy,active_query_expected_gain")
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--spinup-steps", type=int, default=2)
    parser.add_argument("--dawindow", type=int, default=1)
    parser.add_argument("--nmember", type=int, default=12)
    parser.add_argument("--obs-count", type=int, default=16)
    parser.add_argument("--obs-sigma", type=float, default=4.0)
    parser.add_argument("--inflation", type=float, default=1.02)
    parser.add_argument("--fixed-threshold", type=float, default=0.0,
                        help="Constant absolute threshold used by method=fixed_threshold.")
    parser.add_argument("--save-spatial-diagnostics", action="store_true",
                        help="Save selected-location count maps for each method and seed.")
    parser.add_argument("--init-noise", type=float, default=1e-6)
    parser.add_argument("--truth-noise", type=float, default=1e-7)
    parser.add_argument("--newton-iter", type=int, default=8)
    parser.add_argument("--T", type=int, default=21)
    parser.add_argument("--Tgrid", type=int, default=31)
    parser.add_argument("--nlev", type=int, default=3)
    parser.add_argument("--dt", type=float, default=6*3600.0)
    parser.add_argument("--lat-stride", type=int, default=8)
    parser.add_argument("--lon-stride", type=int, default=8)
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--max-candidates", type=int, default=240)
    parser.add_argument("--output-dir", type=str, default="results/shqg_aqd_ida")
    args = parser.parse_args()

    outdir = REPO_ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    # Build SHQG model objects once so that JAX compilation is reused across methods/seeds.
    config = Config(T=args.T, Tgrid=args.Tgrid, nlev=args.nlev, dt=args.dt)
    law = SHQG.default_param()
    nature = SHQG(config=config, param=law)
    model = SHQG(config=config, param=law)
    ensemble = Ensemble(model, args.nmember, observation=None)

    all_df = []
    start = time.time()
    seed_list = (
        list(args.seed_list)
        if args.seed_list is not None and len(args.seed_list) > 0
        else list(range(args.seeds))
    )
    for method in methods:
        for seed in seed_list:
            print(f"running method={method}, seed={seed}", flush=True)
            df = run_one(method, seed, args, nature, model, ensemble, law, outdir=outdir)
            all_df.append(df)
            pd.concat(all_df, ignore_index=True).to_csv(outdir / "time_series_metrics_partial.csv", index=False)

    df_all = pd.concat(all_df, ignore_index=True)
    summary = summarize(df_all)

    df_all.to_csv(outdir / "time_series_metrics.csv", index=False)
    summary.to_csv(outdir / "summary.csv", index=False)

    ncycles_all = int(df_all["cycle"].max()) + 1
    last = df_all[df_all["cycle"] >= ncycles_all // 2]
    per_seed = last.groupby(["method", "seed"]).agg(
        forecast_rmse=("forecast_rmse", "mean"),
        analysis_rmse=("analysis_rmse", "mean"),
        improvement=("improvement", "mean"),
        selection_time_ms=("selection_time_ms", "mean"),
        unique_locations=("unique_locations", "mean"),
    ).reset_index()
    per_seed.to_csv(outdir / "per_seed_summary.csv", index=False)

    make_plots(df_all, summary, outdir)


    try:
        import tabulate  # noqa: F401
        _HAS_TABULATE = True
    except Exception:
        _HAS_TABULATE = False

    run_info = {
        "elapsed_seconds": time.time() - start,
        "args": vars(args),
        "notes": [
            "Uses the DAJax SHQG model and Ensemble utility for SHQG time integration.",
            "Binary-threshold queries are selected in physical SHQG wind space (u/v).",
            "The IDA update is implemented in ensemble model-space.",
        ],
    }
    with open(outdir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    report = f"""# SHQG AQD-IDA experiment

This report summarizes an AQD-IDA experiment using the DAJax SHQG model.
The forecast model and physical wind transformations are provided by the SHQG
model implementation, while binary-threshold query selection and the IDA update
are implemented in `examples/shqg/shqg_aqd_ida.py`.

## Configuration

- SHQG resolution: `T={args.T}`, `Tgrid={args.Tgrid}`, `nlev={args.nlev}`
- Ensemble size: `{args.nmember}`
- DA cycles: `{args.cycles}`
- Seeds: `{seed_list}`
- Query budget: `{args.obs_count}`
- Logistic scale: `{args.obs_sigma}`
- Inflation: `{args.inflation}`
- Candidate grid strides: latitude `{args.lat_stride}`, longitude `{args.lon_stride}`
- Maximum candidate queries: `{args.max_candidates}`

## Results

{summary.to_markdown(index=False) if _HAS_TABULATE else summary.to_csv(index=False)}

The reported summary statistics are computed from the experiment output produced
for the configuration above. Per-seed values are available in
`per_seed_summary.csv`.
"""
    (outdir / "report.md").write_text(report)

    print(summary.to_string(index=False))
    print(f"saved to {outdir}")


if __name__ == "__main__":
    main()
