#!/usr/bin/env python3
"""Active Query Design for Interval Data Assimilation on Lorenz-96.

This script is a self-contained Lorenz-96 experiment built inside the DAJax
repository.  It implements and compares:

  * ETKF with sparse equality observations;
  * fixed-threshold IDA;
  * random-threshold IDA;
  * median-threshold Active Interval DA;
  * curvature-threshold Active Interval DA;
  * active-query curvature AQD-IDA, selecting locations and thresholds;
  * active-query expected-gain proxy AQD-IDA, selecting locations and thresholds
    using a local rank-one Laplace trace-reduction proxy;
  * active-query full expected-gain AQD-IDA, selecting locations and thresholds
    by solving hypothetical yes/no IDA updates for each candidate query;
  * active-query log-det greedy AQD-IDA, selecting a non-redundant query set
    using a submodular Fisher-information surrogate.

The implementation additionally logs query-selection diagnostics: the
log-det Fisher surrogate gain, trace/A-optimal surrogate gain, selected-query
entropy, duplicate-location rate, direction diversity, effective information
rank, and query-selection runtime.

The dynamical forecast uses the repository's Lorenz96 model.  The active-query
and IDA updates are implemented explicitly here to keep the proposed method
transparent and easy to modify.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# Make the source tree importable when running the script directly.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dajax.models.lorenz96 import Config, Lorenz96, Param, State


@dataclass
class QueryBatch:
    indices: np.ndarray     # shape (m,)
    thresholds: np.ndarray  # shape (m,)
    name: str


@dataclass
class AssimilationResult:
    forecast_rmse: np.ndarray
    analysis_rmse: np.ndarray
    forecast_spread: np.ndarray
    analysis_spread: np.ndarray
    forecast_spread_over_rmse: np.ndarray
    analysis_spread_over_rmse: np.ndarray
    analysis_increment_norm: np.ndarray
    threshold_mean: np.ndarray
    threshold_std: np.ndarray
    outcome_rate: np.ndarray
    selected_indices: np.ndarray  # ncycles x obs_count, padded with -1 if needed
    selected_thresholds: np.ndarray  # ncycles x obs_count, padded with NaN if needed
    fd_logdet_gain: np.ndarray
    fa_trace_gain: np.ndarray
    query_entropy_mean: np.ndarray
    duplicate_location_rate: np.ndarray
    mean_direction_cosine: np.ndarray
    effective_info_rank: np.ndarray
    selection_time_ms: np.ndarray


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_noise(rng: np.random.Generator, shape, scale: float) -> np.ndarray:
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=shape)
    return scale * np.log(u / (1.0 - u))


def rmse(mean: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((mean - truth) ** 2)))


def ensemble_spread(ens: np.ndarray) -> float:
    """Root-mean ensemble spread averaged over state dimensions.

    For an ensemble with shape (K, n), this computes

        sqrt(mean_i var_k[x_i^(k)]).

    This is directly comparable with RMSE, because both are normalized by the
    state dimension.  A spread/RMSE ratio much smaller than one indicates an
    under-dispersed ensemble.
    """
    ens = np.asarray(ens, dtype=float)
    if ens.ndim != 2 or ens.shape[0] < 2 or not np.all(np.isfinite(ens)):
        return float("nan")
    return float(np.sqrt(np.mean(np.var(ens, axis=0, ddof=1))))


def scaled_norm(x: np.ndarray) -> float:
    """Euclidean norm normalized by sqrt(dimension)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        return float("nan")
    return float(np.linalg.norm(x) / np.sqrt(x.size))


def safe_ratio(num: float, den: float, eps: float = 1e-12) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < eps:
        return float("nan")
    return float(num / den)


def finite_mean(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def finite_std(values, ddof: int = 1) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size <= ddof:
        return 0.0
    return float(arr.std(ddof=ddof))


def ensemble_mean_and_sqrt(ens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ensemble mean and normalized perturbation matrix X.

    ens has shape (K, n). X has shape (n, K), with columns
    (x^k - mean)/sqrt(K-1), matching the IDA ensemble-subspace form.
    """
    mean = ens.mean(axis=0)
    k = ens.shape[0]
    X = ((ens - mean) / math.sqrt(k - 1)).T
    return mean, X


def symmetric_inv_sqrt(A: np.ndarray, jitter: float = 1e-10) -> np.ndarray:
    """Robust symmetric inverse square root for ensemble-space matrices.

    Long final-length runs can occasionally make an ensemble-space precision
    matrix nearly singular or slightly non-finite for an unstable baseline.  We
    symmetrize, sanitize, and floor eigenvalues rather than aborting the whole
    experiment.
    """
    A = np.asarray(A, dtype=float)
    A = 0.5 * (A + A.T)
    A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)
    evals, evecs = np.linalg.eigh(A)
    evals = np.maximum(evals, jitter)
    return evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T


def safe_spd_solve(A: np.ndarray, rhs: np.ndarray, jitter: float = 1e-6) -> np.ndarray:
    """Solve an ensemble-space SPD system with fallback regularization.

    The ETKF equality baseline in very long, sparse-observation Lorenz--96 runs
    can encounter an ill-conditioned transform matrix.  Mathematically the
    matrix is I + HPH^T/R and should be positive definite, but finite precision
    and occasional ensemble blow-up can still trigger a Singular matrix error.
    This fallback keeps the batch experiment running and records the stabilized
    baseline rather than stopping all AQD-IDA runs.
    """
    A = np.asarray(A, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    A = 0.5 * (A + A.T)
    A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)
    rhs = np.nan_to_num(rhs, nan=0.0, posinf=1e12, neginf=-1e12)
    I = np.eye(A.shape[0])
    try:
        return np.linalg.solve(A + jitter * I, rhs)
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(A)
        evals = np.maximum(evals, jitter)
        return evecs @ ((evecs.T @ rhs) / evals)


def recentered_ensemble(mean: np.ndarray, anoms: np.ndarray) -> np.ndarray:
    ens = mean[None, :] + anoms
    return mean[None, :] + (ens - ens.mean(axis=0, keepdims=True))


def ida_binary_update(
    ens_f: np.ndarray,
    indices: np.ndarray,
    thresholds: np.ndarray,
    signs: np.ndarray,
    obs_sigma: float,
    inflation: float = 1.03,
    newton_iter: int = 10,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """One IDA update for binary threshold observations.

    signs[i] = +1 means H_i x > theta_i was observed.
    signs[i] = -1 means H_i x < theta_i was observed.
    """
    K, _n = ens_f.shape
    mean_f, X = ensemble_mean_and_sqrt(ens_f)

    HX = X[indices, :]  # m x K
    Hmean = mean_f[indices]
    b = signs.astype(float)
    Y = HX / (b[:, None] * obs_sigma)
    d = (thresholds - Hmean) / (b * obs_sigma)

    def objective_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = Y @ w - d
        # -log(sigmoid(z)) = log(1 + exp(-z)) = logaddexp(0, -z)
        obs_cost = np.logaddexp(0.0, -z).sum()
        val = 0.5 * float(w @ w) + float(obs_cost)
        s = sigmoid(z)
        grad = w - Y.T @ (1.0 - s)
        return val, grad

    def cost(w: np.ndarray) -> float:
        return objective_and_grad(w)[0]

    # Damped Newton for the convex IDA problem.
    w = np.zeros(K)
    nit = 0
    for nit in range(1, newton_iter + 1):
        z_newton = Y @ w - d
        s_newton = sigmoid(z_newton)
        curv_newton = s_newton * (1.0 - s_newton)
        grad = w - Y.T @ (1.0 - s_newton)
        Hmat = np.eye(K) + Y.T @ (curv_newton[:, None] * Y)
        step = np.linalg.solve(Hmat + 1e-9 * np.eye(K), grad)
        old_cost = cost(w)
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            cand = w - alpha * step
            if cost(cand) <= old_cost + 1e-12:
                w = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            w = w - 0.05 * step
        if np.linalg.norm(step) < 1e-7:
            break

    mean_a = mean_f + X @ w

    z = Y @ w - d
    s = sigmoid(z)
    curv = s * (1.0 - s)
    A = np.eye(K) + Y.T @ (curv[:, None] * Y)
    Wa = symmetric_inv_sqrt(A)
    anoms_a = (X @ (math.sqrt(K - 1) * Wa)).T
    anoms_a = inflation * anoms_a
    ens_a = recentered_ensemble(mean_a, anoms_a)

    info = {
        "opt_success": 1.0,
        "opt_nit": float(nit),
        "mean_curvature": float(np.mean(curv)) if len(curv) else 0.0,
    }
    return ens_a, info


def etkf_equality_update(
    ens_f: np.ndarray,
    indices: np.ndarray,
    y_obs: np.ndarray,
    obs_std: float,
    inflation: float = 1.03,
) -> np.ndarray:
    """Deterministic ensemble square-root update for sparse equality observations.

    Observation model: y = Hx + e, e ~ N(0, obs_std^2 I).
    The update is implemented in the same ensemble-control coordinates as IDA.
    """
    K, _n = ens_f.shape
    mean_f, X = ensemble_mean_and_sqrt(ens_f)
    HX = X[indices, :]  # m x K
    innov = y_obs - mean_f[indices]
    Rinv = 1.0 / (obs_std ** 2)

    A = np.eye(K) + Rinv * (HX.T @ HX)
    rhs = Rinv * (HX.T @ innov)
    w = safe_spd_solve(A, rhs, jitter=1e-6)
    mean_a = mean_f + X @ w

    Wa = symmetric_inv_sqrt(A)
    anoms_a = (X @ (math.sqrt(K - 1) * Wa)).T
    anoms_a = inflation * anoms_a
    return recentered_ensemble(mean_a, anoms_a)


# -----------------------------------------------------------------------------
# Query construction utilities
# -----------------------------------------------------------------------------


def evaluate_query_batch_metrics(
    ens_f: np.ndarray,
    q: QueryBatch,
    obs_sigma: float,
) -> Dict[str, float]:
    """Evaluate selection-quality metrics for a chosen query batch.

    These diagnostics are computed before the binary outcomes are observed.  They
    therefore evaluate the query *selection* stage rather than the realized IDA
    update.  They are useful because log-det greedy is designed to optimize a
    local Fisher/log-det surrogate, not RMSE directly.

    Metrics
    -------
    fd_logdet_gain:
        F_D(S)=log det(I + sum_q omega_q a_q a_q^T).
    fa_trace_gain:
        F_A(S)=tr(G)-tr(G A(S)^{-1}), where G=X^T X.  This is closer to
        state-space trace/RMSE but does not carry the same submodular guarantee.
    query_entropy_mean:
        Mean binary entropy of selected queries using the forecast probability
        p_q=mean_k s((x_i^{f,k}-theta_q)/sigma).
    duplicate_location_rate:
        1 - (# unique selected indices)/(# selected queries).
    mean_direction_cosine:
        Mean absolute cosine similarity between selected ensemble-space
        directions a_q.  Lower is more diverse.
    effective_info_rank:
        exp(entropy of normalized positive eigenvalues of sum_q M_q).  Larger
        means selected queries add information in more independent directions.
    """
    if q.indices.size == 0:
        return {
            "fd_logdet_gain": 0.0,
            "fa_trace_gain": 0.0,
            "query_entropy_mean": np.nan,
            "duplicate_location_rate": np.nan,
            "mean_direction_cosine": np.nan,
            "effective_info_rank": 0.0,
        }

    _mean, X = ensemble_mean_and_sqrt(ens_f)
    Kdim = X.shape[1]
    G = X.T @ X
    A = np.eye(Kdim)
    Info = np.zeros((Kdim, Kdim), dtype=float)
    entropies: List[float] = []
    directions: List[np.ndarray] = []

    for idx, theta in zip(q.indices.astype(int), q.thresholds.astype(float)):
        vals = ens_f[:, idx]
        z = (vals - theta) / obs_sigma
        prob_yes = float(np.mean(sigmoid(z)))
        if prob_yes <= 1e-12 or prob_yes >= 1.0 - 1e-12:
            ent = 0.0
        else:
            ent = -(prob_yes * math.log(prob_yes) + (1.0 - prob_yes) * math.log(1.0 - prob_yes))
        entropies.append(ent)

        omega = float(np.mean(sigmoid(z) * (1.0 - sigmoid(z))))
        a = X[idx, :] / obs_sigma
        M = omega * np.outer(a, a)
        A += M
        Info += M
        directions.append(a)

    sign, logdet = np.linalg.slogdet(A)
    fd = float(logdet) if sign > 0 else np.nan
    try:
        Ainv = np.linalg.inv(A)
        fa = float(np.trace(G) - np.trace(G @ Ainv))
    except np.linalg.LinAlgError:
        fa = np.nan

    unique_count = len(np.unique(q.indices))
    duplicate_rate = 1.0 - unique_count / max(len(q.indices), 1)

    # Direction redundancy.
    if len(directions) >= 2:
        dirs = np.stack(directions, axis=0)
        norms = np.linalg.norm(dirs, axis=1)
        vals_cos = []
        for ii in range(len(dirs)):
            for jj in range(ii + 1, len(dirs)):
                denom = norms[ii] * norms[jj]
                if denom > 1e-12:
                    vals_cos.append(abs(float(dirs[ii] @ dirs[jj] / denom)))
        mean_cos = float(np.mean(vals_cos)) if vals_cos else np.nan
    else:
        mean_cos = np.nan

    evals = np.linalg.eigvalsh(0.5 * (Info + Info.T))
    pos = evals[evals > 1e-12]
    if pos.size == 0:
        erank = 0.0
    else:
        lam = pos / np.sum(pos)
        erank = float(np.exp(-np.sum(lam * np.log(lam))))

    return {
        "fd_logdet_gain": fd,
        "fa_trace_gain": fa,
        "query_entropy_mean": float(np.mean(entropies)) if entropies else np.nan,
        "duplicate_location_rate": float(duplicate_rate),
        "mean_direction_cosine": mean_cos,
        "effective_info_rank": erank,
    }


DEFAULT_QUERY_QUANTILES = np.array([0.10, 0.25, 0.50, 0.75, 0.90])


def candidate_thresholds(vals: np.ndarray, absolute_thresholds=None) -> np.ndarray:
    """Return threshold candidates for one scalar forecast component.

    Earlier Lorenz--96 experiments compared a fixed baseline using the absolute
    threshold theta=1.0 against active-query methods that could only choose
    ensemble quantiles.  This unintentionally gave the fixed baseline access to
    a candidate that the active methods were not allowed to select.  The helper
    below makes the candidate set explicit:

        forecast quantiles union user-specified absolute thresholds.

    Passing ``--absolute-thresholds 1.0`` therefore makes the active methods
    comparable with the fixed-threshold reference while still retaining
    the adaptive quantile candidates.
    """
    vals = np.asarray(vals, dtype=float)
    cand = list(np.quantile(vals, DEFAULT_QUERY_QUANTILES).astype(float))
    if absolute_thresholds is not None:
        for theta in np.ravel(np.asarray(absolute_thresholds, dtype=float)):
            if np.isfinite(theta):
                cand.append(float(theta))
    if not cand:
        return np.asarray([], dtype=float)
    return np.unique(np.asarray(cand, dtype=float))


def make_query_fixed(ens_f: np.ndarray, obs_indices: np.ndarray, rng: np.random.Generator, obs_sigma: float, fixed_threshold: float = 1.0) -> QueryBatch:
    return QueryBatch(obs_indices.copy(), np.full(len(obs_indices), float(fixed_threshold)), "fixed_threshold")


def make_query_random(ens_f: np.ndarray, obs_indices: np.ndarray, rng: np.random.Generator, obs_sigma: float) -> QueryBatch:
    vals = ens_f[:, obs_indices]
    lo = np.quantile(vals, 0.10, axis=0)
    hi = np.quantile(vals, 0.90, axis=0)
    thresholds = rng.uniform(lo, hi)
    return QueryBatch(obs_indices.copy(), thresholds, "random_threshold")


def make_query_median(ens_f: np.ndarray, obs_indices: np.ndarray, rng: np.random.Generator, obs_sigma: float) -> QueryBatch:
    thresholds = np.median(ens_f[:, obs_indices], axis=0)
    return QueryBatch(obs_indices.copy(), thresholds, "median_threshold")


def make_query_curvature(
    ens_f: np.ndarray,
    obs_indices: np.ndarray,
    rng: np.random.Generator,
    obs_sigma: float,
    absolute_thresholds=None,
) -> QueryBatch:
    vals = ens_f[:, obs_indices]  # K x m
    best = []
    for j in range(vals.shape[1]):
        cand = candidate_thresholds(vals[:, j], absolute_thresholds)
        scores = []
        for theta in cand:
            z = (vals[:, j] - theta) / obs_sigma
            c = sigmoid(z) * (1.0 - sigmoid(z))
            scores.append(np.mean(c))
        best.append(cand[int(np.argmax(scores))])
    return QueryBatch(obs_indices.copy(), np.asarray(best), "curvature_threshold")

def select_nonadjacent(order: Iterable[int], obs_count: int, n: int, min_gap: int = 1) -> List[int]:
    chosen: List[int] = []
    for i in order:
        i = int(i)
        if len(chosen) >= obs_count:
            break
        if all(min((i - j) % n, (j - i) % n) > min_gap for j in chosen):
            chosen.append(i)
    if len(chosen) < obs_count:
        for i in order:
            i = int(i)
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= obs_count:
                break
    return chosen


def make_query_active_curvature(
    ens_f: np.ndarray,
    obs_count: int,
    rng: np.random.Generator,
    obs_sigma: float,
    absolute_thresholds=None,
) -> QueryBatch:
    """Choose locations and thresholds using forecast variance times IDA curvature."""
    _K, n = ens_f.shape
    var = np.var(ens_f, axis=0, ddof=1)
    selected_threshold = np.zeros(n)
    selected_score = np.zeros(n)
    for i in range(n):
        vals = ens_f[:, i]
        cand = candidate_thresholds(vals, absolute_thresholds)
        scores = []
        for theta in cand:
            z = (vals - theta) / obs_sigma
            c = sigmoid(z) * (1.0 - sigmoid(z))
            scores.append(var[i] * np.mean(c) / (obs_sigma ** 2))
        j = int(np.argmax(scores))
        selected_threshold[i] = cand[j]
        selected_score[i] = scores[j]
    order = np.argsort(selected_score)[::-1]
    chosen = select_nonadjacent(order, obs_count, n, min_gap=1)
    indices = np.asarray(chosen, dtype=int)
    return QueryBatch(indices, selected_threshold[indices], "active_query_curvature")

def make_query_active_expected_gain(
    ens_f: np.ndarray,
    obs_count: int,
    rng: np.random.Generator,
    obs_sigma: float,
    absolute_thresholds=None,
) -> QueryBatch:
    """Choose locations and thresholds by a local Laplace expected-gain proxy.

    For a single candidate binary threshold query q=(i, theta), we approximate
    the posterior covariance reduction in the ensemble subspace at the forecast
    mean.  With y = X_i/sigma and c = E[s(z)(1-s(z))], the local Hessian update
    is A = I + c y y^T.  For trace uncertainty Phi(P)=tr(P_x), the trace
    reduction admits the rank-one expression

        Delta tr ~= c * y^T (X^T X) y / (1 + c * y^T y).

    This is a cheap expected-gain criterion: it rewards queries that both have
    high IDA curvature near the forecast and reduce global ensemble covariance.
    """
    _K, n = ens_f.shape
    _mean, X = ensemble_mean_and_sqrt(ens_f)
    G = X.T @ X  # control-space representation of trace state covariance
    selected_threshold = np.zeros(n)
    selected_score = np.zeros(n)
    for i in range(n):
        vals = ens_f[:, i]
        cand = candidate_thresholds(vals, absolute_thresholds)
        y = X[i, :] / obs_sigma
        y_norm2 = float(y @ y)
        gy = float(y @ G @ y)
        scores = []
        for theta in cand:
            z_members = (vals - theta) / obs_sigma
            c = float(np.mean(sigmoid(z_members) * (1.0 - sigmoid(z_members))))
            gain = (c * gy) / (1.0 + c * y_norm2 + 1e-12)
            # A tiny entropy tie-breaker avoids selecting nearly deterministic queries.
            p = float(np.mean(sigmoid(z_members)))
            ent = 0.0 if p <= 1e-12 or p >= 1 - 1e-12 else -(p * math.log(p) + (1 - p) * math.log(1 - p))
            scores.append(gain * (1.0 + 1e-3 * ent))
        j = int(np.argmax(scores))
        selected_threshold[i] = cand[j]
        selected_score[i] = scores[j]
    order = np.argsort(selected_score)[::-1]
    chosen = select_nonadjacent(order, obs_count, n, min_gap=1)
    indices = np.asarray(chosen, dtype=int)
    return QueryBatch(indices, selected_threshold[indices], "active_query_expected_gain")



def solve_hypothetical_ida_trace(
    mean_f: np.ndarray,
    X: np.ndarray,
    G: np.ndarray,
    indices: np.ndarray,
    thresholds: np.ndarray,
    signs: np.ndarray,
    obs_sigma: float,
    newton_iter: int = 10,
    jitter: float = 1e-9,
) -> float:
    """Solve a hypothetical binary IDA update and return tr(P_x^a).

    This helper is used for *query scoring only*.  It solves the IDA MAP problem
    for hypothetical binary outcomes, forms the Laplace Hessian at that
    hypothetical MAP, and returns

        tr(P_x^a) = tr(X H^{-1} X^T) = tr((X^T X) H^{-1}).

    It does not build an analysis ensemble and does not modify the forecast
    ensemble.  The actual DA update is still performed later by
    ``ida_binary_update`` using the realized binary outcomes.
    """
    indices = np.asarray(indices, dtype=int)
    thresholds = np.asarray(thresholds, dtype=float)
    signs = np.asarray(signs, dtype=float)

    K = X.shape[1]
    I = np.eye(K)

    HX = X[indices, :]          # m x K
    Hmean = mean_f[indices]     # m
    b = signs

    # Same sign convention as ida_binary_update:
    #   b = +1  -> z = (x_i - theta_i) / sigma
    #   b = -1  -> z = (theta_i - x_i) / sigma
    Y = HX / (b[:, None] * obs_sigma)
    d = (thresholds - Hmean) / (b * obs_sigma)

    def cost(w: np.ndarray) -> float:
        z = Y @ w - d
        obs_cost = np.logaddexp(0.0, -z).sum()
        return 0.5 * float(w @ w) + float(obs_cost)

    # Damped Newton solve for the hypothetical convex IDA problem.
    w = np.zeros(K)
    for _nit in range(newton_iter):
        z = Y @ w - d
        s = sigmoid(z)
        curv = s * (1.0 - s)
        grad = w - Y.T @ (1.0 - s)
        Hmat = I + Y.T @ (curv[:, None] * Y)

        try:
            step = np.linalg.solve(Hmat + jitter * I, grad)
        except np.linalg.LinAlgError:
            step = safe_spd_solve(Hmat, grad, jitter=max(jitter, 1e-6))

        old_cost = cost(w)
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            cand = w - alpha * step
            if cost(cand) <= old_cost + 1e-12:
                w = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            w = w - 0.05 * step
        if np.linalg.norm(step) < 1e-7:
            break

    # Laplace Hessian at the hypothetical MAP.
    z = Y @ w - d
    s = sigmoid(z)
    curv = s * (1.0 - s)
    Hmat = I + Y.T @ (curv[:, None] * Y)
    Hmat = 0.5 * (Hmat + Hmat.T)

    # tr(P_x^a) = tr(X H^{-1} X^T) = tr((X.T X) H^{-1}).
    # Solve H Z = G instead of explicitly forming H^{-1}.
    try:
        Hinv_G = np.linalg.solve(Hmat + jitter * I, G)
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(Hmat)
        evals = np.maximum(evals, max(jitter, 1e-10))
        Hinv_G = evecs @ ((evecs.T @ G) / evals[:, None])

    trace_px = float(np.trace(Hinv_G))
    return trace_px if np.isfinite(trace_px) else float("inf")


def make_query_active_expected_gain_full(
    ens_f: np.ndarray,
    obs_count: int,
    rng: np.random.Generator,
    obs_sigma: float,
    absolute_thresholds=None,
    newton_iter: int = 10,
) -> QueryBatch:
    """Choose locations and thresholds by outcome-wise hypothetical IDA solves.

    This is the more literal expected-gain implementation.  For each single
    candidate binary threshold query q=(i, theta), it computes

        U(q) = tr(P_x^f)
             - p_yes(q) tr(P_x^a(q, +1))
             - (1 - p_yes(q)) tr(P_x^a(q, -1)),

    where P_x^a(q, sign) is obtained by solving a hypothetical IDA MAP problem
    for that outcome and evaluating the Laplace covariance at the hypothetical
    MAP.  The existing ``make_query_active_expected_gain`` function is retained
    as the cheap rank-one proxy.

    This function scores candidates independently and then selects the highest
    scoring locations under the query budget.  It is therefore a full
    outcome-wise *single-query* expected-gain criterion, not an exact batch
    expected-gain optimization over all 2^B joint outcomes.
    """
    _K, n = ens_f.shape
    mean_f, X = ensemble_mean_and_sqrt(ens_f)
    G = X.T @ X
    trace_f = float(np.trace(G))

    selected_threshold = np.zeros(n)
    selected_score = np.full(n, -np.inf)

    for i in range(n):
        vals = ens_f[:, i]
        cand = candidate_thresholds(vals, absolute_thresholds)
        if cand.size == 0:
            continue

        scores = []
        for theta in cand:
            z_members = (vals - theta) / obs_sigma
            p_yes = float(np.mean(sigmoid(z_members)))

            trace_yes = solve_hypothetical_ida_trace(
                mean_f=mean_f,
                X=X,
                G=G,
                indices=np.asarray([i], dtype=int),
                thresholds=np.asarray([theta], dtype=float),
                signs=np.asarray([1.0], dtype=float),
                obs_sigma=obs_sigma,
                newton_iter=newton_iter,
            )
            trace_no = solve_hypothetical_ida_trace(
                mean_f=mean_f,
                X=X,
                G=G,
                indices=np.asarray([i], dtype=int),
                thresholds=np.asarray([theta], dtype=float),
                signs=np.asarray([-1.0], dtype=float),
                obs_sigma=obs_sigma,
                newton_iter=newton_iter,
            )

            expected_trace = p_yes * trace_yes + (1.0 - p_yes) * trace_no
            gain = trace_f - expected_trace
            scores.append(gain if np.isfinite(gain) else -np.inf)

        j = int(np.argmax(scores))
        selected_threshold[i] = cand[j]
        selected_score[i] = scores[j]

    order = np.argsort(selected_score)[::-1]
    chosen = select_nonadjacent(order, obs_count, n, min_gap=1)
    indices = np.asarray(chosen, dtype=int)
    return QueryBatch(indices, selected_threshold[indices], "active_query_expected_gain_full")



def make_query_active_logdet_greedy(
    ens_f: np.ndarray,
    obs_count: int,
    rng: np.random.Generator,
    obs_sigma: float,
    no_duplicate_location: bool = False,
    absolute_thresholds=None,
) -> QueryBatch:
    """Greedy AQD-IDA using a log-det Fisher-information surrogate.

    Each candidate binary threshold query q=(i, theta) is approximated by a
    fixed rank-one precision update in the IDA ensemble-control space,

        M_q = omega_q a_q a_q^T,
        a_q = X_i / sigma,
        omega_q = mean_k s(z_{q,k})(1 - s(z_{q,k})),
        z_{q,k} = (x_i^{f,k} - theta) / sigma.

    For a selected set S, the local D-optimal surrogate is

        F_D(S) = log det(I + sum_{q in S} M_q).

    Because M_q is positive semidefinite and fixed during selection, this is a
    normalized monotone submodular set function.  We greedily add the query with
    largest marginal gain

        Delta(q | S) = log(1 + omega_q a_q^T A(S)^{-1} a_q),

    and update A(S)^{-1} using Sherman--Morrison.  This selection stage is the
    only place where the surrogate is used; the final assimilation still solves
    the original logistic IDA objective using the realized binary outcomes.

    If no_duplicate_location=True, at most one threshold query is selected for
    each state index i.  This is a practical partition-matroid-style constraint
    that avoids repeatedly asking similar thresholds at the same location.
    """
    _K, n = ens_f.shape
    _mean, X = ensemble_mean_and_sqrt(ens_f)
    cand_indices: List[int] = []
    cand_thresholds: List[float] = []
    cand_omega: List[float] = []
    cand_a: List[np.ndarray] = []

    for i in range(n):
        vals = ens_f[:, i]
        thresholds = candidate_thresholds(vals, absolute_thresholds)
        a_i = X[i, :] / obs_sigma
        for theta in thresholds:
            z = (vals - theta) / obs_sigma
            omega = float(np.mean(sigmoid(z) * (1.0 - sigmoid(z))))
            # Deterministic queries add essentially no Fisher information and can
            # cause ties.  Keep them but let their marginal gain be near zero.
            cand_indices.append(i)
            cand_thresholds.append(float(theta))
            cand_omega.append(max(omega, 0.0))
            cand_a.append(a_i.copy())

    cand_indices_arr = np.asarray(cand_indices, dtype=int)
    cand_thresholds_arr = np.asarray(cand_thresholds, dtype=float)
    cand_omega_arr = np.asarray(cand_omega, dtype=float)
    cand_a_arr = np.stack(cand_a, axis=0)  # ncand x K

    ncand, kdim = cand_a_arr.shape
    Ainv = np.eye(kdim)
    selected: List[int] = []
    used_locations = set()
    available = np.ones(ncand, dtype=bool)

    for _ in range(obs_count):
        if no_duplicate_location and used_locations:
            for cidx in range(ncand):
                if cand_indices_arr[cidx] in used_locations:
                    available[cidx] = False

        avail_idx = np.where(available)[0]
        if len(avail_idx) == 0:
            break

        # Marginal log-det gain for all still-feasible candidates.
        Ainv_a = cand_a_arr[avail_idx] @ Ainv.T  # rows are Ainv a since Ainv symmetric
        quad = np.einsum("ij,ij->i", cand_a_arr[avail_idx], Ainv_a)
        gains = np.log1p(cand_omega_arr[avail_idx] * np.maximum(quad, 0.0))
        best_local = int(np.argmax(gains))
        best = int(avail_idx[best_local])

        # If all remaining gains are numerically zero, still fill the budget with
        # the best available candidate for fair observation-count comparison.
        selected.append(best)
        available[best] = False
        used_locations.add(int(cand_indices_arr[best]))

        omega = cand_omega_arr[best]
        a = cand_a_arr[best]
        Ainv_a_best = Ainv @ a
        denom = 1.0 + omega * float(a @ Ainv_a_best)
        if denom > 1e-12 and omega > 0.0:
            Ainv = Ainv - (omega / denom) * np.outer(Ainv_a_best, Ainv_a_best)
            Ainv = 0.5 * (Ainv + Ainv.T)

    chosen = np.asarray(selected, dtype=int)
    name = "active_query_logdet_greedy_nodup" if no_duplicate_location else "active_query_logdet_greedy"
    return QueryBatch(cand_indices_arr[chosen], cand_thresholds_arr[chosen], name)


# -----------------------------------------------------------------------------
# Experiment loop
# -----------------------------------------------------------------------------


def run_method(
    method: str,
    seed: int,
    truth0: np.ndarray,
    ens0: np.ndarray,
    model: Lorenz96,
    param: Param,
    one_step_state,
    v_one_step,
    ncycles: int,
    obs_count: int,
    obs_sigma: float,
    point_obs_std: float,
    inflation: float,
    absolute_thresholds=None,
    fixed_threshold: float = 1.0,
    expected_gain_newton_iter: int = 10,
) -> AssimilationResult:
    rng = np.random.default_rng(seed + 12345)
    truth = truth0.copy()
    ens = ens0.copy()
    n = truth.shape[0]
    fixed_indices = np.linspace(0, n - 1, obs_count, dtype=int)

    forecast_rmse = np.full(ncycles, np.nan)
    analysis_rmse = np.full(ncycles, np.nan)
    forecast_spread = np.full(ncycles, np.nan)
    analysis_spread = np.full(ncycles, np.nan)
    forecast_spread_over_rmse = np.full(ncycles, np.nan)
    analysis_spread_over_rmse = np.full(ncycles, np.nan)
    analysis_increment_norm = np.full(ncycles, np.nan)
    threshold_mean = np.full(ncycles, np.nan)
    threshold_std = np.full(ncycles, np.nan)
    outcome_rate = np.full(ncycles, np.nan)
    selected_indices = np.full((ncycles, obs_count), -1, dtype=int)
    selected_thresholds = np.full((ncycles, obs_count), np.nan, dtype=float)
    fd_logdet_gain = np.full(ncycles, np.nan)
    fa_trace_gain = np.full(ncycles, np.nan)
    query_entropy_mean = np.full(ncycles, np.nan)
    duplicate_location_rate = np.full(ncycles, np.nan)
    mean_direction_cosine = np.full(ncycles, np.nan)
    effective_info_rank = np.full(ncycles, np.nan)
    selection_time_ms = np.full(ncycles, np.nan)

    for t in range(ncycles):
        truth = one_step_state(truth)
        ens = np.asarray(v_one_step(jnp.asarray(ens)))
        forecast_mean = ens.mean(axis=0)
        forecast_rmse[t] = rmse(forecast_mean, truth)
        forecast_spread[t] = ensemble_spread(ens)
        forecast_spread_over_rmse[t] = safe_ratio(forecast_spread[t], forecast_rmse[t])
        if (not np.isfinite(forecast_rmse[t])) or (not np.all(np.isfinite(ens))) or (not np.all(np.isfinite(truth))):
            break

        if method == "etkf_sparse_equality":
            y_obs = truth[fixed_indices] + rng.normal(scale=point_obs_std, size=len(fixed_indices))
            ens = etkf_equality_update(ens, fixed_indices, y_obs, point_obs_std, inflation=inflation)
            selected_indices[t, :len(fixed_indices)] = fixed_indices
            analysis_mean = ens.mean(axis=0)
            analysis_rmse[t] = rmse(analysis_mean, truth)
            analysis_spread[t] = ensemble_spread(ens)
            analysis_spread_over_rmse[t] = safe_ratio(analysis_spread[t], analysis_rmse[t])
            analysis_increment_norm[t] = scaled_norm(analysis_mean - forecast_mean)
            selection_time_ms[t] = 0.0
            if (not np.isfinite(analysis_rmse[t])) or (not np.all(np.isfinite(ens))):
                break
            continue

        t_select0 = time.perf_counter()
        if method == "fixed_threshold":
            q = make_query_fixed(ens, fixed_indices, rng, obs_sigma, fixed_threshold=fixed_threshold)
        elif method == "random_threshold":
            q = make_query_random(ens, fixed_indices, rng, obs_sigma)
        elif method == "median_threshold":
            q = make_query_median(ens, fixed_indices, rng, obs_sigma)
        elif method == "curvature_threshold":
            q = make_query_curvature(ens, fixed_indices, rng, obs_sigma, absolute_thresholds=absolute_thresholds)
        elif method == "active_query_curvature":
            q = make_query_active_curvature(ens, obs_count, rng, obs_sigma, absolute_thresholds=absolute_thresholds)
        elif method == "active_query_expected_gain":
            q = make_query_active_expected_gain(ens, obs_count, rng, obs_sigma, absolute_thresholds=absolute_thresholds)
        elif method == "active_query_expected_gain_full":
            q = make_query_active_expected_gain_full(
                ens,
                obs_count,
                rng,
                obs_sigma,
                absolute_thresholds=absolute_thresholds,
                newton_iter=expected_gain_newton_iter,
            )
        elif method == "active_query_logdet_greedy":
            q = make_query_active_logdet_greedy(ens, obs_count, rng, obs_sigma, no_duplicate_location=False, absolute_thresholds=absolute_thresholds)
        elif method == "active_query_logdet_greedy_nodup":
            q = make_query_active_logdet_greedy(ens, obs_count, rng, obs_sigma, no_duplicate_location=True, absolute_thresholds=absolute_thresholds)
        else:
            raise ValueError(f"Unknown method: {method}")
        selection_time_ms[t] = 1000.0 * (time.perf_counter() - t_select0)

        q_metrics = evaluate_query_batch_metrics(ens, q, obs_sigma)
        fd_logdet_gain[t] = q_metrics["fd_logdet_gain"]
        fa_trace_gain[t] = q_metrics["fa_trace_gain"]
        query_entropy_mean[t] = q_metrics["query_entropy_mean"]
        duplicate_location_rate[t] = q_metrics["duplicate_location_rate"]
        mean_direction_cosine[t] = q_metrics["mean_direction_cosine"]
        effective_info_rank[t] = q_metrics["effective_info_rank"]

        msel = min(len(q.indices), obs_count)
        selected_indices[t, :msel] = q.indices[:msel]
        selected_thresholds[t, :msel] = q.thresholds[:msel]

        noisy_truth_obs = truth[q.indices] + logistic_noise(rng, q.thresholds.shape, obs_sigma)
        signs = np.where(noisy_truth_obs >= q.thresholds, 1.0, -1.0)
        ens, _ = ida_binary_update(
            ens,
            q.indices,
            q.thresholds,
            signs,
            obs_sigma=obs_sigma,
            inflation=inflation,
        )

        analysis_mean = ens.mean(axis=0)
        analysis_rmse[t] = rmse(analysis_mean, truth)
        analysis_spread[t] = ensemble_spread(ens)
        analysis_spread_over_rmse[t] = safe_ratio(analysis_spread[t], analysis_rmse[t])
        analysis_increment_norm[t] = scaled_norm(analysis_mean - forecast_mean)
        if (not np.isfinite(analysis_rmse[t])) or (not np.all(np.isfinite(ens))):
            break
        threshold_mean[t] = float(np.mean(q.thresholds))
        threshold_std[t] = float(np.std(q.thresholds))
        outcome_rate[t] = float(np.mean(signs > 0))

    return AssimilationResult(
        forecast_rmse, analysis_rmse,
        forecast_spread, analysis_spread,
        forecast_spread_over_rmse, analysis_spread_over_rmse,
        analysis_increment_norm,
        threshold_mean, threshold_std, outcome_rate,
        selected_indices, selected_thresholds,
        fd_logdet_gain, fa_trace_gain, query_entropy_mean, duplicate_location_rate,
        mean_direction_cosine, effective_info_rank, selection_time_ms,
    )


def make_initial_conditions(model: Lorenz96, param: Param, seed: int, nspinup: int, nmember: int, init_spread: float, truth_sd: float=0.1) -> Tuple[np.ndarray, np.ndarray]:
    key = jax.random.PRNGKey(seed)
    state = model.default_state(param)
    key, sub = jax.random.split(key)
    state = model.random_state(sub, param, state, noise_scale=truth_sd)
    state, _ = model.integrate(state, param, nspinup)
    truth0 = np.asarray(state.u)
    rng = np.random.default_rng(seed + 999)
    ens0 = truth0[None, :] + rng.normal(scale=init_spread, size=(nmember, truth0.size))
    return truth0, ens0


def method_list_from_arg(arg: str) -> List[str]:
    default_methods = [
        "etkf_sparse_equality",
        "fixed_threshold",
        "random_threshold",
        "median_threshold",
        "curvature_threshold",
        "active_query_curvature",
        "active_query_logdet_greedy",
        "active_query_logdet_greedy_nodup",
        "active_query_expected_gain",
    ]
    full_expected_gain_methods = default_methods + [
        "active_query_expected_gain_full",
    ]
    key = arg.strip().lower()
    if key in {"all", "default"}:
        # Keep the expensive outcome-wise expected-gain variant out of the
        # default batch unless the user explicitly requests it.
        return default_methods
    if key in {"all_with_full", "all-full", "full"}:
        return full_expected_gain_methods
    return [m.strip() for m in arg.split(",") if m.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0, help="First seed index to run.")
    parser.add_argument("--ncycles", type=int, default=180)
    parser.add_argument("--nspinup", type=int, default=600)
    parser.add_argument("--nx", type=int, default=40)
    parser.add_argument("--nmember", type=int, default=16)
    parser.add_argument("--obs-count", type=int, default=8)
    parser.add_argument("--obs-sigma", type=float, default=1.0)
    parser.add_argument("--absolute-thresholds", type=float, nargs="*", default=[],
                        help="Extra absolute threshold candidates offered to active query methods, e.g., --absolute-thresholds 1.0 for the Lorenz--96 theta=1 baseline.")
    parser.add_argument("--fixed-threshold", type=float, default=1.0,
                        help="Absolute threshold used by the fixed_threshold baseline.")
    parser.add_argument("--point-obs-std", type=float, default=None,
                        help="Gaussian std for ETKF equality obs. Default = obs_sigma*pi/sqrt(3), matching logistic std.")
    parser.add_argument("--inflation", type=float, default=1.04)
    parser.add_argument("--init-spread", type=float, default=1.0)
    parser.add_argument("--forcing", type=float, default=8.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--methods", type=str, default="all")
    parser.add_argument("--expected-gain-newton-iter", type=int, default=10,
                        help="Newton iterations for active_query_expected_gain_full hypothetical IDA solves.")
    parser.add_argument("--output-dir", type=str, default="results/active_query_ida")
    args = parser.parse_args()

    if args.point_obs_std is None:
        args.point_obs_std = args.obs_sigma * math.pi / math.sqrt(3.0)

    output_dir = REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Lorenz96(Config(nx=args.nx, dt=args.dt))
    param = Param(F=jnp.array(args.forcing))

    # Compile the repository Lorenz96 one-step forecast once and reuse it across
    # all methods/seeds.  This avoids repeated JAX compilation inside each method.
    @jax.jit
    def _one_step_jax(u):
        return model.forward(State(u=u), param).u

    v_one_step = jax.jit(jax.vmap(lambda u: model.forward(State(u=u), param).u))

    def one_step_state(u_np: np.ndarray) -> np.ndarray:
        return np.asarray(_one_step_jax(jnp.asarray(u_np)))

    # Warm-up compilation.
    _ = one_step_state(np.zeros(args.nx, dtype=float))
    _ = np.asarray(v_one_step(jnp.zeros((args.nmember, args.nx))))

    methods = method_list_from_arg(args.methods)

    start = time.time()
    all_results: Dict[str, List[AssimilationResult]] = {m: [] for m in methods}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        truth0, ens0 = make_initial_conditions(model, param, seed, args.nspinup, args.nmember, init_spread=args.init_spread)
        for method in methods:
            print(f"Running seed={seed}, method={method}", flush=True)
            res = run_method(
                method=method,
                seed=seed,
                truth0=truth0,
                ens0=ens0,
                model=model,
                param=param,
                one_step_state=one_step_state,
                v_one_step=v_one_step,
                ncycles=args.ncycles,
                obs_count=args.obs_count,
                obs_sigma=args.obs_sigma,
                point_obs_std=args.point_obs_std,
                inflation=args.inflation,
                absolute_thresholds=args.absolute_thresholds,
                fixed_threshold=args.fixed_threshold,
                expected_gain_newton_iter=args.expected_gain_newton_iter,
            )
            all_results[method].append(res)

    rows = []
    per_seed_rows = []
    for method in methods:
        sl = slice(args.ncycles // 2, None)
        per_seed_a = np.array([finite_mean(r.analysis_rmse[sl]) for r in all_results[method]])
        per_seed_f = np.array([finite_mean(r.forecast_rmse[sl]) for r in all_results[method]])
        per_seed_out = np.array([finite_mean(r.outcome_rate[sl]) for r in all_results[method]])
        per_seed_sel_unique = np.array([len(np.unique(r.selected_indices[r.selected_indices >= 0])) for r in all_results[method]])
        per_seed_fd = np.array([finite_mean(r.fd_logdet_gain[sl]) for r in all_results[method]])
        per_seed_fa = np.array([finite_mean(r.fa_trace_gain[sl]) for r in all_results[method]])
        per_seed_ent = np.array([finite_mean(r.query_entropy_mean[sl]) for r in all_results[method]])
        per_seed_dup = np.array([finite_mean(r.duplicate_location_rate[sl]) for r in all_results[method]])
        per_seed_cos = np.array([finite_mean(r.mean_direction_cosine[sl]) for r in all_results[method]])
        per_seed_erank = np.array([finite_mean(r.effective_info_rank[sl]) for r in all_results[method]])
        per_seed_time = np.array([finite_mean(r.selection_time_ms[sl]) for r in all_results[method]])
        per_seed_fspread = np.array([finite_mean(r.forecast_spread[sl]) for r in all_results[method]])
        per_seed_aspread = np.array([finite_mean(r.analysis_spread[sl]) for r in all_results[method]])
        per_seed_fspread_skill = np.array([finite_mean(r.forecast_spread_over_rmse[sl]) for r in all_results[method]])
        per_seed_aspread_skill = np.array([finite_mean(r.analysis_spread_over_rmse[sl]) for r in all_results[method]])
        per_seed_increment = np.array([finite_mean(r.analysis_increment_norm[sl]) for r in all_results[method]])
        for seed_idx in range(len(per_seed_a)):
            per_seed_rows.append({
                "method": method,
                "seed": args.seed_start + seed_idx,
                "forecast_rmse_last_half": float(per_seed_f[seed_idx]),
                "analysis_rmse_last_half": float(per_seed_a[seed_idx]),
                "forecast_spread_last_half": float(per_seed_fspread[seed_idx]) if np.isfinite(per_seed_fspread[seed_idx]) else np.nan,
                "analysis_spread_last_half": float(per_seed_aspread[seed_idx]) if np.isfinite(per_seed_aspread[seed_idx]) else np.nan,
                "forecast_spread_over_rmse_last_half": float(per_seed_fspread_skill[seed_idx]) if np.isfinite(per_seed_fspread_skill[seed_idx]) else np.nan,
                "analysis_spread_over_rmse_last_half": float(per_seed_aspread_skill[seed_idx]) if np.isfinite(per_seed_aspread_skill[seed_idx]) else np.nan,
                "analysis_increment_norm_last_half": float(per_seed_increment[seed_idx]) if np.isfinite(per_seed_increment[seed_idx]) else np.nan,
                "outcome_true_rate_last_half": float(per_seed_out[seed_idx]) if np.isfinite(per_seed_out[seed_idx]) else np.nan,
                "unique_selected_indices": int(per_seed_sel_unique[seed_idx]),
                "fd_logdet_gain_last_half": float(per_seed_fd[seed_idx]) if np.isfinite(per_seed_fd[seed_idx]) else np.nan,
                "fa_trace_gain_last_half": float(per_seed_fa[seed_idx]) if np.isfinite(per_seed_fa[seed_idx]) else np.nan,
                "query_entropy_last_half": float(per_seed_ent[seed_idx]) if np.isfinite(per_seed_ent[seed_idx]) else np.nan,
                "duplicate_location_rate_last_half": float(per_seed_dup[seed_idx]) if np.isfinite(per_seed_dup[seed_idx]) else np.nan,
                "mean_direction_cosine_last_half": float(per_seed_cos[seed_idx]) if np.isfinite(per_seed_cos[seed_idx]) else np.nan,
                "effective_info_rank_last_half": float(per_seed_erank[seed_idx]) if np.isfinite(per_seed_erank[seed_idx]) else np.nan,
                "selection_time_ms_last_half": float(per_seed_time[seed_idx]) if np.isfinite(per_seed_time[seed_idx]) else np.nan,
            })
        rows.append({
            "method": method,
            "forecast_rmse_mean": finite_mean(per_seed_f),
            "forecast_rmse_std": finite_std(per_seed_f),
            "analysis_rmse_mean": finite_mean(per_seed_a),
            "analysis_rmse_std": finite_std(per_seed_a),
            "forecast_spread_mean": finite_mean(per_seed_fspread),
            "forecast_spread_std": finite_std(per_seed_fspread),
            "analysis_spread_mean": finite_mean(per_seed_aspread),
            "analysis_spread_std": finite_std(per_seed_aspread),
            "forecast_spread_over_rmse_mean": finite_mean(per_seed_fspread_skill),
            "analysis_spread_over_rmse_mean": finite_mean(per_seed_aspread_skill),
            "analysis_increment_norm_mean": finite_mean(per_seed_increment),
            "successful_runs": int(np.sum(np.isfinite(per_seed_a))),
            "outcome_true_rate_mean": finite_mean(per_seed_out),
            "unique_selected_indices_mean": finite_mean(per_seed_sel_unique),
            "fd_logdet_gain_mean": finite_mean(per_seed_fd),
            "fd_logdet_gain_std": finite_std(per_seed_fd),
            "fa_trace_gain_mean": finite_mean(per_seed_fa),
            "fa_trace_gain_std": finite_std(per_seed_fa),
            "query_entropy_mean": finite_mean(per_seed_ent),
            "duplicate_location_rate_mean": finite_mean(per_seed_dup),
            "mean_direction_cosine_mean": finite_mean(per_seed_cos),
            "effective_info_rank_mean": finite_mean(per_seed_erank),
            "selection_time_ms_mean": finite_mean(per_seed_time),
        })

    # Save timeseries and selected indices.
    np.savez(
        output_dir / "timeseries.npz",
        **{f"{m}_analysis_rmse": np.stack([r.analysis_rmse for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_forecast_rmse": np.stack([r.forecast_rmse for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_forecast_spread": np.stack([r.forecast_spread for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_analysis_spread": np.stack([r.analysis_spread for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_forecast_spread_over_rmse": np.stack([r.forecast_spread_over_rmse for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_analysis_spread_over_rmse": np.stack([r.analysis_spread_over_rmse for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_analysis_increment_norm": np.stack([r.analysis_increment_norm for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_selected_indices": np.stack([r.selected_indices for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_selected_thresholds": np.stack([r.selected_thresholds for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_fd_logdet_gain": np.stack([r.fd_logdet_gain for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_fa_trace_gain": np.stack([r.fa_trace_gain for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_query_entropy_mean": np.stack([r.query_entropy_mean for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_duplicate_location_rate": np.stack([r.duplicate_location_rate for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_mean_direction_cosine": np.stack([r.mean_direction_cosine for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_effective_info_rank": np.stack([r.effective_info_rank for r in all_results[m]], axis=0) for m in methods},
        **{f"{m}_selection_time_ms": np.stack([r.selection_time_ms for r in all_results[m]], axis=0) for m in methods},
    )
    with open(output_dir / "summary.json", "w") as f:
        json.dump({"config": vars(args), "summary": rows, "per_seed": per_seed_rows}, f, indent=2)

    with open(output_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / "per_seed_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_seed_rows)

    # Save selected-index frequency diagnostics.  This directly tests whether a
    # method behaves like a persistent observing network or scans across all
    # Lorenz--96 state components.
    freq_rows = []
    freq_mean_rows = []
    for method in methods:
        per_seed_counts = []
        for seed_idx, r in enumerate(all_results[method]):
            valid = r.selected_indices[r.selected_indices >= 0].astype(int)
            counts = np.bincount(valid, minlength=args.nx)
            total = int(counts.sum())
            per_seed_counts.append(counts)
            for index, count in enumerate(counts):
                freq_rows.append({
                    "method": method,
                    "seed": args.seed_start + seed_idx,
                    "index": index,
                    "count": int(count),
                    "fraction": float(count / total) if total > 0 else np.nan,
                })
        if per_seed_counts:
            counts_arr = np.stack(per_seed_counts, axis=0)
            totals = counts_arr.sum(axis=1, keepdims=True)
            frac_arr = np.divide(
                counts_arr,
                totals,
                out=np.full_like(counts_arr, np.nan, dtype=float),
                where=totals > 0,
            )
            for index in range(args.nx):
                freq_mean_rows.append({
                    "method": method,
                    "index": index,
                    "count_mean": finite_mean(counts_arr[:, index]),
                    "count_std": finite_std(counts_arr[:, index]),
                    "fraction_mean": finite_mean(frac_arr[:, index]),
                    "fraction_std": finite_std(frac_arr[:, index]),
                })

    if freq_rows:
        with open(output_dir / "selected_index_frequency.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(freq_rows[0].keys()))
            writer.writeheader()
            writer.writerows(freq_rows)
    if freq_mean_rows:
        with open(output_dir / "selected_index_frequency_mean.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(freq_mean_rows[0].keys()))
            writer.writeheader()
            writer.writerows(freq_mean_rows)

    # Plot.
    import matplotlib.pyplot as plt

    x = np.arange(args.ncycles)
    plt.figure(figsize=(9, 5.5))
    for method in methods:
        arr = np.stack([r.analysis_rmse for r in all_results[method]], axis=0)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        plt.plot(x, mean, label=method)
        if arr.shape[0] > 1:
            plt.fill_between(x, mean - 0.5 * std, mean + 0.5 * std, alpha=0.12)
    plt.xlabel("DA cycle")
    plt.ylabel("analysis RMSE")
    plt.title("Active Query Design for IDA on Lorenz-96")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "analysis_rmse.png", dpi=200)

    plt.figure(figsize=(9, 4.8))
    labels = [r["method"] for r in rows]
    vals = [r["analysis_rmse_mean"] for r in rows]
    errs = [r["analysis_rmse_std"] for r in rows]
    plt.bar(np.arange(len(labels)), vals, yerr=errs, capsize=3)
    plt.xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    plt.ylabel("mean analysis RMSE (last half)")
    plt.title("Last-half RMSE summary across seeds")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "summary_bar.png", dpi=200)

    # Selection heatmap for active methods.
    active_methods = [m for m in methods if m.startswith("active_query")]
    if active_methods:
        plt.figure(figsize=(9, 3.8))
        width = 0.8 / len(active_methods)
        xs = np.arange(args.nx)
        for j, method in enumerate(active_methods):
            idx_all = np.concatenate([r.selected_indices.reshape(-1) for r in all_results[method]])
            idx_all = idx_all[idx_all >= 0]
            counts = np.bincount(idx_all, minlength=args.nx)
            plt.bar(xs + j * width, counts, width=width, label=method)
        plt.xlabel("Lorenz-96 state index")
        plt.ylabel("selection count")
        plt.title("Selected query locations")
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / "selected_locations.png", dpi=200)

    # Spread-skill ratio plot.  Values much smaller than 1 indicate that the
    # ensemble is overconfident relative to the actual analysis RMSE.
    plt.figure(figsize=(9, 5.2))
    for method in methods:
        arr = np.stack([r.analysis_spread_over_rmse for r in all_results[method]], axis=0)
        mean = np.nanmean(arr, axis=0)
        plt.plot(x, mean, label=method)
    plt.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="spread/RMSE = 1")
    plt.xlabel("DA cycle")
    plt.ylabel("analysis spread / analysis RMSE")
    plt.title("Lorenz-96 analysis spread-skill ratio")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "analysis_spread_skill_ratio.png", dpi=200)

    # Analysis spread plot.
    plt.figure(figsize=(9, 5.2))
    for method in methods:
        arr = np.stack([r.analysis_spread for r in all_results[method]], axis=0)
        mean = np.nanmean(arr, axis=0)
        plt.plot(x, mean, label=method)
    plt.xlabel("DA cycle")
    plt.ylabel("analysis ensemble spread")
    plt.title("Lorenz-96 analysis ensemble spread")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "analysis_spread.png", dpi=200)

    # Analysis increment norm plot.
    plt.figure(figsize=(9, 5.2))
    for method in methods:
        arr = np.stack([r.analysis_increment_norm for r in all_results[method]], axis=0)
        mean = np.nanmean(arr, axis=0)
        plt.plot(x, mean, label=method)
    plt.xlabel("DA cycle")
    plt.ylabel(r"$||\bar{x}^a-\bar{x}^f|| / \sqrt{n}$")
    plt.title("Lorenz-96 analysis increment norm")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "analysis_increment_norm.png", dpi=200)

    # Mean selected-index frequency for all methods.
    if freq_mean_rows:
        plt.figure(figsize=(10, 4.8))
        xs = np.arange(args.nx)
        for method in methods:
            frac = np.full(args.nx, np.nan)
            for row in freq_mean_rows:
                if row["method"] == method:
                    frac[int(row["index"])] = row["fraction_mean"]
            if np.any(np.isfinite(frac)):
                plt.plot(xs, frac, marker="o", markersize=3, linewidth=1.2, label=method)
        plt.xlabel("Lorenz-96 state index")
        plt.ylabel("mean selection fraction")
        plt.title("Mean selected-index frequency")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / "selected_index_frequency_mean.png", dpi=200)

    elapsed = time.time() - start


    # Additional selection-quality plots.
    metric_names = [
        ("forecast_spread", "forecast ensemble spread"),
        ("analysis_spread", "analysis ensemble spread"),
        ("forecast_spread_over_rmse", "forecast spread / forecast RMSE"),
        ("analysis_spread_over_rmse", "analysis spread / analysis RMSE"),
        ("analysis_increment_norm", r"analysis increment norm $||\bar{x}^a-\bar{x}^f||/\sqrt{n}$"),
        ("fd_logdet_gain", "log-det Fisher surrogate gain $F_D$"),
        ("fa_trace_gain", "trace / A-optimal surrogate gain $F_A$"),
        ("selection_time_ms", "query selection time [ms]"),
        ("duplicate_location_rate", "duplicate location rate"),
        ("mean_direction_cosine", "mean direction cosine"),
        ("effective_info_rank", "effective information rank"),
        ("query_entropy_mean", "selected-query entropy"),
    ]
    metric_getter = {
        "forecast_spread": lambda r: r.forecast_spread,
        "analysis_spread": lambda r: r.analysis_spread,
        "forecast_spread_over_rmse": lambda r: r.forecast_spread_over_rmse,
        "analysis_spread_over_rmse": lambda r: r.analysis_spread_over_rmse,
        "analysis_increment_norm": lambda r: r.analysis_increment_norm,
        "fd_logdet_gain": lambda r: r.fd_logdet_gain,
        "fa_trace_gain": lambda r: r.fa_trace_gain,
        "selection_time_ms": lambda r: r.selection_time_ms,
        "duplicate_location_rate": lambda r: r.duplicate_location_rate,
        "mean_direction_cosine": lambda r: r.mean_direction_cosine,
        "effective_info_rank": lambda r: r.effective_info_rank,
        "query_entropy_mean": lambda r: r.query_entropy_mean,
    }
    for metric_key, ylabel in metric_names:
        plt.figure(figsize=(9, 4.8))
        vals = []
        errs = []
        labels_m = []
        for method in methods:
            arr = np.array([finite_mean(metric_getter[metric_key](r)[args.ncycles // 2:]) for r in all_results[method]])
            if np.all(~np.isfinite(arr)):
                continue
            vals.append(float(np.nanmean(arr)))
            errs.append(float(np.nanstd(arr, ddof=1) if len(arr) > 1 else 0.0))
            labels_m.append(method)
        if labels_m:
            plt.bar(np.arange(len(labels_m)), vals, yerr=errs, capsize=3)
            plt.xticks(np.arange(len(labels_m)), labels_m, rotation=25, ha="right")
            plt.ylabel(ylabel)
            plt.title(ylabel + " (last half)")
            plt.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_dir / f"{metric_key}_bar.png", dpi=200)

    run_info = {
        "elapsed_seconds": elapsed,
        "command_config": vars(args),
        "methods": methods,
        "notes": [
            "ETKF equality observations use Gaussian noise with std point_obs_std.",
            "Binary IDA observations use logistic noise with scale obs_sigma.",
            "active_query_expected_gain is retained as the local Laplace trace-reduction proxy.",
            "active_query_expected_gain_full solves hypothetical yes/no IDA updates for each single candidate query and scores the outcome-wise expected Laplace trace reduction; it is much slower and is not included in the default/all method list. Use --methods active_query_expected_gain_full or --methods all_with_full to run it.",
            "Log-det greedy AQD-IDA uses a fixed local Fisher/log-det surrogate for query selection; the greedy approximation guarantee applies to this surrogate, not to final RMSE.",
            "Selection-quality diagnostics include F_D, F_A, entropy, redundancy, diversity, effective rank, selection runtime, ensemble spread, spread/RMSE ratios, analysis increments, and selected-index frequencies.",
            "Active query methods can include fixed absolute threshold candidates via --absolute-thresholds; use --absolute-thresholds 1.0 to match the Lorenz--96 fixed-threshold baseline candidate set.",
            "Summary statistics use finite runs only and report successful_runs so divergent baselines do not silently contaminate averages.",
        ],
    }
    with open(output_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print("\nSummary:")
    for row in rows:
        print(row)
    print(f"\nElapsed seconds: {elapsed:.2f}")
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
