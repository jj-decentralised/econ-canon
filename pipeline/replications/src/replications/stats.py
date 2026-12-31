"""Standardised econometric estimators, structural break tests, sparkline downsampling,
and deterministic 5-tier replication verdict rubric.

All estimators operate on genuine numerical arrays/DataFrames with strict finite-value
checks and exact statsmodels / Frisch-Waugh-Lovell parity.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from replications.schemas import ReplicationVerdict

_VALID_OLS_COV_TYPES = frozenset({"HC0", "HC1", "HC2", "HC3", "HAC", "nonrobust"})


def _align_xy(
    y: Any,
    X: Any,
    *,
    add_constant: bool = True,
    check_rank: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Align target `y` and design matrix `X`, drop non-finite rows, and prepend constant.

    Supports pandas Series/DataFrame index inner-joins as well as raw 1D/2D NumPy arrays.
    Chronologically sorts `DatetimeIndex`/`PeriodIndex` joins so time-series estimators
    (such as HAC Newey-West) always operate in strict time order.
    Returns `(y_clean, X_clean, col_names, primary_idx)`.
    """
    if isinstance(y, (pd.Series, pd.DataFrame)) and isinstance(
        X, (pd.Series, pd.DataFrame)
    ):
        y_series = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y
        y_series = pd.to_numeric(y_series, errors="coerce").rename("__y__")
        if isinstance(X, pd.Series):
            col_name = str(X.name) if X.name is not None else "x0"
            X_df = pd.to_numeric(X, errors="coerce").to_frame(name=col_name)
        else:
            raw_x_names = [str(c) for c in X.columns]
            if len(set(raw_x_names)) != len(raw_x_names):
                raise ValueError(f"Duplicate column names in X: {raw_x_names}")
            X_df = X.apply(pd.to_numeric, errors="coerce")
            X_df.columns = raw_x_names
        joined = pd.concat([y_series, X_df], axis=1, join="inner")
        if (
            isinstance(joined.index, (pd.DatetimeIndex, pd.PeriodIndex))
            and not joined.index.is_monotonic_increasing
        ):
            joined = joined.sort_index(kind="mergesort")
        y_arr = joined.iloc[:, 0].to_numpy(dtype=float)
        X_arr = joined.iloc[:, 1:].to_numpy(dtype=float)
        names = list(X_df.columns)
    else:
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if isinstance(X, pd.DataFrame):
            names = [str(c) for c in X.columns]
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate column names in X: {names}")
            X_arr = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        elif isinstance(X, pd.Series):
            names = [str(X.name) if X.name is not None else "x0"]
            X_arr = (
                pd.to_numeric(X, errors="coerce")
                .to_numpy(dtype=float)
                .reshape(-1, 1)
            )
        else:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            elif X_arr.ndim != 2:
                raise ValueError(f"X must be 1D or 2D, got shape {X_arr.shape}")
            names = [f"x{i}" for i in range(X_arr.shape[1])]
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError(
                f"Length mismatch: len(y)={len(y_arr)} != X.shape[0]={X_arr.shape[0]}"
            )

    if X_arr.shape[1] == 0:
        raise ValueError("Design matrix X must have at least one column")

    finite_mask = np.isfinite(y_arr) & np.all(np.isfinite(X_arr), axis=1)
    y_clean = y_arr[finite_mask]
    X_clean = X_arr[finite_mask]

    if len(y_clean) == 0:
        raise ValueError("No finite observations remain after alignment")

    has_const_idx: int | None = None
    for idx in range(X_clean.shape[1]):
        if np.allclose(X_clean[:, idx], 1.0, rtol=0.0, atol=1e-12):
            has_const_idx = idx
            break

    if add_constant and has_const_idx is None:
        ones = np.ones((X_clean.shape[0], 1), dtype=float)
        X_clean = np.hstack([ones, X_clean])
        const_name = "const"
        if const_name in names:
            const_name = "_const"
            if const_name in names:
                const_name = "__const__"
            suffix = 1
            while const_name in names:
                const_name = f"__const_{suffix}__"
                suffix += 1
        names = [const_name, *names]
        primary_idx = 1 if X_clean.shape[1] >= 2 else 0
    elif has_const_idx == 0 and X_clean.shape[1] >= 2:
        primary_idx = 1
    else:
        primary_idx = 0

    k_total = X_clean.shape[1]
    if len(y_clean) <= k_total:
        raise ValueError(
            f"Insufficient degrees of freedom: nobs={len(y_clean)} <= k={k_total}"
        )

    if check_rank:
        col_norms = np.linalg.norm(X_clean, axis=0)
        if np.any(col_norms <= 0.0):
            raise ValueError("Collinear or rank-deficient design matrix X")
        X_norm = X_clean / col_norms
        s = np.linalg.svd(X_norm, compute_uv=False)
        tol = max(X_norm.shape) * np.finfo(float).eps * s[0] * 1e3
        if int(np.linalg.matrix_rank(X_norm)) < k_total or len(s) < k_total or s[-1] <= tol:
            raise ValueError("Collinear or rank-deficient design matrix X")

    return y_clean, X_clean, names, primary_idx


def ols_fit(
    y: Any,
    X: Any,
    cov_type: str = "HC1",
    maxlags: int | None = None,
    add_constant: bool = True,
) -> dict[str, Any]:
    """Fit OLS via statsmodels with HC1 (default), HAC (Newey-West), or nonrobust SEs."""
    if cov_type not in _VALID_OLS_COV_TYPES:
        raise ValueError(
            f"Unsupported cov_type={cov_type!r}; expected one of {sorted(_VALID_OLS_COV_TYPES)}"
        )

    y_c, X_c, names, primary_idx = _align_xy(y, X, add_constant=add_constant)
    model = sm.OLS(y_c, X_c)

    eff_maxlags: int | None = None
    if cov_type == "HAC":
        n = len(y_c)
        if maxlags is None:
            auto_lag = int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
            eff_maxlags = min(auto_lag, max(0, n - 2)) if n < 5 else auto_lag
        else:
            if isinstance(maxlags, (bool, np.bool_)) or not isinstance(
                maxlags, (int, np.integer)
            ):
                raise ValueError(
                    f"maxlags must be an integer in [0, {n - 1}], got {maxlags!r}"
                )
            eff_maxlags = int(maxlags)
            if eff_maxlags < 0 or eff_maxlags >= n:
                raise ValueError(
                    f"maxlags must satisfy 0 <= maxlags < nobs ({n}), got {eff_maxlags}"
                )
        res = model.fit(cov_type="HAC", cov_kwds={"maxlags": eff_maxlags})
    elif cov_type == "nonrobust":
        res = model.fit()
    else:
        res = model.fit(cov_type=cov_type)

    params = np.asarray(res.params, dtype=float)
    bse = np.asarray(res.bse, dtype=float)
    pvalues = np.asarray(res.pvalues, dtype=float)

    return {
        "coef": float(params[primary_idx]),
        "se": float(bse[primary_idx]),
        "pvalue": float(pvalues[primary_idx]),
        "r2": float(res.rsquared),
        "nobs": int(res.nobs),
        "params": {name: float(val) for name, val in zip(names, params)},
        "pvalues": {name: float(val) for name, val in zip(names, pvalues)},
        "bse": {name: float(val) for name, val in zip(names, bse)},
        "resid": np.asarray(res.resid, dtype=float),
        "cov_type": cov_type,
        "maxlags": eff_maxlags,
    }


def _mann_whitney_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact tie-aware ROC AUC via Mann-Whitney rank statistic."""
    y_int = np.asarray(y_bin, dtype=int)
    n1 = int(np.sum(y_int == 1))
    n0 = int(np.sum(y_int == 0))
    if n1 == 0 or n0 == 0:
        raise ValueError("Both binary classes (0 and 1) must be present for AUROC")
    ranks = scipy_stats.rankdata(np.asarray(scores, dtype=float), method="average")
    rank_sum_pos = float(np.sum(ranks[y_int == 1]))
    auroc = (rank_sum_pos - (n1 * (n1 + 1)) / 2.0) / float(n1 * n0)
    return float(np.clip(auroc, 0.0, 1.0))


def probit_logit_auroc(
    y_bin: Any,
    X: Any,
    model: str = "probit",
    add_constant: bool = True,
) -> dict[str, Any]:
    """Fit binary Probit or Logit with convergence-checked BFGS/Powell fallback and exact AUROC."""
    model_norm = model.strip().lower()
    if model_norm not in {"probit", "logit"}:
        raise ValueError(f"model must be 'probit' or 'logit', got {model!r}")

    y_c, X_c, names, primary_idx = _align_xy(y_bin, X, add_constant=add_constant)
    unique_vals = set(np.unique(y_c).tolist())
    if not unique_vals.issubset({0.0, 1.0}):
        raise ValueError(f"y_bin must contain only 0 and 1 values, got {sorted(unique_vals)}")
    y_int = y_c.astype(int)
    n1 = int(np.sum(y_int == 1))
    n0 = int(np.sum(y_int == 0))
    if n1 == 0 or n0 == 0:
        raise ValueError(
            f"y_bin must contain both classes (0 and 1); got n1={n1}, n0={n0}"
        )

    est = sm.Probit(y_int, X_c) if model_norm == "probit" else sm.Logit(y_int, X_c)

    def _is_usable(result: Any) -> bool:
        converged = bool(result.mle_retvals.get("converged", False))
        params_ok = bool(np.all(np.isfinite(result.params)))
        bse_ok = bool(np.all(np.isfinite(result.bse)))
        return converged and params_ok and bse_ok

    res = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cand = est.fit(disp=False)
            if _is_usable(cand):
                res = cand
            else:
                res = cand
                try:
                    bfgs = est.fit(method="bfgs", maxiter=500, disp=False)
                    res_llf = float(getattr(res, "llf", np.nan))
                    bfgs_llf = float(getattr(bfgs, "llf", np.nan))
                    bfgs_llf_ok = (
                        not math.isfinite(res_llf)
                        or (math.isfinite(bfgs_llf) and bfgs_llf >= res_llf - 1e-3)
                    )
                    if np.all(np.isfinite(bfgs.params)) and (
                        (_is_usable(bfgs) and bfgs_llf_ok)
                        or not np.all(np.isfinite(res.params))
                    ):
                        res = bfgs
                except (PerfectSeparationError, np.linalg.LinAlgError, ValueError, RuntimeError):
                    pass
        except (PerfectSeparationError, np.linalg.LinAlgError, ValueError, RuntimeError):
            try:
                res = est.fit(method="bfgs", maxiter=500, disp=False)
            except (PerfectSeparationError, np.linalg.LinAlgError, ValueError, RuntimeError):
                res = est.fit(method="powell", maxiter=1000, disp=False)

        if res is None or not np.all(np.isfinite(res.params)):
            res = est.fit(method="powell", maxiter=1000, disp=False)

    params = np.asarray(res.params, dtype=float)
    bse = np.asarray(res.bse, dtype=float)
    pvalues = np.asarray(res.pvalues, dtype=float)
    probs = np.asarray(res.predict(X_c), dtype=float)
    auroc = _mann_whitney_auroc(y_int, probs)
    pseudo_r2 = float(res.prsquared) if np.isfinite(res.prsquared) else None

    return {
        "coef": float(params[primary_idx]),
        "se": float(bse[primary_idx]) if np.isfinite(bse[primary_idx]) else None,
        "pvalue": float(pvalues[primary_idx]) if np.isfinite(pvalues[primary_idx]) else None,
        "pseudo_r2": pseudo_r2,
        "auroc": float(auroc),
        "nobs": int(res.nobs),
        "params": {name: float(val) for name, val in zip(names, params)},
        "bse": {
            name: (float(val) if np.isfinite(val) else None)
            for name, val in zip(names, bse)
        },
        "pvalues": {
            name: (float(val) if np.isfinite(val) else None)
            for name, val in zip(names, pvalues)
        },
        "predicted_prob": probs,
        "model": model_norm,
        "converged": bool(res.mle_retvals.get("converged", False)),
    }


def quantile_reg(
    y: Any,
    X: Any,
    quantiles: Sequence[float] = (0.05, 0.50, 0.95),
    add_constant: bool = True,
) -> dict[float, dict[str, Any]]:
    """Fit statsmodels QuantReg across each requested quantile in (0, 1)."""
    q_list = [float(q) for q in quantiles]
    if not q_list:
        raise ValueError("quantiles must be non-empty")
    for q in q_list:
        if not (0.0 < q < 1.0):
            raise ValueError(f"Each quantile must lie strictly in (0, 1), got {q}")

    y_c, X_c, names, primary_idx = _align_xy(y, X, add_constant=add_constant)
    qr = QuantReg(y_c, X_c)

    out: dict[float, dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for q in q_list:
            res = qr.fit(q=q, max_iter=2000)
            params = np.asarray(res.params, dtype=float)
            bse = np.asarray(res.bse, dtype=float)
            pvalues = np.asarray(res.pvalues, dtype=float)
            out[q] = {
                "coef": float(params[primary_idx]),
                "se": float(bse[primary_idx]),
                "pvalue": float(pvalues[primary_idx]),
                "pseudo_r2": float(res.prsquared) if np.isfinite(res.prsquared) else None,
                "nobs": int(res.nobs),
                "params": {name: float(val) for name, val in zip(names, params)},
                "bse": {name: float(val) for name, val in zip(names, bse)},
                "pvalues": {name: float(val) for name, val in zip(names, pvalues)},
            }
    return out


def ar1_halflife(
    series: Any,
    cov_type: str = "HC1",
    maxlags: int | None = None,
) -> dict[str, Any]:
    """Fit AR(1) x_t = c + rho * x_{t-1} + e_t (lagging BEFORE dropping NaNs) and half-life."""
    if (
        isinstance(series, pd.Series)
        and isinstance(series.index, (pd.DatetimeIndex, pd.PeriodIndex))
        and not series.index.is_monotonic_increasing
    ):
        series = series.sort_index(kind="mergesort")
    arr = np.asarray(series, dtype=float).reshape(-1)
    if len(arr) < 4:
        raise ValueError(f"AR(1) requires at least 4 observations, got {len(arr)}")

    # Lag BEFORE dropping NaNs so missing periods never falsely pair x_{t+1} with x_{t-1}.
    x_curr = arr[1:]
    x_lag = arr[:-1]
    valid = np.isfinite(x_curr) & np.isfinite(x_lag)
    if int(np.sum(valid)) < 3:
        raise ValueError(
            f"AR(1) requires at least 3 valid adjacent pairs, got {int(np.sum(valid))}"
        )
    if float(np.std(x_lag[valid])) <= 1e-12:
        raise ValueError("Series has zero variance; AR(1) persistence is undefined")

    fit = ols_fit(x_curr, x_lag, cov_type=cov_type, maxlags=maxlags, add_constant=True)
    rho = float(fit["coef"])
    halflife = float(-math.log(2.0) / math.log(rho)) if (0.0 < rho < 1.0) else None

    return {
        "rho": rho,
        "se": float(fit["se"]),
        "pvalue": float(fit["pvalue"]),
        "halflife_periods": halflife,
        "nobs": int(fit["nobs"]),
        "intercept": float(fit["params"]["const"]),
        "r2": float(fit["r2"]),
    }


def panel_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: str | Sequence[str],
    entity_col: str,
    time_col: str | None = None,
    cluster_entity: bool = True,
    use_t: bool = False,
) -> dict[str, Any]:
    """Exact Frisch-Waugh-Lovell (FWL) 1-way or 2-way Fixed-Effects OLS on unbalanced panels.

    Matches full statsmodels LSDV (`OLS` with explicit entity & time dummies + entity-clustered
    or HC1 sandwich covariance) to <= 1e-10, including exact absorbed DOF on disconnected
    bipartite entity-time components.
    """
    x_list = [x_cols] if isinstance(x_cols, str) else list(x_cols)
    if not x_list:
        raise ValueError("x_cols must contain at least one regressor column")
    if len(set(x_list)) != len(x_list):
        raise ValueError(f"Duplicate regressor columns in x_cols: {x_list}")

    reserved_cols = {y_col, entity_col}
    if time_col is not None:
        reserved_cols.add(time_col)
    overlap = [c for c in x_list if c in reserved_cols]
    if overlap:
        raise ValueError(
            f"x_cols must not overlap with y_col/entity_col/time_col: {overlap}"
        )
    if y_col == entity_col or (
        time_col is not None and (y_col == time_col or entity_col == time_col)
    ):
        raise ValueError("y_col, entity_col, and time_col must be distinct column names")

    required_cols = [y_col, *x_list, entity_col]
    if time_col is not None:
        required_cols.append(time_col)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")

    sub = df.loc[:, required_cols].copy()
    for col in [y_col, *x_list]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    # Drop rows with missing entity/time keys or non-finite numeric values
    valid_mask = sub[entity_col].notna()
    if time_col is not None:
        valid_mask &= sub[time_col].notna()
    y_num = sub[y_col].to_numpy(dtype=float)
    X_num = sub[x_list].to_numpy(dtype=float)
    valid_mask &= np.isfinite(y_num) & np.all(np.isfinite(X_num), axis=1)

    sub = sub.loc[valid_mask].reset_index(drop=True)
    n = len(sub)
    if n == 0:
        raise ValueError("No valid observations remain for panel_fe_ols")

    y = sub[y_col].to_numpy(dtype=float)
    X = sub[x_list].to_numpy(dtype=float)
    ent_codes, ent_uniques = pd.factorize(sub[entity_col], sort=True)
    G = len(ent_uniques)
    if cluster_entity and G < 2:
        raise ValueError(
            f"Entity-clustered SEs require at least 2 entities, got G={G}"
        )

    ent_counts = np.bincount(ent_codes, minlength=G).astype(float)

    def _demean_entity(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            sums = np.bincount(ent_codes, weights=arr, minlength=G)
            means = sums / ent_counts
            return arr - means[ent_codes]
        sums = np.zeros((G, arr.shape[1]), dtype=float)
        np.add.at(sums, ent_codes, arr)
        means = sums / ent_counts[:, None]
        return arr - means[ent_codes]

    y_tilde = _demean_entity(y)
    X_tilde = _demean_entity(X)
    k_absorbed = G
    n_periods: int | None = None

    if time_col is not None:
        n_periods = int(sub[time_col].nunique())
        D_time = pd.get_dummies(
            sub[time_col], drop_first=True, dtype=float
        ).to_numpy(dtype=float)
        if D_time.shape[1] > 0:
            T_tilde = _demean_entity(D_time)
            rhs = np.column_stack([y_tilde, X_tilde])
            coefs, _, rank_t, _ = np.linalg.lstsq(T_tilde, rhs, rcond=None)
            y_tilde = y_tilde - T_tilde @ coefs[:, 0]
            X_tilde = X_tilde - T_tilde @ coefs[:, 1:]
            k_absorbed = G + int(rank_t)

    k_x = len(x_list)
    k_total = k_x + k_absorbed
    df_resid = n - k_total
    if df_resid <= 0:
        raise ValueError(
            f"Insufficient residual degrees of freedom: n={n}, k_total={k_total}"
        )

    orig_norms = np.linalg.norm(X, axis=0)
    tilde_norms = np.linalg.norm(X_tilde, axis=0)
    absorbed_cols = [
        name
        for name, tnorm, onorm in zip(x_list, tilde_norms, orig_norms)
        if onorm == 0.0 or tnorm <= 1e-10 * onorm
    ]
    if absorbed_cols:
        raise ValueError(
            f"Regressor(s) absorbed by fixed effects (zero within variation): {absorbed_cols}"
        )

    X_norm = X_tilde / tilde_norms
    s = np.linalg.svd(X_norm, compute_uv=False)
    tol = max(X_norm.shape) * np.finfo(float).eps * s[0] * 1e3
    if int(np.linalg.matrix_rank(X_norm)) < k_x or len(s) < k_x or s[-1] <= tol:
        raise ValueError(
            "Collinear regressors after fixed-effects absorption (rank-deficient X_tilde)"
        )

    xtx = X_tilde.T @ X_tilde
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Collinear regressors after fixed-effects absorption (singular X'X)"
        ) from exc

    beta = xtx_inv @ (X_tilde.T @ y_tilde)
    resid = y_tilde - X_tilde @ beta

    if cluster_entity:
        scores = np.zeros((G, k_x), dtype=float)
        np.add.at(scores, ent_codes, X_tilde * resid[:, None])
        meat = scores.T @ scores
        scale = (G / (G - 1.0)) * ((n - 1.0) / float(df_resid))
        vcov = scale * (xtx_inv @ meat @ xtx_inv)
        cov_label = "cluster"
    else:
        xe = X_tilde * resid[:, None]
        meat = xe.T @ xe
        scale = float(n) / float(df_resid)
        vcov = scale * (xtx_inv @ meat @ xtx_inv)
        cov_label = "HC1"

    diag_v = np.maximum(np.diag(vcov), 0.0)
    bse = np.sqrt(diag_v)
    tstats = np.divide(beta, bse, out=np.full_like(beta, np.nan), where=bse > 0)

    if use_t:
        df_t = (G - 1) if cluster_entity else df_resid
        pvalues = 2.0 * scipy_stats.t.sf(np.abs(tstats), df=df_t)
    else:
        pvalues = 2.0 * scipy_stats.norm.sf(np.abs(tstats))

    tss_within = float(np.sum(y_tilde**2))
    rss = float(np.sum(resid**2))
    r2_within = (1.0 - rss / tss_within) if tss_within > 0 else 0.0

    return {
        "coef": float(beta[0]),
        "se": float(bse[0]),
        "pvalue": float(pvalues[0]),
        "r2": float(r2_within),
        "r2_within": float(r2_within),
        "nobs": int(n),
        "n_entities": int(G),
        "n_periods": n_periods,
        "df_resid": int(df_resid),
        "k_absorbed": int(k_absorbed),
        "params": {name: float(val) for name, val in zip(x_list, beta)},
        "bse": {name: float(val) for name, val in zip(x_list, bse)},
        "pvalues": {name: float(val) for name, val in zip(x_list, pvalues)},
        "resid": resid,
        "cov_type": cov_label,
    }


def chow_welch_break_test(
    orig_est: float,
    orig_se: float | None,
    orig_n: int,
    mod_est: float,
    mod_se: float | None,
    mod_n: int,
    break_year: int | None,
) -> dict[str, Any]:
    """Two-sample Welch t-test comparing original vs modern period parameter estimates."""
    if isinstance(orig_se, (bool, np.bool_)) or isinstance(mod_se, (bool, np.bool_)):
        raise ValueError("Standard errors must be non-negative numeric floats or None, not booleans")
    if orig_se is not None and math.isfinite(float(orig_se)) and float(orig_se) < 0.0:
        raise ValueError(f"Standard errors must be non-negative, got orig_se={orig_se}")
    if mod_se is not None and math.isfinite(float(mod_se)) and float(mod_se) < 0.0:
        raise ValueError(f"Standard errors must be non-negative, got mod_se={mod_se}")

    out_year = int(break_year) if break_year is not None else None
    if (
        orig_se is None
        or mod_se is None
        or not (math.isfinite(orig_est) and math.isfinite(mod_est))
        or not (math.isfinite(orig_se) and math.isfinite(mod_se))
    ):
        return {
            "test_name": "Split-Sample Welch t-Test",
            "statistic": None,
            "p_value": None,
            "break_year": out_year,
        }

    v1 = float(orig_se) ** 2
    v2 = float(mod_se) ** 2
    denom_var = v1 + v2
    if denom_var <= 0.0:
        return {
            "test_name": "Split-Sample Welch t-Test",
            "statistic": None,
            "p_value": None,
            "break_year": out_year,
        }

    t_stat = (float(mod_est) - float(orig_est)) / math.sqrt(denom_var)
    if orig_n >= 2 and mod_n >= 2:
        dof_denom = (v1**2) / float(orig_n - 1) + (v2**2) / float(mod_n - 1)
        dof = (denom_var**2) / dof_denom
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=dof))
    else:
        p_val = float(2.0 * scipy_stats.norm.sf(abs(t_stat)))

    return {
        "test_name": "Split-Sample Welch t-Test",
        "statistic": float(t_stat),
        "p_value": p_val,
        "break_year": out_year,
    }


def chow_f_test(
    y_orig: Any,
    X_orig: Any,
    y_mod: Any,
    X_mod: Any,
    break_year: int | None,
    add_constant: bool = True,
) -> dict[str, Any]:
    """Exact Chow (1960) F-test for structural parameter break across two sub-samples."""
    y1, X1, _, _ = _align_xy(y_orig, X_orig, add_constant=add_constant)
    y2, X2, _, _ = _align_xy(y_mod, X_mod, add_constant=add_constant)
    out_year = int(break_year) if break_year is not None else None

    if X1.shape[1] != X2.shape[1]:
        raise ValueError(
            f"Regressor column mismatch between samples: {X1.shape[1]} vs {X2.shape[1]}"
        )

    k = X1.shape[1]
    n1, n2 = len(y1), len(y2)
    df_denom = n1 + n2 - 2 * k
    if n1 <= k or n2 <= k or df_denom <= 0:
        raise ValueError(
            f"Insufficient sample sizes for Chow F-test: n1={n1}, n2={n2}, k={k}"
        )

    y_pool = np.concatenate([y1, y2])
    X_pool = np.vstack([X1, X2])

    rss1 = float(sm.OLS(y1, X1).fit().ssr)
    rss2 = float(sm.OLS(y2, X2).fit().ssr)
    rss_pool = float(sm.OLS(y_pool, X_pool).fit().ssr)
    rss_unrestricted = rss1 + rss2

    if rss_unrestricted <= 0.0:
        return {
            "test_name": "Chow Structural Break F-Test",
            "statistic": None,
            "p_value": None,
            "break_year": out_year,
        }

    f_stat = (max(0.0, rss_pool - rss_unrestricted) / float(k)) / (
        rss_unrestricted / float(df_denom)
    )
    p_val = float(scipy_stats.f.sf(f_stat, dfn=k, dfd=df_denom))

    return {
        "test_name": "Chow Structural Break F-Test",
        "statistic": float(f_stat),
        "p_value": p_val,
        "break_year": out_year,
    }


def shiller_variance_bound(
    real_price: Any,
    real_dividend: Any,
    discount_rate: float | None = None,
    detrend: bool = False,
) -> dict[str, Any]:
    """Compute Shiller (1981) ex-post rational stock price P* and variance-bound ratio.

    When `detrend=True`, implements Shiller (1981, AER) Equation 2 log-linear exponential
    detrending before backward recursion with terminal condition `p*_{T-1} = mean(p)`.
    """
    r_input: float | None = None
    if discount_rate is not None:
        if isinstance(discount_rate, (bool, np.bool_)):
            raise ValueError("discount_rate must be a finite numeric float, not a boolean")
        try:
            r_input = float(discount_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid discount_rate={discount_rate!r}") from exc
        if not math.isfinite(r_input):
            raise ValueError(f"discount_rate must be finite, got {discount_rate!r}")

    if isinstance(real_price, pd.Series) and isinstance(real_dividend, pd.Series):
        joined = pd.concat(
            [
                pd.to_numeric(real_price, errors="coerce").rename("p"),
                pd.to_numeric(real_dividend, errors="coerce").rename("d"),
            ],
            axis=1,
            join="inner",
        )
        if (
            isinstance(joined.index, (pd.DatetimeIndex, pd.PeriodIndex))
            and not joined.index.is_monotonic_increasing
        ):
            joined = joined.sort_index(kind="mergesort")
        p_raw = joined["p"].to_numpy(dtype=float)
        d_raw = joined["d"].to_numpy(dtype=float)
    else:
        p_raw = np.asarray(real_price, dtype=float).reshape(-1)
        d_raw = np.asarray(real_dividend, dtype=float).reshape(-1)
        if len(p_raw) != len(d_raw):
            raise ValueError(
                f"Length mismatch: len(real_price)={len(p_raw)} != len(real_dividend)={len(d_raw)}"
            )

    mask = np.isfinite(p_raw) & np.isfinite(d_raw) & (p_raw > 0.0)
    p = p_raw[mask]
    d = d_raw[mask]
    T = len(p)
    if T < 5:
        raise ValueError(f"shiller_variance_bound requires at least 5 finite observations, got {T}")

    if not detrend:
        if r_input is None:
            tot_ret = (p[1:] + d[:-1]) / p[:-1] - 1.0
            r = float(np.mean(tot_ret))
            if not math.isfinite(r) or r <= 0.0:
                r = float(np.mean(d / p))
        else:
            r = r_input
        if not math.isfinite(r) or r <= -1.0:
            raise ValueError(f"Invalid discount_rate={r}; must be finite and exceed -1")

        gamma = 1.0 / (1.0 + r)
        p_star = np.empty(T, dtype=float)
        p_star[-1] = p[-1]
        for t in range(T - 2, -1, -1):
            p_star[t] = gamma * (p_star[t + 1] + d[t])

        sigma_p = float(np.std(p, ddof=1))
        sigma_p_star = float(np.std(p_star, ddof=1))
        ratio = float(sigma_p / sigma_p_star) if sigma_p_star > 0.0 else float("inf")
        eff_rate = r
        p_star_out = p_star
    else:
        t_idx = np.arange(T, dtype=float)
        slope_b, _ = np.polyfit(t_idx, np.log(p), 1)
        lam = math.exp(float(slope_b))
        growth_factor = lam ** (t_idx - float(T - 1))
        p_det = p / growth_factor
        # Shiller (1981, AER, p. 423, Eq. 2): d_t = D_t / lambda^{t+1-(T-1)} = D_t / (lam * growth_factor)
        d_det = d / (lam * growth_factor)

        if r_input is None:
            r_bar = float(np.mean(d_det) / np.mean(p_det))
        else:
            r_bar = (1.0 + r_input) / lam - 1.0
        if not math.isfinite(r_bar) or r_bar <= 0.0:
            raise ValueError(
                f"Detrended discount rate r_bar={r_bar} must be finite and strictly positive"
            )

        gamma_bar = 1.0 / (1.0 + r_bar)
        p_star_det = np.empty(T, dtype=float)
        p_star_det[-1] = float(np.mean(p_det))
        for t in range(T - 2, -1, -1):
            p_star_det[t] = gamma_bar * (p_star_det[t + 1] + d_det[t])

        sigma_p = float(np.std(p_det, ddof=1))
        sigma_p_star = float(np.std(p_star_det, ddof=1))
        ratio = float(sigma_p / sigma_p_star) if sigma_p_star > 0.0 else float("inf")
        eff_rate = r_bar
        p_star_out = p_star_det

    return {
        "sigma_p": sigma_p,
        "sigma_p_star": sigma_p_star,
        "variance_ratio": ratio,
        "p_star": p_star_out,
        "discount_rate": float(eff_rate),
        "nobs": int(T),
    }


def downsample_sparkline(
    points: Iterable[Any],
    target_n: int = 18,
) -> list[dict[str, Any]]:
    """Downsample finite `(x, y)` series to exact `target_n` (clamped 12..24) preserving endpoints & extrema."""
    clean: list[dict[str, Any]] = []
    for pt in points:
        if isinstance(pt, dict):
            x_val = pt.get("x")
            y_val = pt.get("y")
        elif hasattr(pt, "x") and hasattr(pt, "y"):
            x_val = getattr(pt, "x")
            y_val = getattr(pt, "y")
        elif isinstance(pt, (tuple, list)) and len(pt) == 2:
            x_val, y_val = pt[0], pt[1]
        else:
            raise ValueError(f"Unsupported sparkline point format: {pt!r}")

        if x_val is None or y_val is None or isinstance(y_val, (bool, np.bool_)):
            continue
        x_str = str(x_val).strip()
        if not x_str:
            continue
        try:
            yf = float(y_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(yf):
            continue
        clean.append({"x": x_str, "y": yf})

    eff_target = max(12, min(24, int(target_n)))
    m = len(clean)
    if m <= eff_target:
        return clean

    base = [int(round(v)) for v in np.linspace(0, m - 1, eff_target)]
    ys = np.array([pt["y"] for pt in clean], dtype=float)
    idx_min = int(np.argmin(ys))
    idx_max = int(np.argmax(ys))
    protected = {0, m - 1, idx_min, idx_max}

    for ext in (idx_min, idx_max):
        if ext not in base:
            replaceable = [i for i, idx in enumerate(base) if idx not in protected]
            best_pos = min(replaceable, key=lambda pos: abs(base[pos] - ext))
            base[best_pos] = ext

    return [clean[i] for i in sorted(base)]


def _validate_optional_pvalue(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric float in [0, 1] or None, not a boolean")
    try:
        p = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric float in [0, 1] or None, got {val!r}") from exc
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {val!r}")
    return p


def classify_verdict(
    orig_est: float,
    mod_est: float,
    p_modern: float | None,
    break_p: float | None = None,
    data_revised_flag: bool = False,
    partial_subset_flag: bool = False,
    within_theoretical_band: bool = False,
) -> ReplicationVerdict:
    """Apply the deterministic 5-tier verdict rubric (`SCOPE.md § 2.4`)."""
    if isinstance(orig_est, (bool, np.bool_)) or isinstance(mod_est, (bool, np.bool_)):
        raise ValueError("orig_est and mod_est must be numeric floats, not booleans")
    orig = float(orig_est)
    mod = float(mod_est)
    if not (math.isfinite(orig) and math.isfinite(mod)):
        raise ValueError(f"orig_est and mod_est must be finite, got ({orig}, {mod})")

    p_mod = _validate_optional_pvalue(p_modern, "p_modern")
    p_brk = _validate_optional_pvalue(break_p, "break_p")

    same_sign = (
        (orig > 0.0 and mod > 0.0)
        or (orig < 0.0 and mod < 0.0)
        or (orig == 0.0 and mod == 0.0)
    )
    opposite_sign = (orig > 0.0 and mod < 0.0) or (orig < 0.0 and mod > 0.0)
    ratio = (mod / orig) if orig != 0.0 else (1.0 if mod == 0.0 else math.inf)
    in_confirm_band = (0.65 <= ratio <= 1.35) if orig != 0.0 else (mod == 0.0)

    p_sig = p_mod is not None and p_mod < 0.05
    p_null = p_mod is not None and p_mod > 0.20
    has_break = p_brk is not None and p_brk < 0.05

    # Priority 1: Data Revised / Method Contested
    if data_revised_flag:
        return "Data Revised / Method Contested"

    # Priority 2: Refuted / Reversed
    if (opposite_sign and p_sig) or (
        orig != 0.0 and abs(mod) < 0.20 * abs(orig) and p_null
    ):
        return "Refuted / Reversed"

    # Priority 3: Regime Shifted / Evolved (guarded against tiny drift in huge-N samples)
    if has_break and (opposite_sign or not in_confirm_band):
        return "Regime Shifted / Evolved"

    # Priority 4: Confirmed
    if (
        same_sign
        and not partial_subset_flag
        and in_confirm_band
        and (p_sig or within_theoretical_band)
    ):
        return "Confirmed"

    # Priority 5: Partially Confirmed / Attenuated
    if same_sign:
        return "Partially Confirmed / Attenuated"

    # Exhaustive fallback (opposite sign with non-significant p_modern & non-significant break_p)
    return "Regime Shifted / Evolved"


__all__ = [
    "ar1_halflife",
    "chow_f_test",
    "chow_welch_break_test",
    "classify_verdict",
    "downsample_sparkline",
    "ols_fit",
    "panel_fe_ols",
    "probit_logit_auroc",
    "quantile_reg",
    "shiller_variance_bound",
]
