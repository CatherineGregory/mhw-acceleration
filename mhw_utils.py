"""
Shared functions for the MHW-acceleration analysis.

Contents
--------
1. General helpers (area weights, no-leap day of year, p-values, Holm)
2. Global trend models with exact AR(1) likelihood        -> notebook 04
   (linear, quadratic, cubic, continuous piecewise-linear; Sections 2.4-2.5)
3. Moving 30-year factor increase                          -> notebook 04 (Section 2.6)
4. Regional / grid-cell trend tests (least squares fit,
   AR(1) parametric Monte Carlo)                           -> notebook 05 (Section 2.7)

Time is centred on the mean year and expressed in decades inside every
design matrix, so all rates returned here are per decade.
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

TREND_MODELS = ["linear", "quadratic", "cubic", "piecewise"]
NONLINEAR_MODELS = ["quadratic", "cubic", "piecewise"]


# ============================================================
# 1. General helpers
# ============================================================

def area_weights(lat):
    """Cosine-latitude weights, proportional to grid-cell area on a regular grid."""
    return np.cos(np.deg2rad(lat))


def noleap_dayofyear(time_index):
    """
    Day of year on a 365-day calendar.

    29 February is given the same day number as 28 February (59), and the
    remaining days of a leap year are shifted back by one, so that every
    calendar date has the same day number in every year.
    """
    doy = time_index.dayofyear.to_numpy().copy()
    feb29 = (time_index.month == 2) & (time_index.day == 29)
    after_feb29 = time_index.is_leap_year & (time_index.dayofyear > 59)
    doy[feb29] = 59
    doy[after_feb29] -= 1
    return doy


def monte_carlo_p(simulated, observed):
    """One-sided Monte Carlo p-value, (count(sim >= obs) + 1) / (n + 1)."""
    simulated = np.asarray(simulated, float)
    return (np.count_nonzero(simulated >= observed) + 1) / (len(simulated) + 1)


def holm_adjust(pvalues):
    """Holm (1979) step-down adjustment of a {name: p} dictionary."""
    names = list(pvalues)
    values = np.array([pvalues[name] for name in names])
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return dict(zip(names, adjusted))


def aicc_bic_from_nll(nll, n, k):
    """AICc and BIC from a negative log-likelihood with k free parameters."""
    aic = 2 * nll + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1)
    bic = 2 * nll + k * np.log(n)
    return aicc, bic


def aicc_bic_from_rss(rss, n, k):
    """AICc and BIC for a Gaussian least-squares fit (up to a constant)."""
    rss = max(float(rss), np.finfo(float).tiny)
    aic = n * np.log(rss / n) + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1)
    bic = n * np.log(rss / n) + k * np.log(n)
    return aicc, bic


def candidate_breakpoints(x, min_segment):
    """Years with at least `min_segment` years of data before and after them."""
    x = np.asarray(x, float)
    return [year for year in x
            if np.sum(x < year) >= min_segment and np.sum(x > year) >= min_segment]


# ============================================================
# 2. Global trend models with exact AR(1) likelihood
#
#    y_t = trend(t) + e_t,  e_t = phi * e_{t-1} + u_t,  u_t ~ N(0, sigma^2)
#
#    For a given phi the series is Prais-Winsten transformed and the trend
#    coefficients follow from least squares; phi is then chosen to maximise
#    the exact stationary AR(1) likelihood.
# ============================================================

class FitError(RuntimeError):
    """Raised when a trend model cannot be fitted."""


class TrendBasis:
    """Design matrix (and its time derivative) for one trend model."""

    def __init__(self, x, name, breakpoints=None):
        self.name = name
        self.centre = float(np.mean(x))
        if breakpoints is None:
            breakpoints = []
        elif np.isscalar(breakpoints):
            breakpoints = [breakpoints]
        self.breakpoints = list(breakpoints)

    def _z(self, x):
        return (np.atleast_1d(x).astype(float) - self.centre) / 10.0   # decades

    def matrix(self, x, derivative=0):
        z = self._z(x)

        if self.name == "piecewise":
            knots = [(b - self.centre) / 10.0 for b in self.breakpoints]
            if derivative == 0:
                columns = [np.ones(len(z)), z] + [np.maximum(0.0, z - k) for k in knots]
            elif derivative == 1:
                columns = [np.zeros(len(z)), np.ones(len(z))] + [(z > k).astype(float) for k in knots]
            else:
                raise ValueError("Only the first derivative is available for piecewise fits.")
            return np.column_stack(columns)

        degree = {"constant": 0, "linear": 1, "quadratic": 2, "cubic": 3}[self.name]
        columns = []
        for power in range(degree + 1):
            if power < derivative:
                columns.append(np.zeros(len(z)))
            else:
                factor = math.factorial(power) / math.factorial(power - derivative)
                columns.append(factor * z ** (power - derivative))
        return np.column_stack(columns)


def ar1_negative_log_likelihood(y, X, phi, full=False):
    """Profile negative log-likelihood of a regression with AR(1) errors."""
    if not (-0.995 < phi < 0.995):
        return np.inf

    transformed = np.column_stack([y, X]).astype(float)
    transformed[1:] -= phi * transformed[:-1].copy()
    transformed[0] *= np.sqrt(1 - phi ** 2)
    yw, Xw = transformed[:, 0], transformed[:, 1:]

    beta, _, rank, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    if rank != X.shape[1]:
        raise FitError("Rank-deficient design matrix.")

    innovations = yw - Xw @ beta
    sigma2 = innovations @ innovations / len(y)
    if sigma2 <= 0 or not np.isfinite(sigma2):
        raise FitError("Invalid residual variance.")

    nll = 0.5 * (len(y) * (np.log(2 * np.pi) + 1 + np.log(sigma2)) - np.log1p(-phi ** 2))
    if full:
        return nll, beta, sigma2
    return nll


def fit_fixed_model(x, y, name, breakpoints=None):
    """Fit one trend model (breakpoints fixed) with AR(1) errors."""
    basis = TrendBasis(x, name, breakpoints)
    X = basis.matrix(x)

    # Coarse grid search for phi, then a bounded refinement around the best value
    grid = np.linspace(-0.95, 0.95, 21)
    values = np.array([ar1_negative_log_likelihood(y, X, phi) for phi in grid])
    best = int(np.nanargmin(values))
    bounds = (grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)])

    result = minimize_scalar(lambda phi: ar1_negative_log_likelihood(y, X, phi),
                             bounds=bounds, method="bounded", options={"xatol": 1e-6})
    if not result.success:
        raise FitError(f"AR(1) optimisation failed for the {name} model.")

    phi = float(result.x)
    nll, beta, sigma2 = ar1_negative_log_likelihood(y, X, phi, full=True)

    # One breakpoint -> store it as a number; several -> as a list; none -> None
    breaks = basis.breakpoints
    breakpoint = breaks[0] if len(breaks) == 1 else (breaks if breaks else None)

    return {
        "name": name,
        "basis": basis,
        "beta": beta,
        "phi": phi,
        "sigma2": sigma2,
        "nll": nll,
        "breakpoint": breakpoint,
        "x": np.asarray(x, float),
        "fitted": X @ beta,
    }


def fit_model(x, y, name, min_segment=5):
    """
    Fit a trend model with AR(1) errors.

    For the piecewise model every admissible breakpoint is tried and the one
    with the highest likelihood is kept.
    """
    if name != "piecewise":
        return fit_fixed_model(x, y, name)

    candidates = candidate_breakpoints(x, min_segment)
    if not candidates:
        raise FitError("No admissible piecewise breakpoints.")
    fits = [fit_fixed_model(x, y, name, breakpoints=year) for year in candidates]
    return min(fits, key=lambda fit: fit["nll"])


def fit_all_models(x, y, min_segment=5, models=TREND_MODELS):
    return {name: fit_model(x, y, name, min_segment) for name in models}


def n_parameters(fit):
    """Trend coefficients + phi + sigma^2 (+ one per estimated breakpoint)."""
    k = len(fit["beta"]) + 2
    if fit["name"] == "piecewise":
        k += len(fit["basis"].breakpoints)
    return k


def evaluate_model(fit, x_new):
    """Fitted values and rates (per decade) at the years x_new."""
    values = fit["basis"].matrix(x_new, derivative=0) @ fit["beta"]
    rates = fit["basis"].matrix(x_new, derivative=1) @ fit["beta"]
    return values, rates


def piecewise_rates(fit):
    """Rates (per decade) before and after the breakpoint of a two-segment fit."""
    return fit["beta"][1], fit["beta"][1] + fit["beta"][2]


def simulate_from_fit(fit, rng):
    """One synthetic series: fitted trend + stationary AR(1) noise."""
    n = len(fit["x"])
    phi, sigma = fit["phi"], np.sqrt(fit["sigma2"])
    errors = np.empty(n)
    errors[0] = rng.normal(scale=sigma / np.sqrt(1 - phi ** 2))
    innovations = rng.normal(scale=sigma, size=n - 1)
    for i in range(1, n):
        errors[i] = phi * errors[i - 1] + innovations[i - 1]
    return fit["fitted"] + errors


def bootstrap_rate_intervals(x, fits, x_grid, n_boot, seed, min_segment=5, verbose=True):
    """
    Parametric bootstrap of the rate of change (Section 2.5).

    Each replicate is simulated from the fitted model with AR(1) noise and the
    same model is refitted. For the piecewise model the breakpoint search is
    repeated in every replicate, and separate intervals are returned for the
    before/after rates and for the breakpoint year.
    """
    rng = np.random.default_rng(seed)
    output = {}

    for name, fit in fits.items():
        failed = 0

        if name == "piecewise":
            before, after, breaks = [], [], []
            for i in range(n_boot):
                try:
                    refit = fit_model(x, simulate_from_fit(fit, rng), name, min_segment)
                    b, a = piecewise_rates(refit)
                    before.append(b)
                    after.append(a)
                    breaks.append(refit["breakpoint"])
                except (FitError, ValueError, np.linalg.LinAlgError):
                    failed += 1
            output[name] = {
                "before_ci": np.percentile(before, [2.5, 97.5]),
                "after_ci": np.percentile(after, [2.5, 97.5]),
                "breakpoint_ci": np.percentile(breaks, [2.5, 97.5]),
                "successful": len(before),
                "failed": failed,
            }
        else:
            draws = []
            for i in range(n_boot):
                try:
                    refit = fit_model(x, simulate_from_fit(fit, rng), name, min_segment)
                    draws.append(evaluate_model(refit, x_grid)[1])
                except (FitError, ValueError, np.linalg.LinAlgError):
                    failed += 1
            draws = np.asarray(draws)
            output[name] = {
                "lower": np.percentile(draws, 2.5, axis=0),
                "upper": np.percentile(draws, 97.5, axis=0),
                "successful": len(draws),
                "failed": failed,
            }

        if verbose:
            print(f"Rate bootstrap {name:9s}: {output[name]['successful']} successful, {failed} failed")
    return output


def likelihood_improvement(null_fit, alternative_fit):
    """Likelihood-ratio statistic 2 * (nll_null - nll_alt), floored at zero."""
    return max(0.0, 2 * (null_fit["nll"] - alternative_fit["nll"]))


def linear_significance_test(x, y, n_sim, seed):
    """
    Linear trend vs. a constant mean with stationary AR(1) noise (Section 2.4).
    Returns the observed LR statistic and its Monte Carlo p-value.
    """
    rng = np.random.default_rng(seed)
    constant = fit_fixed_model(x, y, "constant")
    linear = fit_fixed_model(x, y, "linear")
    observed = likelihood_improvement(constant, linear)

    simulated = []
    for _ in range(n_sim):
        try:
            ys = simulate_from_fit(constant, rng)
            simulated.append(likelihood_improvement(fit_fixed_model(x, ys, "constant"),
                                                    fit_fixed_model(x, ys, "linear")))
        except (FitError, ValueError, np.linalg.LinAlgError):
            pass
    return {"LR": observed, "p": monte_carlo_p(simulated, observed), "valid": len(simulated)}


def nonlinearity_tests(x, fits, n_sim, seed, min_segment=5, verbose=True):
    """
    Departure from linearity under a linear + AR(1) null (Section 2.5).

    5000 synthetic series are generated from the fitted linear model and all
    four models are refitted to each. Returns
      - model-specific raw and Holm-adjusted p-values, and
      - an omnibus p-value comparing the largest observed improvement with the
        largest simulated improvement (Westfall and Young, 1993).
    """
    rng = np.random.default_rng(seed)
    observed = {name: likelihood_improvement(fits["linear"], fits[name]) for name in NONLINEAR_MODELS}
    simulated = {name: [] for name in NONLINEAR_MODELS}
    simulated_max = []

    for i in range(n_sim):
        try:
            ys = simulate_from_fit(fits["linear"], rng)
            linear = fit_model(x, ys, "linear")
            scores = [likelihood_improvement(linear, fit_model(x, ys, name, min_segment))
                      for name in NONLINEAR_MODELS]
        except (FitError, ValueError, np.linalg.LinAlgError):
            continue
        for name, score in zip(NONLINEAR_MODELS, scores):
            simulated[name].append(score)
        simulated_max.append(max(scores))
        if verbose and (i + 1) % 500 == 0:
            print(f"  significance simulations: {i + 1}/{n_sim}")

    raw_p = {name: monte_carlo_p(simulated[name], observed[name]) for name in NONLINEAR_MODELS}
    return {
        "LR": observed,
        "p_raw": raw_p,
        "p_holm": holm_adjust(raw_p),
        "omnibus_LR": max(observed.values()),
        "omnibus_p": monte_carlo_p(simulated_max, max(observed.values())),
        "valid": len(simulated_max),
    }


def model_comparison_table(x, fits, significance, start_year, end_year):
    """AICc, BIC, AR(1) coefficient, rates and p-values for each model."""
    n = len(x)
    linear_aicc, linear_bic = aicc_bic_from_nll(fits["linear"]["nll"], n, n_parameters(fits["linear"]))
    rows = []
    for name, fit in fits.items():
        k = n_parameters(fit)
        aicc, bic = aicc_bic_from_nll(fit["nll"], n, k)
        rate_start = float(evaluate_model(fit, [start_year])[1][0])
        rate_end = float(evaluate_model(fit, [end_year])[1][0])
        rows.append({
            "model": name,
            "n_years": n,
            "n_parameters": k,
            "AICc": aicc,
            "delta_AICc_vs_linear": aicc - linear_aicc,
            "BIC": bic,
            "delta_BIC_vs_linear": bic - linear_bic,
            "AR1_phi": fit["phi"],
            "breakpoint": fit["breakpoint"] if name == "piecewise" else np.nan,
            f"rate_{start_year}_per_decade": rate_start,
            f"rate_{end_year}_per_decade": rate_end,
            "LR_vs_linear": significance["LR"].get(name, np.nan),
            "p_vs_linear_raw": significance["p_raw"].get(name, np.nan),
            "p_vs_linear_holm": significance["p_holm"].get(name, np.nan),
            "omnibus_p": significance["omnibus_p"],
        })
    return pd.DataFrame(rows)


def fit_multisegment(x, y, n_segments, min_segment=5):
    """
    Continuous piecewise-linear fit with (n_segments - 1) breakpoints,
    found by exhaustive search. Used to check whether extra breakpoints are
    supported (Section 2.5.3). Every segment has at least `min_segment` years.
    """
    x = np.asarray(x, float)
    n_breaks = n_segments - 1
    best = None
    for breaks in combinations(range(len(x)), n_breaks):
        edges = [0, *breaks, len(x) - 1]
        if any(edges[i + 1] - edges[i] < min_segment for i in range(len(edges) - 1)):
            continue
        try:
            fit = fit_fixed_model(x, y, "piecewise", breakpoints=[x[b] for b in breaks])
        except FitError:
            continue
        if best is None or fit["nll"] < best["nll"]:
            best = fit
    return best


# ============================================================
# 3. Moving 30-year factor increase (Section 2.6)
# ============================================================

def factor_increase_over_window(years, values, start_year, end_year):
    """
    Factor increase 1 + (L - 1) * b / y0 within one complete window, where b
    is the least-squares slope and y0 the observed value in the first year.
    Returns NaN if any year in the window is missing.
    """
    years = np.asarray(years, float)
    values = np.asarray(values, float)
    inside = (years >= start_year) & (years <= end_year) & np.isfinite(values)
    if inside.sum() != end_year - start_year + 1:
        return np.nan
    x, y = years[inside], values[inside]
    slope = np.polyfit(x, y, 1)[0]
    if y[0] == 0:
        return np.nan
    return 1 + slope * (len(x) - 1) / y[0]


def rolling_factor_table(df, products, start_year, end_year, window_length=30):
    """Factor increase for every product and every complete moving window."""
    rows = []
    for product in products:
        for start in range(start_year, end_year - window_length + 2):
            end = start + window_length - 1
            rows.append({
                "product": product,
                "period": f"{start}-{end}",
                "start_year": start,
                "end_year": end,
                "factor_increase": factor_increase_over_window(df["year"], df[product], start, end),
            })
    return pd.DataFrame(rows)


# ============================================================
# 4. Regional and grid-cell tests
#
#    Trends are fitted by ordinary least squares and compared through their
#    residual sums of squares. Significance comes from a parametric Monte
#    Carlo test in which the null-model residuals are represented by an AR(1)
#    process (phi from the lag-1 autocorrelation of the residuals).
# ============================================================

def ols_design(x, name, breakpoint=None, centre=None):
    x = np.asarray(x, float)
    centre = np.mean(x) if centre is None else centre
    t = (x - centre) / 10.0
    if name == "linear":
        return np.column_stack([np.ones(len(t)), t])
    if name == "quadratic":
        return np.column_stack([np.ones(len(t)), t, t ** 2])
    if name == "cubic":
        return np.column_stack([np.ones(len(t)), t, t ** 2, t ** 3])
    if name == "piecewise":
        knot = (breakpoint - centre) / 10.0
        return np.column_stack([np.ones(len(t)), t, np.maximum(0.0, t - knot)])
    raise ValueError(f"Unknown model {name}")


OLS_N_PARAMETERS = {"linear": 2, "quadratic": 3, "cubic": 4, "piecewise": 4}  # piecewise includes the breakpoint


def ols_fit_model(x, y, name, min_segment=5):
    """Least-squares fit; the piecewise breakpoint minimises the RSS."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    centre = float(np.mean(x))

    def fit_fixed(breakpoint=None):
        X = ols_design(x, name, breakpoint, centre)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        fitted = X @ beta
        return {"name": name, "beta": beta, "fitted": fitted, "resid": y - fitted,
                "rss": float(np.sum((y - fitted) ** 2)), "breakpoint": breakpoint, "centre": centre}

    if name != "piecewise":
        return fit_fixed()
    return min((fit_fixed(year) for year in candidate_breakpoints(x, min_segment)),
               key=lambda fit: fit["rss"])


def ols_predict(fit, x_new):
    X = ols_design(x_new, fit["name"], fit["breakpoint"], fit["centre"])
    return X @ fit["beta"]


def ols_rate(fit, year):
    """Fitted rate of change (per decade) in a given year."""
    beta = fit["beta"]
    t = (float(year) - fit["centre"]) / 10.0
    name = fit["name"]
    if name == "linear":
        return beta[1]
    if name == "quadratic":
        return beta[1] + 2 * beta[2] * t
    if name == "cubic":
        return beta[1] + 2 * beta[2] * t + 3 * beta[3] * t ** 2
    return beta[1] if year <= fit["breakpoint"] else beta[1] + beta[2]


def estimate_ar1(residuals):
    """Lag-1 autoregressive coefficient and innovation standard deviation."""
    residuals = np.asarray(residuals, float) - np.mean(residuals)
    denominator = np.sum(residuals[:-1] ** 2)
    if denominator <= 0:
        return 0.0, 0.0
    phi = np.clip(np.sum(residuals[:-1] * residuals[1:]) / denominator, -0.99, 0.99)
    innovations = residuals[1:] - phi * residuals[:-1]
    return float(phi), float(np.std(innovations, ddof=1))


def simulate_ar1_batch(n_sim, n_years, phi, sigma, rng):
    """(n_sim, n_years) array of stationary AR(1) noise."""
    innovations = rng.normal(0.0, sigma, size=(n_sim, n_years))
    noise = np.empty_like(innovations)
    noise[:, 0] = rng.normal(0.0, sigma / np.sqrt(max(1.0 - phi ** 2, 1e-10)), size=n_sim)
    for i in range(1, n_years):
        noise[:, i] = phi * noise[:, i - 1] + innovations[:, i]
    return noise


def analyse_regional_series(x, y, n_sim, seed, alpha=0.05, min_segment=5, support_threshold=2.0):
    """
    Trend classification of one regional series (Fig. 3 regional panels).

    1. Fit linear, quadratic, cubic and piecewise models.
    2. Omnibus test of departure from linearity under a linear + AR(1) null.
    3. If significant: keep the nonlinear models that are individually
       significant, and plot those whose AICc or BIC is within
       `support_threshold` of the best significant nonlinear model.
    4. Otherwise: plot the linear model if it significantly improves on a
       constant mean (constant + AR(1) null).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    fits = {name: ols_fit_model(x, y, name, min_segment) for name in TREND_MODELS}
    linear = fits["linear"]

    # --- departure from linearity ------------------------------------------
    observed = {name: max(0.0, linear["rss"] - fits[name]["rss"]) for name in NONLINEAR_MODELS}
    phi, sigma = estimate_ar1(linear["resid"])
    simulated_series = linear["fitted"] + simulate_ar1_batch(n_sim, len(y), phi, sigma, rng)

    simulated = {name: np.empty(n_sim) for name in NONLINEAR_MODELS}
    for i, ys in enumerate(simulated_series):
        rss_linear = ols_fit_model(x, ys, "linear")["rss"]
        for name in NONLINEAR_MODELS:
            simulated[name][i] = max(0.0, rss_linear - ols_fit_model(x, ys, name, min_segment)["rss"])

    raw_p = {name: monte_carlo_p(simulated[name], observed[name]) for name in NONLINEAR_MODELS}
    simulated_max = np.maximum.reduce([simulated[name] for name in NONLINEAR_MODELS])
    omnibus_p = monte_carlo_p(simulated_max, max(observed.values()))

    # --- linear vs. constant -------------------------------------------------
    constant = np.full(len(y), y.mean())
    phi0, sigma0 = estimate_ar1(y - constant)
    observed_linear = np.sum((y - constant) ** 2) - linear["rss"]
    null_series = constant + simulate_ar1_batch(n_sim, len(y), phi0, sigma0, rng)
    simulated_linear = [max(0.0, np.sum((ys - ys.mean()) ** 2) - ols_fit_model(x, ys, "linear")["rss"])
                        for ys in null_series]
    linear_p = monte_carlo_p(simulated_linear, observed_linear)

    # --- information criteria and model selection ---------------------------
    criteria = {name: aicc_bic_from_rss(fit["rss"], len(y), OLS_N_PARAMETERS[name])
                for name, fit in fits.items()}

    if omnibus_p < alpha:
        classification = "Significant accelerating/nonlinear trend"
        significant = [name for name in NONLINEAR_MODELS if raw_p[name] < alpha]
        if not significant:   # omnibus significant but no single model: keep the best by AICc
            significant = [min(NONLINEAR_MODELS, key=lambda name: criteria[name][0])]
        best_aicc = min(criteria[name][0] for name in significant)
        best_bic = min(criteria[name][1] for name in significant)
        supported = [name for name in significant
                     if criteria[name][0] - best_aicc <= support_threshold
                     or criteria[name][1] - best_bic <= support_threshold]
    elif linear_p < alpha:
        classification = "Significant linear trend"
        supported = ["linear"]
    else:
        classification = "No significant trend"
        supported = []

    return {
        "x": x, "y": y, "fits": fits, "supported": supported,
        "classification": classification,
        "omnibus_p": omnibus_p, "raw_p": raw_p, "linear_p": linear_p,
        "criteria": criteria,
    }


# ---- fast version for many grid cells (QR projections, vectorised) ----

def _q_basis(X):
    return np.linalg.qr(X, mode="reduced")[0]


def _rss(y, q):
    """RSS of y (n,) or Y (s, n) projected onto the column space of q."""
    if y.ndim == 1:
        return max(0.0, float(y @ y - np.sum((q.T @ y) ** 2)))
    return np.sum(y ** 2, axis=1) - np.sum((y @ q) ** 2, axis=1)


def classify_gridcell_series(y, x, n_sim, seed, alpha=0.05, min_segment=5):
    """
    Map class for one grid cell (Fig. 3 map):
      0 = no significant trend
      1 = significant linear trend
      2 = significant accelerating trend (omnibus nonlinearity test significant
          and the best-AICc nonlinear model has a higher rate at the end of the
          record than at the start)

    Returns (class, best nonlinear model, omnibus p, linear p).
    """
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if len(y) < max(12, 2 * min_segment + 1) or np.std(y) == 0:
        return 0, "none", np.nan, np.nan

    rng = np.random.default_rng(seed)
    centre = x.mean()
    X = {name: ols_design(x, name, centre=centre) for name in ["linear", "quadratic", "cubic"]}
    q = {name: _q_basis(X[name]) for name in X}

    breaks = candidate_breakpoints(x, min_segment)
    X_pw = [ols_design(x, "piecewise", b, centre) for b in breaks]
    q_pw = np.stack([_q_basis(Xb) for Xb in X_pw])

    def best_piecewise_rss(Y):
        Y2 = np.atleast_2d(Y)
        projections = np.einsum("sy,byc->sbc", Y2, q_pw, optimize=True)
        all_rss = np.sum(Y2 ** 2, axis=1)[:, None] - np.sum(projections ** 2, axis=2)
        return all_rss.min(axis=1), all_rss.argmin(axis=1)

    fit_linear = q["linear"] @ (q["linear"].T @ y)
    rss = {"linear": float(np.sum((y - fit_linear) ** 2)),
           "quadratic": _rss(y, q["quadratic"]),
           "cubic": _rss(y, q["cubic"])}
    pw_rss, pw_index = best_piecewise_rss(y)
    rss["piecewise"], best_break = float(pw_rss[0]), int(pw_index[0])

    observed = {name: max(0.0, rss["linear"] - rss[name]) for name in NONLINEAR_MODELS}

    # --- omnibus departure from linearity -----------------------------------
    phi, sigma = estimate_ar1(y - fit_linear)
    if not np.isfinite(sigma) or sigma <= 0:
        return 0, "none", np.nan, np.nan
    Ys = fit_linear[None, :] + simulate_ar1_batch(n_sim, len(y), phi, sigma, rng)
    sim_linear = _rss(Ys, q["linear"])
    sim_improvement = np.maximum.reduce([
        np.maximum(0.0, sim_linear - _rss(Ys, q["quadratic"])),
        np.maximum(0.0, sim_linear - _rss(Ys, q["cubic"])),
        np.maximum(0.0, sim_linear - best_piecewise_rss(Ys)[0]),
    ])
    omnibus_p = monte_carlo_p(sim_improvement, max(observed.values()))

    # --- is the best nonlinear model accelerating? ---------------------------
    criteria = {name: aicc_bic_from_rss(rss[name], len(y), OLS_N_PARAMETERS[name])[0]
                for name in NONLINEAR_MODELS}
    best_model = min(criteria, key=criteria.get)
    if best_model == "piecewise":
        beta = np.linalg.lstsq(X_pw[best_break], y, rcond=None)[0]
        accelerating = beta[2] > 0
    else:
        fit = {"name": best_model, "beta": np.linalg.lstsq(X[best_model], y, rcond=None)[0],
               "centre": centre, "breakpoint": None}
        accelerating = ols_rate(fit, x[-1]) > ols_rate(fit, x[0])

    if omnibus_p < alpha and accelerating:
        return 2, best_model, omnibus_p, np.nan

    # --- linear trend vs. constant + AR(1) ----------------------------------
    phi0, sigma0 = estimate_ar1(y - y.mean())
    if not np.isfinite(sigma0) or sigma0 <= 0:
        return 0, "none", omnibus_p, np.nan
    t = (x - centre) / 10.0
    slope = np.sum(t * y) / np.sum(t ** 2)
    null = y.mean() + simulate_ar1_batch(n_sim, len(y), phi0, sigma0, rng)
    sim_slopes = (null @ t) / np.sum(t ** 2)
    linear_p = monte_carlo_p(np.abs(sim_slopes), abs(slope))

    if linear_p < alpha and slope > 0:
        return 1, "linear", omnibus_p, linear_p
    return 0, "none", omnibus_p, linear_p


GRIDCELL_MODEL_CODES = {"none": 0, "linear": 1, "quadratic": 2, "cubic": 3, "piecewise": 4}


def classify_gridcell_task(task):
    """
    Wrapper for parallel processing (ProcessPoolExecutor needs a module-level function).
    task = (flat_index, y, x, seed, n_sim, alpha, min_segment)
    """
    flat_index, y, x, seed, n_sim, alpha, min_segment = task
    valid = np.isfinite(y)
    trend_class, model, omnibus_p, linear_p = classify_gridcell_series(
        y[valid], x[valid], n_sim, seed, alpha, min_segment)
    return flat_index, trend_class, GRIDCELL_MODEL_CODES[model], omnibus_p, linear_p
