from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class FitResult:
    distribution: str
    params: dict[str, float]
    n: int
    loglik: float
    aic: float
    bic: float
    ks_stat: float
    ks_pvalue: float

    def to_record(self) -> dict[str, object]:
        return {
            "distribution": self.distribution,
            "params_json": json.dumps(self.params),
            "n": self.n,
            "loglik": self.loglik,
            "aic": self.aic,
            "bic": self.bic,
            "ks_stat": self.ks_stat,
            "ks_pvalue": self.ks_pvalue,
        }


DISTRIBUTIONS = {
    "normal": (stats.norm, ["loc", "scale"]),
    "student_t": (stats.t, ["df", "loc", "scale"]),
    "laplace": (stats.laplace, ["loc", "scale"]),
    "logistic": (stats.logistic, ["loc", "scale"]),
    "skewnorm": (stats.skewnorm, ["a", "loc", "scale"]),
}


def _clean_sample(x: np.ndarray) -> np.ndarray:
    """
    Clean the input sample by removing NaN and infinite values.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if x.size < 10:
        raise ValueError("Need at least 10 finite observations to fit distributions.")

    return x


def _params_to_dict(
    values: tuple[float, ...],
    names: list[str],
) -> dict[str, float]:
    """
    Convert fitted distribution parameters into a named dictionary.
    """
    return {
        name: float(value)
        for name, value in zip(names, values)
    }


def fit_distribution(
    x: np.ndarray,
    distribution: str,
) -> FitResult:
    """
    Fit a specified distribution to the data and return the fit result.
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution: {distribution}")

    x = _clean_sample(x)

    dist, param_names = DISTRIBUTIONS[distribution]

    params = dist.fit(x)
    params_dict = _params_to_dict(params, param_names)

    logpdf = dist.logpdf(x, *params)

    if not np.all(np.isfinite(logpdf)):
        loglik = -np.inf
    else:
        loglik = float(np.sum(logpdf))

    n = int(x.size)
    k = len(params)

    aic = float(2 * k - 2 * loglik)
    bic = float(k * np.log(n) - 2 * loglik)

    ks = stats.kstest(
        x,
        lambda values: dist.cdf(values, *params),
        method="asymp",
    )

    return FitResult(
        distribution=distribution,
        params=params_dict,
        n=n,
        loglik=loglik,
        aic=aic,
        bic=bic,
        ks_stat=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
    )


def fit_candidate_distributions(
    x: np.ndarray,
    candidates: list[str] | None = None,
) -> list[FitResult]:
    """
    Fit several candidate distributions to the same sample.
    """
    if candidates is None:
        candidates = list(DISTRIBUTIONS)

    results: list[FitResult] = []

    for distribution in candidates:
        try:
            result = fit_distribution(x, distribution)
            results.append(result)
        except Exception:
            continue

    if not results:
        raise RuntimeError("No distribution could be fitted successfully.")

    return results


def select_best_distribution(
    results: list[FitResult],
    criterion: str = "bic",
) -> FitResult:
    """
    Select the best fitted distribution according to AIC or BIC.
    """
    if not results:
        raise ValueError("results cannot be empty")

    if criterion not in {"aic", "bic"}:
        raise ValueError("criterion must be either 'aic' or 'bic'")

    return min(results, key=lambda result: getattr(result, criterion))