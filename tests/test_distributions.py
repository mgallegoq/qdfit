from __future__ import annotations

import numpy as np
import pytest

from qdfit.distributions import (
    FitResult,
    fit_candidate_distributions,
    fit_distribution,
    select_best_distribution,
)


def test_fit_distribution_normal_returns_valid_result() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=0.001, scale=0.02, size=500)

    result = fit_distribution(x, "normal")

    assert isinstance(result, FitResult)
    assert result.distribution == "normal"
    assert result.n == 500

    assert "loc" in result.params
    assert "scale" in result.params

    assert np.isfinite(result.loglik)
    assert np.isfinite(result.aic)
    assert np.isfinite(result.bic)

    assert result.params["scale"] > 0.0
    assert 0.0 <= result.ks_stat <= 1.0
    assert 0.0 <= result.ks_pvalue <= 1.0


def test_fit_distribution_student_t_returns_degrees_of_freedom() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_t(df=5, size=500) * 0.01

    result = fit_distribution(x, "student_t")

    assert result.distribution == "student_t"
    assert "df" in result.params
    assert "loc" in result.params
    assert "scale" in result.params
    assert result.params["df"] > 0.0
    assert result.params["scale"] > 0.0


def test_fit_distribution_laplace_returns_valid_result() -> None:
    rng = np.random.default_rng(123)
    x = rng.laplace(loc=0.0, scale=0.01, size=500)

    result = fit_distribution(x, "laplace")

    assert result.distribution == "laplace"
    assert "loc" in result.params
    assert "scale" in result.params
    assert result.params["scale"] > 0.0


def test_fit_distribution_raises_for_unknown_distribution() -> None:
    x = np.random.default_rng(123).normal(size=100)

    with pytest.raises(ValueError, match="Unknown distribution"):
        fit_distribution(x, "not_a_distribution")


def test_fit_distribution_raises_for_too_few_observations() -> None:
    x = np.array([0.01, 0.02, 0.03])

    with pytest.raises(ValueError, match="at least"):
        fit_distribution(x, "normal")


def test_fit_distribution_ignores_non_finite_values() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(size=100)
    x[0] = np.nan
    x[1] = np.inf
    x[2] = -np.inf

    result = fit_distribution(x, "normal")

    assert result.n == 97


def test_fit_candidate_distributions_returns_all_successful_candidates() -> None:
    rng = np.random.default_rng(123)
    x = rng.normal(loc=0.0, scale=0.01, size=300)

    results = fit_candidate_distributions(
        x,
        candidates=["normal", "student_t", "laplace"],
    )

    names = {result.distribution for result in results}

    assert names == {"normal", "student_t", "laplace"}


def test_select_best_distribution_by_bic() -> None:
    results = [
        FitResult(
            distribution="a",
            params={},
            n=100,
            loglik=10.0,
            aic=5.0,
            bic=8.0,
            ks_stat=0.1,
            ks_pvalue=0.5,
        ),
        FitResult(
            distribution="b",
            params={},
            n=100,
            loglik=12.0,
            aic=6.0,
            bic=3.0,
            ks_stat=0.1,
            ks_pvalue=0.5,
        ),
    ]

    best = select_best_distribution(results, criterion="bic")

    assert best.distribution == "b"


def test_select_best_distribution_by_aic() -> None:
    results = [
        FitResult(
            distribution="a",
            params={},
            n=100,
            loglik=10.0,
            aic=2.0,
            bic=10.0,
            ks_stat=0.1,
            ks_pvalue=0.5,
        ),
        FitResult(
            distribution="b",
            params={},
            n=100,
            loglik=12.0,
            aic=5.0,
            bic=3.0,
            ks_stat=0.1,
            ks_pvalue=0.5,
        ),
    ]

    best = select_best_distribution(results, criterion="aic")

    assert best.distribution == "a"


def test_select_best_distribution_raises_for_invalid_criterion() -> None:
    results = [
        FitResult(
            distribution="normal",
            params={},
            n=100,
            loglik=10.0,
            aic=2.0,
            bic=3.0,
            ks_stat=0.1,
            ks_pvalue=0.5,
        )
    ]

    with pytest.raises(ValueError, match="criterion"):
        select_best_distribution(results, criterion="not_valid")