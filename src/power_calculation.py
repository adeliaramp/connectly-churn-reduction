"""
power_calculation.py: Sample size and power analysis utilities.

Used by: notebooks/03_experiment_design.ipynb
"""

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower
import matplotlib.pyplot as plt


def calculate_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> dict:
    """
    Calculate minimum users required per group for a two-proportion test.

    Parameters
    ----------
    baseline_rate : Current churn rate in the control group (0-1 scale).
    mde           : Minimum detectable effect in absolute percentage points (0-1 scale).
                    E.g., 0.03 = 3pp reduction from baseline.
    alpha         : False positive rate (Type I error). Default 0.05.
    power         : Probability of detecting a real effect (1 - Type II error). Default 0.80.
    two_sided     : If True, use two-sided test (recommended; detects unexpected harm). Default True.

    Returns
    -------
    dict with keys:
        baseline_rate, treatment_rate, mde, alpha, power,
        effect_size_h (Cohen's h), n_per_group, n_total,
        two_sided
    """
    treatment_rate = baseline_rate - mde
    if treatment_rate <= 0 or treatment_rate >= 1:
        raise ValueError(
            f"treatment_rate = baseline_rate - mde = {treatment_rate:.3f} is outside (0, 1). "
            "Reduce the MDE or increase the baseline."
        )

    effect_size_h = abs(proportion_effectsize(baseline_rate, treatment_rate))
    alpha_adj = alpha / 2 if two_sided else alpha

    analysis = NormalIndPower()
    n = analysis.solve_power(
        effect_size=effect_size_h,
        alpha=alpha_adj,
        power=power,
        alternative="two-sided" if two_sided else "larger",
    )
    n_per_group = int(np.ceil(n))

    return {
        "baseline_rate": baseline_rate,
        "treatment_rate": round(treatment_rate, 4),
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "effect_size_h": round(effect_size_h, 4),
        "n_per_group": n_per_group,
        "n_total": n_per_group * 2,
        "two_sided": two_sided,
    }


def experiment_duration(
    n_per_group: int,
    daily_enrollment: int,
    observation_days: int = 60,
) -> dict:
    """
    Estimate total experiment duration from sample size and enrollment rate.

    Parameters
    ----------
    n_per_group      : Required users per group (from calculate_sample_size).
    daily_enrollment : Expected new eligible users enrolled per day.
    observation_days : Days to observe after the last user enrolls. Default 60.

    Returns
    -------
    dict with keys: n_per_group, daily_enrollment, exposure_days,
                    observation_days, total_days
    """
    exposure_days = int(np.ceil(n_per_group / daily_enrollment))
    total_days = exposure_days + observation_days
    return {
        "n_per_group": n_per_group,
        "daily_enrollment": daily_enrollment,
        "exposure_days": exposure_days,
        "observation_days": observation_days,
        "total_days": total_days,
    }


def power_curve(
    baseline_rate: float,
    mde_range: tuple = (0.01, 0.12),
    mde_step: float = 0.005,
    alpha: float = 0.05,
    power: float = 0.80,
) -> pd.DataFrame:
    """
    Compute required sample size across a range of MDE values.

    Parameters
    ----------
    baseline_rate : Control group churn rate.
    mde_range     : (min_mde, max_mde) in absolute pp (0-1 scale).
    mde_step      : Step size for MDE sweep. Default 0.005.
    alpha, power  : Test parameters.

    Returns
    -------
    DataFrame with columns: mde_pp, n_per_group
    """
    mde_values = np.arange(mde_range[0], mde_range[1], mde_step)
    rows = []
    for mde in mde_values:
        try:
            result = calculate_sample_size(baseline_rate, mde, alpha=alpha, power=power)
            rows.append({"mde_pp": round(mde * 100, 2), "n_per_group": result["n_per_group"]})
        except ValueError:
            continue
    return pd.DataFrame(rows)


def plot_power_curve(
    curve_df: pd.DataFrame,
    chosen_mde_pp: float = None,
    title: str = "Sample Size vs Minimum Detectable Effect",
    ax: plt.Axes = None,
) -> plt.Axes:
    """
    Visualize the power curve with an optional marker at the chosen MDE.

    Parameters
    ----------
    curve_df      : Output of power_curve().
    chosen_mde_pp : Chosen MDE in percentage points (0-100 scale) to highlight.
    title         : Chart title.
    ax            : Existing Axes; creates new figure if None.

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    ax.plot(curve_df["mde_pp"], curve_df["n_per_group"],
            color="#2563EB", linewidth=2.5)
    ax.fill_between(curve_df["mde_pp"], curve_df["n_per_group"],
                    alpha=0.12, color="#2563EB")

    if chosen_mde_pp is not None:
        chosen_n = curve_df.loc[
            (curve_df["mde_pp"] - chosen_mde_pp).abs().idxmin(), "n_per_group"
        ]
        ax.scatter([chosen_mde_pp], [chosen_n], color="#DC2626", s=150, zorder=5)
        ax.annotate(
            f"Design:\nMDE={chosen_mde_pp}pp\nn={chosen_n:,}/group",
            xy=(chosen_mde_pp, chosen_n),
            xytext=(chosen_mde_pp + 1.0, chosen_n + 500),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="black"),
        )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Minimum Detectable Effect (percentage points)")
    ax.set_ylabel("Required Users per Group")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    return ax


def print_power_summary(result: dict) -> None:
    """Pretty-print the output of calculate_sample_size()."""
    print("=" * 55)
    print("  POWER ANALYSIS RESULTS")
    print("=" * 55)
    print(f"  Baseline churn rate:    {result['baseline_rate'] * 100:.1f}%")
    print(f"  Treatment churn rate:   {result['treatment_rate'] * 100:.1f}%")
    print(f"  MDE:                    {result['mde'] * 100:.1f}pp")
    print(f"  Alpha (α):              {result['alpha']}")
    print(f"  Power (1-β):            {result['power']}")
    print(f"  Cohen's h:              {result['effect_size_h']:.4f}")
    print(f"  Required per group:     {result['n_per_group']:,}")
    print(f"  Required total:         {result['n_total']:,}")
    print(f"  Two-sided test:         {result['two_sided']}")
    print("=" * 55)
