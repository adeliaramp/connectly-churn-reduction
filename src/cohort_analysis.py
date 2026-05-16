"""
cohort_analysis.py: Reusable cohort analysis utilities.

Used by: notebooks/02_churn_analysis.ipynb, notebooks/05_sql_equivalents.ipynb
"""

import pandas as pd
import numpy as np
from scipy.stats import norm as sp_norm
from statsmodels.stats.proportion import proportions_ztest
import matplotlib.pyplot as plt


def bucket_tenure(
    df: pd.DataFrame,
    tenure_col: str = "tenure",
    bins: list = None,
    labels: list = None,
) -> pd.Series:
    """
    Assign users to tenure buckets for cohort analysis.

    Parameters
    ----------
    df          : DataFrame with a numeric tenure column.
    tenure_col  : Name of the column containing tenure in months.
    bins        : Bin edges. Defaults to [0, 3, 12, 24, 36, 72].
    labels      : Bucket labels. Must have len(bins) - 1 items.

    Returns
    -------
    pd.Series of string labels, same index as df.
    """
    if bins is None:
        bins = [0, 3, 12, 24, 36, 72]
    if labels is None:
        labels = ["0-3 mo", "4-12 mo", "13-24 mo", "25-36 mo", "37+ mo"]
    return pd.cut(df[tenure_col], bins=bins, labels=labels, right=True)


def cohort_churn_rates(
    df: pd.DataFrame,
    tenure_col: str = "tenure",
    churn_col: str = "Churn",
    churn_value: str = "Yes",
    bins: list = None,
    labels: list = None,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """
    Compute churn rate per tenure cohort with confidence intervals.

    Parameters
    ----------
    df           : Source DataFrame.
    tenure_col   : Tenure column name (months).
    churn_col    : Binary or string churn column.
    churn_value  : Value that indicates a churned user.
    bins, labels : Passed to bucket_tenure().
    ci_level     : Confidence level for proportion CI (default 0.95).

    Returns
    -------
    DataFrame with columns:
        tenure_group, total_users, churned_users, churn_rate,
        churn_rate_pct, ci_lower, ci_upper
    """
    df = df.copy()
    df["tenure_group"] = bucket_tenure(df, tenure_col, bins, labels)
    df["_churned"] = (df[churn_col] == churn_value).astype(int)

    z = sp_norm.ppf(1 - (1 - ci_level) / 2)

    rows = []
    for group in df["tenure_group"].cat.categories:
        sub = df[df["tenure_group"] == group]
        n = len(sub)
        k = int(sub["_churned"].sum())
        p = k / n if n > 0 else 0.0
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0.0
        rows.append(
            {
                "tenure_group": str(group),
                "total_users": n,
                "churned_users": k,
                "churn_rate": round(p, 4),
                "churn_rate_pct": round(p * 100, 1),
                "ci_lower": round(max(0.0, p - z * se) * 100, 1),
                "ci_upper": round(min(1.0, p + z * se) * 100, 1),
            }
        )

    return pd.DataFrame(rows)


def separation_tests(
    df: pd.DataFrame,
    segment_col: str,
    churn_col: str = "Churn",
    churn_value: str = "Yes",
    segment_order: list = None,
) -> pd.DataFrame:
    """
    Run pairwise two-proportion z-tests between adjacent risk segments.

    Parameters
    ----------
    df            : Source DataFrame.
    segment_col   : Column containing segment labels.
    churn_col     : Churn column.
    churn_value   : Value indicating a churn event.
    segment_order : Ordered list of segment names for adjacency tests.

    Returns
    -------
    DataFrame: seg_a, seg_b, n_a, n_b, churn_pct_a, churn_pct_b, z_stat, p_value, significant
    """
    df = df.copy()
    df["_churned"] = (df[churn_col] == churn_value).astype(int)

    segments = segment_order or sorted(df[segment_col].unique())
    pairs = [(segments[i], segments[i + 1]) for i in range(len(segments) - 1)]
    if len(segments) > 2:
        pairs.append((segments[0], segments[-1]))

    rows = []
    for seg_a, seg_b in pairs:
        grp_a = df[df[segment_col] == seg_a]
        grp_b = df[df[segment_col] == seg_b]
        na, nb = len(grp_a), len(grp_b)
        ka, kb = int(grp_a["_churned"].sum()), int(grp_b["_churned"].sum())
        pa, pb = ka / na, kb / nb

        z, p = proportions_ztest(
            count=np.array([ka, kb]),
            nobs=np.array([na, nb]),
            alternative="two-sided",
        )
        rows.append(
            {
                "seg_a": seg_a,
                "seg_b": seg_b,
                "n_a": na,
                "n_b": nb,
                "churn_pct_a": round(pa * 100, 1),
                "churn_pct_b": round(pb * 100, 1),
                "z_stat": round(float(z), 3),
                "p_value": round(float(p), 4),
                "significant": bool(p < 0.05),
            }
        )

    return pd.DataFrame(rows)


def kaplan_meier(
    durations: np.ndarray,
    event_observed: np.ndarray,
) -> pd.DataFrame:
    """
    Compute the Kaplan-Meier survival curve.

    S(t) = product over all t_i <= t of (1 - d_i / n_i)
    where d_i = events at time t_i, n_i = users at risk at time t_i.

    Parameters
    ----------
    durations       : Array of tenure values (months).
    event_observed  : 1 if churned, 0 if right-censored (still active).

    Returns
    -------
    DataFrame: time, survival, at_risk, events
    """
    data = pd.DataFrame({"t": durations, "event": event_observed})
    S = 1.0
    rows = []
    for t in sorted(data["t"].unique()):
        at_risk = int((data["t"] >= t).sum())
        events  = int(((data["t"] == t) & (data["event"] == 1)).sum())
        if at_risk > 0:
            S *= 1.0 - events / at_risk
        rows.append({"time": t, "survival": round(S, 4), "at_risk": at_risk, "events": events})
    return pd.DataFrame(rows)


def plot_cohort_churn(
    cohort_df: pd.DataFrame,
    baseline: float = None,
    title: str = "Churn Rate by Tenure Cohort",
    ax: plt.Axes = None,
) -> plt.Axes:
    """
    Bar chart of cohort churn rates with optional baseline reference line.

    Parameters
    ----------
    cohort_df : Output of cohort_churn_rates().
    baseline  : Overall churn rate (0-100 scale) to draw as dashed reference.
    title     : Chart title.
    ax        : Existing Axes; creates a new figure if None.

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    colors = ["#DC2626", "#F97316", "#EAB308", "#2563EB", "#16A34A"][: len(cohort_df)]
    bars = ax.bar(
        cohort_df["tenure_group"],
        cohort_df["churn_rate_pct"],
        color=colors,
        edgecolor="white",
        linewidth=1.5,
        width=0.6,
    )
    for bar, rate in zip(bars, cohort_df["churn_rate_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{rate}%",
            ha="center",
            fontweight="bold",
            fontsize=11,
        )

    if baseline is not None:
        ax.axhline(
            baseline, color="black", linestyle="--", linewidth=1.2,
            label=f"Overall baseline {baseline}%",
        )
        ax.legend()

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, cohort_df["churn_rate_pct"].max() * 1.25)
    return ax
