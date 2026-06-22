"""
Reproduce SQ1/SQ2 descriptive statistics, tests, tables, and figures.

This script uses raw Qilin data via HuggingFace. It does not generate or use
sentence-transformer embeddings.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.proportion import proportions_ztest

from config import figure_path, result_path, ensure_output_dirs
from data_preprocessing import get_behavioral_datasets
from pbm_estimation import estimate_pbm_examination

FIGURE_SIZE = (10, 6)
EXPORT_DPI = 300


def print_table(title: str, df: pd.DataFrame, formatters: dict | None = None) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(df.to_string(index=False, formatters=formatters or {}))


def cohens_h(p1: float, p2: float) -> float:
    return 2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def assign_layout(df: pd.DataFrame) -> pd.DataFrame:
    mapped = df.copy()
    mapped["row"] = (mapped["position"] + 1) // 2
    mapped["column"] = np.where(mapped["position"] % 2 != 0, "Left", "Right")
    return mapped


def save_ctr_decay(base_imp: pd.DataFrame, dqa_imp: pd.DataFrame) -> None:
    base_pos_ctr = base_imp.groupby("position")["click"].mean() * 100
    dqa_pos_ctr = dqa_imp.groupby("position")["click"].mean() * 100
    base_pos_ctr = base_pos_ctr[base_pos_ctr.index <= 10]
    dqa_pos_ctr = dqa_pos_ctr[dqa_pos_ctr.index <= 10]

    plt.figure(figsize=FIGURE_SIZE)
    sns.lineplot(
        x=base_pos_ctr.index,
        y=base_pos_ctr.values,
        marker="o",
        label="Standard Baseline",
        color="#4C72B0",
    )
    sns.lineplot(
        x=dqa_pos_ctr.index,
        y=dqa_pos_ctr.values,
        marker="s",
        label="DQA-Present",
        color="#DD8452",
    )
    plt.xlabel("Organic Rank Position")
    plt.ylabel("Click-Through Rate (%)")
    plt.xticks(range(1, 11))
    plt.tight_layout()
    plt.savefig(figure_path("Fig_2_CTR_decay.pdf"), bbox_inches="tight", dpi=EXPORT_DPI)
    plt.close()


def save_layout_bias(base_imp: pd.DataFrame, dqa_imp: pd.DataFrame) -> pd.DataFrame:
    base_layout = assign_layout(base_imp[base_imp["position"] <= 10])
    dqa_layout = assign_layout(dqa_imp[dqa_imp["position"] <= 10])

    base_row_ctr = base_layout.groupby(["row", "column"])["click"].mean().reset_index()
    base_row_ctr["Environment"] = "Standard Baseline"
    dqa_row_ctr = dqa_layout.groupby(["row", "column"])["click"].mean().reset_index()
    dqa_row_ctr["Environment"] = "DQA-Present"

    layout_ctr = pd.concat([base_row_ctr, dqa_row_ctr], ignore_index=True)
    layout_ctr["click_pct"] = layout_ctr["click"] * 100
    layout_ctr.to_csv(result_path("sq1_layout_ctr.csv"), index=False)

    sns.set_theme(style="whitegrid")
    g = sns.catplot(
        data=layout_ctr,
        kind="bar",
        x="row",
        y="click_pct",
        hue="column",
        col="Environment",
        palette={"Left": "#55A868", "Right": "#C44E52"},
        height=4,
        aspect=1.25,
        alpha=0.9,
    )
    g.set_axis_labels("Row Depth", "Click-Through Rate (%)")
    g.set_titles("{col_name}")
    plt.savefig(figure_path("Fig_3_row_column_ctr.pdf"), bbox_inches="tight", dpi=EXPORT_DPI)
    plt.close()
    return layout_ctr


def save_pbm(base_imp: pd.DataFrame, dqa_imp: pd.DataFrame) -> pd.DataFrame:
    base_pbm = estimate_pbm_examination(base_imp, max_position=10)
    dqa_pbm = estimate_pbm_examination(dqa_imp, max_position=10)

    comparison_df = pd.merge(
        base_pbm[["position", "examination_prob"]],
        dqa_pbm[["position", "examination_prob"]],
        on="position",
        suffixes=("_Standard", "_DQA"),
    )
    comparison_df["Absolute_Difference"] = (
        comparison_df["examination_prob_Standard"]
        - comparison_df["examination_prob_DQA"]
    )
    comparison_df["Relative_Drop_Pct"] = (
        comparison_df["Absolute_Difference"]
        / comparison_df["examination_prob_Standard"]
    ) * 100
    comparison_df.to_csv(
        result_path("table_4_normalised_ctr_examination_proxy.csv"),
        index=False,
    )

    plt.figure(figsize=FIGURE_SIZE)
    plt.plot(
        base_pbm["position"],
        base_pbm["examination_prob"],
        marker="o",
        linewidth=2,
        color="#008080",
        label="Standard Baseline",
    )
    plt.plot(
        dqa_pbm["position"],
        dqa_pbm["examination_prob"],
        marker="s",
        linewidth=2,
        linestyle="--",
        color="#D11141",
        label="DQA-Present",
    )
    plt.xlabel("Organic Rank Position")
    plt.ylabel("Normalised CTR-Based Examination Proxy")
    plt.xticks(range(1, 11))
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        figure_path("Fig_4_normalised_ctr_examination_proxy.pdf"),
        bbox_inches="tight",
        dpi=EXPORT_DPI,
    )
    plt.close()
    return comparison_df


def main() -> None:
    ensure_output_dirs()
    base_imp, dqa_imp = get_behavioral_datasets()

    clicks_base = base_imp["click"].sum()
    clicks_dqa = dqa_imp["click"].sum()
    nobs_base = len(base_imp)
    nobs_dqa = len(dqa_imp)
    ctr_base = clicks_base / nobs_base
    ctr_dqa = clicks_dqa / nobs_dqa
    z_stat, p_value = proportions_ztest(
        [clicks_base, clicks_dqa],
        [nobs_base, nobs_dqa],
    )

    overall = pd.DataFrame(
        [
            {
                "environment": "Standard Baseline",
                "impressions": nobs_base,
                "clicks": clicks_base,
                "ctr": ctr_base,
            },
            {
                "environment": "DQA-Present",
                "impressions": nobs_dqa,
                "clicks": clicks_dqa,
                "ctr": ctr_dqa,
            },
        ]
    )
    overall.to_csv(result_path("sq1_overall_ctr.csv"), index=False)
    pd.DataFrame([{"z_statistic": z_stat, "p_value": p_value}]).to_csv(
        result_path("sq1_overall_ztest.csv"),
        index=False,
    )

    rows = []
    for pos in range(1, 11):
        base_pos = base_imp[base_imp["position"] == pos]
        dqa_pos = dqa_imp[dqa_imp["position"] == pos]
        if len(base_pos) == 0 or len(dqa_pos) == 0:
            continue
        base_clicks = base_pos["click"].sum()
        dqa_clicks = dqa_pos["click"].sum()
        p_base = base_clicks / len(base_pos)
        p_dqa = dqa_clicks / len(dqa_pos)
        stat, pos_p = proportions_ztest(
            [base_clicks, dqa_clicks],
            [len(base_pos), len(dqa_pos)],
        )
        rows.append(
            {
                "Position": pos,
                "Base_CTR": p_base,
                "DQA_CTR": p_dqa,
                "Diff_Base_DQA": p_base - p_dqa,
                "p_value": pos_p,
                "Cohen_h": cohens_h(p_base, p_dqa),
                "Significant_p_lt_0_05": pos_p < 0.05,
            }
        )
    position_tests = pd.DataFrame(rows)
    position_tests.to_csv(result_path("table_3_ctr_position_tests.csv"), index=False)

    save_ctr_decay(base_imp, dqa_imp)
    layout_ctr = save_layout_bias(base_imp, dqa_imp)
    proxy_table = save_pbm(base_imp, dqa_imp)

    table_1 = (
        position_tests[["Position", "Base_CTR", "DQA_CTR"]]
        .merge(
            proxy_table[
                [
                    "position",
                    "examination_prob_Standard",
                    "examination_prob_DQA",
                ]
            ],
            left_on="Position",
            right_on="position",
        )
        .query("Position <= 5")
        .drop(columns=["position"])
        .rename(
            columns={
                "Position": "Rank",
                "Base_CTR": "Standard Empirical CTR",
                "examination_prob_Standard": "Standard Examination Proxy",
                "DQA_CTR": "DQA Empirical CTR",
                "examination_prob_DQA": "DQA Examination Proxy",
            }
        )
    )
    table_1.to_csv(
        result_path("table_1_empirical_ctr_examination_proxy.csv"),
        index=False,
    )

    print_table(
        "Table 1: Empirical CTR and normalised CTR-based examination proxies",
        table_1,
        {
            "Standard Empirical CTR": "{:.4f}".format,
            "Standard Examination Proxy": "{:.4f}".format,
            "DQA Empirical CTR": "{:.4f}".format,
            "DQA Examination Proxy": "{:.4f}".format,
        },
    )

    table_3 = position_tests.rename(
        columns={
            "Position": "Rank",
            "Base_CTR": "Standard CTR",
            "DQA_CTR": "DQA CTR",
            "Diff_Base_DQA": "Abs. Difference",
            "p_value": "p-value",
            "Cohen_h": "Cohen's h",
        }
    )
    print_table(
        "Appendix Table 3: CTR statistical results",
        table_3[
            [
                "Rank",
                "Standard CTR",
                "DQA CTR",
                "Abs. Difference",
                "p-value",
                "Cohen's h",
                "Significant_p_lt_0_05",
            ]
        ],
        {
            "Standard CTR": "{:.4f}".format,
            "DQA CTR": "{:.4f}".format,
            "Abs. Difference": "{:.4f}".format,
            "p-value": lambda value: "< 0.0001" if value < 0.0001 else f"{value:.4f}",
            "Cohen's h": "{:.4f}".format,
        },
    )

    table_4 = proxy_table.rename(
        columns={
            "position": "Rank",
            "examination_prob_Standard": "Standard Proxy E",
            "examination_prob_DQA": "DQA-Present Proxy E",
            "Absolute_Difference": "Difference (Standard - DQA)",
            "Relative_Drop_Pct": "Relative Difference vs. Standard (%)",
        }
    )
    print_table(
        "Appendix Table 4: Normalised CTR-based examination proxies",
        table_4,
        {
            "Standard Proxy E": "{:.4f}".format,
            "DQA-Present Proxy E": "{:.4f}".format,
            "Difference (Standard - DQA)": "{:.4f}".format,
            "Relative Difference vs. Standard (%)": "{:.2f}".format,
        },
    )

    print(f"Standard Baseline Impressions: {nobs_base:,}")
    print(f"DQA-Present Impressions: {nobs_dqa:,}")
    print(f"Standard Baseline CTR: {ctr_base:.4%}")
    print(f"DQA-Present CTR: {ctr_dqa:.4%}")
    print(f"Two-proportion Z-statistic: {z_stat:.4f}")
    print(f"P-value: {p_value:.4f}")


if __name__ == "__main__":
    main()
