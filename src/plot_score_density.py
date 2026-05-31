import logging

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def build_score_density_plot(scores, threshold=0.98):
    scores_series = pd.Series(scores, name="score")

    n_rows = len(scores_series)
    mean_score = scores_series.mean()
    median_score = scores_series.median()
    above_threshold = (scores_series > threshold).sum()
    above_threshold_share = (scores_series > threshold).mean()

    summary_text = (
        f"n={n_rows:,} | mean={mean_score:.4f} | "
        f"median={median_score:.4f} | >{threshold}="
        f"{above_threshold:,} ({above_threshold_share:.2%})"
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    axis_color = "#787878"
    text_color = "#4B4B4B"
    bgr_color = "#fdfdfd"
    threshold_color = "#d62728"
    hist_color = plt.get_cmap("tab10")(0)

    fig.patch.set_facecolor(bgr_color)
    ax.set_facecolor(bgr_color)

    ax.hist(
        scores_series,
        bins=80,
        color=hist_color,
        alpha=0.4,
        edgecolor=bgr_color,
        density=True,
    )

    ymax = ax.get_ylim()[1]
    rug_y = -0.03 * ymax
    ax.set_ylim(-0.06 * ymax, ymax)

    rug_scores = scores_series.sample(min(len(scores_series), 3000), random_state=42)

    ax.plot(
        rug_scores,
        [rug_y] * len(rug_scores),
        "|",
        color=hist_color,
        alpha=0.12,
        markersize=8,
        markeredgewidth=0.8,
        clip_on=False,
    )

    scores_series.plot(
        kind="density",
        ax=ax,
        color=hist_color,
        linewidth=1.5,
        alpha=0.9,
        label="KDE",
    )

    ax.axvline(
        threshold,
        color=threshold_color,
        linestyle="--",
        linewidth=1,
        label=f"Threshold = {threshold}",
    )
    ax.axvspan(threshold, 1.0, alpha=0.07, color=threshold_color)

    ax.set_title(
        "Predicted Fraud Score Distribution",
        fontweight="bold",
        fontsize=14,
        color=text_color,
        pad=16,
    )
    ax.set_xlabel("Predicted probability of class 1", labelpad=12)
    ax.set_ylabel("Density", labelpad=12)
    ax.set_xlim(0, 1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(axis_color)
    ax.spines["bottom"].set_color(axis_color)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(axis="both", colors=axis_color)
    ax.xaxis.label.set_color(text_color)
    ax.yaxis.label.set_color(text_color)

    ax.grid(axis="y", alpha=0.2)
    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=9,
        bbox_to_anchor=(0.95, 0.85),
    )

    ax.text(
        0.5,
        0.98,
        summary_text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color=axis_color,
    )

    fig.tight_layout()

    logger.info('Score density plot created')
    return fig
