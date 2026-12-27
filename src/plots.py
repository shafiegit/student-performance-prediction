import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .data import FIG
from .model import BANDS

TEAL, INK = "#057a72", "#182f50"


def finish(fig, key):
    FIG.mkdir(exist_ok=True)
    fig.tight_layout(pad=1.6)
    fig.savefig(FIG / (key + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def explore(d):
    sns.set_theme(style="whitegrid", rc={"axes.spines.top": False, "axes.spines.right": False,
                                         "axes.titleweight": "bold", "axes.titlecolor": INK})
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=d, x="study_band", y="final_grade", color="#89d6c7", ax=ax)
    ax.set_xticks(range(4), BANDS)
    ax.set(title="Study time and final grades", xlabel="Weekly study hours (reported band)",
           ylabel="Final grade / 100")
    finish(fig, "study")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=d, x="absences", y="final_grade", color=TEAL, alpha=.35, ax=ax)
    ax.set(title="Attendance and final grades", xlabel="Recorded absences (more means lower attendance)",
           ylabel="Final grade / 100")
    finish(fig, "attendance")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for i, ax in enumerate(axes, 1):
        sns.scatterplot(data=d, x=f"period_{i}", y="final_grade", alpha=.35, color=TEAL, ax=ax)
        ax.plot([0, 100], [0, 100], "--", color=INK)
        ax.set(xlabel=f"Period {i} / 100", ylabel="Final grade / 100", title=f"Period {i} vs final")
    finish(fig, "previous")
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Study band", "Absences", "Period 1", "Period 2", "Final"]
    sns.heatmap(d.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0,
                vmin=-1, vmax=1, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Training data • Spearman rank correlation")
    finish(fig, "correlations")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(d.final_grade, bins=range(-2, 104, 5), color=TEAL, ax=ax)
    ax.set(title="Final grade distribution", xlabel="Final grade / 100", ylabel="Training records")
    finish(fig, "distribution")


def comparison(table):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        bars = ax.barh(table.index, table[metric], color=[TEAL, INK, "#6583aa"])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_xlim(0, table[metric].max()*1.35)
        ax.set_title(metric + (" • higher is better" if metric == "R2" else " • lower is better"))
        ax.set_xticks([])
    finish(fig, "models")
