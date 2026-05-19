import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ─────────────────────────────────────────
# THEME COMMUN
# ─────────────────────────────────────────

BG_COLOR   = "#0F172A"
CARD_COLOR = "#1E293B"
TEXT_COLOR = "#F1F5F9"
MUTED      = "#64748B"

COLORS = {
    "blue":   "#3b82f6",
    "purple": "#8b5cf6",
    "green":  "#22c55e",
    "red":    "#ef4444",
    "indigo": "#6366f1",
    "amber":  "#f59e0b",
}

def _apply_dark_theme(fig, ax_list):
    """Applique le thème sombre à une figure et ses axes."""
    fig.patch.set_facecolor(BG_COLOR)
    for ax in ax_list:
        ax.set_facecolor(CARD_COLOR)
        ax.tick_params(colors=TEXT_COLOR)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor(MUTED)


# ─────────────────────────────────────────
# 1. CAMEMBERT — Skill Match
# ─────────────────────────────────────────

def plot_skill_match(resume_skills, matched_skills):
    """Camembert : compétences matchées vs manquantes dans le CV."""

    matched = len(matched_skills)
    missing = max(len(resume_skills) - matched, 0)

    values  = [matched, missing]
    labels  = ["Matched", "Missing"]
    colors  = [COLORS["green"], COLORS["red"]]
    explode = (0.05, 0)

    fig, ax = plt.subplots(figsize=(5, 4))
    _apply_dark_theme(fig, [ax])

    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors,
        explode=explode,
        startangle=140,
        wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2},
    )

    for t in texts:
        t.set_color(TEXT_COLOR)
        t.set_fontsize(11)
    for at in autotexts:
        at.set_color(BG_COLOR)
        at.set_fontweight("bold")
        at.set_fontsize(10)

    ax.set_title("Skill Match Analysis", fontsize=13, fontweight="bold", pad=14)

    return fig


# ─────────────────────────────────────────
# 2. RADAR — 3 Scores
# ─────────────────────────────────────────

def plot_scores_radar(skill_score, tfidf_score, bow_score):
    """Graphique radar des 3 scores de matching."""

    categories  = ["Skills", "TF-IDF", "BoW"]
    N           = len(categories)
    values      = [skill_score, tfidf_score, bow_score]

    # Fermer le polygone
    values_plot = values + [values[0]]
    angles      = [n / float(N) * 2 * np.pi for n in range(N)]
    angles     += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 4), subplot_kw={"polar": True})
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(CARD_COLOR)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(
        np.degrees(angles[:-1]),
        categories,
        fontsize=11,
        color=TEXT_COLOR,
    )
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], color=MUTED, fontsize=8)
    ax.grid(color=MUTED, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.spines["polar"].set_color(MUTED)

    ax.plot(angles, values_plot, color=COLORS["indigo"], linewidth=2)
    ax.fill(angles, values_plot, color=COLORS["indigo"], alpha=0.25)

    for angle, value in zip(angles[:-1], values):
        ax.plot(angle, value, "o", color=COLORS["indigo"], markersize=6)
        ax.annotate(
            f"{value:.0f}%",
            xy=(angle, value),
            xytext=(angle, value + 8),
            ha="center",
            va="center",
            color=TEXT_COLOR,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("Score Radar", fontsize=13, fontweight="bold", pad=20, color=TEXT_COLOR)

    return fig


# ─────────────────────────────────────────
# 3. BARRES — Comparaison CV vs Offre
# ─────────────────────────────────────────

def plot_skills_bar(resume_skills, job_skills, matched_skills):
    """Barres comparatives : nombre de compétences par catégorie."""

    categories = ["CV Skills", "Job Skills", "Matchées", "Manquantes"]
    counts     = [
        len(resume_skills),
        len(job_skills),
        len(matched_skills),
        len(set(job_skills) - set(resume_skills)),
    ]
    bar_colors = [COLORS["blue"], COLORS["purple"], COLORS["green"], COLORS["red"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    _apply_dark_theme(fig, [ax])

    bars = ax.bar(
        categories,
        counts,
        color=bar_colors,
        edgecolor=BG_COLOR,
        linewidth=1.5,
        width=0.55,
    )

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            str(count),
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title("Comparaison des Compétences", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Nombre de compétences", fontsize=10)
    ax.set_ylim(0, max(counts) + 2 if counts else 5)
    ax.tick_params(axis="x", labelsize=10)

    patches = [
        mpatches.Patch(color=c, label=l)
        for c, l in zip(bar_colors, categories)
    ]
    ax.legend(
        handles=patches,
        loc="upper right",
        framealpha=0.15,
        labelcolor=TEXT_COLOR,
        fontsize=8,
    )

    return fig


# ─────────────────────────────────────────
# 4. MATRICE DE CONFUSION
# ─────────────────────────────────────────

def plot_confusion_matrix(cm):
    """
    Affiche la matrice de confusion.
    cm : liste 2×2 [[TN, FP], [FN, TP]]
    """
    cm_array = np.array(cm)

    fig, ax = plt.subplots(figsize=(5, 4))
    _apply_dark_theme(fig, [ax])

    # Heatmap manuelle avec imshow
    im = ax.imshow(cm_array, cmap="Blues", aspect="auto")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COLOR)

    # Labels axes
    class_labels = ["Faible (0)", "Fort (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels, color=TEXT_COLOR, fontsize=10)
    ax.set_yticklabels(class_labels, color=TEXT_COLOR, fontsize=10)
    ax.set_xlabel("Prédit", fontsize=11, labelpad=8)
    ax.set_ylabel("Réel", fontsize=11, labelpad=8)
    ax.set_title("Matrice de Confusion", fontsize=13, fontweight="bold", pad=14)

    # Valeurs dans chaque cellule
    thresh = cm_array.max() / 2.0
    for i in range(2):
        for j in range(2):
            cell_label = ["TN", "FP", "FN", "TP"][i * 2 + j]
            ax.text(
                j, i,
                f"{cell_label}\n{cm_array[i, j]}",
                ha="center", va="center",
                color="white" if cm_array[i, j] > thresh else TEXT_COLOR,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────
# 5. COURBE ROC
# ─────────────────────────────────────────

def plot_roc_curve(fpr, tpr, roc_auc):
    """
    Trace la courbe ROC.
    fpr, tpr : listes de float
    roc_auc  : float (score en %)
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    _apply_dark_theme(fig, [ax])

    # Courbe ROC
    ax.plot(
        fpr, tpr,
        color=COLORS["indigo"],
        linewidth=2.5,
        label=f"AUC = {roc_auc:.1f}%",
    )

    # Ligne diagonale (aléatoire)
    ax.plot(
        [0, 1], [0, 1],
        color=MUTED,
        linewidth=1,
        linestyle="--",
        label="Aléatoire (50%)",
    )

    # Remplissage sous la courbe
    ax.fill_between(fpr, tpr, alpha=0.12, color=COLORS["indigo"])

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Taux de Faux Positifs (FPR)", fontsize=10)
    ax.set_ylabel("Taux de Vrais Positifs (TPR)", fontsize=10)
    ax.set_title("Courbe ROC", fontsize=13, fontweight="bold", pad=14)

    legend = ax.legend(
        loc="lower right",
        framealpha=0.2,
        fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    # Grille légère
    ax.grid(color=MUTED, linestyle="--", linewidth=0.4, alpha=0.4)

    fig.tight_layout()
    return fig
