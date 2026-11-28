"""Original Stage 38 plotting code with portable paths; no training."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

results_dir = project_root / "results"
figures_dir = project_root / "generated_figures"

figures_dir.mkdir(parents=True, exist_ok=True)

# Load completed research results
integrated = pd.read_csv(
    results_dir /
    "Table_33_Final_Privacy_Utility_Analysis.csv"
)

matched = pd.read_csv(
    results_dir /
    "Table_34_Matched_Feature_Count_Comparisons.csv"
)

assert len(integrated) == 18
assert len(matched) == 6

# Publication settings
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

order = [
    "FB-41 | L=-1.0",
    "CS-12 | L=0.0",
    "CS-27 | L=0.0",
    "EA-12 | L=2.0",
    "EA-27 | L=2.0",
    "EA-27 | L=1.0"
]

labels = [
    "FB-41",
    "CS-12",
    "CS-27",
    "EA-12\nλ=2",
    "EA-27\nλ=2",
    "EA-27\nλ=1"
]

full = (
    integrated[
        integrated["Population"] == "Full"
    ]
    .set_index("Configuration_ID")
    .loc[order]
    .reset_index()
)

common = (
    integrated[
        integrated["Population"] == "Common_Nonoverlap"
    ]
    .set_index("Configuration_ID")
    .loc[order]
    .reset_index()
)

generated = []

def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:

        path = figures_dir / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight"
        )

        generated.append(path.name)

    plt.show()
    plt.close(fig)


# --------------------------------------------------
# Figure 1: Intrusion detection performance
# --------------------------------------------------

x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - width / 2,
    full["Detection_F1"],
    width,
    label="Full test population"
)

ax.bar(
    x + width / 2,
    common["Detection_F1"],
    width,
    label="Common non-overlapping population"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Intrusion detection F1")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "Final_Figure_01_Detection_Performance"
)


# --------------------------------------------------
# Figure 2: Adversarial service inference
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - width / 2,
    full["Exposure_F1"],
    width,
    label="Full test population"
)

ax.bar(
    x + width / 2,
    common["Exposure_F1"],
    width,
    label="Common non-overlapping population"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Known-service inference macro F1")
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "Final_Figure_02_Service_Inference"
)


# --------------------------------------------------
# Figure 3: Privacy-utility trade-off
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

offsets = [
    (8, 8),
    (8, -16),
    (8, 8),
    (8, -16),
    (8, 8),
    (-70, -16)
]

for i, row in full.iterrows():

    ax.scatter(
        row["Exposure_F1"],
        row["Detection_F1"],
        s=row["Feature_Count"] * 7,
        alpha=0.8
    )

    ax.annotate(
        labels[i].replace("\n", " "),
        (
            row["Exposure_F1"],
            row["Detection_F1"]
        ),
        xytext=offsets[i],
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel(
    "Adversarial service inference macro F1 "
    "(lower is preferable)"
)

ax.set_ylabel(
    "Intrusion detection F1 "
    "(higher is preferable)"
)

ax.set_xlim(0.30, 0.98)
ax.set_ylim(0.83, 0.92)
ax.grid(alpha=0.2)

save_figure(
    fig,
    "Final_Figure_03_Privacy_Utility_Tradeoff"
)


# --------------------------------------------------
# Figure 4: False positive rate
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - width / 2,
    full["Detection_FPR"] * 100,
    width,
    label="Full test population"
)

ax.bar(
    x + width / 2,
    common["Detection_FPR"] * 100,
    width,
    label="Common non-overlapping population"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("False positive rate (%)")
ax.set_ylim(0, 45)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "Final_Figure_04_False_Positive_Rates"
)


# --------------------------------------------------
# Figure 5: Exposure reduction sensitivity
# --------------------------------------------------

matched_full = matched[
    matched["Population"] == "Full"
].copy()

matched_common = matched[
    matched["Population"] == "Common_Nonoverlap"
].copy()

comparison_order = [
    ("EA-12", 2.0),
    ("EA-27", 2.0),
    ("EA-27", 1.0)
]

comparison_keys = [
    "Exposure_Aware_Configuration",
    "Lambda"
]

matched_full = (
    matched_full
    .set_index(comparison_keys)
    .loc[comparison_order]
)

matched_common = (
    matched_common
    .set_index(comparison_keys)
    .loc[comparison_order]
)

comparison_labels = [
    "EA-12 λ=2\nvs CS-12",
    "EA-27 λ=2\nvs CS-27",
    "EA-27 λ=1\nvs CS-27"
]

positions = np.arange(3)

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    positions - width / 2,
    matched_full["Exposure_Reduction_Percent"],
    width,
    label="Full test population"
)

ax.bar(
    positions + width / 2,
    matched_common["Exposure_Reduction_Percent"],
    width,
    label="Common non-overlapping population"
)

ax.set_xticks(positions)
ax.set_xticklabels(comparison_labels)
ax.set_ylabel("Relative exposure reduction (%)")
ax.set_ylim(0, 65)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "Final_Figure_05_Exposure_Sensitivity"
)


# --------------------------------------------------
# Publication figure inventory
# --------------------------------------------------

inventory = pd.DataFrame({
    "Filename": generated,
    "Format": [
        Path(name).suffix
        for name in generated
    ],
    "Size_Bytes": [
        (figures_dir / name).stat().st_size
        for name in generated
    ]
})

inventory.to_csv(
    figures_dir /
    "Final_Publication_Figure_Inventory.csv",
    index=False
)

print("\nPUBLICATION FIGURES")
print("-" * 65)

print(inventory.to_string(index=False))

print("\nFigures generated:", 5)
print("Figure files saved:", len(generated))
print("Formats: PNG, PDF and SVG")
print("PNG resolution: 300 DPI")

print("\nSTAGE 38: COMPLETE")
print("All figures saved to:", figures_dir)
print("No additional models trained.")
