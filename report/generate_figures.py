"""
Generate all figures for the PDF report.
Run from the report/ directory:
    python generate_figures.py
Outputs PNG files into report/figures/.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

CLASS_NAMES = ["up", "down", "left", "right", "unknown", "silence"]

# ── Training history (from train_v2_log.txt) ─────────────────────────────────
epochs = list(range(1, 51))

train_loss = [
    1.6888,1.4232,1.2541,1.1602,1.1196,1.1076,1.0448,1.0681,1.0206,1.0127,
    0.9906,0.9819,0.9785,0.9590,0.9690,0.9757,0.9696,0.9853,0.9328,0.9335,
    0.9281,0.9628,0.9117,0.9415,0.9393,0.9153,0.9110,0.9072,0.9565,0.9221,
    0.9194,0.9084,0.9198,0.8881,0.8919,0.8921,0.8882,0.9248,0.8752,0.8744,
    0.8721,0.8943,0.9051,0.8892,0.8747,0.8652,0.8764,0.8709,0.8828,0.8945,
]
val_loss = [
    1.4893,1.0097,0.9205,0.7538,0.7365,0.6597,0.6545,0.6739,0.6415,0.7061,
    0.6111,0.6176,0.6227,0.6469,0.5976,0.5842,0.5908,0.5942,0.5756,0.5817,
    0.5740,0.5730,0.5639,0.5619,0.5598,0.5922,0.5756,0.5586,0.5462,0.5522,
    0.5516,0.5460,0.5484,0.5479,0.5435,0.5411,0.5403,0.5396,0.5427,0.5401,
    0.5389,0.5386,0.5404,0.5424,0.5368,0.5398,0.5364,0.5352,0.5358,0.5372,
]
train_acc = [
    0.3364,0.5238,0.6595,0.7114,0.7405,0.7677,0.7817,0.7953,0.8068,0.8130,
    0.8179,0.8253,0.8257,0.8314,0.8368,0.8358,0.8463,0.8464,0.8471,0.8511,
    0.8519,0.8520,0.8602,0.8578,0.8629,0.8642,0.8638,0.8692,0.8732,0.8697,
    0.8725,0.8731,0.8732,0.8769,0.8771,0.8770,0.8820,0.8808,0.8807,0.8858,
    0.8809,0.8850,0.8857,0.8878,0.8858,0.8889,0.8872,0.8867,0.8873,0.8937,
]
val_acc = [
    0.4600,0.7133,0.8119,0.8681,0.8633,0.9048,0.9076,0.9019,0.9148,0.8924,
    0.9329,0.9314,0.9295,0.9133,0.9338,0.9405,0.9319,0.9443,0.9467,0.9395,
    0.9486,0.9481,0.9510,0.9490,0.9429,0.9290,0.9419,0.9505,0.9567,0.9538,
    0.9533,0.9571,0.9519,0.9538,0.9543,0.9567,0.9610,0.9571,0.9557,0.9581,
    0.9562,0.9600,0.9586,0.9524,0.9576,0.9557,0.9571,0.9576,0.9571,0.9576,
]

# ── Figure 1: Training curves ─────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(epochs, train_loss, label="Train", color="#2196F3", linewidth=1.5)
ax1.plot(epochs, val_loss,   label="Val",   color="#F44336", linewidth=1.5)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epochs, [a*100 for a in train_acc], label="Train", color="#2196F3", linewidth=1.5)
ax2.plot(epochs, [a*100 for a in val_acc],   label="Val",   color="#F44336", linewidth=1.5)
ax2.axhline(96.10, color="#4CAF50", linestyle="--", linewidth=1.2, label="Best val 96.10%")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Training & Validation Accuracy")
ax2.set_ylim(30, 100); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "training_curves.png", bbox_inches="tight")
plt.close()
print("Saved training_curves.png")

# ── Figure 2: Validation confusion matrix ────────────────────────────────────
cm = np.array([
    [340,   2,   4,   1,   3,   0],
    [  0, 340,   0,   1,   8,   1],
    [  2,   0, 340,   1,   5,   2],
    [  1,   0,   2, 342,   4,   1],
    [ 10,  13,  13,   5, 306,   3],
    [  0,   0,   0,   0,   0, 350],
])
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ticks = np.arange(len(CLASS_NAMES))
ax.set_xticks(ticks); ax.set_yticks(ticks)
ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
ax.set_yticklabels(CLASS_NAMES)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Confusion Matrix — Validation Set (row-normalised)")

for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        color = "white" if cm_norm[i, j] > 0.5 else "black"
        ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                ha="center", va="center", fontsize=8, color=color)

plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", bbox_inches="tight")
plt.close()
print("Saved confusion_matrix.png")

# ── Figure 3: Synthetic MFCC + delta + delta-delta example ───────────────────
np.random.seed(0)
T = 98; C = 13
# Simulate a plausible keyword MFCC (low-frequency energy, some temporal variation)
t_axis = np.linspace(0, 1, T)
mfcc = np.zeros((C, T))
for c in range(C):
    freq = (C - c) * 2.0
    mfcc[c] = np.sin(freq * t_axis + c * 0.3) * np.exp(-c * 0.15) + np.random.randn(T) * 0.1
mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)

def compute_delta(x, N=2):
    pad = np.pad(x, ((0,0),(N,N)), mode="edge")
    denom = 2 * sum(n**2 for n in range(1, N+1))
    delta = sum(n * (pad[:, N+n:N+n+T] - pad[:, N-n:N-n+T]) for n in range(1, N+1))
    return delta / denom

delta  = compute_delta(mfcc)
delta2 = compute_delta(delta)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, data, title in zip(axes,
                            [mfcc, delta, delta2],
                            ["MFCC (Channel 0)", "Delta (Channel 1)", "Delta-Delta (Channel 2)"]):
    im = ax.imshow(data, aspect="auto", origin="lower", cmap="RdBu_r")
    ax.set_xlabel("Time Frame"); ax.set_ylabel("MFCC Coefficient")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

plt.suptitle("Three-Channel Feature Input: MFCC and Temporal Derivatives", y=1.02)
plt.tight_layout()
plt.savefig(OUT / "features.png", bbox_inches="tight")
plt.close()
print("Saved features.png")

# ── Figure 4: Architecture diagram ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 3); ax.axis("off")

blocks = [
    (0.3,  "Input\n[1,3,13,98]",       "#ECEFF1", 0.9),
    (1.55, "Conv2d\n16×3×3\n+BN+ReLU", "#BBDEFB", 1.0),
    (2.65, "MaxPool\n2×2",             "#C8E6C9", 0.7),
    (3.55, "Conv2d\n32×3×3\n+BN+ReLU", "#BBDEFB", 1.0),
    (4.65, "MaxPool\n2×2",             "#C8E6C9", 0.7),
    (5.55, "Conv2d\n48×3×3\n+BN+ReLU", "#BBDEFB", 1.0),
    (6.65, "Adaptive\nAvgPool\n1×1",   "#C8E6C9", 0.9),
    (7.65, "Flatten\n[48]",            "#FFF9C4", 0.7),
    (8.45, "Linear\n48→32\n+ReLU",     "#F8BBD0", 0.9),
    (9.55, "Linear\n32→6",             "#F8BBD0", 0.7),
    (10.4, "Output\n[6 logits]",       "#ECEFF1", 0.7),
]

for x, label, color, width in blocks:
    rect = mpatches.FancyBboxPatch((x, 0.8), width, 1.4,
                                    boxstyle="round,pad=0.05",
                                    facecolor=color, edgecolor="gray", linewidth=1)
    ax.add_patch(rect)
    ax.text(x + width/2, 1.5, label, ha="center", va="center", fontsize=7.5,
            multialignment="center")

for i in range(len(blocks)-1):
    x0 = blocks[i][0] + blocks[i][3]
    x1 = blocks[i+1][0]
    ax.annotate("", xy=(x1, 1.5), xytext=(x0, 1.5),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

ax.set_title("KeywordCNN Architecture  (21K parameters · 47 KB MCU footprint)", pad=8)
plt.tight_layout()
plt.savefig(OUT / "architecture.png", bbox_inches="tight")
plt.close()
print("Saved architecture.png")

# ── Figure 5: Per-class accuracy bar chart ────────────────────────────────────
per_class_v2_val  = [97.14, 97.14, 97.14, 97.71, 87.43, 100.0]
per_class_v2_test = [95.45, 94.70, 98.23, 97.73, 88.89, 100.0]

x = np.arange(len(CLASS_NAMES))
w = 0.35

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - w/2, per_class_v2_val,  w, label="Validation", color="#2196F3", alpha=0.85)
ax.bar(x + w/2, per_class_v2_test, w, label="Test",       color="#FF9800", alpha=0.85)
ax.axhline(96.10, color="#2196F3", linestyle="--", linewidth=0.8, alpha=0.5)
ax.axhline(95.83, color="#FF9800", linestyle="--", linewidth=0.8, alpha=0.5)
ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
ax.set_ylabel("Accuracy (%)"); ax.set_ylim(80, 102)
ax.set_title("Per-Class Accuracy: Validation vs Test Set")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "per_class_accuracy.png", bbox_inches="tight")
plt.close()
print("Saved per_class_accuracy.png")

print("\nAll figures saved to", OUT.resolve())
