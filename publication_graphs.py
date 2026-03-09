
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
from scipy import stats
import os

os.makedirs("results/figures", exist_ok=True)

# --------------------------------------------------
# Global publication style
# --------------------------------------------------
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    12,
    "axes.linewidth":    1.0,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "legend.fontsize":   10,
    "legend.frameon":    True,
    "legend.edgecolor":  "0.5",
    "figure.dpi":        300,
    "savefig.dpi":       600,
    "savefig.bbox":      "tight",
    "savefig.format":    "tiff",
    "lines.linewidth":   1.5,
    "lines.markersize":  6,
    "axes.grid":         True,
    "grid.linestyle":    "--",
    "grid.linewidth":    0.5,
    "grid.alpha":        0.4,
})

# Colour palette (colourblind-friendly)
PALETTE = {
    "AlTiN": "#1f77b4",   # steel blue
    "CrN":   "#d62728",   # brick red
    "TiC":   "#2ca02c",   # forest green
}

HATCH = {"AlTiN": "//", "CrN": "xx", "TiC": ".."}

# ==============================================================================
# DATA
# ==============================================================================

data = {
    "Coating": [
        "AlTiN","AlTiN","CrN","AlTiN","AlTiN","TiC","CrN","TiC","CrN","TiC",
        "AlTiN","CrN","TiC","AlTiN","CrN","AlTiN","CrN","TiC","AlTiN","CrN",
        "AlTiN","CrN","AlTiN","CrN","TiC","AlTiN","CrN","TiC"
    ],
    "Temperature": [
        45,45,40,40,45,45,45,50,40,50,
        45,50,45,45,50,40,50,40,45,45,
        45,50,40,50,40,45,45,40
    ],
    "Load": [
        10,10,5,15,10,10,10,5,15,15,
        15,15,5,10,5,10,10,5,10,10,
        10,5,10,10,5,10,10,5
    ],
    "Thickness": [
        3,3,4,2,4,3,3,4,4,4,
        3,2,3,2,2,3,3,2,3,3,
        2,2,3,3,2,3,3,2
    ],
    "WearRate": [
        0.0119,0.0125,0.0489,0.0135,0.0132,0.0289,0.0204,0.0674,0.0179,
        0.0252,0.0131,0.0193,0.0537,0.0147,0.0578,0.0162,0.0258,0.062,
        0.0119,0.0212,0.0289,0.0524,0.0127,0.0258,0.0663,0.0137,0.0424,0.0404
    ]
}

df = pd.DataFrame(data)
df["SN_Ratio"] = -10 * np.log10(df["WearRate"] ** 2)

coatings   = ["AlTiN", "CrN", "TiC"]
temps      = sorted(df["Temperature"].unique())
loads      = sorted(df["Load"].unique())
thicknesses = sorted(df["Thickness"].unique())

# ==============================================================================
# FIGURE 1 – Mean Wear Rate by Coating (bar chart + error bars + scatter overlay)
# ==============================================================================
print("Generating Figure 1 …")

fig, ax = plt.subplots(figsize=(6.5, 4.5))

x   = np.arange(len(coatings))
w   = 0.55

for i, coat in enumerate(coatings):
    subset = df[df["Coating"] == coat]["WearRate"]
    mu, se = subset.mean(), subset.std(ddof=1) / np.sqrt(len(subset))
    bar = ax.bar(x[i], mu, w,
                 color=PALETTE[coat], edgecolor="black", linewidth=0.8,
                 hatch=HATCH[coat], label=coat, zorder=3)
    ax.errorbar(x[i], mu, yerr=1.96 * se,
                fmt="none", color="black", capsize=5, linewidth=1.2, zorder=4)
    # raw data jitter
    jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(subset))
    ax.scatter(x[i] + jitter, subset.values,
               color="white", edgecolors=PALETTE[coat],
               s=30, zorder=5, linewidths=0.8)
    ax.text(x[i], mu + 1.96 * se + 0.001,
            f"{mu:.4f}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(coatings, fontsize=11)
ax.set_ylabel(r"Wear Rate (mm$^3\cdot$N$^{-1}\cdot$m$^{-1}$)")
ax.set_xlabel("PVD Coating Type")
ax.set_title("Fig. 1  –  Mean Wear Rate Comparison of PVD Coatings\n"
             "(error bars: 95 % CI; individual data points overlaid)", pad=8)
ax.legend(title="Coating", loc="upper right", framealpha=0.9)
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
plt.tight_layout()
plt.savefig("results/figures/fig1_mean_wear_rate_coating.tiff")
plt.close()
print("  Fig 1 saved.")

# ==============================================================================
# FIGURE 2 – Taguchi Main-Effects Plot (S/N ratio)
# ==============================================================================
print("Generating Figure 2 …")

params = {
    "Temperature (°C)": ("Temperature", temps),
    "Load (N)":         ("Load",        loads),
    "Thickness (µm)":   ("Thickness",   thicknesses),
}

fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=False)
fig.suptitle("Fig. 2  –  Taguchi Main-Effects Plot for S/N Ratio (Smaller-the-Better)", y=1.02)

for ax, (label, (col, levels)) in zip(axes, params.items()):
    means = [df[df[col] == lv]["SN_Ratio"].mean() for lv in levels]
    ax.plot(levels, means, "o-", color="#1f77b4", linewidth=1.8,
            markersize=7, markerfacecolor="white", markeredgewidth=1.5)
    ax.axhline(df["SN_Ratio"].mean(), color="gray", linestyle="--",
               linewidth=1.0, label="Grand mean")
    for lv, m in zip(levels, means):
        ax.annotate(f"{m:.2f}", (lv, m), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xlabel(label)
    ax.set_ylabel("Mean S/N Ratio (dB)" if ax == axes[0] else "")
    ax.set_xticks(levels)
    ax.legend(fontsize=8)

fig.tight_layout()
plt.savefig("results/figures/fig2_taguchi_main_effects.tiff")
plt.close()
print("  Fig 2 saved.")

# ==============================================================================
# FIGURE 3 – Wear Rate vs Load for Each Coating (line + scatter)
# ==============================================================================
print("Generating Figure 3 …")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
markers = {"AlTiN": "o", "CrN": "s", "TiC": "^"}

for coat in coatings:
    sub     = df[df["Coating"] == coat].groupby("Load")["WearRate"]
    mu      = sub.mean()
    se      = sub.std(ddof=1) / np.sqrt(sub.count())
    ax.errorbar(mu.index, mu.values, yerr=1.96 * se.values,
                fmt=markers[coat] + "-",
                color=PALETTE[coat], label=coat,
                capsize=4, linewidth=1.5, markersize=7,
                markerfacecolor="white", markeredgewidth=1.5)

ax.set_xlabel("Applied Load (N)")
ax.set_ylabel(r"Mean Wear Rate (mm$^3\cdot$N$^{-1}\cdot$m$^{-1}$)")
ax.set_title("Fig. 3  –  Effect of Applied Load on Wear Rate\nfor Different PVD Coatings", pad=6)
ax.legend(title="Coating")
ax.set_xticks(loads)
plt.tight_layout()
plt.savefig("results/figures/fig3_wear_vs_load.tiff")
plt.close()
print("  Fig 3 saved.")

# ==============================================================================
# FIGURE 4 – Wear Rate vs Temperature (scatter coloured by coating)
# ==============================================================================
print("Generating Figure 4 …")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
fig.suptitle("Fig. 4  –  Wear Rate Distribution across Temperature for Each PVD Coating",
             y=1.02)

for ax, coat in zip(axes, coatings):
    sub = df[df["Coating"] == coat]
    for temp in temps:
        tsub = sub[sub["Temperature"] == temp]["WearRate"]
        jx = np.random.default_rng(temp).uniform(-0.25, 0.25, len(tsub))
        ax.scatter(np.full(len(tsub), temp) + jx, tsub,
                   color=PALETTE[coat], edgecolors="black",
                   s=45, linewidths=0.6, zorder=4)
        # mean marker
        if len(tsub):
            ax.plot(temp, tsub.mean(), "D",
                    color="black", markersize=6, zorder=5)

    # linear trend
    x_vals = sub["Temperature"].values
    y_vals = sub["WearRate"].values
    if len(set(x_vals)) > 1:
        m, b, r, p, _ = stats.linregress(x_vals, y_vals)
        xfit = np.linspace(x_vals.min() - 1, x_vals.max() + 1, 50)
        ax.plot(xfit, m * xfit + b, "k--", linewidth=1.2,
                label=f"r = {r:.2f}, p = {p:.3f}")
        ax.legend(fontsize=8)

    ax.set_title(coat)
    ax.set_xlabel("Temperature (°C)")
    if ax == axes[0]:
        ax.set_ylabel(r"Wear Rate (mm$^3\cdot$N$^{-1}\cdot$m$^{-1}$)")
    ax.set_xticks(temps)

handles = [
    Line2D([0], [0], marker="o", color="w",
           markerfacecolor=PALETTE[c], markersize=7, label=c)
    for c in coatings
]
handles.append(Line2D([0], [0], marker="D", color="k", linewidth=0,
                       markersize=6, label="Group mean"))
fig.legend(handles=handles, loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, -0.06), title="Coating / Legend")
fig.tight_layout()
plt.savefig("results/figures/fig4_wear_vs_temperature.tiff")
plt.close()
print("  Fig 4 saved.")

# ==============================================================================
# FIGURE 5 – Box-and-Whisker Plot (per coating, coloured)
# ==============================================================================
print("Generating Figure 5 …")

fig, ax = plt.subplots(figsize=(6.5, 5))

data_bp = [df[df["Coating"] == c]["WearRate"].values for c in coatings]
bp = ax.boxplot(data_bp, patch_artist=True, widths=0.45,
                medianprops=dict(color="black", linewidth=1.8),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2),
                flierprops=dict(marker="o", markersize=5,
                                markeredgewidth=0.8))

for patch, coat in zip(bp["boxes"], coatings):
    patch.set_facecolor(PALETTE[coat])
    patch.set_hatch(HATCH[coat])
    patch.set_alpha(0.75)

# overlay stripplot
for i, (coat, d) in enumerate(zip(coatings, data_bp), start=1):
    jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(d))
    ax.scatter(i + jitter, d, color=PALETTE[coat],
               edgecolors="black", s=25, zorder=4, linewidths=0.6)

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(coatings, fontsize=11)
ax.set_ylabel(r"Wear Rate (mm$^3\cdot$N$^{-1}\cdot$m$^{-1}$)")
ax.set_xlabel("PVD Coating Type")
ax.set_title("Fig. 5  –  Statistical Distribution of Wear Rate\nby PVD Coating Type", pad=6)

# manual legend
patches = [mpatches.Patch(facecolor=PALETTE[c], hatch=HATCH[c],
                           edgecolor="black", label=c, alpha=0.75)
           for c in coatings]
ax.legend(handles=patches, title="Coating", loc="upper left")
plt.tight_layout()
plt.savefig("results/figures/fig5_boxplot_coating.tiff")
plt.close()
print("  Fig 5 saved.")

# ==============================================================================
# FIGURE 6 – Interaction Plot (Temperature × Load effect on Wear Rate)
#             Averaged across all coatings
# ==============================================================================
print("Generating Figure 6 …")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Fig. 6  –  Interaction Effects on Wear Rate", y=1.02)

ls_styles = ["-", "--", ":"]
markers_int = ["o", "s", "^"]

# Panel A: Temperature lines, x-axis = Load
ax = axes[0]
for j, temp in enumerate(temps):
    sub = df[df["Temperature"] == temp].groupby("Load")["WearRate"].mean()
    ax.plot(sub.index, sub.values, ls_styles[j] + markers_int[j],
            color=plt.cm.tab10(j / 3),
            label=f"{temp}°C", linewidth=1.5, markersize=7,
            markerfacecolor="white", markeredgewidth=1.5)
ax.set_xlabel("Load (N)")
ax.set_ylabel(r"Mean Wear Rate (mm$^3\cdot$N$^{-1}\cdot$m$^{-1}$)")
ax.set_title("(a) Temperature × Load Interaction")
ax.legend(title="Temperature", fontsize=9)
ax.set_xticks(loads)

# Panel B: Thickness lines, x-axis = Load
ax = axes[1]
for j, th in enumerate(thicknesses):
    sub = df[df["Thickness"] == th].groupby("Load")["WearRate"].mean()
    ax.plot(sub.index, sub.values, ls_styles[j] + markers_int[j],
            color=plt.cm.tab10(j / 3 + 0.3),
            label=f"{th} µm", linewidth=1.5, markersize=7,
            markerfacecolor="white", markeredgewidth=1.5)
ax.set_xlabel("Load (N)")
ax.set_title("(b) Thickness × Load Interaction")
ax.legend(title="Thickness", fontsize=9)
ax.set_xticks(loads)

fig.tight_layout()
plt.savefig("results/figures/fig6_interaction_plots.tiff")
plt.close()
print("  Fig 6 saved.")

# ==============================================================================
# FIGURE 7 – Pearson Correlation Heatmap (numeric variables + SN_Ratio)
# ==============================================================================
print("Generating Figure 7 …")

num_cols   = ["Temperature", "Load", "Thickness", "WearRate", "SN_Ratio"]
corr_mat   = df[num_cols].corr()
labels     = ["Temp.\n(°C)", "Load\n(N)", "Thick.\n(µm)",
              "Wear\nRate", "S/N\nRatio"]

fig, ax = plt.subplots(figsize=(6, 5))
cax = ax.imshow(corr_mat.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
fig.colorbar(cax, ax=ax, label="Pearson r", shrink=0.82)

n = len(labels)
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(labels, ha="center")
ax.set_yticklabels(labels)

# Annotate cells
for i in range(n):
    for j in range(n):
        val = corr_mat.values[i, j]
        colour = "black" if abs(val) < 0.7 else "white"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=9.5, color=colour, fontweight="bold")

ax.set_title("Fig. 7  –  Pearson Correlation Heatmap of\nExperimental Variables", pad=8)
plt.tight_layout()
plt.savefig("results/figures/fig7_correlation_heatmap.tiff")
plt.close()
print("  Fig 7 saved.")

# ==============================================================================
# FIGURE 8 – S/N Ratio per Coating × Thickness (grouped bar, 3×3)
# ==============================================================================
print("Generating Figure 8 …")

fig, ax = plt.subplots(figsize=(8, 5))
n_thick = len(thicknesses)
bar_w   = 0.22
x_base  = np.arange(n_thick)

for ci, coat in enumerate(coatings):
    sn_means = []
    sn_sems  = []
    for th in thicknesses:
        sub = df[(df["Coating"] == coat) & (df["Thickness"] == th)]["SN_Ratio"]
        if len(sub):
            sn_means.append(sub.mean())
            sn_sems.append(sub.std(ddof=1) / np.sqrt(len(sub)) if len(sub) > 1 else 0)
        else:
            sn_means.append(np.nan)
            sn_sems.append(0)

    offset = (ci - 1) * bar_w
    bars = ax.bar(x_base + offset, sn_means, bar_w,
                  label=coat, color=PALETTE[coat],
                  edgecolor="black", linewidth=0.7,
                  hatch=HATCH[coat], alpha=0.82, zorder=3)
    ax.errorbar(x_base + offset, sn_means, yerr=[1.96 * s for s in sn_sems],
                fmt="none", color="black", capsize=3.5, linewidth=1.0, zorder=4)

ax.set_xticks(x_base)
ax.set_xticklabels([f"{th} µm" for th in thicknesses], fontsize=11)
ax.set_xlabel("Coating Thickness (µm)")
ax.set_ylabel("Mean S/N Ratio (dB)")
ax.set_title("Fig. 8  –  Mean S/N Ratio by Coating Type and Thickness\n"
             "(error bars: 95 % CI)", pad=6)
ax.legend(title="Coating", loc="lower right")
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
plt.tight_layout()
plt.savefig("results/figures/fig8_sn_coating_thickness.tiff")
plt.close()
print("  Fig 8 saved.")

# ==============================================================================
# SUMMARY
# ==============================================================================
print("\n" + "=" * 60)
print(" All 8 publication-quality figures saved to:")
print(" results/figures/")
print("  fig1_mean_wear_rate_coating.tiff")
print("  fig2_taguchi_main_effects.tiff")
print("  fig3_wear_vs_load.tiff")
print("  fig4_wear_vs_temperature.tiff")
print("  fig5_boxplot_coating.tiff")
print("  fig6_interaction_plots.tiff")
print("  fig7_correlation_heatmap.tiff")
print("  fig8_sn_coating_thickness.tiff")
print("=" * 60)
print("Resolution : 600 DPI (TIFF) – meets most SCI journal requirements")
print("Style      : Times New Roman serif, in-tick axes, colourblind-safe palette")
