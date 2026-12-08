"""Draw the README figures from the numbers in the training reports.

The values below are copied from reports/report.md of each run (2015 test year
for profit and AUC, 2014 validation year for the return-calibration bins), so
the figures can be redrawn without the 1.6 GB data file:

    python docs/figures/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE, ORANGE = "#257de0", "#f47230"   # validated pair (CVD dE 26.6)
GRAY, LIGHT = "#9c9c9c", "#d9d9d9"
TEXT, TEXT2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": LIGHT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "figure.dpi": 150,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. net profit by model -------------------------------------------------------
rows = [  # label, net profit $M, AUC, served?
    ("Approve every loan", 12.8, None, False),
    ("Basic fields (2007 to 2013)", 16.0, 0.665, False),
    ("Basic fields (2013 only)", 16.0, 0.665, False),
    ("Basic + LC grade and rate", 19.4, 0.686, False),
    ("Basic + credit report, monotone (served)", 25.6, 0.685, True),
    ("Basic + credit report", 27.8, 0.686, False),
    ("Basic + credit report + LC grade", 32.2, 0.698, False),
]
fig, ax = plt.subplots(figsize=(8, 3.9))
y = range(len(rows))[::-1]
for yi, (label, v, auc, served) in zip(y, rows):
    ax.barh(yi, v, height=0.62, color=BLUE if served else GRAY, edgecolor="white", linewidth=2)
    note = f"${v:.1f}M" + (f"   AUC {auc:.3f}" if auc else "")
    ax.text(v + 0.4, yi, note, va="center", color=TEXT, fontsize=9)
ax.set_yticks(list(y), [r[0] for r in rows])
ax.axvline(12.8, color=TEXT2, lw=1, ls=":")
ax.set_xlim(0, 40)
ax.set_xlabel("net profit on 2015 loans after 4%/yr cost of funds ($M)")
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
ax.set_title("Better inputs, not a fancier model, drove the gain")
save(fig, "net_profit_by_model.png")

# 2. return calibration bins (2014 validation year, XGBoost) -------------------
basic = {"pred": [.0283, .0537, .0657, .0746, .0838, .0932, .1039, .1161, .1316, .1659],
         "real": [.0612, .0678, .0760, .0776, .0854, .0909, .0948, .1028, .1051, .1233]}
bureau = {"pred": [.0302, .0567, .0680, .0769, .0857, .0951, .1055, .1172, .1321, .1651],
          "real": [.0458, .0655, .0724, .0787, .0851, .0904, .0981, .1033, .1115, .1341]}
fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot([0.02, 0.17], [0.02, 0.17], color=TEXT2, lw=1, ls="--")
ax.text(0.155, 0.162, "perfect", color=TEXT2, fontsize=9, ha="right")
ax.plot(basic["pred"], basic["real"], color=ORANGE, lw=2, marker="s", ms=6,
        markeredgecolor="white", markeredgewidth=1.5)
ax.plot(bureau["pred"], bureau["real"], color=BLUE, lw=2, marker="o", ms=7,
        markeredgecolor="white", markeredgewidth=1.5)
ax.text(0.168, 0.1233, "basic fields\nslope 0.47", color=TEXT, fontsize=9, va="center")
ax.text(0.168, 0.1341 + 0.006, "+ credit report\nslope 0.65", color=TEXT, fontsize=9, va="center")
ax.plot([], [], color=ORANGE, marker="s", label="basic fields")
ax.plot([], [], color=BLUE, marker="o", label="basic + credit report")
ax.legend(frameon=False, loc="upper left")
ax.set_xlim(0.02, 0.2)
ax.set_ylim(0.02, 0.18)
ax.set_xlabel("predicted return E[r] (mean of each tenth of loans)")
ax.set_ylabel("realized return (same loans)")
ax.grid(color="#eeeeee")
ax.set_axisbelow(True)
ax.set_title("Return calibration, 2014 loans")
save(fig, "return_calibration.png")

# 3. gap by LC grade among the 20% of loans the model liked least --------------
grades = ["A", "B", "C", "D", "E"]
gap_basic = [0.0252, 0.0305, 0.0173, -0.0006, -0.0162]
gap_bureau = [0.0157, 0.0200, 0.0065, -0.0057, -0.0138]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
x = range(len(grades))
w = 0.36
ax.bar([i - w / 2 - 0.01 for i in x], gap_basic, w, color=ORANGE, label="basic fields",
       edgecolor="white", linewidth=2)
ax.bar([i + w / 2 + 0.01 for i in x], gap_bureau, w, color=BLUE, label="basic + credit report",
       edgecolor="white", linewidth=2)
ax.axhline(0, color=TEXT2, lw=1)
ax.set_xticks(list(x), [f"LC grade {g}" for g in grades])
ax.set_ylabel("realized minus predicted return")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color="#eeeeee")
ax.set_axisbelow(True)
ax.set_title("Where LC disagreed with the model, LC was usually right")
save(fig, "gap_by_lc_grade.png")

# 4. drivers of the served model ----------------------------------------------
drivers = [  # feature label, mean |contribution|, +1 raises risk as it grows
    ("credit score (FICO)", .1980, -1), ("annual income", .1506, -1),
    ("debt-to-income", .1207, +1), ("loan amount / income", .1143, +1),
    ("accounts opened, 24 months", .1133, +1), ("months since last inquiry", .0848, -1),
    ("loan purpose", .0725, 0), ("accounts opened, 12 months", .0720, +1),
    ("open-to-buy on bank cards", .0653, -1), ("home ownership", .0600, 0),
    ("months since newest bank card", .0588, -1), ("months since newest account", .0564, -1),
]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
y = range(len(drivers))[::-1]
for yi, (label, v, d) in zip(y, drivers):
    ax.barh(yi, v, height=0.62, color=BLUE, edgecolor="white", linewidth=2)
    arrow = {1: "higher = riskier", -1: "higher = safer", 0: "category"}[d]
    ax.text(v + 0.003, yi, arrow, va="center", color=TEXT2, fontsize=8.5)
ax.set_yticks(list(y), [d[0] for d in drivers])
ax.set_xlim(0, 0.25)
ax.set_xlabel("mean |contribution| to log-odds of default (TreeSHAP, 20,000 test loans)")
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
ax.set_title("What drives the served model")
save(fig, "drivers.png")
