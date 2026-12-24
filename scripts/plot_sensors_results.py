"""Redraw Sensors Figs. 4–8 from the exported CSVs. No model fitting."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/ieee_sensors"
OUT.mkdir(exist_ok=True, parents=True)
DATA = ROOT / "results/ieee_sensors"
W, H = 3360, 2010
WIDTH_PT = {4: 251.054764, 5: 251.056503, 6: 251.056503}
# Match the printed sizes of fonts, lines and ticks in Figs. 7 and 8.
S = 600 * 251.043 / (4282 * 72)
BLUE = ("#287BB5", "#174A70", "//////")
GREEN = ("#229572", "#229572", None)
ORANGE = ("#D98932", "#D98932", None)


def rows(number):
    with (DATA / f"Figure_{number:02d}_data.csv").open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

labels4 = {"SVM_RBF":"SVM\n(RBF)", "SVM_Linear":"SVM\n(linear)",
           "Random_Forest":"Random\nforest", "KNN_k=3":"KNN\n(k=3)",
           "KNN_k=5":"KNN\n(k=5)", "MLP":"MLP"}
CLASSIFIERS = [(labels4[r["model"]], float(r["accuracy_pct"]), float(r["macro_f1_pct"])) for r in rows(4)]
CONCENTRATIONS = [50, 100, 250, 500, 1000]
RF_COUNTS = np.array([[int(r[str(c)]) for c in CONCENTRATIONS] for r in rows(5)])
names6 = ["ESN", "LSM_membrane", "LSM_spikes"]
by_fold = {(r["model"],int(r["fold"])):r for r in rows(6)}
def reservoir_array(field):
    return np.array([[float(by_fold[(m, f)][field]) for f in range(3)] for m in names6])

def canvas(n):
    dpi = 72 * W / WIDTH_PT[n]
    return plt.figure(figsize=((W+.00001)/dpi, (H+.00001)/dpi), dpi=dpi)


def finish(fig, n, title):
    path = OUT / f"Figure_{n:02d}"
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": title})
    plt.close(fig)


def bars(n, labels, metrics, values, ylabel, errors=None):
    fig = canvas(n)
    width = WIDTH_PT[n]
    height = width * H / W
    left, right, bottom, top = 35.41, 2.70, (22.16 if n == 4 else 28.0), 16.82
    ax = fig.add_axes([left/width, bottom/height,
                       1-(left+right)/width, 1-(bottom+top)/height])
    ax.set_axisbelow(True)
    ax.set_xlim(-.54, len(labels)-.46)
    ax.set_ylim(0, 111 if n == 4 else 115)
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_minor_locator(FixedLocator(range(10, 101, 20)))
    ax.tick_params(which="major", direction="out", length=5*S, width=S, pad=4*S)
    ax.tick_params(axis="y", which="minor", direction="out", length=2.5*S, width=.6*S)
    ax.grid(axis="y", which="major", color="#DDE2E6", lw=.65*S, alpha=.8)
    ax.set_ylabel(ylabel, labelpad=11*S)
    if n == 6:
        ax.set_xlabel("Held-out sweep fold", labelpad=6*S)
    spacing, bar_width = (.464, .398) if n == 4 else (.286, .247)
    for j, (name, (fill, edge, hatch)) in enumerate(metrics):
        positions = np.arange(len(labels)) + (j-(len(metrics)-1)/2)*spacing
        sd = None if errors is None else errors[j]
        ax.bar(positions, values[j], width=bar_width, color=fill, edgecolor=edge,
               linewidth=.8*S, hatch=hatch, label=name, yerr=sd,
               error_kw=dict(ecolor="black", elinewidth=1.05*S, capsize=3.25*S,
                             capthick=1.05*S, zorder=3))
        for i, (x, mean) in enumerate(zip(positions, values[j])):
            y = mean if sd is None else mean + sd[i]
            ax.annotate(f"{mean:.1f}", (x, y), xytext=(0, 2.7*S),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=11.85*S, fontweight="bold")
    fig.legend(loc="center", bbox_to_anchor=(.5, 1-8.33/height), frameon=False,
               ncol=len(metrics), handlelength=1.65, handleheight=.83,
               handletextpad=.65, columnspacing=1.8, borderaxespad=0,
               prop={"size":12*S, "weight":"bold"})
    finish(fig, n, "Physical-feature classifiers: sweep accuracy and macro-F1"
           if n == 4 else "Reservoir sweep accuracy by fold: mean and population SD across five seeds")


def confusion():
    fig = canvas(5)
    w = WIDTH_PT[5]
    h = w * H / W
    side, bottom = 119, 25
    left = (w-side)/2 + 5.25
    ax = fig.add_axes((left/w, bottom/h, side/w, side/h))
    ticks = np.arange(5)
    mesh = ax.pcolormesh(np.arange(6)-.5, np.arange(6)-.5, RF_COUNTS,
                         cmap="Blues", vmin=0, vmax=3, shading="flat",
                         edgecolors="#DDE2E6", linewidth=.65*S)
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(4.5, -.5)
    ax.set_xticks(ticks, labels=CONCENTRATIONS)
    ax.set_yticks(ticks, labels=CONCENTRATIONS)
    ax.tick_params(which="major", direction="out", length=5*S, width=S, pad=4*S)
    ax.set_xlabel("Predicted glucose concentration (mM)", labelpad=7*S)
    ax.set_ylabel("True glucose\nconcentration (mM)", labelpad=11*S)
    for (i,j), count in np.ndenumerate(RF_COUNTS):
        ax.text(j, i, str(count), ha="center", va="center", fontsize=16*S,
                weight="bold", color="white" if count >= 2 else "black")
    cax = fig.add_axes(((left+side+8)/w, bottom/h, 7.2/w, side/h))
    cb = fig.colorbar(mesh, cax=cax, ticks=[0,1,2,3])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")  # avoid seams between adjoining PDF colour bands
    cb.outline.set_linewidth(.85*S)
    cb.ax.tick_params(direction="out", length=5*S, width=S, pad=4*S)
    cb.set_label("Number of sweeps", labelpad=9*S)
    finish(fig, 5, "Random forest confusion matrix for 15 held-out sweeps")


def draw():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12*S, "font.weight": "bold",
        "axes.labelweight": "bold", "axes.labelsize": 16*S,
        "axes.linewidth": 1.1*S, "axes.edgecolor": "black",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "xtick.labelsize": 14*S, "ytick.labelsize": 14*S,
        "hatch.linewidth": 0.65*S, "pdf.fonttype": 42,
        "savefig.bbox": None, "savefig.facecolor": "white",
    })
    names, acc, f1 = zip(*CLASSIFIERS)
    bars(4, names, [("Accuracy", BLUE), ("Macro-F1", GREEN)], [acc, f1], "Score (%)")
    confusion()
    bars(6, ["Fold 0", "Fold 1", "Fold 2"],
         [("ESN", BLUE), ("LSM (membrane)", ORANGE), ("LSM (spikes)", GREEN)],
         reservoir_array("accuracy_pct"), "Sweep-level accuracy (%)",
         reservoir_array("sd_seeds_pp"))



labels7 = {"matching":"Direct\nmatching", "rf_physical":"RF", "cnn1d":"CNN1D", "esn":"ESN", "lsm":"LSM\n(spikes)"}
pairs = {(r["model"],r["group"]): (round(float(r["accuracy_pct"]),1), round(float(r["sd_partitions_pp"]),1)) for r in rows(7)}
S8 = [(text,pairs[(m,"original")],pairs[(m,"additional")]) for m,text in labels7.items()]
with (ROOT / "results/supplementary/tables/S13_recurrence-ablation.csv").open(encoding="utf-8-sig") as f:
    summary = {r["unit"]:r for r in csv.DictReader(f) if r["fold"] == "All"}
def feedback(unit, mode):
    return tuple(float(summary[unit][mode+"_pct"+s]) for s in ("", "_sd"))
S13 = [("Recurrent feedback\n"+lab,feedback("Sweep",m),feedback("Window",m)) for lab,m in [("disabled","off"),("enabled","on")]]
from matplotlib.ticker import MultipleLocator

def draw7():
    W, H = 4282, 2117
    WIDTH_PT = 251.043
    OUTPUT = OUT
    DPI = W * 72 / WIDTH_PT
    # Scale the usual 600 dpi plot settings to the printed column width.
    S = 600 / DPI
    SERIES = [
        ("Original 3 partitions",    "#287BB5", "#174A70", "//////"),
        ("Additional 15 partitions", "#229572", "#229572", None),
    ]
    
    
    
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12*S, "font.weight": "bold",
        "axes.labelweight": "bold", "axes.labelsize": 16*S,
        "axes.linewidth": 1.1*S, "axes.edgecolor": "black",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "xtick.labelsize": 14*S, "ytick.labelsize": 14*S,
        "hatch.linewidth": 0.65*S, "pdf.fonttype": 42,
        "savefig.bbox": None, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(W/DPI, H/DPI), dpi=DPI)
    left, right, bottom, top = 604, 46, 378, 287
    ax = fig.add_axes((left/W, bottom/H, (W-left-right)/W, (H-bottom-top)/H))
    ax.set_axisbelow(True)
    ax.set_xlim(-.54, len(S8)-.46)
    ax.set_ylim(0, 111)
    ax.set_xticks(range(len(S8)), labels=[row[0] for row in S8])
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.tick_params(which="major", direction="out", length=5*S, width=S, pad=4*S)
    ax.tick_params(axis="y", which="minor", direction="out", length=2.5*S, width=.6*S)
    ax.grid(axis="y", which="major", color="#DDE2E6", lw=.65*S, alpha=.8)
    ax.set_ylabel("Sweep-level accuracy (%)", labelpad=11*S)
    for j, (name, fill, edge, hatch) in enumerate(SERIES):
        positions = [i + (j-.5)*.408 for i in range(len(S8))]
        means, sds = zip(*(row[j+1] for row in S8))
        ax.bar(positions, means, width=.354, color=fill, edgecolor=edge,
               linewidth=.8*S, hatch=hatch, label=name, yerr=sds,
               error_kw=dict(ecolor="black", elinewidth=1.05*S, capsize=3.25*S,
                             capthick=1.05*S, zorder=3))
        for x, mean, sd in zip(positions, means, sds):
            ax.annotate(f"{mean:.1f}", (x, mean + sd), xytext=(0, 2.7*S),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=11.85*S, fontweight="bold")
    fig.legend(loc="center", bbox_to_anchor=(.5, 1-142/H), frameon=False,
               ncol=2, handlelength=1.65, handleheight=.83, handletextpad=.65,
               columnspacing=1.8, borderaxespad=0, prop={"size":12*S, "weight":"bold"})
    fig.savefig(OUTPUT / "Figure_07.pdf", metadata={
        "Title":"Sweep-level classification accuracy across complete-sweep partitions",
        "Subject":"Supplementary Table S8: means and population SD across partition means."})
    plt.close(fig)



def draw8():
    W, H = 4282, 2117
    WIDTH_PT = 251.043
    OUTPUT = OUT
    DPI = W * 72 / WIDTH_PT
    # Scale the usual 600 dpi plot settings to the printed column width.
    S = 600 / DPI
    SERIES = [
        ("Sweep level",    "#287BB5", "#174A70", "//////"),
        ("Window level", "#229572", "#229572", None),
    ]
    
    
    
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12*S, "font.weight": "bold",
        "axes.labelweight": "bold", "axes.labelsize": 16*S,
        "axes.linewidth": 1.1*S, "axes.edgecolor": "black",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "xtick.labelsize": 14*S, "ytick.labelsize": 14*S,
        "hatch.linewidth": 0.65*S, "pdf.fonttype": 42,
        "savefig.bbox": None, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(W/DPI, H/DPI), dpi=DPI)
    left, right, bottom, top = 604, 46, 378, 287
    ax = fig.add_axes((left/W, bottom/H, (W-left-right)/W, (H-bottom-top)/H))
    ax.set_axisbelow(True)
    ax.set_xlim(-.54, len(S13)-.46)
    ax.set_ylim(0, 111)
    ax.set_xticks(range(len(S13)), labels=[row[0] for row in S13])
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.tick_params(which="major", direction="out", length=5*S, width=S, pad=4*S)
    ax.tick_params(axis="y", which="minor", direction="out", length=2.5*S, width=.6*S)
    ax.grid(axis="y", which="major", color="#DDE2E6", lw=.65*S, alpha=.8)
    ax.set_ylabel("Accuracy (%)", labelpad=11*S)
    for j, (name, fill, edge, hatch) in enumerate(SERIES):
        positions = [i + (j-.5)*.408 for i in range(len(S13))]
        means, sds = zip(*(row[j+1] for row in S13))
        ax.bar(positions, means, width=.354, color=fill, edgecolor=edge,
               linewidth=.8*S, hatch=hatch, label=name, yerr=sds,
               error_kw=dict(ecolor="black", elinewidth=1.05*S, capsize=3.25*S,
                             capthick=1.05*S, zorder=3))
        for x, mean, sd in zip(positions, means, sds):
            ax.annotate(f"{mean:.2f}", (x, mean + sd), xytext=(0, 2.7*S),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=11.85*S, fontweight="bold")
    fig.legend(loc="center", bbox_to_anchor=(.5, 1-142/H), frameon=False,
               ncol=2, handlelength=1.65, handleheight=.83, handletextpad=.65,
               columnspacing=1.8, borderaxespad=0, prop={"size":12*S, "weight":"bold"})
    fig.savefig(OUTPUT / "Figure_08.pdf", metadata={
        "Title":"Effect of recurrent spike feedback on LSM classification accuracy",
        "Subject":"Supplementary Table S13: means and population SD across three fold means after averaging five seeds per fold."})
    plt.close(fig)



if __name__ == "__main__":
    draw()
    draw7()
    draw8()
