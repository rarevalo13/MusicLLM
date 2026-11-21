"""Evaluation plots for the slides, from eval_metrics.py outputs (no recomputation).

Reads the frozen results in --results (distribution.csv, paired.csv, per_clip.csv,
confusion.csv, cross_genre.csv, ltas.npz) plus the generate_eval manifests in
--manifests (<set>/<genre>/manifest.csv, for generation speed only) and writes PNGs
to --out. Every number plotted comes from those files.

Local:  python eval_plots.py --results eval_results_hawk \
            --manifests eval_results_hawk/manifests --out eval_plots
Hawk:    ./hawk_container.sh python eval_plots.py    # eval_results/ + repo-root manifests
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

GENRES = ["rock", "hiphop", "classical", "house"]
GLABEL = {"rock": "Rock", "hiphop": "Hip hop", "classical": "Classical", "house": "House"}
CONDS = [("real", "Real (held-out)", "#7f7f7f"), ("base", "Base", "#1f77b4"),
         ("lora", "LoRA", "#ff7f0e")]
EMBS = [("clap", "CLAP embedding"), ("ast", "AST embedding")]
# generated sets by step count; eval_gen = small-music 8 steps, eval_gen_base50 =
# small-music-base 50 steps CFG 7 (the "base checkpoint", drawn hollow at x*1.08)
STEP_SETS = [(4, "eval_gen_steps4"), (8, "eval_gen"), (16, "eval_gen_steps16"),
             (32, "eval_gen_steps32"), (50, "eval_gen_steps50")]
BASE50 = "eval_gen_base50"
STEPS_X = np.array([s for s, _ in STEP_SETS], dtype=float)
X50 = 50 * 1.08
STEP_XTICKS = [4, 8, 16, 32, 50]

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="eval_results")
ap.add_argument("--manifests", default=".",
                help="folder holding <set>/<genre>/manifest.csv (repo root on Hawk)")
ap.add_argument("--out", default="eval_plots")
args = ap.parse_args()


def csv_rows(name):
    with open(os.path.join(args.results, name + ".csv"), newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def ci(row, key):
    # asymmetric error-bar lengths (value - lo, hi - value); blanks/missing -> 0
    v, lo, hi = num(row[key]), num(row[key + "_lo"]), num(row[key + "_hi"])
    if np.isnan(v):
        return np.zeros(2)
    return np.array([max(v - lo, 0.0) if not np.isnan(lo) else 0.0,
                     max(hi - v, 0.0) if not np.isnan(hi) else 0.0])


def lookup(rows, **kw):
    for r in rows:
        if all(r[k] == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


DIST = csv_rows("distribution")
PAIRED = csv_rows("paired")
PERCLIP = csv_rows("per_clip")
CONF = csv_rows("confusion")
CROSS = csv_rows("cross_genre")
LTAS = np.load(os.path.join(args.results, "ltas.npz"))

os.makedirs(args.out, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})


def finish(fig, name):
    fig.savefig(os.path.join(args.out, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def kad_row(set_name, genre, emb):
    return lookup(DIST, set=set_name, genre=genre, embedding=emb, metric="kad")


def cond_val(row, cond):
    return num(row[cond])


def step_axes(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(STEP_XTICKS)
    ax.set_xticklabels([str(t) for t in STEP_XTICKS])
    ax.set_xlim(3, 75)


# ---------- 1: KAD at the deployed setting (8 steps) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, (emb, embname) in zip(axes, EMBS):
    offs = [-0.27, 0.0, 0.27]
    tops = {"base": [], "lora": []}  # upper CI per genre, for label placement
    for j, (cond, label, color) in enumerate(CONDS):
        vals, errs = [], []
        for g in GENRES:
            r = kad_row("eval_gen", g, emb)
            vals.append(cond_val(r, cond))
            errs.append(ci(r, cond))
        err = np.array(errs).T
        ax.bar(np.arange(4) + offs[j], vals, width=0.24, color=color,
               label=label, yerr=err, capsize=2, error_kw={"lw": 0.8})
        if cond in tops:
            tops[cond] = np.array(vals) + err[1]
    ymax = max(tops["base"].max(), tops["lora"].max())
    ax.set_ylim(0, ymax * 1.18)  # headroom for the gap labels
    yr = ax.get_ylim()[1]
    for i, g in enumerate(GENRES):
        gap = num(kad_row("eval_gen", g, emb)["gap_closed"])
        y = max(tops["base"][i], tops["lora"][i]) + 0.03 * yr
        ax.text(i + offs[2], y, f"{gap * 100:+.0f}%", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([GLABEL[g] for g in GENRES])
    ax.set_title(embname)
    ax.set_ylabel("KAD ×100 (lower = closer to real)")
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("KAD vs held-out real music — small-music, 8 steps", fontsize=11)
fig.text(0.5, 0.02, "% above each LoRA bar = share of the base-to-real gap closed "
         "by the LoRA (negative = further from real)", ha="center", fontsize=8,
         style="italic")
fig.subplots_adjust(top=0.9, bottom=0.15)
finish(fig, "1_kad_8steps.png")


# ---------- 2: KAD vs steps ----------
def kad_series(genre, emb, cond):
    ys, los, his = [], [], []
    for _, s in STEP_SETS:
        r = kad_row(s, genre, emb)
        ys.append(cond_val(r, cond))
        e = ci(r, cond)
        los.append(ys[-1] - e[0])
        his.append(ys[-1] + e[1])
    return np.array(ys), np.array(los), np.array(his)


fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for i, (emb, embname) in enumerate(EMBS):
    for j, g in enumerate(GENRES):
        ax = axes[i, j]
        for cond, label, color in CONDS[1:]:
            ys, los, his = kad_series(g, emb, cond)
            ax.plot(STEPS_X, ys, "-o", ms=3.5, color=color, label=label)
            ax.fill_between(STEPS_X, los, his, color=color, alpha=0.18, lw=0)
            ax.plot([X50], [cond_val(kad_row(BASE50, g, emb), cond)], "o", ms=5,
                    mfc="none", mec=color, mew=1.4)
        ax.axhline(cond_val(kad_row("eval_gen", g, emb), "real"), color="#7f7f7f",
                   ls="--", lw=1, label="Real (held-out)")
        step_axes(ax)
        if i == 1:
            ax.set_xlabel("steps (log2)")
        if j == 0:
            ax.set_ylabel("KAD ×100 (lower = closer to real)")
        ax.set_title(f"{GLABEL[g]} — {embname}")
legend_handles = [Line2D([0], [0], color="#1f77b4", marker="o", ms=3.5, label="Base"),
                  Line2D([0], [0], color="#ff7f0e", marker="o", ms=3.5, label="LoRA"),
                  Line2D([0], [0], color="#7f7f7f", ls="--", label="Real (held-out)"),
                  Line2D([0], [0], marker="o", mfc="none", mec="#555555",
                         label="base checkpoint, 50 steps, CFG 7")]
fig.legend(handles=legend_handles, loc="upper center", ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(top=0.93)
finish(fig, "2_kad_vs_steps.png")

# ---------- 3: clipping vs steps ----------
clip_frac = {}  # (set, genre, cond) -> [n, n_clipped]
for r in PERCLIP:
    v = num(r["clip_frac"])
    if np.isnan(v):
        continue
    a = clip_frac.setdefault((r["set"], r["genre"], r["condition"]), [0, 0])
    a[0] += 1
    a[1] += v > 0.01

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for j, g in enumerate(GENRES):
    ax = axes[j]
    for cond, label, color in CONDS[1:]:
        ys = [100 * clip_frac[(s, g, cond)][1] / clip_frac[(s, g, cond)][0]
              for _, s in STEP_SETS]
        ax.plot(STEPS_X, ys, "-o", ms=3.5, color=color, label=label)
        n, nc = clip_frac[(BASE50, g, cond)]
        ax.plot([X50], [100 * nc / n], "o", ms=5, mfc="none", mec=color, mew=1.4)
    n, nc = clip_frac[("heldout_clips", g, "real")]
    ax.axhline(100 * nc / n, color="#7f7f7f", ls="--", lw=1)
    step_axes(ax)
    ax.set_title(GLABEL[g])
    if j == 0:
        ax.set_ylabel("% of clips with >1% of samples clipped")
legend_handles = [Line2D([0], [0], color="#1f77b4", marker="o", ms=3.5, label="Base"),
                  Line2D([0], [0], color="#ff7f0e", marker="o", ms=3.5, label="LoRA"),
                  Line2D([0], [0], color="#7f7f7f", ls="--", label="Real (held-out)"),
                  Line2D([0], [0], marker="o", mfc="none", mec="#555555",
                         label="base checkpoint, 50 steps, CFG 7")]
axes[2].legend(handles=legend_handles, loc="upper left", fontsize=8)  # classical: its upper left is empty
fig.suptitle("Clipping vs steps (>1% of samples clipped)", fontsize=10)
fig.subplots_adjust(top=0.85)
finish(fig, "3_clipping_vs_steps.png")

# ---------- 4: generation speed vs steps ----------
speed = {s: {"base": [], "lora": []} for _, s in STEP_SETS}
speed[BASE50] = {"base": [], "lora": []}
for set_name in [s for _, s in STEP_SETS] + [BASE50]:
    for g in GENRES:
        path = os.path.join(args.manifests, set_name, g, "manifest.csv")
        if not os.path.exists(path):
            print(f"warning: no manifest {path}")
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                v = num(r["gen_seconds"])
                if not np.isnan(v) and r["condition"] in speed[set_name]:
                    speed[set_name][r["condition"]].append(v)

fig, ax = plt.subplots(figsize=(7, 4.2))
for cond, label, color in CONDS[1:]:
    ax.plot(STEPS_X, [np.median(speed[s][cond]) for _, s in STEP_SETS],
            "-o", ms=4, color=color, label=label)
    ax.plot([X50], [np.median(speed[BASE50][cond])], "o", ms=6, mfc="none",
            mec=color, mew=1.6)
step_axes(ax)
ax.set_xlabel("steps (log2)")
ax.set_ylabel("median seconds per 30 s clip")
ax.set_title("Generation time per 30 s clip (Hawk A100)")
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([0], [0], marker="o", mfc="none", mec="#555555",
                      label="base checkpoint, 50 steps, CFG 7"))
labels.append("base checkpoint, 50 steps, CFG 7")
ax.legend(handles, labels, fontsize=8)
finish(fig, "4_speed_vs_steps.png")

# ---------- 5: per-clip metrics at 8 steps ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
panels = [("ast_p_target", "AST P(target genre)",
           "AST probability of the clip's genre"),
          ("zs_p_target", "CLAP zero-shot P(target genre)",
           "CLAP zero-shot probability of the clip's genre"),
          ("clap_score", "CLAP score (caption match)",
           "cosine similarity, audio vs caption")]
for ax, (metric, title, ylabel) in zip(axes, panels):
    offs = [-0.27, 0.0, 0.27]
    for j, (cond, label, color) in enumerate(CONDS):
        vals, errs = [], []
        for g in GENRES:
            r = lookup(PAIRED, set="eval_gen", genre=g, metric=metric)
            vals.append(num(r[cond]))
            errs.append(ci(r, cond))
        err = np.array(errs).T
        ax.bar(np.arange(4) + offs[j], vals, width=0.24, color=color,
               label=label, yerr=err, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(4))
    ax.set_xticklabels([GLABEL[g] for g in GENRES])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, None)
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Per-clip metrics — small-music, 8 steps (gray = real music)",
             fontsize=10)
fig.subplots_adjust(top=0.86)
finish(fig, "5_per_clip_metrics.png")

# ---------- 6: long-term average spectrum ----------
freqs = LTAS["freqs"]
band = (freqs >= 30) & (freqs <= 22050)
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for ax, g in zip(axes.flat, GENRES):
    for cond, label, color in CONDS:
        set_name = "heldout_clips" if cond == "real" else "eval_gen"
        ax.semilogx(freqs[band], LTAS[f"{set_name}__{g}__{cond}"][band],
                    color=color, lw=1.1, label=label)
    ax.axvspan(16000, 22050, color="0.85", zorder=0)
    ax.text(0.97, 0.95, "above 16 kHz\n(MP3 cut-off)", transform=ax.transAxes,
            fontsize=7, color="0.4", ha="right", va="top")
    ax.set_xlim(30, 22050)
    ax.set_title(GLABEL[g])
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("LTAS (dB)")
    ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
finish(fig, "6_spectrum.png")

# ---------- 7: confusion matrices ----------
CONF_USED = {("heldout_clips", "real"), ("eval_gen", "base"), ("eval_gen", "lora")}


def confusion_matrices(judge):
    out = {k: np.zeros((4, 4)) for k in CONF_USED}
    for r in CONF:
        if r["judge"] != judge or (r["set"], r["condition"]) not in CONF_USED:
            continue
        m = out[(r["set"], r["condition"])]
        m[GENRES.index(r["genre"]), GENRES.index(r["predicted"])] += num(r["count"])
    return out


for fname, judge, title in (("7_confusion_ast.png", "ast", "AST"),
                            ("7b_confusion_clap.png", "clap_zs", "CLAP zero-shot")):
    mats = confusion_matrices(judge)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    ims = []
    for k, (ax, (cond, label, _)) in enumerate(zip(axes, CONDS)):
        set_name = "heldout_clips" if cond == "real" else "eval_gen"
        m = mats[(set_name, cond)]
        pct = np.divide(m, m.sum(1, keepdims=True), out=np.zeros_like(m),
                        where=m.sum(1, keepdims=True) > 0) * 100
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ims.append(im)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if pct[i, j] > 55 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels([GLABEL[g] for g in GENRES], fontsize=7)
        ax.set_yticks(range(4))
        ax.set_yticklabels([GLABEL[g] for g in GENRES], fontsize=7)
        ax.set_title(label)
        ax.set_xlabel("predicted genre", fontsize=8)
        if k == 0:
            ax.set_ylabel("clip genre", fontsize=8)
    fig.colorbar(ims[-1], ax=axes, fraction=0.03, pad=0.02, label="% of clips")
    fig.suptitle(f"Genre confusion — {title}", fontsize=10)
    finish(fig, fname)

# ---------- 8: cross-genre KAD ----------
fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), layout="constrained")
for i, (emb, embname) in enumerate(EMBS):
    row_max = 0.0
    cells = {}
    for j, (cond, _, _) in enumerate(CONDS):
        set_name = "heldout_clips" if cond == "real" else "eval_gen"
        m = np.zeros((4, 4))
        for r in CROSS:
            if (r["set"], r["condition"], r["embedding"]) != (set_name, cond, emb):
                continue
            m[GENRES.index(r["eval_genre"]), GENRES.index(r["ref_genre"])] = num(r["kad"])
        cells[j] = m
        row_max = max(row_max, m.max())
    norm = Normalize(vmin=0, vmax=row_max)
    for j, (cond, label, _) in enumerate(CONDS):
        ax = axes[i, j]
        m = cells[j]
        im = ax.imshow(m, cmap="magma", norm=norm)
        for a in range(4):
            for b in range(4):
                # magma: low KAD = dark cell -> white text, high = light -> black
                ax.text(b, a, f"{m[a, b]:.1f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if m[a, b] < row_max * 0.5 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels([GLABEL[g] for g in GENRES], fontsize=7)
        ax.set_yticks(range(4))
        ax.set_yticklabels([GLABEL[g] for g in GENRES], fontsize=7)
        if i == 0:
            ax.set_title(label)
        if j == 0:
            ax.set_ylabel(f"{embname} — clip genre")
        if i == 1:
            ax.set_xlabel("reference genre", fontsize=8)
    fig.colorbar(im, ax=axes[i, :], fraction=0.03, pad=0.02, label="KAD ×100")
fig.suptitle("KAD of each genre's clips vs each genre's held-out reference — small-music, 8 steps",
             fontsize=10)
finish(fig, "8_cross_genre_kad.png")

print("wrote", ", ".join(sorted(os.listdir(args.out))))
