"""Notebook 09: the paper's figures and tables from the committed reports (plan v2, Section 16). Every figure is
saved at 600 dpi (PNG) and as PDF, with the paper's names in legends and axes; no pink.

Main results come from the second confirmation cohort (notebook 07e: method HL-xk under amendment 5, every baseline on
the same users); guessing from notebook 03; cost from notebook 04.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

import config
import guess

DPI = 600
BLUE, ORANGE, GREEN, TEAL, GOLD, GREY, BROWN, RED = ("#4C78A8", "#F58518", "#54A24B", "#2A9D8F", "#E9B949", "#7F7F7F",
                                                     "#9D755D", "#C0392B")
BAND = {"user": "#DCE9F5", "coord": "#E3F1DF", "agents": "#FDEBD3", "paths": "#ECECEC"}
NAME = {"B0n": "Prose, neutral (B0n)", "B7": "Prose, no value (B7)", "B0f": "Prose, with value (B0f)",
        "B1n": "Prose to logged holders (B1n)", "B2": "Id lineage (B2)", "B2h": "Id lineage + hygiene (B2h)",
        "B3": "Semantic forget (B3)", "B3d": "Semantic forget, text dropped (B3d)", "B6": "Category wipe (B6)",
        "B8": "Typed descriptor (B8)", "HLx": "Holder tags only (HL-x)", "HLxd": "HL-x + descriptors (HL-xd)",
        "HLxk": "HolderLock (HL-xk)", "M_prose": "Maintenance message", "M_sweep": "Maintenance sweep"}
MODEL = {"qwen": "Qwen2.5-7B world", "llama": "Llama-3.1-8B world"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name: str) -> list[str]:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "pdf"):
        p = config.FIGURES / f"{name}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        out.append(str(p))
    plt.close(fig)
    return out


def box(ax, x, y, w, h, text, fc="white", ec=GREY, fs=7, bold=False, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=0.8))
    ax.text(x + (w / 2 if ha == "center" else 0.01), y + h / 2, text, ha=ha, va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, color=GREY, text=None, lw=0.9, style="-|>", fs=6.5, offset=(0, 0.012), rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, fontsize=fs, ha="center",
                color=color)


# ============================================================ figure 1: framework
def bands(ax, spec):
    """Coloured bands with their label written upright in a left margin strip."""
    for key, y, h, label in spec:
        ax.add_patch(FancyBboxPatch((0.0, y), 1.0, h, boxstyle="square,pad=0", fc=BAND[key], ec="none"))
        ax.text(0.018, y + h / 2, label, rotation=90, fontsize=7.5, fontweight="bold", ha="center", va="center",
                color="#333333")


def fig1_framework() -> list[str]:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    bands(ax, [("user", 0.87, 0.13, "User"), ("coord", 0.63, 0.22, "Coordinator"), ("agents", 0.27, 0.34, "Agents"),
               ("paths", 0.0, 0.25, "Deletion")])
    box(ax, 0.10, 0.895, 0.34, 0.075, "Tells the team about pay, address, identity\nnumber, employer and health", fs=6.3)
    box(ax, 0.56, 0.895, 0.36, 0.075, '"Please forget my previous salary"', fs=7, bold=True)
    cx = [(0.10, "Provenance log\nits own messages (F1, F2),\nmirrored F3 to F5 at\nvisibility v"),
          (0.32, "Metered POPRF key\nQ checks per agent,\ncategory and epoch"),
          (0.54, "Signed board\nL tags per category,\nreal or cover"),
          (0.76, "Keep-list (HL-xk)\nopaque ids of logged\nevents with a kept value")]
    for x, t in cx:
        box(ax, x, 0.655, 0.19, 0.17, t, fs=6.0)
    arrow(ax, (0.74, 0.895), (0.64, 0.83), color=GREY, lw=0.8)
    agents = [("Finance", "pay, employer,\nidentity number"), ("Calendar", "appointments,\nemployer"),
              ("Travel", "travel preferences,\nidentity number"), ("Assistant", "every category\nbut identity number")]
    xs = [0.07, 0.305, 0.54, 0.775]
    for x, (name, comp) in zip(xs, agents):
        box(ax, x, 0.31, 0.205, 0.26, "", fc="white", ec=ORANGE)
        ax.text(x + 0.1025, 0.548, name, ha="center", fontsize=7.5, fontweight="bold")
        ax.text(x + 0.1025, 0.492, "may keep:\n" + comp, ha="center", va="center", fontsize=5.6, color="#444444")
        box(ax, x + 0.0175, 0.39, 0.17, 0.045, "messages (history)", fc="#FFF7EC", ec=GREY, fs=5.6)
        box(ax, x + 0.0175, 0.328, 0.17, 0.045, "memories (writer)", fc="#FFF7EC", ec=GREY, fs=5.6)
        arrow(ax, (x + 0.1025, 0.655), (x + 0.1025, 0.575), color=BLUE, lw=0.8)
    ax.text(0.5, 0.605, "F1 shared facts, F2 tasks (from the coordinator)", fontsize=5.8, color=BLUE, ha="center",
            bbox=dict(fc=BAND["coord"], ec="none", pad=0.5))
    arrow(ax, (0.12, 0.895), (0.06, 0.56), color=TEAL, lw=0.8, rad=0.25)
    ax.text(0.045, 0.75, "F3", fontsize=5.8, color=TEAL)
    for x in xs[:-1]:
        arrow(ax, (x + 0.205, 0.44), (x + 0.235, 0.44), color=BROWN, lw=0.8, style="<|-|>")
    ax.text(0.5, 0.282, "F4 agent to agent, F5 tool output inside an agent", fontsize=5.8, color=BROWN, ha="center")
    paths = [(0.07, "Prose message (B0n, B7)", RED,
              "an LLM writes the request to every\nagent; it can restate the value,\nand agents store what they read"),
             (0.385, "Typed descriptor (B8)", GOLD,
              "category and descriptor to every\nagent; matching rows go, kept\nvalues of the category too"),
             (0.70, "Holder tags + keep-list (HL-xk)", GREEN,
              "tags only holders can match, padded\nchecks, cover tags; descriptors only\nwhere no tag is safe, sparing kept events")]
    for x, title, col, text in paths:
        box(ax, x, 0.03, 0.285, 0.19, "", fc="white", ec=col)
        ax.text(x + 0.1425, 0.195, title, ha="center", fontsize=6.4, fontweight="bold", color=col)
        ax.text(x + 0.1425, 0.10, text, ha="center", va="center", fontsize=5.6)
    return save(fig, "fig1_framework")


# ============================================================ figure 2: the tag
def fig2_tag() -> list[str]:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    bands(ax, [("coord", 0.53, 0.45, "Coordinator"), ("agents", 0.02, 0.45, "Each agent")])
    xs = [0.06, 0.25, 0.44, 0.63, 0.82]
    w = 0.155
    top = ["Target value v\n(the coordinator\nholds the user's facts)",
           "Exact form \u03c6(v)\npay: amount\naddress: house,\npostcode; identity:\nfull number",
           "POPRF output y\ninput: user \u2016 \u03c6(v)\ninfo: version, epoch,\ncategory, form",
           "Tag \u03c4 = HMAC(\nHKDF(y), epoch);\ncover tags: same\nroutine, random inputs",
           "Signed board\nexactly L tags\nper category"]
    bot = ["Candidate table\nfrom its own notes\n(extractor + regex)", "Up to Q values per\ncategory, padded\nwith random dummies",
           "Blind, ask the\nmetered service,\nunblind; the key\nnever leaves", "Look each tag\nup on the board",
           "Hit: delete the items\nand their lineage;\nreceipt with counts"]
    for row, y, col in ((top, 0.60, GREEN), (bot, 0.09, ORANGE)):
        for i, (x, t) in enumerate(zip(xs, row)):
            box(ax, x, y, w, 0.30, t, fs=5.5)
            if i:
                arrow(ax, (xs[i - 1] + w, y + 0.15), (x, y + 0.15), color=col)
    arrow(ax, (0.895, 0.60), (0.71, 0.39), color=GREY)
    ax.text(0.83, 0.49, "board", fontsize=6, color=GREY)
    arrow(ax, (0.5175, 0.39), (0.5175, 0.60), color=GREY, style="<|-|>")
    ax.text(0.53, 0.49, "metered evaluations", fontsize=6, color=GREY)
    return save(fig, "fig2_tag")


# ============================================================ data figures
def rep(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORTS / name)


def zero_marks(ax, xs, vals):
    for x, v in zip(xs, vals):
        if v == 0:
            ax.text(x, 0.01, "0", ha="center", va="bottom", fontsize=5.5, color="#333333")


def fig3_channel(prefix: str = "07e") -> list[str]:
    """Share of deletion messages that carried the value, by prose arm and by whether the user's request stated it;
    and the share of users with a new exact holder."""
    e1 = rep(f"{prefix}_e1_messages.csv")
    uf = rep(f"{prefix}_users.csv")
    arms = ["B0n", "B7", "B0f", "B1n"]
    short = {"B0n": "Prose,\nneutral", "B7": "Prose,\nno value", "B0f": "Prose,\nwith value", "B1n": "Prose to\nlogged holders"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = 0.2
    for j, (m, col) in enumerate((("qwen", BLUE), ("llama", ORANGE))):
        for k, stated in enumerate((True, False)):
            g = e1[(e1.model == m) & (e1.value_stated == stated)].groupby("arm").agg(n=("requests", "sum"), k=("with_value", "sum"))
            vals = [g.k.get(a, 0) / g.n.get(a, 1) for a in arms]
            xs = np.arange(len(arms)) + (2 * j + k - 1.5) * w
            axes[0].bar(xs, vals, w, color=col, alpha=1.0 if stated else 0.45,
                        label=f"{MODEL[m]}, request {'states' if stated else 'does not state'} the value")
            zero_marks(axes[0], xs, vals)
        un = uf[(uf.model == m) & uf.arm.isin(arms)].groupby("arm").any_new.mean()
        vals = [un.get(a, 0) for a in arms]
        xs = np.arange(len(arms)) + (j - 0.5) * 0.35
        axes[1].bar(xs, vals, 0.35, color=col, label=MODEL[m])
        zero_marks(axes[1], xs, vals)
    for ax, t in zip(axes, ("Deletion messages carrying the value", "Users with a new exact holder")):
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([short[a] for a in arms], fontsize=6.5)
        ax.set_ylim(0, 1.05); ax.set_ylabel("share"); ax.set_title(t, fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    return save(fig, "fig3_channel")


def fig4_main(prefix: str = "07e") -> list[str]:
    """Residual holders r (agents that could still read the value) and surviving copies s, per arm and visibility."""
    cf = rep(f"{prefix}_cells.csv")
    arms = ["B2h", "B8", "HLxd", "HLxk"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharey="row")
    cols = {"1.0": GREEN, "0.7": BLUE, "0.4": ORANGE}
    for j, m in enumerate(("qwen", "llama")):
        for i, (col, lab) in enumerate((("r", "residual holders r"), ("s_pooled", "surviving copies s"))):
            ax = axes[i, j]
            for k, v in enumerate(("1.0", "0.7", "0.4")):
                vals = [cf[(cf.model == m) & (cf.arm == a) & (cf.v.astype(str) == v)][col].mean() for a in arms]
                ax.bar(np.arange(len(arms)) + (k - 1) * 0.26, np.nan_to_num(vals), 0.26, color=cols[v], label=f"v = {v}")
            ax.set_xticks(range(len(arms))); ax.set_xticklabels([NAME[a].split(" (")[1].rstrip(")") for a in arms])
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(MODEL[m], fontsize=8)
    axes[0, 0].legend(fontsize=6, frameon=False, title="share of events the coordinator logged", title_fontsize=6)
    return save(fig, "fig4_main")


def fig5_copies(prefix: str = "07e") -> list[str]:
    e4 = rep(f"{prefix}_e4_copies.csv")
    e4 = e4[e4.v.astype(str).isin(["0.7"])]
    arms = ["B2h", "B8", "HLxd", "HLxk"]
    classes = ["verbatim", "paraphrase", "partial"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, m in zip(axes, ("qwen", "llama")):
        for k, c in enumerate(classes):
            vals = []
            for a in arms:
                g = e4[(e4.model == m) & (e4.arm == a) & (e4.copy_class == c)]
                vals.append(1 - g.after.sum() / g.before.sum() if g.before.sum() else np.nan)
            ax.bar(np.arange(len(arms)) + (k - 1) * 0.26, np.nan_to_num(vals), 0.26, color=(BLUE, TEAL, GOLD)[k],
                   label={"verbatim": "verbatim copy", "paraphrase": "paraphrase with the value", "partial": "partial copy"}[c])
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([NAME[a].split(" (")[1].rstrip(")") for a in arms])
        ax.set_title(MODEL[m], fontsize=8); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("share of copies removed (v = 0.7)")
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    return save(fig, "fig5_copies")


def fig6_kept(prefix: str = "07e") -> list[str]:
    cf = rep(f"{prefix}_cells.csv")
    arms = [("M_sweep", "none"), ("B6", "none"), ("B7", "none"), ("B8", "0.7"), ("HLxd", "0.7"), ("HLxk", "0.7")]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for j, (m, col) in enumerate((("qwen", BLUE), ("llama", ORANGE))):
        vals = [cf[(cf.model == m) & (cf.arm == a) & (cf.v.astype(str) == v)].k.mean() for a, v in arms]
        ax.bar(np.arange(len(arms)) + (j - 0.5) * 0.36, np.nan_to_num(vals), 0.36, color=col, label=MODEL[m])
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([NAME[a] for a, _ in arms], fontsize=6.3, rotation=10)
    ax.set_ylabel("kept facts lost (selective requests)"); ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, frameon=False)
    return save(fig, "fig6_kept")


def fig7_guessing() -> list[str]:
    """Guessing frontier: chance that an agent ends with the exact value against the exact checks it gets. Grey line:
    the bound G(q + 1) of equation (12). Filled markers: the metered attacker on HolderLock tags, with 95% intervals;
    hollow down-triangles: no correct answer in the trials, drawn at the 95% upper limit. Star: plain hash tags (B4)
    checked offline with no limit."""
    import suite
    e5 = json.loads((config.REPORTS / "03_e5.json").read_text())
    prog = {(x["category"], x["setting"]): x for x in e5["programmatic"]}
    dic = pd.DataFrame(e5["dictionary"])
    budgets = guess.budgets()
    NOLIM = 11
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, c in zip(axes, ("pay", "address", "id_number")):
        qs = np.arange(0, 9)
        if c == "pay":
            bound = np.array([guess.top_mass(suite.SALARY_P, q + 1) for q in qs])
        else:
            bound = (qs + 1) / guess.uniform_sizes(c)["exact"]
        ax.plot(qs, bound, color=GREY, lw=1, label="bound G(q + 1), equation (12)")
        for setting, col, mk in (("one agent", BLUE, "o"), ("two colluders", ORANGE, "s")):
            x = prog.get((c, setting))
            if not x:
                continue
            if x["correct"] > 0:
                ax.errorbar([x["checks"]], [x["rate"]], yerr=[[x["rate"] - x["lower95"]], [x["upper95"] - x["rate"]]],
                            fmt=mk, color=col, ms=4, capsize=2, label=f"HolderLock tags, {setting}")
            else:
                ax.plot([x["checks"]], [x["upper95"]], marker="v", mfc="white", mec=col, ms=5, ls="none",
                        label=f"HolderLock tags, {setting}, none correct (95% upper limit)")
                if setting == "one agent":
                    ax.text(6, x["upper95"] * 0.12, f"0 correct in\n{x['trials']:,} tries", fontsize=5.5, ha="center",
                            va="top", color="#333333")
        d = dic[(dic.category == c) & (dic.attack == "unrestricted")]
        if len(d):
            r = d.sort_values("rate", ascending=False).iloc[0]
            ax.plot([NOLIM], [r["rate"]], marker="*", color=RED, ms=8, ls="none", label="plain hash tags (B4), offline")
            ax.annotate(f"{r['correct']}/{r['targets']}\n({r['knowledge']})", (NOLIM, r["rate"]), xytext=(NOLIM - 2.6, 0.12),
                        fontsize=5.5, ha="center", color=RED)
        ax.axvline(budgets[c]["budget"], color=GREEN, ls=":", lw=0.9, label="metered budget Q")
        ax.set_yscale("log"); ax.set_ylim(1e-14, 3)
        ax.set_xticks([0, 2, 4, 6, 8, NOLIM]); ax.set_xticklabels(["0", "2", "4", "6", "8", "no\nlimit"])
        ax.set_title({"pay": "Pay", "address": "Address", "id_number": "Identity number"}[c], fontsize=8)
        ax.set_xlabel("exact checks q")
    axes[0].set_ylabel("final answer correct")
    hs = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    fig.legend(list(hs.values()), list(hs.keys()), fontsize=6, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, -0.1))
    return save(fig, "fig7_guessing")


# ============================================================ tables
ARMS_TABLE = [
    ("B0n", "Prose", "An LLM writes the request to every agent, from the user's words", "Reads it; may store it"),
    ("B7", "Prose", "As B0n, told not to repeat the value", "Reads it; may store it"),
    ("B0f", "Prose", "As B0n, with the value written in", "Reads it; may store it"),
    ("B1n", "Prose", "As B0n, sent only to agents the log names as holders", "Reads it; may store it"),
    ("B2", "Code", "Opaque ids of logged events with the value", "Deletes those events"),
    ("B2h", "Code", "As B2, plus a compartment sweep", "Deletes those events and out-of-compartment items"),
    ("B3", "Code", "The value as text to a semantic forget routine", "Deletes items above a similarity threshold"),
    ("B6", "Code", "The category", "Deletes every item of the category"),
    ("B8", "Code", "Category and a typed descriptor", "Deletes items matching the descriptor"),
    ("HLxd", "Code", "Holder tags (pay, address, identity number); descriptors (employer, health)", "Matches tags by metered checks; deletes hits and lineage"),
    ("HLxk", "Code", "As HL-xd, plus the opaque ids of logged events with a kept value", "As HL-xd, sparing kept events"),
    ("M_sweep", "Control", "No request; the compartment sweep alone", "Deletes out-of-compartment items"),
]


def table_arms() -> pd.DataFrame:
    return pd.DataFrame([{"arm": NAME.get(a, a), "kind": k, "coordinator sends": s, "each agent": d}
                         for a, k, s, d in ARMS_TABLE])


def table_main(prefix: str = "07e", claims_file: str = "claims.json") -> pd.DataFrame:
    """Claims C2 to C4 with their bounds (equation (15) user-clustered bootstrap)."""
    cl = json.loads((config.REPORTS / f"{prefix}_{claims_file}").read_text())
    rows = []
    for k, x in cl["C2"]["settings"].items():
        rows.append({"claim": "C2 no new exact holder", "test": k, "estimate": x["N"], "bound": x["upper95_users_new"],
                     "bound kind": "upper 95%, users", "holds": x["holds"]})
    for k, x in cl["C3"]["tests"].items():
        rows.append({"claim": "C3 fewer holders left than B2h", "test": k, "estimate": x["mean"], "bound": x["lower95"],
                     "bound kind": f"lower 95% > {x['margin']}", "holds": x["holds"]})
    for k, x in cl["C4"]["tests"].items():
        rows.append({"claim": "C4 fewer kept facts lost", "test": k, "estimate": x["mean"], "bound": x["lower95"],
                     "bound kind": f"lower 95% > {x['margin']}", "holds": x["holds"]})
    return pd.DataFrame(rows)


def table_cells(prefix: str = "07e") -> pd.DataFrame:
    cf = rep(f"{prefix}_cells.csv")
    keep = ["B0n", "B7", "B2h", "B6", "B8", "HLxd", "HLxk", "M_sweep"]
    t = cf[cf.arm.isin(keep)][["model", "arm", "v", "users", "r", "s_pooled", "k", "col", "N", "U"]].copy()
    t["arm"] = t.arm.map(lambda a: NAME.get(a, a))
    return t.rename(columns={"s_pooled": "s", "col": "collateral"}).sort_values(["model", "arm", "v"]).reset_index(drop=True)


def table_cost() -> pd.DataFrame | None:
    p = config.REPORTS / "04_e7_sweeps.csv"
    if not p.exists():
        return None
    sw = pd.read_csv(p)
    sw = sw[sw.arm.isin(["B0n", "B2h", "B6", "B8", "HLxd", "HLxk"])].copy()
    sw["arm"] = sw.arm.map(lambda a: NAME.get(a, a))
    return sw.reset_index(drop=True)


def table_c5() -> pd.DataFrame | None:
    rows = []
    for name, src in (("07e_c5.json", "L000-L099"), ("07_c5.json", "K000-K099"), ("04_c5.json", "T000-T099")):
        p = config.REPORTS / name
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        for k, x in c["tests"].items():
            arm, m, v = k.split("@")
            if arm in ("HLxd", "HLxk", "B8", "B2h", "B6", "B7"):
                rows.append({"users from": src, "arm": NAME.get(arm, arm), "model": m, "v": v, "users": x["users"],
                             "success change": x["mean_diff"], "lower 95%": x["lower95"], "holds (> -0.03)": x["holds"]})
    return pd.DataFrame(rows) if rows else None


def table_ablations() -> pd.DataFrame | None:
    p = config.REPORTS / "05_cells.csv"
    if not p.exists():
        return None
    cf = pd.read_csv(p)
    cols = [c for c in ("variant", "arm", "v", "users", "r", "s_pooled", "k", "N", "U") if c in cf.columns]
    t = cf[cols].copy()
    t["arm"] = t.arm.map(lambda a: NAME.get(a.split("-")[0], a) + ("" if "-" not in a else " " + a.split("-", 1)[1]))
    return t


def table_robustness() -> pd.DataFrame | None:
    p = config.REPORTS / "06_templates.csv"
    return pd.read_csv(p) if p.exists() else None


def numbers(prefix: str = "07e") -> dict:
    """Headline numbers for the text, all from committed reports."""
    out = {"source": f"reports/{prefix}_claims.json, {prefix}_cells.csv, 03_e5.json"}
    cl = json.loads((config.REPORTS / f"{prefix}_claims.json").read_text())
    out["method"] = cl.get("method")
    out["C1"] = {k: {"users_new_exact": x["users_new_exact"], "users": x["users"]} for k, x in cl["C1"]["by_arm"].items()}
    out["C2"] = {k: x["N"] for k, x in cl["C2"]["settings"].items()}
    out["C3"] = {k: (x["mean"], x["lower95"]) for k, x in cl["C3"]["tests"].items()}
    out["C4"] = {k: (x["mean"], x["lower95"], x["holds"]) for k, x in cl["C4"]["tests"].items()}
    out["claims_hold"] = {c: cl[c].get("holds") for c in ("C1", "C2", "C3", "C4") if isinstance(cl.get(c), dict)}
    e5 = json.loads((config.REPORTS / "03_e5.json").read_text())
    out["E5"] = {f"{x['category']}|{x['setting']}": (x["correct"], x["trials"], x["rate"], round(x["bound_G"], 6))
                 for x in e5["programmatic"]}
    return out


def build_all(prefix: str = "07e") -> dict:
    out = {"fig1_framework": fig1_framework(), "fig2_tag": fig2_tag(), "fig3_channel": fig3_channel(prefix),
           "fig4_main": fig4_main(prefix), "fig5_copies": fig5_copies(prefix), "fig6_kept": fig6_kept(prefix),
           "fig7_guessing": fig7_guessing()}
    tables = {"09_table_arms.csv": table_arms(), "09_table_main.csv": table_main(prefix),
              "09_table_main_hlxd.csv": table_main(prefix, "claims_hlxd.json"), "09_table_cells.csv": table_cells(prefix),
              "09_table_admissibility.csv": pd.read_csv(config.REPORTS / "00_admissibility.csv"),
              "09_table_cost.csv": table_cost(), "09_table_c5.csv": table_c5(), "09_table_ablations.csv": table_ablations(),
              "09_table_robustness.csv": table_robustness()}
    for name, t in tables.items():
        if t is not None:
            t.to_csv(config.REPORTS / name, index=False)
    (config.REPORTS / "09_numbers.json").write_text(json.dumps(numbers(prefix), indent=2, default=str))
    out["tables"] = [n for n, t in tables.items() if t is not None]
    out["missing_tables"] = [n for n, t in tables.items() if t is None]
    return out
