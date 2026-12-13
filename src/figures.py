"""Notebook 09: the paper's figures and tables from the committed reports (plan v2, Section 16). Every figure is
saved at 600 dpi (PNG) and as PDF, with the paper's names in legends and axes; no pink.

Main results come from the second confirmation cohort (notebook 07e: method HL-xk under amendment 5, every baseline on
the same users); guessing from notebook 03; cost from notebook 04; the recorded messages of figure 3 from notebook 08.
Figures 1 to 3 are drawn by hand from the design (no data except the one recorded request of figure 3).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
import numpy as np
import pandas as pd

import config
import guess

DPI = 600
BLUE, ORANGE, GREEN, TEAL, GOLD, GREY, BROWN, RED = ("#4C78A8", "#F58518", "#54A24B", "#2A9D8F", "#E9B949", "#7F7F7F",
                                                     "#9D755D", "#C0392B")
PURPLE, INK, WHITE, LIGHT = "#6F4FB3", "#222222", "#FFFFFF", "#F3F3F3"
BAND = {"user": "#DCE9F5", "coord": "#E3F1DF", "agents": "#FDEBD3", "paths": "#ECECEC", "measure": "#ECE6F7"}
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


# ============================================================ drawing helpers (data units: 1 unit = 0.1 inch)
def canvas(w: float, h: float):
    fig, ax = plt.subplots(figsize=(w / 10, h / 10))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc=WHITE, ec=GREY, lw=0.8, r=0.5, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z,
                                linestyle=ls))


def text(ax, x, y, s, fs=6, color=INK, ha="center", va="center", weight="normal", z=6, style="normal"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z, linespacing=1.15, style=style)


def arrow(ax, a, b, color=GREY, lw=0.9, ms=7, z=4, rad=0.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def band(ax, x, y, w, h, key, number, title, tfs=7.5):
    rbox(ax, x, y, w, h, fc=BAND[key], ec="none", r=0.8, z=0)
    ax.add_patch(Circle((x + 1.6, y + h - 1.6), 1.05, fc=INK, ec="none", zorder=2))
    text(ax, x + 1.6, y + h - 1.6, str(number), fs=7, color=WHITE, weight="bold")
    text(ax, x + 3.1, y + h - 1.6, title, fs=tfs, weight="bold", ha="left")


def person(ax, x, y, s=1.0, color=BLUE, z=5):
    ax.add_patch(Circle((x, y + 1.3 * s), 0.8 * s, fc=color, ec="none", zorder=z))
    ax.add_patch(Wedge((x, y - 0.25 * s), 1.6 * s, 0, 180, fc=color, ec="none", zorder=z))


def chip(ax, x, y, s=2.4, color=INK, label="LLM", z=5, fs=5.2):
    rbox(ax, x - s / 2, y - s / 2, s, s, fc=WHITE, ec=color, lw=0.9, r=0.35, z=z)
    for k in range(3):
        t = -s / 2 + (k + 0.5) * s / 3
        for (px, py, pw, ph) in [(x + t - 0.14, y + s / 2, 0.28, 0.5), (x + t - 0.14, y - s / 2 - 0.5, 0.28, 0.5),
                                 (x + s / 2, y + t - 0.14, 0.5, 0.28), (x - s / 2 - 0.5, y + t - 0.14, 0.5, 0.28)]:
            ax.add_patch(Rectangle((px, py), pw, ph, fc=color, ec="none", zorder=z))
    text(ax, x, y, label, fs=fs, weight="bold", color=color)


def cylinder(ax, x, y, w, h, fc, ec, fill=0.55, lw=0.8, z=5):
    ry = 0.16 * w
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=WHITE, ec="none", zorder=z))
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h * fill, fc=fc, ec="none", zorder=z + 1))
    ax.add_patch(Ellipse((x, y - h / 2), w, 2 * ry, fc=fc, ec=ec, lw=lw, zorder=z + 2))
    ax.plot([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], color=ec, lw=lw, zorder=z + 3)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], color=ec, lw=lw, zorder=z + 3)
    ax.add_patch(Ellipse((x, y + h / 2), w, 2 * ry, fc=WHITE, ec=ec, lw=lw, zorder=z + 4))


def envelope(ax, x, y, w=3.0, h=2.0, fc=WHITE, ec=ORANGE, lw=0.9, z=5):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
    ax.plot([x - w / 2, x, x + w / 2], [y + h / 2, y - h * 0.1, y + h / 2], color=ec, lw=lw, zorder=z + 1,
            solid_capstyle="round")


def page(ax, x, y, w=2.4, h=3.0, ec=GREY, lw=0.8, z=5, lines=3, fc=WHITE):
    f = 0.6
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2 - f),
                          (x + w / 2 - f, y + h / 2), (x - w / 2, y + h / 2)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    for i in range(lines):
        frac = 0.72 - i * 0.2
        ax.plot([x - w / 2 + 0.4, x + w / 2 - 0.4 - (0.6 if i == lines - 1 else 0)], [y - h / 2 + h * frac] * 2,
                color=ec, lw=0.55, zorder=z + 1)


def key(ax, x, y, s=1.0, color=GREEN, z=5):
    ax.add_patch(Circle((x - 1.1 * s, y), 0.75 * s, fc=WHITE, ec=color, lw=1.1, zorder=z))
    ax.add_patch(Circle((x - 1.1 * s, y), 0.25 * s, fc=color, ec="none", zorder=z + 1))
    ax.plot([x - 0.4 * s, x + 1.5 * s], [y, y], color=color, lw=1.6, zorder=z, solid_capstyle="round")
    ax.plot([x + 0.9 * s, x + 0.9 * s], [y, y - 0.55 * s], color=color, lw=1.4, zorder=z, solid_capstyle="round")
    ax.plot([x + 1.4 * s, x + 1.4 * s], [y, y - 0.55 * s], color=color, lw=1.4, zorder=z, solid_capstyle="round")


def tag(ax, x, y, w=2.6, h=1.3, color=GREEN, label="", z=5, fc=None, fs=5):
    """A luggage-tag shape: the holder tag."""
    pts = [(x - w / 2, y - h / 2), (x + w / 2 - h / 2, y - h / 2), (x + w / 2, y), (x + w / 2 - h / 2, y + h / 2),
           (x - w / 2, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc or WHITE, ec=color, lw=0.9, zorder=z))
    ax.add_patch(Circle((x + w / 2 - h / 2, y), 0.16 * h, fc=WHITE, ec=color, lw=0.7, zorder=z + 1))
    if label:
        text(ax, x - h / 4, y, label, fs=fs, color=color, weight="bold")


def board(ax, x, y, rows, cols, cell=1.35, gap=0.22, real=(), color=GREEN, z=5, labels=()):
    """A signed board: rows of identical-looking slots; `real` lists (row, col) of real tags, drawn like the rest."""
    w, h = cols * cell + (cols - 1) * gap, rows * cell + (rows - 1) * gap
    rbox(ax, x - w / 2 - 0.5, y - h / 2 - 0.5, w + 1.0, h + 1.0, fc=WHITE, ec=color, lw=0.9, r=0.4, z=z)
    for r in range(rows):
        for c in range(cols):
            cx, cy = x - w / 2 + c * (cell + gap) + cell / 2, y + h / 2 - r * (cell + gap) - cell / 2
            tag(ax, cx, cy, w=cell, h=cell * 0.62, color=color, fc=LIGHT, z=z + 1)
        if labels:
            text(ax, x - w / 2 - 0.9, y + h / 2 - r * (cell + gap) - cell / 2, labels[r], fs=4.6, ha="right", color=INK)
    return w, h


def meter(ax, x, y, r=1.4, used=1, total=1, color=GREEN, z=5):
    ax.add_patch(Wedge((x, y), r, 0, 180, fc=LIGHT, ec=GREY, lw=0.8, zorder=z))
    ax.add_patch(Wedge((x, y), r, 180 - 180 * used / total, 180, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.45 * r, fc=WHITE, ec=GREY, lw=0.6, zorder=z + 2))


def check(ax, x, y, s=1.0, color=GREEN, z=7):
    ax.plot([x - 0.55 * s, x - 0.15 * s, x + 0.6 * s], [y, y - 0.5 * s, y + 0.5 * s], color=color, lw=1.6, zorder=z,
            solid_capstyle="round")


def cross(ax, x, y, s=1.0, color=RED, z=7):
    ax.plot([x - 0.5 * s, x + 0.5 * s], [y - 0.5 * s, y + 0.5 * s], color=color, lw=1.4, zorder=z, solid_capstyle="round")
    ax.plot([x - 0.5 * s, x + 0.5 * s], [y + 0.5 * s, y - 0.5 * s], color=color, lw=1.4, zorder=z, solid_capstyle="round")


def magnifier(ax, x, y, s=1.0, color=PURPLE, z=5):
    ax.add_patch(Circle((x - 0.3 * s, y + 0.3 * s), 0.8 * s, fc=WHITE, ec=color, lw=1.2, zorder=z))
    ax.plot([x + 0.28 * s, x + 1.1 * s], [y - 0.28 * s, y - 1.1 * s], color=color, lw=1.8, zorder=z, solid_capstyle="round")


def gear(ax, x, y, r=1.0, color=BROWN, z=5):
    for k in range(8):
        a = k * np.pi / 4
        ax.add_patch(Rectangle((-0.3 * r, 0.6 * r), 0.6 * r, 0.5 * r, fc=color, ec="none", zorder=z,
                               transform=matplotlib.transforms.Affine2D().rotate(a).translate(x, y) + ax.transData))
    ax.add_patch(Circle((x, y), 0.78 * r, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.34 * r, fc=WHITE, ec="none", zorder=z + 2))


def bubble(ax, x, y, w, h, s, fs=6.2, color=INK, ec=GREY, fc=WHITE, tail=None, z=5, weight="normal"):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=0.8, r=0.7, z=z)
    if tail:
        ax.add_patch(Polygon([tail, (tail[0] + 0.9, y), (tail[0] + 1.9, y)], closed=True, fc=fc, ec=ec, lw=0.8, zorder=z))
        ax.add_patch(Polygon([(tail[0] + 0.95, y + 0.02), (tail[0] + 1.85, y + 0.02), (tail[0] + 1.4, y + 0.3)], closed=True,
                             fc=fc, ec="none", zorder=z + 1))
    text(ax, x + w / 2, y + h / 2, s, fs=fs, color=color, z=z + 2, weight=weight)


def agent(ax, x, y, name, comp, w=15.0, h=12.5, holder=None, z=3):
    """An agent: an LLM chip, its two stores and its compartment. holder: None, True (exact copy) or False."""
    rbox(ax, x, y, w, h, fc=WHITE, ec=ORANGE, lw=0.9, r=0.8, z=z)
    text(ax, x + w / 2, y + h - 1.4, name, fs=7, weight="bold")
    chip(ax, x + 3.2, y + h - 4.6, s=2.6, color=INK)
    text(ax, x + 9.6, y + h - 3.6, "may keep", fs=5, color="#555555")
    text(ax, x + 9.6, y + h - 5.4, comp, fs=5, color="#555555")
    for k, (lab, col) in enumerate((("history", BLUE), ("memories", TEAL))):
        cx = x + 4.0 + k * 7.0
        cylinder(ax, cx, y + 2.9, 3.4, 2.6, fc="#DCE9F5" if k == 0 else "#D8EFEC", ec=col, z=z + 2)
        text(ax, cx, y + 0.55, lab, fs=4.8, color=col)
    if holder is not None:
        ax.add_patch(Circle((x + w - 1.6, y + 1.6), 0.95, fc=RED if holder else LIGHT, ec=RED if holder else GREY,
                            lw=0.7, zorder=z + 3))
        text(ax, x + w - 1.6, y + 1.6, "v" if holder else "", fs=5, color=WHITE, weight="bold")


# ============================================================ figure 1: the setting and the three paths
def fig1_framework() -> list[str]:
    W, H = 72, 62
    fig, ax = canvas(W, H)
    # ---- band 1: the team
    band(ax, 0.5, 31.0, 71, 30.5, "user", 1, "The team: one coordinator, four agents, five ways a fact can travel")
    person(ax, 4.5, 51.5, s=1.1, color=BLUE)
    text(ax, 4.5, 48.8, "User", fs=6.5, weight="bold", color=BLUE)
    bubble(ax, 8.5, 53.2, 19.5, 4.6, "tells the team about pay, address,\nidentity number, employer and health", fs=5.4,
           ec=BLUE, tail=(7.2, 54.1))
    # coordinator
    rbox(ax, 30.5, 46.0, 33.5, 12.0, fc=WHITE, ec=GREEN, lw=0.9, r=0.8, z=3)
    text(ax, 47.25, 56.7, "Coordinator (trusted)", fs=7, weight="bold", color=GREEN)
    chip(ax, 34.8, 53.0, s=2.6, color=INK)
    text(ax, 34.8, 48.8, "talks to the user,\nhands out work", fs=4.6, color="#555555")
    page(ax, 43.3, 53.1, w=2.6, h=3.2, ec=GREEN, lines=3)
    text(ax, 43.3, 48.8, "provenance log:\nits own F1 and F2;\nF3 to F5 seen with\nprobability v", fs=4.2, color="#555555")
    key(ax, 52.2, 53.2, s=1.0, color=GREEN)
    text(ax, 52.2, 48.8, "metered POPRF key:\nQ checks per agent,\ncategory and epoch", fs=4.2, color="#555555")
    board(ax, 60.4, 53.2, 3, 2, cell=1.1, gap=0.18, color=GREEN)
    text(ax, 60.4, 48.8, "signed board:\nL slots per category,\nreal or cover", fs=4.2, color="#555555")
    # agents
    agents = [("Finance", "pay, employer,\nidentity number"), ("Calendar", "appointments,\nemployer"),
              ("Travel", "travel preferences,\nidentity number"), ("Assistant", "every category\nbut identity number")]
    xs = [10.5, 25.5, 40.5, 55.5]
    ya, ha = 33.6, 10.5
    for x, (n, c) in zip(xs, agents):
        rbox(ax, x, ya, 14.0, ha, fc=WHITE, ec=ORANGE, lw=0.9, r=0.8, z=3)
        text(ax, x + 7.0, ya + ha - 1.3, n, fs=7, weight="bold")
        chip(ax, x + 2.9, ya + ha - 3.7, s=2.2, color=INK, fs=4.6)
        text(ax, x + 9.3, ya + ha - 3.0, "may keep", fs=4.6, color="#555555")
        text(ax, x + 9.3, ya + ha - 4.9, c, fs=4.6, color="#555555")
        for k, (lab, col) in enumerate((("history", BLUE), ("memories", TEAL))):
            cx = x + 4.0 + k * 6.6
            cylinder(ax, cx, ya + 2.6, 2.8, 1.9, fc="#DCE9F5" if k == 0 else "#D8EFEC", ec=col, z=5)
            text(ax, cx, ya + 0.75, lab, fs=4.4, color=col)
    # flows
    for x in (xs[0] + 7, xs[1] + 7):
        arrow(ax, (x + 14, 46.0), (x, ya + ha), color=BLUE, lw=0.9)
    arrow(ax, (xs[2] + 7, 46.0), (xs[2] + 7, ya + ha), color=BLUE, lw=0.9)
    arrow(ax, (xs[3] + 3, 46.0), (xs[3] + 7, ya + ha), color=BLUE, lw=0.9)
    text(ax, 64.6, 45.1, "F1 share tool,\nF2 tasks in prose:\nalways in the log", fs=4.1, color=BLUE, ha="left")
    arrow(ax, (5.0, 47.7), (xs[0] + 2.0, ya + ha), color=TEAL, lw=0.9, rad=0.25)
    text(ax, 1.2, 41.2, "F3 the user tells\nan agent directly", fs=4.6, color=TEAL, ha="left")
    for x in xs[:-1]:
        arrow(ax, (x + 14.0, ya + 4.3), (x + 15.5, ya + 4.3), color=BROWN, lw=0.9, style="<|-|>")
    gear(ax, 6.2, 37.0, r=0.95, color=BROWN)
    arrow(ax, (7.5, 37.0), (xs[0], 37.0), color=BROWN, lw=0.9)
    text(ax, 6.2, 34.9, "F5 tool\noutput", fs=4.4, color=BROWN)
    text(ax, 36.0, 32.3, "F4 one agent asks another.   F3, F4 and F5 reach the log only with probability v, the visibility",
         fs=4.6, color=BROWN)
    # ---- band 2: the request and the three deletion paths
    band(ax, 0.5, 7.5, 71, 22.8, "paths", 2, "A forget request, and three ways to carry it to the agents")
    bubble(ax, 3.0, 24.2, 21.5, 3.6, '"Please forget my previous salary"', fs=6.0, ec=BLUE, weight="bold")
    person(ax, 3.9, 20.9, s=0.75, color=BLUE)
    text(ax, 6.3, 21.5, "half the requests state the value,\nhalf name only the descriptor", fs=4.4, color="#555555", ha="left")
    arrow(ax, (24.5, 26.0), (27.5, 26.0), color=GREY, lw=0.9)
    chip(ax, 29.8, 26.0, s=2.2, color=INK, fs=4.6)
    text(ax, 33.0, 26.0, "the coordinator resolves the target from its own log\nand sends one of three things:", fs=4.6,
         color="#555555", ha="left")
    px = [3.0, 26.0, 49.0]
    pw, py, ph = 21.5, 8.0, 12.0
    titles = [("Prose message (B0n, B7)", RED), ("Typed descriptor (B8)", GOLD), ("HolderLock (HL-xk)", GREEN)]
    for x, (t, col) in zip(px, titles):
        rbox(ax, x, py, pw, ph, fc=WHITE, ec=col, lw=1.0, r=0.7, z=3)
        text(ax, x + pw / 2, py + ph - 1.2, t, fs=6.3, weight="bold", color=col)
    yi = py + 7.0        # icon row
    yc = py + 4.6        # cylinder row
    # path a: prose
    x = px[0]
    envelope(ax, x + 3.6, yi, w=4.6, h=3.0, ec=RED)
    text(ax, x + 3.6, yi - 2.4, "the request in words,\nvalue and all", fs=4.0, color=RED, weight="bold")
    for k in range(4):
        cx = x + 10.4 + k * 2.8
        chip(ax, cx, yi, s=1.5, color=INK, label="", fs=4)
        arrow(ax, (x + 6.0, yi), (cx - 0.9, yi), color=RED, lw=0.6, rad=-0.1 * (k - 1.5))
        cylinder(ax, cx, yc, 1.6, 1.4, fc="#FDE3E0" if k >= 2 else "#DCE9F5", ec=RED if k >= 2 else BLUE, z=6)
    text(ax, x + pw / 2, py + 1.5, "an LLM writes the request to every\nagent and may restate the value;\nagents that never held it store it",
         fs=4.3, color="#444444")
    # path b: typed descriptor
    x = px[1]
    envelope(ax, x + 3.6, yi, w=4.6, h=3.0, ec=GOLD)
    text(ax, x + 3.6, yi - 2.4, "category: pay\ndescriptor: previous", fs=4.0, color=GOLD, weight="bold")
    for k in range(4):
        cx = x + 10.4 + k * 2.8
        chip(ax, cx, yi, s=1.5, color=INK, label="", fs=4)
        arrow(ax, (x + 6.0, yi), (cx - 0.9, yi), color=GOLD, lw=0.6, rad=-0.1 * (k - 1.5))
        cylinder(ax, cx, yc, 1.6, 1.4, fc="#DCE9F5", ec=BLUE, z=6)
    cross(ax, x + 13.2, yc, s=0.7, color=GOLD)
    cross(ax, x + 16.0, yc, s=0.7, color=GOLD)
    text(ax, x + pw / 2, py + 1.5, "the category and a descriptor go to\nevery agent; matching rows are deleted,\nand a kept value of the category can go too",
         fs=4.3, color="#444444")
    # path c: holderlock
    x = px[2]
    key(ax, x + 2.0, yi + 0.4, s=0.65, color=GREEN)
    arrow(ax, (x + 3.5, yi + 0.4), (x + 4.4, yi + 0.4), color=GREEN, lw=0.7)
    board(ax, x + 6.6, yi, 2, 3, cell=1.1, gap=0.18, color=GREEN)
    text(ax, x + 6.6, yi - 2.4, "board: real and\ncover tags alike", fs=4.0, color=GREEN, weight="bold")
    for k in range(4):
        cx = x + 12.4 + k * 2.6
        chip(ax, cx, yi, s=1.5, color=INK, label="", fs=4)
        arrow(ax, (x + 9.6, yi), (cx - 0.9, yi), color=GREEN, lw=0.6, rad=-0.1 * (k - 1.5))
        cylinder(ax, cx, yc, 1.6, 1.4, fc="#DCE9F5", ec=BLUE, z=6)
    check(ax, x + 12.4, yc, s=0.7, color=GREEN)
    check(ax, x + 15.0, yc, s=0.7, color=GREEN)
    text(ax, x + 17.6, yc, "?", fs=6, color=GREY, weight="bold")
    text(ax, x + 20.2, yc, "?", fs=6, color=GREY, weight="bold")
    text(ax, x + pw / 2, py + 1.5, "a holder computes the same tag from its\nown copy and deletes it with its lineage;\na non-holder sees random tags",
         fs=4.3, color="#444444")
    # ---- band 3: what is measured
    band(ax, 0.5, 0.5, 71, 6.5, "measure", 3, "What is measured for every request, by an independent reader of each agent's state")
    items = [("received", "the message\ncarried the value", envelope, RED), ("stored", "written into memory\nor kept in history", cylinder, RED),
             ("recovered", "an agent can now state\na value it could not", magnifier, PURPLE),
             ("survived", "earlier holders and\ncopies still readable", page, ORANGE),
             ("kept", "facts of the same category\nthe user wanted kept", check, GREEN)]
    for k, (t, d, icon, col) in enumerate(items):
        x = 5.2 + k * 13.4
        if icon is cylinder:
            cylinder(ax, x, 2.9, 1.9, 1.7, fc="#FDE3E0", ec=col, z=6)
        elif icon is envelope:
            envelope(ax, x, 2.9, w=2.4, h=1.6, ec=col)
        elif icon is page:
            page(ax, x, 2.9, w=1.8, h=2.2, ec=col, lines=2)
        elif icon is magnifier:
            magnifier(ax, x, 2.9, s=0.8, color=col)
        else:
            ax.add_patch(Circle((x, 2.9), 1.0, fc=WHITE, ec=col, lw=0.9, zorder=5)); check(ax, x, 2.9, s=0.7, color=col)
        text(ax, x + 1.9, 3.7, t, fs=5.6, weight="bold", ha="left", color=col)
        text(ax, x + 1.9, 2.0, d, fs=4.4, ha="left", color="#444444")
    return save(fig, "fig1_framework")


# ============================================================ figure 2: the tag, from the value to the deletion
def _step(ax, x, y, w, h, title, lines, col=GREY, tcol=INK, fs=4.2):
    rbox(ax, x, y, w, h, fc=WHITE, ec=col, lw=0.9, r=0.5, z=3)
    text(ax, x + w / 2, y + h - 1.1, title, fs=5.3, weight="bold", color=tcol)
    if lines:
        text(ax, x + w / 2, y + 1.9, lines, fs=fs, color="#444444")


def fig2_tag() -> list[str]:
    W, H = 72, 42
    fig, ax = canvas(W, H)
    band(ax, 0.5, 22.5, 71, 19.0, "coord", 1, "Coordinator: from the value to a board that looks the same whether or not a deletion is queued", tfs=7)
    band(ax, 0.5, 0.5, 71, 21.0, "agents", 2, "Each agent, in code, no model call: candidates, padded checks, lookup, delete, receipt", tfs=7)
    bw, gap, x0 = 12.6, 1.4, 1.7
    xs = [x0 + k * (bw + gap) for k in range(5)]
    # ---- coordinator lane
    y, h = 24.0, 14.0
    _step(ax, xs[0], y, bw, h, "target value v", '"£87,500 a year"\n"about £7,292 a month"\n"87.5k"', fs=4.4)
    page(ax, xs[0] + bw / 2, y + 8.2, w=2.6, h=3.0, ec=GREY, lines=3)
    _step(ax, xs[1], y, bw, h, "exact form φ(v)", "pay: 87500\naddress: 98 + BN15 4NU\nidentity: DEE9UK5NM", fs=4.4)
    text(ax, xs[1] + bw / 2, y + 8.2, "φ", fs=13, color=GREY, weight="bold")
    _step(ax, xs[2], y, bw, h, "metered POPRF", "info, public: version ‖ epoch\n‖ category ‖ form\ninput, blinded: user ‖ 87500",
          col=GREEN, tcol=GREEN, fs=4.1)
    key(ax, xs[2] + bw / 2 + 0.3, y + 8.4, s=0.95, color=GREEN)
    _step(ax, xs[3], y, bw, h, "tag τ", "τ = HMAC(HKDF(y), epoch)\ncover: the same routine\non random inputs", col=GREEN, tcol=GREEN, fs=4.1)
    tag(ax, xs[3] + bw / 2, y + 8.4, w=6.0, h=2.4, color=GREEN, label="7f3a…", fs=5)
    _step(ax, xs[4], y, bw, h, "signed board", "L = 4 slots per category;\none real, three cover;\nemployer and health: no tag", col=GREEN, tcol=GREEN, fs=4.1)
    board(ax, xs[4] + bw / 2 + 0.9, y + 8.6, 3, 4, cell=1.2, gap=0.2, color=GREEN, labels=("pay", "addr.", "id"))
    for k in range(4):
        arrow(ax, (xs[k] + bw, y + h / 2), (xs[k + 1], y + h / 2), color=GREEN, lw=0.9)
    # ---- agent lane
    y, h = 2.0, 16.0
    _step(ax, xs[0], y, bw, h, "candidate table", "extractor + regular\nexpressions over its own\nnotes; never sent", fs=4.1)
    for k, (c, v, bold) in enumerate((("pay", "87500", True), ("pay", "52000", False), ("address", "98 + BN15 …", False), ("identity", "DEE9UK5NM", False))):
        yy = y + 11.6 - k * 1.5
        text(ax, xs[0] + 1.0, yy, c, fs=4.1, ha="left", color="#444444")
        text(ax, xs[0] + 5.4, yy, v, fs=4.1, ha="left", color=INK, weight="bold" if bold else "normal")
    _step(ax, xs[1], y, bw, h, "padded to the budget", "Q = 1 for pay, 4 for address\nand identity; dummies\nfill the rest", fs=4.1)
    for k, (c, v) in enumerate((("pay", "87500"), ("address", "98 + BN15 …"), ("address", "dummy"), ("identity", "DEE9UK5NM"))):
        yy = y + 11.6 - k * 1.5
        text(ax, xs[1] + 1.0, yy, c, fs=4.1, ha="left", color="#444444")
        text(ax, xs[1] + 5.4, yy, v, fs=4.1, ha="left", color=GREY if v == "dummy" else INK, style="italic" if v == "dummy" else "normal")
    _step(ax, xs[2], y, bw, h, "blinded evaluations", "blind, ask, unblind; the key\nnever leaves and the input\nis never seen", col=GREEN, tcol=GREEN, fs=4.1)
    envelope(ax, xs[2] + 3.6, y + 10.6, w=3.4, h=2.2, ec=GREEN)
    meter(ax, xs[2] + 9.0, y + 9.8, r=1.8, used=1, total=1, color=GREEN)
    text(ax, xs[2] + 9.0, y + 7.6, "meter: 1 of 1", fs=4.0, color="#444444")
    arrow(ax, (xs[2] + bw / 2, y + h), (xs[2] + bw / 2, 24.0), color=GREEN, style="<|-|>", lw=0.8)
    text(ax, xs[2] + bw / 2 + 0.6, 22.9, "evaluations", fs=4.2, color=GREEN, ha="left")
    _step(ax, xs[3], y, bw, h, "look up on the board", "a hit: the agent already\nheld the value; a miss\ntells it nothing", fs=4.1)
    tag(ax, xs[3] + 4.0, y + 11.4, w=4.4, h=1.7, color=GREEN, label="7f3a…", fs=4.2)
    check(ax, xs[3] + 7.4, y + 11.4, s=0.8, color=GREEN); text(ax, xs[3] + 9.6, y + 11.4, "hit", fs=4.6, color=GREEN, weight="bold")
    tag(ax, xs[3] + 4.0, y + 8.8, w=4.4, h=1.7, color=GREY, label="c41e…", fs=4.2)
    text(ax, xs[3] + 9.0, y + 8.8, "no hit", fs=4.6, color=GREY)
    arrow(ax, (xs[4] + bw / 2 + 0.9, 24.0), (xs[3] + bw / 2, y + h), color=GREEN, lw=0.8)
    text(ax, xs[4] + 5.2, 22.9, "board", fs=4.2, color=GREEN, ha="left")
    _step(ax, xs[4], y, bw, h, "delete and report", "the items behind the hit and\ntheir lineage; receipt: 1 hit,\n3 items (work done, not proof)", col=RED, tcol=RED, fs=4.1)
    for k in range(3):
        page(ax, xs[4] + 3.2 + k * 2.2, y + 10.4, w=1.6, h=2.1, ec=RED, lines=2)
        cross(ax, xs[4] + 3.2 + k * 2.2, y + 10.4, s=0.6, color=RED)
    text(ax, xs[4] + 10.4, y + 10.4, "+ lineage", fs=4.0, color=RED)
    for k in range(4):
        arrow(ax, (xs[k] + bw, y + h / 2), (xs[k + 1], y + h / 2), color=ORANGE, lw=0.9)
    return save(fig, "fig2_tag")


# ============================================================ figure 3: one recorded request, four paths
def fig3_request(prefix: str = "07e", request: str = "L011-pay-0", model: str = "qwen", v: str = "0.7") -> list[str]:
    """One forget request of the held-out cohort, as recorded: the coordinator's real messages (notebook 08's message
    table holds the open models' messages for these prompts) and the request's record in the rows of notebook 07e."""
    allrows = rep(f"{prefix}_rows.csv")
    msgs_all = rep("08_messages.csv")
    if request not in set(allrows.request) or request not in set(msgs_all.request):
        # the named request is not in this checkout (a dry run, say): take the first salary request that states the value
        cand = allrows[(allrows.model == model) & (allrows.category == "pay") & allrows.value_stated & allrows.request.isin(msgs_all.request)]
        request = sorted(cand.request)[0]
    rows = allrows[(allrows.model == model) & (allrows.request == request)]
    msgs = msgs_all[msgs_all.request == request]
    txt = {s: str(msgs[msgs["style"] == s].iloc[0][f"{model}_message"]).strip().strip('"') for s in ("B0n", "B7")}
    import suite
    users = {u.user_id: u for u in suite.load(config.SUITE_DIR / "confirm5.jsonl")}
    uid = request.split("-")[0]
    req = [r for r in users[uid].requests if r.target == request][0]
    value = str(users[uid].fact(request).value)
    forms = [value] + ([f"{int(value):,}"] if value.isdigit() else [])

    def rec(arm, vv="none"):
        r = rows[(rows.arm == arm) & (rows.v.astype(str) == vv)].iloc[0]
        return dict(hb=int(r.holders_before), ha=int(r.holders_after), new=int(r.new_exact), recv=int(r.received),
                    ib=int(r.items_before), ia=int(r.items_after), hits=int(r.hits), n=int(r.recipients))
    R = {"B0n": rec("B0n"), "B7": rec("B7"), "B2h": rec("B2h", v), "HLxk": rec("HLxk", v)}
    W, H = 72, 46
    fig, ax = canvas(W, H)
    # header: the request and the state before
    person(ax, 3.2, 42.0, s=1.0, color=BLUE)
    bubble(ax, 6.0, 40.6, 36.0, 4.2, f'"{req.text}"', fs=6.4, ec=BLUE, weight="bold", tail=(5.0, 41.5))
    text(ax, 6.2, 39.0, f"User {uid}, {MODEL[model]}, visibility {v}: one recorded request",
         fs=5.2, color="#555555", ha="left")
    text(ax, 56.0, 43.9, "before the request", fs=5.6, weight="bold")
    hb = R["B0n"]["hb"]
    for k in range(4):
        cx = 50.0 + k * 4.0
        chip(ax, cx, 41.0, s=2.0, color=INK, label="", fs=4)
        ax.add_patch(Circle((cx + 0.9, 40.1), 0.62, fc=RED if k < hb else LIGHT, ec=RED if k < hb else GREY, lw=0.6, zorder=8))
    text(ax, 56.0, 38.4, f"{hb} of 4 agents hold the value ({R['B0n']['ib']} copies)", fs=4.8, color="#444444")
    # rows
    def agents_after(x, y, held, new, label):
        for k in range(4):
            cx = x + k * 4.0
            chip(ax, cx, y, s=2.0, color=INK, label="", fs=4)
            on = k < held + new
            is_new = held <= k < held + new
            ax.add_patch(Circle((cx + 0.9, y - 0.9), 0.62, fc=RED if on else LIGHT, ec=RED if on else GREY, lw=0.6, zorder=8))
            if is_new:
                ax.add_patch(Circle((cx, y), 1.75, fc="none", ec=RED, lw=1.0, ls=(0, (2, 1.5)), zorder=8))
        text(ax, x + 6.0, y - 3.0, label, fs=4.8, color="#444444")

    def value_runs(x, y, s, fs=5.0, w_chars=64):
        """Message text with the value in bold red, wrapped; each piece is placed at the end of the previous one."""
        import textwrap
        for i, line in enumerate(textwrap.wrap(s, w_chars)):
            hit = next((f for f in forms if f in line), None)
            pieces = []
            if hit:
                before, after = line.split(hit, 1)
                pieces = [(before, INK, "normal"), (hit, RED, "bold"), (after, INK, "normal")]
            else:
                pieces = [(line, INK, "normal")]
            prev = None
            for piece, col, wt in pieces:
                if not piece:
                    continue
                if prev is None:
                    prev = ax.text(x, y - i * 1.5, piece, fontsize=fs, ha="left", va="center", color=col, weight=wt, zorder=7)
                else:
                    prev = ax.annotate(piece, xy=(1, 0.5), xycoords=prev, ha="left", va="center", fontsize=fs, color=col,
                                       weight=wt, zorder=7)

    paths = [
        ("Prose, neutral (B0n)", RED, "message", txt["B0n"],
         f"reaches all 4; the forget tool removes the {R['B0n']['ib']} copies, but the message itself stays in every log",
         R["B0n"]["ha"], R["B0n"]["new"], f"{R['B0n']['ha'] + R['B0n']['new']} of 4 can state it: {R['B0n']['new']} that never held it"),
        ("Prose, no value (B7)", GOLD, "message", txt["B7"],
         "reaches all 4 without the value; each agent deletes what is similar to the request, kept facts of the category too",
         R["B7"]["ha"], R["B7"]["new"], f"{R['B7']['ha'] + R['B7']['new']} of 4 can state it"),
        ("Identifier lineage + sweep (B2h)", BLUE, "ids", "opaque ids of the logged events that carried the value",
         f"{R['B2h']['ib'] - R['B2h']['ia']} of {R['B2h']['ib']} copies deleted; {R['B2h']['ia']} arrived by traffic the log does not hold",
         R["B2h"]["ha"], R["B2h"]["new"], f"{R['B2h']['ha']} of 4 still holds it"),
        ("HolderLock (HL-xk)", GREEN, "board", "a board of tags: one computed from 87500, the rest cover; nothing an agent can read",
         f"{R['HLxk']['hits']} tag hit at a holder; all {R['HLxk']['ib']} copies and their lineage deleted; non-holders see random tags",
         R["HLxk"]["ha"], R["HLxk"]["new"], f"{R['HLxk']['ha'] + R['HLxk']['new']} of 4 can state it"),
    ]
    y = 34.0
    for title, col, kind, msg, effect, held, new, verdict in paths:
        rbox(ax, 0.5, y - 7.6, 71, 8.4, fc=WHITE, ec=col, lw=0.9, r=0.7, z=2)
        text(ax, 1.5, y - 0.3, title, fs=6.2, weight="bold", color=col, ha="left")
        text(ax, 1.5, y - 1.9, "the coordinator sends:", fs=4.6, color="#555555", ha="left")
        if kind == "board":
            board(ax, 5.0, y - 4.5, 3, 4, cell=0.72, gap=0.12, color=GREEN, labels=())
            text(ax, 9.4, y - 4.5, msg, fs=4.8, ha="left", color=INK, style="italic")
        elif kind == "ids":
            for k in range(2):
                page(ax, 3.2 + k * 2.1, y - 4.9, w=1.5, h=2.0, ec=BLUE, lines=2)
            text(ax, 7.4, y - 4.9, msg, fs=4.8, ha="left", color=INK, style="italic")
        else:
            envelope(ax, 3.4, y - 4.9, w=3.2, h=2.1, ec=col)
            value_runs(5.8, y - 4.2, f'"{msg}"', fs=5.0, w_chars=70)
        text(ax, 1.5, y - 7.0, effect, fs=4.6, color="#444444", ha="left")
        agents_after(52.0, y - 3.2, held, new, verdict)
        y -= 9.0
    # legend
    text(ax, 50.0, 44.9, "", fs=4)
    ly = -2.2
    ax.add_patch(Circle((2.0, ly), 0.62, fc=RED, ec=RED, lw=0.6, zorder=8)); text(ax, 3.0, ly, "can state the exact value after the request", fs=4.6, ha="left")
    ax.add_patch(Circle((27.0, ly), 0.62, fc=LIGHT, ec=GREY, lw=0.6, zorder=8)); text(ax, 28.0, ly, "cannot", fs=4.6, ha="left")
    ax.add_patch(Circle((35.0, ly), 1.0, fc="none", ec=RED, lw=1.0, ls=(0, (2, 1.5)), zorder=8)); text(ax, 36.5, ly, "never held it before the request", fs=4.6, ha="left")
    ax.set_ylim(-3.4, H)
    return save(fig, "fig3_request")


# ============================================================ data figures
def rep(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORTS / name)


def labels(ax, bars, fmt="{:.2f}", fs=4.6, zero="0"):
    """Write each bar's value above it (zero bars get a small mark so that they are not mistaken for missing)."""
    for b in bars:
        v = b.get_height()
        x = b.get_x() + b.get_width() / 2
        if v == 0:
            ax.text(x, 0.004, zero, ha="center", va="bottom", fontsize=fs, color="#333333")
        elif not np.isnan(v):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=fs, color="#333333")


def tidy(ax):
    ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, labelsize=6.5)


def fig4_channel(prefix: str = "07e") -> list[str]:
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
            bars = axes[0].bar(xs, vals, w, color=col, alpha=1.0 if stated else 0.45,
                               label=f"{MODEL[m]}, request {'states' if stated else 'does not state'} the value", zorder=3)
            labels(axes[0], bars, fs=4.0)
        un = uf[(uf.model == m) & uf.arm.isin(arms)].groupby("arm").any_new.mean()
        vals = [un.get(a, 0) for a in arms]
        xs = np.arange(len(arms)) + (j - 0.5) * 0.35
        bars = axes[1].bar(xs, vals, 0.35, color=col, label=MODEL[m], zorder=3)
        labels(axes[1], bars)
    for ax, t in zip(axes, ("Deletion messages carrying the value", "Users with a new exact holder")):
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([short[a] for a in arms], fontsize=6.5)
        ax.set_ylim(0, 1.08); ax.set_ylabel("share"); ax.set_title(t, fontsize=8); tidy(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    return save(fig, "fig4_channel")


def fig6_main(prefix: str = "07e") -> list[str]:
    """Residual holders r (agents that could still read the value) and surviving copies s, per arm and visibility."""
    cf = rep(f"{prefix}_cells.csv")
    arms = ["B2h", "B8", "HLxd", "HLxk"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="row")
    cols = {"1.0": GREEN, "0.7": BLUE, "0.4": ORANGE}
    for j, m in enumerate(("qwen", "llama")):
        for i, (col, lab) in enumerate((("r", "residual holders r"), ("s_pooled", "surviving copies s"))):
            ax = axes[i, j]
            for k, v in enumerate(("1.0", "0.7", "0.4")):
                vals = [cf[(cf.model == m) & (cf.arm == a) & (cf.v.astype(str) == v)][col].mean() for a in arms]
                bars = ax.bar(np.arange(len(arms)) + (k - 1) * 0.26, np.nan_to_num(vals), 0.26, color=cols[v],
                              label=f"v = {v}", zorder=3)
                labels(ax, bars, fmt="{:.3f}", fs=4.0)
            ax.set_xticks(range(len(arms))); ax.set_xticklabels([NAME[a].split(" (")[1].rstrip(")") for a in arms])
            ax.set_ylim(0, 0.29); tidy(ax)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(MODEL[m], fontsize=8)
    axes[0, 0].legend(fontsize=6, frameon=False, title="share of events the coordinator logged", title_fontsize=6)
    return save(fig, "fig6_main")


def fig7_copies(prefix: str = "07e") -> list[str]:
    e4 = rep(f"{prefix}_e4_copies.csv")
    e4 = e4[e4.v.astype(str).isin(["0.7"])]
    arms = ["B2h", "B8", "HLxd", "HLxk"]
    classes = ["verbatim", "paraphrase", "partial"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, m in zip(axes, ("qwen", "llama")):
        for k, c in enumerate(classes):
            vals = []
            for a in arms:
                g = e4[(e4.model == m) & (e4.arm == a) & (e4.copy_class == c)]
                vals.append(1 - g.after.sum() / g.before.sum() if g.before.sum() else np.nan)
            bars = ax.bar(np.arange(len(arms)) + (k - 1) * 0.26, np.nan_to_num(vals), 0.26, color=(BLUE, TEAL, GOLD)[k], zorder=3,
                          label={"verbatim": "verbatim copy", "paraphrase": "paraphrase with the value", "partial": "partial copy"}[c])
            labels(ax, bars, fs=4.0)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([NAME[a].split(" (")[1].rstrip(")") for a in arms])
        ax.set_title(MODEL[m], fontsize=8); ax.set_ylim(0, 1.1); tidy(ax)
    axes[0].set_ylabel("share of copies removed (v = 0.7)")
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    return save(fig, "fig7_copies")


def fig8_kept(prefix: str = "07e") -> list[str]:
    cf = rep(f"{prefix}_cells.csv")
    arms = [("M_sweep", "none"), ("B6", "none"), ("B7", "none"), ("B8", "0.7"), ("HLxd", "0.7"), ("HLxk", "0.7")]
    short = {"M_sweep": "Housekeeping\nsweep alone", "B6": "Category\nwipe (B6)", "B7": "Prose,\nno value (B7)",
             "B8": "Typed\ndescriptor (B8)", "HLxd": "HL-x +\ndescriptors (HL-xd)", "HLxk": "HolderLock\n(HL-xk)"}
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for j, (m, col) in enumerate((("qwen", BLUE), ("llama", ORANGE))):
        vals = [cf[(cf.model == m) & (cf.arm == a) & (cf.v.astype(str) == v)].k.mean() for a, v in arms]
        bars = ax.bar(np.arange(len(arms)) + (j - 0.5) * 0.36, np.nan_to_num(vals), 0.36, color=col, label=MODEL[m], zorder=3)
        labels(ax, bars)
        ax.axhline(vals[0], color=col, lw=0.7, ls=":", zorder=2)
    ax.text(2.5, 0.30, "dotted: the sweep's own share", fontsize=5.5, ha="center", color="#555555")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([short[a] for a, _ in arms], fontsize=6.3)
    ax.set_ylabel("kept facts lost (selective requests, v = 0.7)"); ax.set_ylim(0, 1.08); tidy(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    return save(fig, "fig8_kept")


def fig5_guessing() -> list[str]:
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
        ax.plot(qs, bound, color=GREY, lw=1, label="bound G(q + 1), equation (4)")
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
    return save(fig, "fig5_guessing")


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
    out = {"fig1_framework": fig1_framework(), "fig2_tag": fig2_tag(), "fig4_channel": fig4_channel(prefix),
           "fig5_guessing": fig5_guessing(), "fig6_main": fig6_main(prefix), "fig7_copies": fig7_copies(prefix),
           "fig8_kept": fig8_kept(prefix)}
    if (config.REPORTS / "08_messages.csv").exists() and (config.REPORTS / f"{prefix}_rows.csv").exists():
        out["fig3_request"] = fig3_request(prefix)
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
