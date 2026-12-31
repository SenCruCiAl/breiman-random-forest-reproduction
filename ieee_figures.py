import math
import os
import pandas as pd
import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from extended_analysis import BREIMAN, DATASETS, external, load, reproduction, score_table

# Figures of the IEEE-format paper, drawn as vector PDF with ReportLab (no matplotlib) from results/extended_*.csv.
# IEEE style: one column 3.5 in or two columns 7.16 in wide, 8 pt Times, boxed axes, inward ticks, "Quantity (unit)"
# labels, and marker shapes that still separate the series in greyscale.
# shortcut: Times New Roman is read from the Windows font folder, set TIMES_FONT_DIR elsewhere on Linux or macOS.
FONTS = os.environ.get("TIMES_FONT_DIR", "C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Times", f"{FONTS}/times.ttf"))
ONE, TWO = 3.5 * 72, 7.16 * 72
BLACK, BLUE, ORANGE, GREY, LIGHT = (HexColor(c) for c in ("#000000", "#1f5fbf", "#d9541e", "#7a7a7a", "#d4d4d4"))


class Figure:
    def __init__(self, name, width, height):
        self.path = f"figures/ieee_{name}"
        self.c = Canvas(self.path + ".pdf", pagesize=(width, height))
        self.c.setTitle(name)

    def save(self):
        self.c.save()
        with pymupdf.open(self.path + ".pdf") as pdf:
            pdf[0].get_pixmap(dpi=600).save(self.path + ".png")
        print("saved", self.path)

    def text(self, x, y, s, align="left", size=8, color=BLACK):
        self.c.setFillColor(color)
        self.c.setFont("Times", size)
        {"left": self.c.drawString, "right": self.c.drawRightString, "center": self.c.drawCentredString}[align](x, y, s)

    def line(self, x1, y1, x2, y2, color=BLACK, width=0.5, dash=()):
        self.c.setStrokeColor(color)
        self.c.setLineWidth(width)
        self.c.setDash(*dash)
        self.c.line(x1, y1, x2, y2)
        self.c.setDash()

    def marker(self, x, y, shape, color=BLACK, filled=True, r=2.6):
        c = self.c
        c.setStrokeColor(color)
        c.setFillColor(color if filled else HexColor("#ffffff"))
        c.setLineWidth(0.8)
        if shape == "circle":
            c.circle(x, y, r, fill=1)
        elif shape == "tick":
            c.setLineWidth(1.4)
            c.line(x, y - 4, x, y + 4)
        else:
            pts = {"square": [(-.9, -.9), (.9, -.9), (.9, .9), (-.9, .9)],
                   "diamond": [(0, -1.3), (1.3, 0), (0, 1.3), (-1.3, 0)]}[shape]
            p = c.beginPath()
            p.moveTo(x + pts[0][0] * r, y + pts[0][1] * r)
            for a, b in pts[1:]:
                p.lineTo(x + a * r, y + b * r)
            p.close()
            c.drawPath(p, fill=1)

    def legend(self, x, y, items, offsets):
        for dx, (shape, color, filled, label) in zip(offsets, items):
            self.marker(x + dx, y + 2.6, shape, color, filled)
            self.text(x + dx + 6, y, label)


class Axes:
    """Boxed plot area. `rows` puts named categories on the y axis, first at the top."""

    def __init__(self, fig, box, xlim, xticks, xlabel, ylim=None, yticks=(), ylabel=None, rows=None, logx=False, logy=False, fmt="%g"):
        self.fig, (self.x0, self.y0, self.x1, self.y1) = fig, box
        self.fx, self.fy = math.log10 if logx else float, math.log10 if logy else float
        self.xlim, self.ylim = xlim, ylim or (len(rows) - 0.4, -0.6)
        for t in xticks:
            x = self.x(t)
            for y, d in ((self.y0, 3), (self.y1, -3)):
                fig.line(x, y, x, y + d)
            fig.text(x, self.y0 - 9, fmt % t, "center")
        for i, t in enumerate(rows if rows else yticks):
            y = self.y(i if rows else t)
            if rows:
                fig.line(self.x0, y, self.x1, y, LIGHT, 0.4)
            else:
                for x, d in ((self.x0, 3), (self.x1, -3)):
                    fig.line(x, y, x + d, y)
            fig.text(self.x0 - 4, y - 2.6, t if rows else fmt % t, "right")
        fig.text((self.x0 + self.x1) / 2, self.y0 - 20, xlabel, "center")
        if ylabel:
            fig.c.saveState()
            fig.c.translate(self.x0 - 20, (self.y0 + self.y1) / 2)
            fig.c.rotate(90)
            fig.text(0, 0, ylabel, "center")
            fig.c.restoreState()

    def x(self, v):
        a, b = map(self.fx, self.xlim)
        return self.x0 + (self.fx(v) - a) / (b - a) * (self.x1 - self.x0)

    def y(self, v):
        a, b = map(self.fy, self.ylim)
        return self.y0 + (self.fy(v) - a) / (b - a) * (self.y1 - self.y0)

    def vline(self, v, color=BLACK):
        self.fig.line(self.x(v), self.y0, self.x(v), self.y1, color, 0.7, (3, 2))

    def frame(self):
        self.fig.c.setStrokeColor(BLACK)
        self.fig.c.setLineWidth(0.6)
        self.fig.c.rect(self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)


def fig_reproduction(rep):
    f = Figure("reproduction", ONE, 178)
    ax = Axes(f, (34, 28, ONE - 6, 172), (0, 42), range(0, 41, 10), "Test error in Breiman (2001), Table 2 (%)",
              (0, 42), range(0, 41, 10), "Test error in this study (%)")
    f.line(ax.x(0), ax.y(0), ax.x(42), ax.y(42), GREY, 0.7, (3, 2))
    kinds = {"selection": ("circle", BLUE, True, "Forest, F selected"), "single": ("diamond", ORANGE, False, "Forest, F = 1"),
             "one tree": ("square", BLACK, False, "One tree")}
    for r in rep.itertuples():
        x = ax.x(r.breiman)
        f.line(x, ax.y(r.ours - 2 * r.se), x, ax.y(r.ours + 2 * r.se), kinds[r.setting][1], 0.7)
        f.marker(x, ax.y(r.ours), *kinds[r.setting][:3])
    miss = rep[(rep.dataset == "Ecoli") & (rep.setting == "single")].iloc[0]
    f.text(ax.x(miss.breiman) - 5, ax.y(miss.ours) + 5, "Ecoli, F = 1", "right")
    for i, (shape, color, filled, label) in enumerate(kinds.values()):
        f.marker(ax.x(27), ax.y(11 - 4 * i) + 2.6, shape, color, filled)
        f.text(ax.x(27) + 7, ax.y(11 - 4 * i), label)
    ax.frame()
    f.save()


def fig_leakage(redraw):
    s = redraw[redraw.dataset == "WBC"][["twins", "twins wrong", "others", "others wrong"]].sum()
    d = redraw[redraw.dataset == "WBC (dedup)"][["others", "others wrong"]].sum()
    bars = [("Copy in training set", s["twins wrong"], s["twins"], GREY),
            ("All test records", s["twins wrong"] + s["others wrong"], s["twins"] + s["others"], GREY),
            ("No copy in training set", s["others wrong"], s["others"], BLUE),
            ("Copies removed first", d["others wrong"], d["others"], BLUE)]
    f = Figure("leakage", ONE, 112)
    ax = Axes(f, (88, 28, ONE - 6, 106), (0, 7), range(8), "Test error on WBC (%)", rows=[b[0] for b in bars])
    for i, (_, wrong, n, color) in enumerate(bars):
        v = 100 * wrong / n
        f.c.setFillColor(color)
        f.c.rect(ax.x0, ax.y(i) - 5, ax.x(v) - ax.x0, 10, stroke=0, fill=1)
        f.text(ax.x(v) + 4, ax.y(i) - 2.6, f"{v:.2f}  ({int(wrong):,}/{int(n):,})")
    ax.frame()
    f.save()


def fig_splits(splits):
    t = splits.set_index("dataset").loc[DATASETS, ["disagree", "disagree n<10", "disagree n>=50"]] * 100
    t = t.sort_values("disagree", ascending=False)
    f = Figure("splits", ONE, 176)
    ax = Axes(f, (50, 28, ONE - 6, 158), (0, 50), range(0, 51, 10), "Nodes where Gini and entropy choose different splits (%)",
              rows=list(t.index))
    ax.vline(2)
    for i, (every, small, large) in enumerate(t.to_numpy()):
        f.line(ax.x(small), ax.y(i), ax.x(large), ax.y(i), GREY, 0.9)
        f.marker(ax.x(small), ax.y(i), "square", BLACK, False)
        f.marker(ax.x(large), ax.y(i), "diamond", ORANGE)
        f.marker(ax.x(every), ax.y(i), "circle", BLUE)
    f.legend(54, 165, [("square", BLACK, False, "n < 10"), ("circle", BLUE, True, "All nodes"), ("diamond", ORANGE, True, "n \u2265 50")],
             (0, 42, 94))
    f.line(190, 167.6, 202, 167.6, BLACK, 0.7, (3, 2))
    f.text(205, 165, "2%")
    ax.frame()
    f.save()


def fig_mechanism(dna):
    """Why the self term matters: 1 / (1 + S) goes flat for small S, 1 / S does not (S from one DNA forest)."""
    f = Figure("mechanism", ONE, 172)
    ax = Axes(f, (36, 28, ONE - 8, 142), (0.01, 10), (.01, .1, 1, 10), "Sum of squared same-class proximities, S (log scale)",
              (0.05, 200), (.1, 1, 10, 100), "Score / class size", logx=True, logy=True)
    for shift, color in ((1, BLACK), (0, BLUE)):
        pts = [10 ** (-2 + 3 * i / 90) for i in range(91)]
        for a, b in zip(pts, pts[1:]):
            f.line(ax.x(a), ax.y(1 / (shift + a)), ax.x(b), ax.y(1 / (shift + b)), color, 1.1)
    f.text(ax.x(.013), ax.y(1.25), "With self-proximity, 1/(1 + S)")
    f.text(ax.x(.05), ax.y(28), "Without, 1/S", color=BLUE)
    for name, sel, shape, color, filled, y in (("Switched labels", dna.switched, "diamond", ORANGE, True, .2),
                                               ("Correct labels", ~dna.switched, "square", BLACK, False, .1)):
        lo, mid, hi = dna.S[sel].quantile([.1, .5, .9])
        f.line(ax.x(max(lo, .01)), ax.y(y), ax.x(hi), ax.y(y), color, 0.9)
        f.marker(ax.x(mid), ax.y(y), shape, color, filled)
    f.legend(58, 152, [("diamond", ORANGE, True, "Switched labels"), ("square", BLACK, False, "Correct labels")], (0, 78))
    ax.frame()
    f.save()


SERIES = [("per-class MAD", "square", BLACK, False, "Outlier score with self-proximity"),
          ("per-class MAD, no self", "circle", BLUE, True, "Without self-proximity"),
          ("out-of-bag vote", "diamond", ORANGE, True, "Out-of-bag vote")]


def fig_recovery(alt, oracle):
    f = Figure("recovery", TWO, 190)
    panels = (("base", "(a) Random label errors"), ("boundary", "(b) Label errors near the class boundary"))
    for (cond, title), x0 in zip(panels, (48, 304)):
        t = score_table(alt, cond)
        top = oracle[oracle.condition == cond].groupby("dataset").oracle.mean()
        ax = Axes(f, (x0, 40, x0 + 204, 172), (0, 1), (0, .2, .4, .6, .8, 1), "Recall@k (share of wrong labels found)",
                  rows=DATASETS, fmt="%.1f")
        for i, n in enumerate(DATASETS):
            a, b = t.loc[n, "per-class MAD"], t.loc[n, "per-class MAD, no self"]
            f.line(ax.x(a), ax.y(i), ax.x(b), ax.y(i), BLUE, 1.1)
            f.marker(ax.x(top[n]), ax.y(i), "tick", GREY)
            for col, shape, color, filled, _ in SERIES[::-1]:
                f.marker(ax.x(t.loc[n, col]), ax.y(i), shape, color, filled)
        f.text((ax.x0 + ax.x1) / 2, 178, title, "center")
        ax.frame()
    f.legend(42, 5, [s[1:] for s in SERIES] + [("tick", GREY, True, "Ceiling for within-class orders")], (0, 136, 238, 324))
    f.save()


def fig_rules(alt, oracle):
    rows = [("per-class log-MAD", "Log-MAD"), ("per-class IQR", "IQR"), ("per-class MAD", "MAD (Breiman)"), ("global MAD", "No class scaling"),
            ("per-class percentile", "Percentile"), ("Fortran measure", "Fortran version"), ("out-of-bag vote", "Out-of-bag vote"),
            ("proximity contrast", "Proximity contrast"), ("self_confidence", "Confident learning")]
    f = Figure("rules", ONE, 172)
    ax = Axes(f, (76, 28, ONE - 8, 155), (0.4, 0.8), (.4, .5, .6, .7, .8), "Mean recall@k over ten datasets, random errors",
              rows=[r[1] for r in rows], fmt="%.1f")
    f.line(ax.x0, ax.y(4.5), ax.x1, ax.y(4.5), GREY, 0.7, (1, 2))
    ax.vline(oracle[oracle.condition == "base"].groupby("dataset").oracle.mean().mean())
    m = pd.concat([score_table(alt, "base"), external(alt, "base")[["self_confidence"]]], axis=1).mean()
    for i, (col, _) in enumerate(rows):
        if i < 5:
            f.line(ax.x(m[col]), ax.y(i), ax.x(m[col + ", no self"]), ax.y(i), BLUE, 1.1)
            f.marker(ax.x(m[col + ", no self"]), ax.y(i), "circle", BLUE)
            f.marker(ax.x(m[col]), ax.y(i), "square", BLACK, False)
        else:
            f.marker(ax.x(m[col]), ax.y(i), "diamond", ORANGE)
    f.legend(40, 162, [("square", BLACK, False, "With self"), ("circle", BLUE, True, "Without self"), ("diamond", ORANGE, True, "Other scores")],
             (0, 47, 104))
    f.line(205, 164.6, 217, 164.6, BLACK, 0.7, (3, 2))
    f.text(220, 162, "Ceiling")
    ax.frame()
    f.save()


if __name__ == "__main__":
    assert set(BREIMAN) <= set(DATASETS)
    alt, oracle = load("alternatives"), load("oracle")
    fig_reproduction(reproduction(load("accuracy")))
    fig_leakage(load("redraw"))
    fig_splits(load("splits"))
    fig_mechanism(load("dna_scores"))
    fig_recovery(alt, oracle)
    fig_rules(alt, oracle)
