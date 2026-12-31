import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from mad_study import RULES, holm, paired_p

# Statistics for the paper (figures: ieee_figures.py), from the results/extended_*.csv files of extended_study.py.
# Breiman (2001), Table 2, test set error in %: Adaboost, Forest-RI selection, single input, one tree.
BREIMAN = {"WBC": (3.2, 2.9, 2.7, 6.3), "Glass": (22.0, 20.6, 21.2, 36.9), "Sonar": (15.6, 15.9, 18.0, 31.7),
           "Ionosphere": (6.4, 7.1, 7.5, 12.7), "Vehicle": (23.2, 25.8, 26.4, 33.1), "Ecoli": (14.8, 12.8, 13.0, 24.5)}
DATASETS = ["WBC", "WDBC", "Glass", "Wine", "Iris", "Sonar", "Ionosphere", "Vehicle", "Ecoli", "Heart"]
CONDITIONS = {"base": "5% random flips", "10% flipped": "10% random flips", "20% flipped": "20% random flips",
              "boundary": "5% boundary flips", "entropy": "Entropy splits", "gini2": "Gini, new seed",
              "40 trees": "40 trees", "300 trees": "300 trees", "300 trees, OOB": "300 trees, out-of-bag"}
OTHERS = [r for r in RULES if r != "per-class MAD"]


SHOWN = ["per-class MAD", "per-class MAD, no self", "Fortran measure", "out-of-bag vote", "proximity contrast"]


def load(part):
    return pd.read_csv(f"results/extended_{part}.csv")


def reproduction(acc):
    """Our Gini forest against Breiman's Table 2 on the published (not de-duplicated) data."""
    rows = []
    for n, pub in BREIMAN.items():
        a = acc[acc.dataset == n]
        for col, ref in zip(("selection", "single", "one tree"), pub[1:]):
            v = a[f"gini {col}"].to_numpy() * 100
            se = v.std(ddof=1) / np.sqrt(len(v))
            rows.append({"dataset": n, "setting": col, "ours": v.mean(), "se": se, "breiman": ref, "z": (v.mean() - ref) / se})
    return pd.DataFrame(rows)


def criterion(acc):
    """Paired entropy minus Gini error per dataset, Holm-adjusted over the ten datasets."""
    rows = []
    for n in acc.dataset.unique():
        a = acc[acc.dataset == n]
        d = (a["entropy selection"] - a["gini selection"]).to_numpy() * 100
        rows.append({"dataset": n, "gini": a["gini selection"].mean() * 100, "entropy": a["entropy selection"].mean() * 100,
                     "diff": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)), "ties": np.mean(np.round(d, 9) == 0),
                     "p": paired_p(a["entropy selection"], a["gini selection"])})
    out = pd.DataFrame(rows)
    main = out.dataset.isin(DATASETS)
    out.loc[main, "p holm"] = holm(out.loc[main, "p"])
    return out


def criterion_robustness(acc):
    """Dataset-level entropy minus Gini difference for each forest setting, as published and without duplicates."""
    rows, dedup = [], [f"{n} (dedup)" if f"{n} (dedup)" in set(acc.dataset) else n for n in DATASETS]
    for col in ("selection", "single", "one tree"):
        for version, names in (("as published", DATASETS), ("no duplicates", dedup)):
            m = acc.groupby("dataset")[[f"gini {col}", f"entropy {col}"]].mean().loc[names] * 100
            d = m.iloc[:, 1] - m.iloc[:, 0]
            rows.append({"setting": col, "version": version, "mean diff": d.mean(), "entropy lower in": int((d < 0).sum()),
                         "p": paired_p(d, 0)})
    return pd.DataFrame(rows)


def within_dataset(rec, cond):
    """Each rule against per-class MAD within each dataset (20 paired trials), Holm over all 40 tests."""
    rows = []
    for n in DATASETS:
        q = rec[(rec.condition == cond) & (rec.dataset == n)].pivot_table(index="trial", columns="rule", values="recall@k")
        rows += [{"dataset": n, "rule": r, "diff": (q[r] - q["per-class MAD"]).mean(), "p": paired_p(q[r], q["per-class MAD"])} for r in OTHERS]
    out = pd.DataFrame(rows)
    out["p holm"] = holm(out.p)
    return out


def quota(rec, rho):
    """Trial-level link between the percentile rule's gain and how unevenly the flips fall over the classes."""
    gain = []
    for cond in ("base", "boundary"):
        q = rec[rec.condition == cond].pivot_table(index=["dataset", "trial"], columns="rule", values="recall@k")
        mm = rho.set_index(["dataset", "trial"])[f"mismatch {cond}"]
        gain.append(pd.DataFrame({"gain": q["per-class percentile"] - q["per-class MAD"], "mismatch": mm, "cond": cond}))
    g = pd.concat(gain)
    per = {(n, c): spearmanr(v.gain, v.mismatch).statistic for (n, c), v in g.groupby(["dataset", "cond"])}
    per = pd.Series({k: v for k, v in per.items() if np.isfinite(v)})
    return g.groupby(["cond", "dataset"]).mismatch.mean().unstack(0).loc[DATASETS], per.unstack().reindex(DATASETS), paired_p(per, 0)


def recall_table(rec, cond, metric="recall@k"):
    return rec[rec.condition == cond].pivot_table(index="dataset", columns="rule", values=metric).loc[DATASETS, list(RULES)]


def rule_tests(rec, metric="recall@k"):
    """Dataset-level comparison (n = 10) of each rule with per-class MAD under every condition."""
    rows = []
    for cond in CONDITIONS:
        t = recall_table(rec, cond, metric)
        rank = t.rank(axis=1, ascending=False).mean()
        fr = friedmanchisquare(*[t[r] for r in RULES]).pvalue
        raw = [paired_p(t[r], t["per-class MAD"]) for r in OTHERS]
        p, adj = dict(zip(OTHERS, raw)), dict(zip(OTHERS, holm(raw)))
        for r in RULES:
            rows.append({"condition": cond, "rule": r, "mean": t[r].mean(), "rank": rank[r], "friedman p": fr,
                         "diff": (t[r] - t["per-class MAD"]).mean(), "wins": int((t[r] > t["per-class MAD"] + 1e-9).sum()),
                         "p": p.get(r, np.nan), "p holm": adj.get(r, np.nan)})
    return pd.DataFrame(rows)


def hypotheses(rec, gap):
    """Direct tests of the explanations offered in the paper (dataset level, n = 10)."""
    base, bound = recall_table(rec, "base"), recall_table(rec, "boundary")
    gain = base["per-class percentile"] - base["per-class MAD"]
    gain_b = bound["per-class percentile"] - bound["per-class MAD"]
    med = gap.groupby("dataset").ratio.median()
    ratio = pd.Series({n: med.get(f"{n} (dedup)", med[n]) for n in DATASETS})  # the version used for recovery
    rho = spearmanr(gain, ratio.replace(np.inf, 1e9))
    inbag, oob = recall_table(rec, "300 trees"), recall_table(rec, "300 trees, OOB")
    return {"rho": rho.statistic, "rho p": rho.pvalue, "gain": gain, "gain_b": gain_b, "noise p": paired_p(gain, gain_b),
            "oob": {r: ((inbag[r] - oob[r]).mean(), int((inbag[r] > oob[r]).sum()), paired_p(inbag[r], oob[r])) for r in RULES}}


PAIRS = [("per-class MAD, no self", "per-class MAD"), ("per-class MAD, no self", "per-class percentile"),
         ("Fortran measure", "per-class MAD"), ("proximity contrast", "per-class MAD"),
         ("proximity contrast", "per-class MAD, no self"), ("out-of-bag vote", "per-class MAD, no self")]


def alternatives(alt, cond, pairs=PAIRS):
    """Definitions of the outlier score, and the two scores that use the other classes (n = 10, Holm over the pairs)."""
    t = score_table(alt, cond)
    p = [paired_p(t[a], t[b]) for a, b in pairs]
    return pd.DataFrame([{"condition": cond, "score": a, "against": b, "mean": t[a].mean(), "diff": (t[a] - t[b]).mean(),
                          "wins": int((t[a] > t[b] + 1e-9).sum()), "p": u, "p holm": v} for (a, b), u, v in zip(pairs, p, holm(p))])


def external(alt, cond):
    """Recall@k of cleanlab beside ours; main comparison: its default ranking (self_confidence) against the corrected score."""
    c = pd.read_csv("results/external_cleanlab.csv")
    c = c[c.condition == cond].groupby("dataset")[["self_confidence", "normalized_margin"]].mean()
    return score_table(alt, cond)[["per-class MAD", "per-class MAD, no self"]].join(c)


def score_table(alt, cond=None, metric="recall@k"):
    return (alt if cond is None else alt[alt.condition == cond]).pivot_table(index="dataset", columns="score", values=metric).loc[DATASETS]


if __name__ == "__main__":
    acc, split, gap, rec, rho, alt, oob = (load(p) for p in ("accuracy", "splits", "mad_gap", "recovery", "rho", "alternatives", "oob"))
    rep, crit, tests, auroc, h = reproduction(acc), criterion(acc), rule_tests(rec), rule_tests(rec, "auroc"), hypotheses(rec, gap)
    main = crit[crit.dataset.isin(DATASETS)]
    rm = rho.groupby("dataset")[["rho entropy", "rho gini2"]].mean().loc[DATASETS]
    red = load("redraw")
    red_tab = red.groupby("dataset", sort=False).agg(f1=("F=1", "mean"), f1_se=("F=1", "sem"), selection=("selection", "mean"), sel_se=("selection", "sem"),
                                                    impure_leaves=("impure leaves F=1", "mean"), twins=("twins", "sum"), twins_wrong=("twins wrong", "sum"),
                                                    others=("others", "sum"), others_wrong=("others wrong", "sum"))
    red_tab.iloc[:, :4] *= 100
    ceiling = load("oracle").pivot_table(index="dataset", columns="condition", values="oracle").loc[DATASETS]
    ent = recall_table(rec, "entropy") - recall_table(rec, "base")
    gap_tab = gap.groupby("dataset", sort=False).agg(median=("ratio", "median"), low=("ratio", "min"), high=("ratio", "max"),
                                                    zero_mad=("ratio", lambda v: int(np.isinf(v).sum())), flagged=("flagged >3", "mean"))
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        out = "\n\n".join([
            "1. Gini forest vs Breiman (2001) Table 2, test error %, 100 repetitions\n" + rep.to_string(index=False),
            "2. Entropy vs Gini test error % (selection), paired over 100 repetitions\n" + crit.to_string(index=False)
            + f"\nacross the {len(main)} datasets: mean diff {main['diff'].mean():+.3f}, Wilcoxon p = {wilcoxon(main['diff']).pvalue:.3f}",
            "3. Split disagreement\n" + split.to_string(index=False),
            "4. Between-class MAD ratio, clean labels, 20 seeds\n" + gap_tab.to_string(),
            "5. Rules, recall@k, dataset level (n = 10), Holm over 4 rules\n" + tests.to_string(index=False),
            "6. Rules, AUROC\n" + auroc.to_string(index=False),
            "7. Recall@k per dataset, base\n" + recall_table(rec, "base").to_string()
            + "\n\nboundary\n" + recall_table(rec, "boundary").to_string(),
            f"8. Explanations tested (n = 10)\npercentile gain vs MAD gap: Spearman {h['rho']:.3f}, p = {h['rho p']:.3f}\n"
            f"percentile gain, random {h['gain'].mean():+.3f} vs boundary {h['gain_b'].mean():+.3f}: p = {h['noise p']:.4f}\n"
            "in-bag minus out-of-bag recall (mean, datasets where in-bag is better, p):\n"
            + "\n".join(f"  {r}: {a:+.3f}, {b}/10, p = {p:.4f}" for r, (a, b, p) in h["oob"].items()),
            "9. Criterion effect on outlier scores (Spearman with the Gini forest)\n" + rm.to_string()
            + f"\nmean {rm['rho entropy'].mean():.3f} vs {rm['rho gini2'].mean():.3f}, p = {paired_p(rm['rho entropy'], rm['rho gini2']):.4f}"
            + "\nentropy minus Gini recall@k, mean over datasets (p):\n"
            + "\n".join(f"  {r}: {ent[r].mean():+.3f} ({paired_p(ent[r], 0):.3f})" for r in RULES),
            "10. Redrawing when all drawn features are constant (error %), and Part 1 errors by whether the test row has a copy in training\n"
            + red_tab.to_string(),
            "11. Ceiling on recall@k for any rule that keeps the within-class order\n" + ceiling.to_string()
            + f"\nmean {ceiling.base.mean():.3f} (random), {ceiling.boundary.mean():.3f} (boundary)"])
    mm, per, p_q = quota(rec, rho)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        out += "\n\n" + "\n\n".join([
            "12. Entropy minus Gini, dataset level (n = 10)\n" + criterion_robustness(acc).to_string(index=False),
            *(f"13. Each rule vs per-class MAD within each dataset, {c}, Holm over 40 tests\n" + within_dataset(rec, c)
              .assign(cell=lambda t: t["diff"].map("{:+.3f}".format) + " (" + t["p holm"].map("{:.3f}".format) + ")")
              .pivot(index="dataset", columns="rule", values="cell").loc[DATASETS, OTHERS].to_string() for c in ("base", "boundary")),
            "14. Quota mismatch (0 = flips spread over classes by size)\n" + mm.to_string()
            + f"\nmeans {mm.base.mean():.3f} vs {mm.boundary.mean():.3f}, p = {paired_p(mm.base, mm.boundary):.4f}"
            + "\nSpearman of percentile gain with mismatch over the 20 trials of each dataset\n" + per.to_string()
            + f"\nmean {per.stack().mean():.3f}, negative in {(per.stack() < 0).sum()} of {per.stack().size}, p = {p_q:.4f}",
            "15. Out-of-bag (about 40 trees per pair) vs in-bag with 40 trees, recall@k\n" + "\n".join(
                f"  {r}: {a[r].mean():.3f} vs {b[r].mean():.3f}, in-bag better in {(b[r] > a[r]).sum()}/10, p = {paired_p(a[r], b[r]):.4f}"
                for a, b in [(recall_table(rec, "300 trees, OOB"), recall_table(rec, "40 trees"))] for r in RULES),
            "16. Definitions of the score, recall@k (n = 10), Holm over 6 tests per condition\n"
            + pd.concat([alternatives(alt, c) for c in ("base", "boundary")]).to_string(index=False)
            + "\n\nmeans over datasets\n" + pd.DataFrame({f"{m}, {c}": score_table(alt, c, m).mean() for m in ("recall@k", "auroc")
                                                        for c in ("base", "boundary")}).to_string()
            + "\n\nper dataset, base\n" + score_table(alt, "base")[SHOWN].to_string()
            + "\n\nper dataset, boundary\n" + score_table(alt, "boundary")[SHOWN].to_string(),
            "17. Breiman and Cutler's DNA example: 100 of 2,000 labels switched, mean and SD of 10 trials\n"
            + load("dna").drop(columns="trial").agg(["mean", "std"]).T.to_string(),
            "18. Self-proximity term under out-of-bag proximities (300 trees, 10 trials, random errors)\n"
            + score_table(oob)[["per-class MAD", "per-class MAD, no self"]].to_string()
            + "\nmeans\n" + score_table(oob).mean().to_string()
            + f"\nper-class MAD, with vs without: p = {paired_p(score_table(oob)['per-class MAD'], score_table(oob)['per-class MAD, no self']):.4f}"])
    out += "\n\n19. cleanlab (confident learning) on the same trials, recall@k (n = 10), Holm over 2 tests\n"
    for c in ("base", "boundary"):
        t = external(alt, c)
        p = holm([paired_p(t["self_confidence"], t[r]) for r in ("per-class MAD", "per-class MAD, no self")])
        out += f"\n{c}\n{t.round(3).to_string()}\nmean\n{t.mean().round(4).to_string()}\nself_confidence vs with self p = {p[0]:.4f}, vs without p = {p[1]:.4f}\n"
    c = pd.read_csv("results/external_cleanlab.csv")
    out += "\nDNA\n" + c[c.dataset == "DNA"][["flagged", "flagged switched", "self_confidence", "normalized_margin"]].mean().to_string()
    out += "\n\n20. Independent check: scikit-learn forests, separate scoring code, new seeds, recall@k (n = 10)\n"
    ind = pd.read_csv("results/external_independent.csv")
    for s, g in ind.groupby("setting", sort=False):
        m = g.groupby("dataset")[["with", "without"]].mean()
        d = (m["without"] - m["with"]).round(9)
        out += f"{s:13s} {m['with'].mean():.3f} -> {m['without'].mean():.3f}, better {(d > 0).sum()}, worse {(d < 0).sum()}, p = {paired_p(m['without'], m['with']):.4f}\n"
    out = out.rstrip()
    print(out)
    with open("results/extended_study.txt", "w", encoding="utf-8") as fh:
        fh.write(out + "\n")
