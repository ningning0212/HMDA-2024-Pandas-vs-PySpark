"""Lender-level diagnostics that answer three reviewer questions.  Reads existing pipeline outputs only; no new data.

  1. Representativeness of the predictive extension: which lenders and how many decisions does the population filter remove?
  2. Why is the median O/E (about 0.50) so far from the decision-weighted mean (about 0.99)?
  3. How can unusual lenders be screened without testing every lender separately?

Inputs (all produced by run.py): outputs/pandas/tables/q2_lender_table.csv, outputs/pandas/raw/rb_baseline_cube_lender.csv,
outputs/pandas/raw/rb_exclude_lenders_with_exempt_values_cube_lender.csv, outputs/compare/tables/pred_lender_oe.csv.
Outputs: outputs/compare/tables/q2x_*.csv, outputs/tables_report/extra_macros.tex, outputs/figures/fig_q2b_screening.{pdf,png}.

Usage (from the repository root):  python scripts/lender_diagnostics.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OKABE = {"blue": "#0072B2", "orange": "#E69F00", "vermillion": "#D55E00", "sky": "#56B4E9", "grey": "#888888"}
Z95, Z998 = 1.96, 3.09


def wquantile(x: np.ndarray, w: np.ndarray, p: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, p)])


def fmt_int(v) -> str:
    return f"{int(round(v)):,}"


def main(root: Path) -> None:
    out_t = root / "outputs" / "compare" / "tables"
    out_f = root / "outputs" / "figures"
    out_r = root / "outputs" / "tables_report"
    for d in (out_t, out_f, out_r):
        d.mkdir(parents=True, exist_ok=True)
    M: dict[str, str] = {}          # LaTeX macros

    q = pd.read_csv(root / "outputs/pandas/tables/q2_lender_table.csv", dtype={"lei": str}, keep_default_na=False, na_values=[""])
    el = q[q["eligible"] == 1].copy()
    tot_dec = q["n_decided"].sum()

    # ------------------------------------------------------------------ 1. predictive representativeness
    raw = root / "outputs/pandas/raw"
    base = pd.read_csv(raw / "rb_baseline_cube_lender.csv", dtype={"lei": str, "loan_type": str, "loan_purpose": str, "lien_status": str})
    kept_cube = pd.read_csv(raw / "rb_exclude_lenders_with_exempt_values_cube_lender.csv", dtype={"lei": str})
    L = base.groupby("lei")[["is_decided", "is_denied"]].sum()
    L["kept"] = L.index.isin(set(kept_cube["lei"]))
    L = L.join(q.set_index("lei")[["respondent_name", "agency_code"]])
    rows = []
    for name, g in (("Lenders kept in predictive population", L[L["kept"]]), ("Lenders removed (any Exempt value)", L[~L["kept"]])):
        rows.append({"group": name, "lenders": len(g), "share_of_lenders": len(g) / len(L), "decided": int(g["is_decided"].sum()),
                     "share_of_decided": g["is_decided"].sum() / L["is_decided"].sum(),
                     "denial_rate": g["is_denied"].sum() / g["is_decided"].sum(),
                     "median_decided_per_lender": g["is_decided"].median(), "p90_decided_per_lender": g["is_decided"].quantile(.9),
                     "largest_lender_decided": int(g["is_decided"].max())})
    cov = pd.DataFrame(rows)
    cov.to_csv(out_t / "q2x_pred_coverage.csv", index=False)
    rem, kep = L[~L["kept"]], L[L["kept"]]
    top10 = L.nlargest(10, "is_decided")
    top50 = L.nlargest(50, "is_decided")
    elig_removed = int(((~L["kept"]) & L.index.isin(el["lei"])).sum())
    M.update({
        "XRemLenders": fmt_int(len(rem)), "XRemLendShare": f"{100 * len(rem) / len(L):.1f}",
        "XRemDecShare": f"{100 * rem['is_decided'].sum() / L['is_decided'].sum():.1f}",
        "XRemDenial": f"{100 * rem['is_denied'].sum() / rem['is_decided'].sum():.1f}",
        "XKeptDenial": f"{100 * kep['is_denied'].sum() / kep['is_decided'].sum():.1f}",
        "XRemMedian": fmt_int(rem["is_decided"].median()), "XKeptMedian": fmt_int(kep["is_decided"].median()),
        "XRemMax": fmt_int(rem["is_decided"].max()),
        "XTopTenRemoved": str(int((~top10["kept"]).sum())), "XTopFiftyRemoved": str(int((~top50["kept"]).sum())),
        "XEligRemoved": fmt_int(elig_removed), "XEligTotal": fmt_int(len(el)),
        "XRemBankShare": "",
    })
    ag = L.assign(agency=L["agency_code"].astype("string")).groupby(["agency", "kept"]).agg(lenders=("is_decided", "size"), decided=("is_decided", "sum")).reset_index()
    ag.to_csv(out_t / "q2x_pred_removed_by_agency.csv", index=False)
    # removed share of lenders among depository (agency 1,2,3,5) vs HUD-supervised mortgage companies (7) and CFPB (9)
    dep = L[L["agency_code"].astype(str).isin(["1", "2", "3", "5"])]
    M["XRemDepShare"] = f"{100 * (~dep['kept']).mean():.0f}"
    mc = L[L["agency_code"].astype(str).isin(["7", "9"])]
    M["XRemMcShare"] = f"{100 * (~mc['kept']).mean():.1f}"
    M.pop("XRemBankShare")
    # test lenders (from the predictive step)
    pl = pd.read_csv(root / "outputs/compare/tables/pred_lender_oe.csv", dtype={"lei": str})
    tl = L[L.index.isin(pl["lei"])]
    M["XTestLenders"] = fmt_int(len(tl))
    M["XTestDecShare"] = f"{100 * tl['is_decided'].sum() / L['is_decided'].sum():.1f}"
    M["XTestMedian"] = fmt_int(tl["is_decided"].median())
    M["XTestInTopFifty"] = str(int(top50.index.isin(pl["lei"]).sum()))

    # ------------------------------------------------------------------ 2. median O/E 0.50 versus weighted mean 0.99
    w = el["n_decided"].to_numpy(float)
    oe = el["oe_ratio"].to_numpy(float)
    O, E = el["n_denied"].to_numpy(float), el["expected"].to_numpy(float)
    below = oe < 1
    summ = {
        "eligible_lenders": len(el), "mean_oe_unweighted": oe.mean(), "median_oe": np.median(oe),
        "mean_oe_weighted_by_decisions": np.average(oe, weights=w), "weighted_median_oe": wquantile(oe, w, .5),
        "pooled_oe_eligible": O.sum() / E.sum(), "pooled_oe_all_lenders": q["n_denied"].sum() / q["expected"].sum(),
        "share_lenders_oe_below_1": below.mean(), "share_decisions_in_lenders_oe_below_1": w[below].sum() / w.sum(),
        "share_lenders_oe_below_half": (oe < .5).mean(),
    }
    pd.DataFrame([summ]).to_csv(out_t / "q2x_oe_summary.csv", index=False)
    el["size_quintile"] = pd.qcut(el["n_decided"], 5, labels=["Q1 (smallest)", "Q2", "Q3", "Q4", "Q5 (largest)"])
    qt = el.groupby("size_quintile", observed=True).agg(lenders=("lei", "size"), min_decided=("n_decided", "min"), max_decided=("n_decided", "max"),
                                                       decided=("n_decided", "sum"), observed=("n_denied", "sum"), expected=("expected", "sum"),
                                                       median_oe=("oe_ratio", "median"), median_raw_rate=("denial_rate", "median")).reset_index()
    qt["share_of_decisions"] = qt["decided"] / qt["decided"].sum()
    qt["pooled_oe"] = qt["observed"] / qt["expected"]
    qt.to_csv(out_t / "q2x_oe_by_size_quintile.csv", index=False)
    ag2 = el.assign(agency=el["agency_code"].astype("string")).groupby("agency").agg(lenders=("lei", "size"), decided=("n_decided", "sum"),
          observed=("n_denied", "sum"), expected=("expected", "sum"), median_oe=("oe_ratio", "median")).reset_index()
    ag2["pooled_oe"] = ag2["observed"] / ag2["expected"]
    ag2["share_of_decisions"] = ag2["decided"] / ag2["decided"].sum()
    ag2.to_csv(out_t / "q2x_oe_by_agency.csv", index=False)
    M.update({
        "XOEMean": f"{summ['mean_oe_unweighted']:.2f}", "XOEMedian": f"{summ['median_oe']:.2f}",
        "XOEWmean": f"{summ['mean_oe_weighted_by_decisions']:.2f}", "XOEWmedian": f"{summ['weighted_median_oe']:.2f}",
        "XOEPooledAll": f"{summ['pooled_oe_all_lenders']:.2f}",
        "XShareLendBelow": f"{100 * summ['share_lenders_oe_below_1']:.0f}", "XShareDecBelow": f"{100 * summ['share_decisions_in_lenders_oe_below_1']:.0f}",
        "XQsmallPooled": f"{qt.iloc[0]['pooled_oe']:.2f}", "XQlargePooled": f"{qt.iloc[-1]['pooled_oe']:.2f}",
        "XQlargeDecShare": f"{100 * qt.iloc[-1]['share_of_decisions']:.0f}", "XQsmallMaxDec": fmt_int(qt.iloc[0]["max_decided"]),
        "XQlargeMinDec": fmt_int(qt.iloc[-1]["min_decided"]),
    })

    # ------------------------------------------------------------------ 3. screening criteria
    z = (O - E) / np.sqrt(E)
    lo, hi = np.percentile(z, [10, 90])
    phi = float(np.mean(np.clip(z, lo, hi) ** 2))                    # Spiegelhalter (2005) multiplicative overdispersion, winsorised
    za = z / np.sqrt(phi)
    y, v = np.log((O + .5) / E), 1 / (O + .5)                          # random-effects (DerSimonian-Laird) on log O/E
    wfe = 1 / v
    ybar = np.sum(wfe * y) / wfe.sum()
    Q = np.sum(wfe * (y - ybar) ** 2)
    k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (wfe.sum() - np.sum(wfe ** 2) / wfe.sum()))
    wre = 1 / (v + tau2)
    zre = (y - np.sum(wre * y) / wre.sum()) / np.sqrt(v + tau2)
    excess = O - E
    material = (np.abs(excess) >= 100) & ((oe >= 2) | (oe <= .5))
    both = (np.abs(zre) > Z998) & material
    absx = np.sort(np.abs(excess))[::-1]
    crit = [
        ("Poisson 95% interval excludes 1 (Garwood), every lender", int(el["oe_above_1"].sum() + el["oe_below_1"].sum()),
         int(el["oe_above_1"].sum()), int(el["oe_below_1"].sum())),
        (f"Overdispersion-adjusted funnel, 95% limits (phi = {phi:.1f})", int((np.abs(za) > Z95).sum()), int((za > Z95).sum()), int((za < -Z95).sum())),
        (f"Overdispersion-adjusted funnel, 99.8% limits", int((np.abs(za) > Z998).sum()), int((za > Z998).sum()), int((za < -Z998).sum())),
        (f"Random-effects z, 99.8% (tau = {np.sqrt(tau2):.2f})", int((np.abs(zre) > Z998).sum()), int((zre > Z998).sum()), int((zre < -Z998).sum())),
        ("Material: |O-E| >= 100 denials and O/E outside 0.5-2", int(material.sum()), int((material & (excess > 0)).sum()), int((material & (excess < 0)).sum())),
        ("Random-effects 99.8% AND material", int(both.sum()), int((both & (excess > 0)).sum()), int((both & (excess < 0)).sum())),
    ]
    ct = pd.DataFrame(crit, columns=["criterion", "lenders_flagged", "flagged_high", "flagged_low"])
    ct["share_of_eligible"] = ct["lenders_flagged"] / len(el)
    ct.to_csv(out_t / "q2x_screening_criteria.csv", index=False)
    conc = {"abs_excess_total": absx.sum(), "top20_share": absx[:20].sum() / absx.sum(), "top50_share": absx[:50].sum() / absx.sum(),
            "top100_share": absx[:100].sum() / absx.sum(), "phi": phi, "tau": np.sqrt(tau2), "Q": Q, "df": k - 1, "I2": 1 - (k - 1) / Q,
            "variance_share_between_lender_median_size": tau2 / (tau2 + np.median(v)), "pearson_z_sd": z.std(ddof=1),
            "spearman_o_e_vs_log_size": stats.spearmanr(np.log(w), oe)[0]}
    pd.DataFrame([conc]).to_csv(out_t / "q2x_screening_summary.csv", index=False)
    M.update({
        "XPoissonFlag": fmt_int(ct.iloc[0]["lenders_flagged"]), "XPoissonFlagShare": f"{100 * ct.iloc[0]['share_of_eligible']:.0f}",
        "XPhi": f"{phi:.0f}", "XFunnelNinetyFive": fmt_int(ct.iloc[1]["lenders_flagged"]), "XFunnelNinetyFiveShare": f"{100 * ct.iloc[1]['share_of_eligible']:.0f}",
        "XFunnel": fmt_int(ct.iloc[2]["lenders_flagged"]), "XFunnelShare": f"{100 * ct.iloc[2]['share_of_eligible']:.1f}",
        "XFunnelHigh": fmt_int(ct.iloc[2]["flagged_high"]), "XFunnelLow": fmt_int(ct.iloc[2]["flagged_low"]),
        "XRE": fmt_int(ct.iloc[3]["lenders_flagged"]), "XMaterial": fmt_int(ct.iloc[4]["lenders_flagged"]), "XBoth": fmt_int(ct.iloc[5]["lenders_flagged"]),
        "XBothHigh": fmt_int(ct.iloc[5]["flagged_high"]), "XBothLow": fmt_int(ct.iloc[5]["flagged_low"]),
        "XTau": f"{np.sqrt(tau2):.2f}", "XIsq": f"{100 * conc['I2']:.1f}", "XVarShare": f"{100 * conc['variance_share_between_lender_median_size']:.0f}",
        "XTwentyShare": f"{100 * conc['top20_share']:.0f}", "XFiftyShare": f"{100 * conc['top50_share']:.0f}", "XHundredShare": f"{100 * conc['top100_share']:.0f}",
        "XPearsonSD": f"{conc['pearson_z_sd']:.0f}",
    })

    # predictive-model residual O/E on the same test lenders (descriptive, from step 11)
    pe = pl[pl["eligible"] == 1].merge(el[["lei", "oe_ratio"]].rename(columns={"oe_ratio": "oe_product"}), on="lei", how="left")
    pe = pe[pe["oe_product"].notna()]
    pm = {"test_lenders_eligible": len(pe), "median_oe_model": pe["oe_ratio"].median(), "median_oe_product_only": pe["oe_product"].median(),
          "spearman_model_vs_product": stats.spearmanr(pe["oe_ratio"], pe["oe_product"])[0],
          "poisson_flag_share_model": float((pe["unusual_high"] + pe["unusual_low"]).mean())}
    pd.DataFrame([pm]).to_csv(out_t / "q2x_model_residual_oe.csv", index=False)
    M["XAboveFive"] = str(int((oe > 5).sum()))
    M.update({"XModelN": fmt_int(pm["test_lenders_eligible"]), "XModelMedian": f"{pm['median_oe_model']:.2f}",
              "XProdMedianSame": f"{pm['median_oe_product_only']:.2f}", "XModelRho": f"{pm['spearman_model_vs_product']:.2f}",
              "XModelPoissonShare": f"{100 * pm['poisson_flag_share_model']:.0f}"})

    # agency summary macros and split sizes
    pa = ag2.set_index("agency")["pooled_oe"]
    dep_vals = [pa[a] for a in ("1", "2", "3", "5") if a in pa.index]
    M.update({"XAgDepMin": f"{min(dep_vals):.2f}", "XAgDepMax": f"{max(dep_vals):.2f}",
              "XAgHUD": f"{pa.get('7', np.nan):.2f}", "XAgCFPB": f"{pa.get('9', np.nan):.2f}"})
    sp = pd.read_csv(out_t / "pred_split_summary.csv")
    M["XKeptLenders"] = fmt_int(len(kep))
    M["XSplitLenders"] = fmt_int(sp["lenders"].sum())

    # ready-made LaTeX tables
    def _pct(x, d=1):
        return f"{100 * x:.{d}f}\\%"
    names = ["Poisson 95\\% interval (Garwood), each lender", "Funnel, 95\\% limits, overdispersion-adjusted",
             "Funnel, 99.8\\% limits, overdispersion-adjusted", "Random-effects $z$, 99.8\\%",
             "Material: $|O-E|\\ge100$ and O/E outside 0.5--2", "Random-effects 99.8\\% and material"]
    tl_ = [r"\begin{table*}[t]", r"\caption{Criteria for flagging unusual lenders among \XEligTotal{} eligible lenders. ``Above'' and ``below'' refer to O/E.}",
           r"\label{tab:screen}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
           r"Criterion & Flagged (share) & Above & Below\\", r"\midrule"]
    for nm, (_, r) in zip(names, ct.iterrows()):
        tl_.append(f"{nm} & {int(r['lenders_flagged']):,} ({_pct(r['share_of_eligible'])}) & {int(r['flagged_high']):,} & {int(r['flagged_low']):,}\\\\")
    tl_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out_r / "table_q2x_screening.tex").write_text("\n".join(tl_) + "\n")
    tp = [r"\begin{table*}[t]", r"\caption{Lenders kept and removed by the Exempt-lender filter of the predictive population (all decided applications of the lender).}",
          r"\label{tab:predcov}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"Group & Lenders & Decisions & Denial & Median & Largest\\", r"\midrule"]
    for nm, (_, r) in zip(("Retained", "Removed"), cov.iterrows()):
        tp.append(f"{nm} & {int(r['lenders']):,} ({_pct(r['share_of_lenders'])}) & {int(r['decided']):,} ({_pct(r['share_of_decided'])}) & "
                  f"{_pct(r['denial_rate'])} & {int(round(r['median_decided_per_lender'])):,} & {int(r['largest_lender_decided']):,}\\\\")
    tp += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out_r / "table_pred_coverage.tex").write_text("\n".join(tp) + "\n")

    # ------------------------------------------------------------------ macros + figure
    lines = ["% Generated by scripts/lender_diagnostics.py; do not edit by hand."]
    lines += [rf"\newcommand{{\{k_}}}{{{v_}}}" for k_, v_ in sorted(M.items())]
    (out_r / "extra_macros.tex").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), constrained_layout=True)
    # a: pooled O/E and share of decisions by lender-size quintile
    ax = axs[0]
    x = np.arange(len(qt))
    ax.bar(x, qt["pooled_oe"], color=OKABE["blue"], width=0.65)
    ax.axhline(1, color="black", lw=0.7, ls=":")
    for i, r in qt.iterrows():
        ax.text(i, r["pooled_oe"] + 0.03, f"{100 * r['share_of_decisions']:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\nsmall", "Q2", "Q3", "Q4", "Q5\nlarge"])
    ax.set_xlabel("Lender size quintile\n(label = share of all decisions)")
    ax.set_ylabel("Pooled O/E (sum O / sum E)")
    ax.set_ylim(0, 1.45)
    ax.set_title("a", loc="left", fontweight="bold")
    # b: funnel plot
    ax = axs[1]
    flag_hi, flag_lo = za > Z998, za < -Z998
    ax.scatter(E[~(flag_hi | flag_lo)], oe[~(flag_hi | flag_lo)], s=4, color=OKABE["grey"], lw=0, alpha=.6)
    ax.scatter(E[flag_hi], oe[flag_hi], s=7, color=OKABE["vermillion"], lw=0)
    ax.scatter(E[flag_lo], oe[flag_lo], s=7, color=OKABE["sky"], lw=0)
    xs = np.logspace(np.log10(E.min()), np.log10(E.max()), 200)
    for kk, ls_, col, lab in ((Z998, "-", "black", "99.8%, overdispersion-adjusted"), (Z95, "--", OKABE["orange"], "95%, Poisson only")):
        s_ = np.sqrt((phi if ls_ == "-" else 1.0) / xs)
        ax.plot(xs, 1 + kk * s_, ls=ls_, color=col, lw=0.9, label=lab)
        ax.plot(xs, np.clip(1 - kk * s_, 0, None), ls=ls_, color=col, lw=0.9)
    ax.axhline(1, color="black", lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 5)
    ax.set_xlabel("Expected denials E\n(log scale)")
    ax.set_ylabel("Observed / expected (O/E)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.6, fontsize=6.5)
    ax.text(-0.2, 1.08, "b", transform=ax.transAxes, fontweight="bold", fontsize=8.5)
    # c: concentration of excess denials
    ax = axs[2]
    cs = np.cumsum(absx) / absx.sum()
    ax.plot(np.arange(1, len(cs) + 1), cs, color=OKABE["blue"], lw=1.2)
    for n_, c_ in ((20, cs[19]), (100, cs[99])):
        ax.plot([n_], [c_], "o", color=OKABE["vermillion"], ms=4)
        ax.annotate(f"top {n_}: {100 * c_:.0f}%", (n_, c_), textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Lenders ranked by |O - E|\n(log scale)")
    ax.set_ylabel("Cumulative share of total |O - E|")
    ax.set_ylim(0, 1.02)
    ax.set_title("c", loc="left", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(out_f / f"fig_q2b_screening.{ext}", dpi=220)
    plt.close(fig)
    print("done; macros:", len(M))
    print(ct.to_string(index=False))
    print(qt.round(3).to_string(index=False))
    print(cov.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    main(Path(ap.parse_args().root).resolve())
