# -*- coding: utf-8 -*-
"""
fig5_bridge_calibration.py

Replacement for the legacy bridge_validation_fig.png (review comments R4/R9).
The old figure mixed two different models (a pre-bridge trunk from the
dropout_scan directory and the bridge-trained hetero_fixed model), used an
obsolete uniform Sigma_trans, and printed coverage values inconsistent with
the text.

This figure uses ONE model (hetero_fixed), ONE test set (n=5443), and ONE
covariance convention.  Every number is recomputed from the MC-1000 npz files
at draw time.  The corrected mm_bridge covariance comes from the 5-fold
cross-fitted product of e7_crossfit_translation_unc.py.

Outputs
-------
    result_fix/b_d0p2_bridge_hetero_l0p1_fixed/fig5_bridge_calibration_en.png
    result_fix/b_d0p2_bridge_hetero_l0p1_fixed/fig5_bridge_calibration_cn.png

Usage: python fig5_bridge_calibration.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "result_fix/b_d0p2_bridge_hetero_l0p1_fixed"
NOM1 = 68.27
Z95 = 1.959963985


def wilson(p_pct, n):
    """Wilson 95% interval for a binomial proportion given in per cent."""
    p = p_pct / 100.0
    den = 1.0 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / den
    h = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / den
    return 100.0 * (c - h), 100.0 * (c + h)

BASE = dict(
    en=dict(font="DejaVu Sans",
            a="(a) Point-estimate residual scatter",
            b="(b) Marginal 1-sigma empirical coverage",
            ya="residual scatter [dex]", yb="empirical coverage [%]",
            labels=["multimodal\n(image + spectrum)", "spectrum\nonly",
                    "image-only\nRAW bridge", "image-only\nCORRECTED bridge"],
            nom="nominal 68.27%", age="log tau", met="[M/H]",
            note="One model, same test set (n=5443), MC Dropout x 1000.\n"
                 "(a) The two right-hand bars are identical: the covariance correction changes only the\n"
                 "predictive uncertainty, NOT any point estimate.   (b) Coverage recovery RAW -> CORRECTED is the visual focus;\n"
                 "Sigma_trans from 5-fold cross-fitting.  Error bars: Wilson 95% CI of each coverage proportion."),
    cn=dict(font="Microsoft YaHei",
            a="(a) 点估计残差离散度",
            b="(b) 边际 1σ 经验覆盖率",
            ya="残差离散度 [dex]", yb="经验覆盖率 [%]",
            labels=["双模态\n(图像+光谱)", "仅光谱",
                    "仅图像\n原始桥（未修正）", "仅图像\n修正桥（+Σ_trans）"],
            nom="名义值 68.27%", age="log τ", met="[M/H]",
            note="同一模型、同一测试集（n=5443）、MC Dropout × 1000。\n"
                 "(a) 最右两柱完全相同：协方差修正只改变预测不确定性，不改变任何点估计。\n"
                 "(b) 从原始桥到修正桥的覆盖率恢复是本面板的视觉重点；Σ_trans 由 5 折交叉拟合估计；\n"
                 "误差棒为各覆盖比例的 Wilson 95% 置信区间。"),
)


def load(name):
    return np.load(os.path.join(D, name), allow_pickle=True)


def stats(mu, true, Sig):
    sc = np.std(true - mu, axis=0)
    sd = np.sqrt(np.clip(np.diagonal(Sig, axis1=1, axis2=2), 1e-12, None))
    cov1 = 100.0 * np.mean(np.abs(true - mu) <= sd, axis=0)
    return sc, cov1


mm = load("mc1000_multimodal.npz")
sp = load("mc1000_spectrum_only.npz")
br = load("mc1000_mm_bridge.npz")
fx = load("mc1000_mm_bridge_transfixed_crossfit.npz")

entries = [
    ("multimodal", mm["mu"], mm["true"], mm["cov_total"].astype(float)),
    ("spectrum_only", sp["mu"], sp["true"], sp["cov_total"].astype(float)),
    ("mm_bridge (raw)", br["mu"], br["true"], br["cov_total_raw"].astype(float)),
    ("mm_bridge (+ Sigma_trans)", fx["mu"], fx["true"], fx["cov_total"].astype(float)),
]
assert list(br["fits_name"]) == list(fx["fits_name"])
N = len(br["fits_name"])
SC = np.array([stats(m, t, S)[0] for _, m, t, S in entries])
CV = np.array([stats(m, t, S)[1] for _, m, t, S in entries])
print("n =", N)
for (name, *_), sc, cv in zip(entries, SC, CV):
    print("  %-28s scatter %.4f / %.4f   cov1 %.2f / %.2f" %
          (name, sc[0], sc[1], cv[0], cv[1]))

for lang in ("en", "cn"):
    L = BASE[lang]
    plt.rcParams["font.sans-serif"] = [L["font"]]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    x = np.arange(4)
    w = 0.34
    blue, orange = "#2563eb", "#ea580c"

    # (a) scatter: solid = age, hatched = [M/H]
    b1 = a1.bar(x - w / 2, SC[:, 0], w, color=blue, edgecolor="k",
                linewidth=0.6, label=L["age"])
    b2 = a1.bar(x + w / 2, SC[:, 1], w, color="white", edgecolor=orange,
                hatch="//", linewidth=1.1, label=L["met"])
    for bars in (b1, b2):
        for r in bars:
            a1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004,
                    "%.3f" % r.get_height(), ha="center", va="bottom", fontsize=7.6)
    a1.set_ylabel(L["ya"])
    a1.set_ylim(0, 0.26)
    a1.set_title(L["a"], loc="left", fontsize=11.5, pad=8)
    a1.grid(axis="y", alpha=0.25)

    # (b) marginal 1-sigma coverage, with Wilson 95% intervals (Table 7 convention)
    LO = np.empty_like(CV)
    HI = np.empty_like(CV)
    for i in range(CV.shape[0]):
        for j in range(CV.shape[1]):
            LO[i, j], HI[i, j] = wilson(CV[i, j], N)
    err_cfg = dict(ecolor="#111111", elinewidth=0.9, capsize=2.6, capthick=0.9)
    d1 = a2.bar(x - w / 2, CV[:, 0], w, color=blue, edgecolor="k",
                linewidth=0.6, label=L["age"],
                yerr=np.vstack([CV[:, 0] - LO[:, 0], HI[:, 0] - CV[:, 0]]),
                error_kw=err_cfg)
    d2 = a2.bar(x + w / 2, CV[:, 1], w, color="white", edgecolor=orange,
                hatch="//", linewidth=1.1, label=L["met"],
                yerr=np.vstack([CV[:, 1] - LO[:, 1], HI[:, 1] - CV[:, 1]]),
                error_kw=err_cfg)
    for j, bars in enumerate((d1, d2)):
        for i, r in enumerate(bars):
            a2.text(r.get_x() + r.get_width() / 2, HI[i, j] + 1.8,
                    "%.1f" % CV[i, j], ha="center", va="bottom", fontsize=7.6)
    # nominal band + explicit raw->corrected coverage gain (review: make the
    # coverage recovery, not the scatter comparison, the visual focus of (b))
    a2.axhspan(NOM1 - 2.0, NOM1 + 2.0, color="#dcfce7", alpha=0.55, zorder=0)
    a2.axhline(NOM1, ls="--", color="#444444", linewidth=1.4, label=L["nom"])
    # one directional arrow for the recovery, and two separated gain labels
    # above the CORRECTED bars (the former two overlapping arrows were unreadable)
    y_raw_m, y_cor_m = float(CV[2].mean()), float(CV[3].mean())
    a2.annotate("", xy=(2.50, y_cor_m), xytext=(2.50, y_raw_m),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=2.0,
                                linestyle="--", mutation_scale=13))
    for j, (col, xc, yc) in enumerate(zip((blue, orange), (2.78, 3.24), (79.0, 83.0))):
        gain = CV[3, j] - CV[2, j]
        a2.text(xc, yc, "+%.1f pp" % gain, color=col, ha="center", va="center",
                fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col,
                          lw=0.8, alpha=0.95))
    a2.set_ylabel(L["yb"])
    a2.set_ylim(0, 88)
    a2.set_title(L["b"], loc="left", fontsize=11.5, pad=8)
    a2.grid(axis="y", alpha=0.25)

    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels(L["labels"], fontsize=8.6)
        ax.tick_params(axis="x", pad=4)
    a2.legend(fontsize=8.2, loc="upper left", ncol=3, framealpha=0.95)

    fig.text(0.5, 0.010, L["note"], ha="center", va="bottom", fontsize=7.2,
             color="#475569", linespacing=1.35)
    fig.tight_layout(rect=(0, 0.145, 1, 1))
    out = os.path.join(D, "fig5_bridge_calibration_%s.png" % lang)
    fig.savefig(out, facecolor="white", dpi=200)
    plt.close(fig)
    print("[save]", out, os.path.getsize(out), "bytes")
