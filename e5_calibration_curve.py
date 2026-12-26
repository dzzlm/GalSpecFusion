# -*- coding: utf-8 -*-
"""
e5_calibration_curve.py — Figure 3: calibration (reliability) diagram.

Reads an MC-1000 covariance-mode npz and draws two panels with the SAME
nominal level p on the horizontal axis but two DIFFERENT coverage conventions:

  (a) marginal coverage, per coordinate:
        |r_j| / sqrt(Sigma_jj) <= Phi^{-1}((1+p)/2)
  (b) joint coverage of the central full-covariance credible region:
        d^2 = r^T Sigma^{-1} r <= chi^2_2(p)

The two panels are deliberately kept separate (no marginal curves overlaid
in the joint panel): third-round review asked for marginal and joint
coverage to be clearly distinguished and for the nominal-coverage definition
to be stated once, consistently, in the figure caption.

Usage:
    python e5_calibration_curve.py \
        --npz result_fix/b_d0p2_bridge_hetero_l0p1_fixed/mc1000_multimodal.npz \
        --out result_fix/b_d0p2_bridge_hetero_l0p1_fixed/calibration_mm.png
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

FONT = "DejaVu Sans"
NOM_LEVELS = [(0.6827, "68.27%"), (0.9545, "95.45%"), (0.9973, "99.73%")]


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    mu = z["mu"]
    true = z["true"].astype(float)
    st = z["sigma_total"]
    cov = bool(int(z.get("cov", 0)))
    cov_total = z["cov_total"].astype(float) if "cov_total" in z.files else None
    return mu, true, st, cov, cov_total, z


def marginal_calib(resid, sigma, levels):
    """Per-coordinate marginal coverage vs nominal p (standard normal)."""
    z = np.abs(resid) / np.maximum(sigma, 1e-8)
    zc = stats.norm.ppf((1.0 + levels) / 2.0)
    return np.array([float(np.mean(z <= c)) for c in zc])


def joint_calib(resid, cov_total, levels):
    """Joint coverage of the central chi^2_2 credible region vs nominal p."""
    d2 = np.array([ri @ np.linalg.inv(cov_total[i]) @ ri
                   for i, ri in enumerate(resid)])
    thr = stats.chi2.ppf(levels, df=2)
    return np.array([float(np.mean(d2 <= t)) for t in thr])


def decorate(ax, title, definition):
    ax.plot([0, 100], [0, 100], "k--", lw=1.2, label="perfect calibration")
    for p, lab in NOM_LEVELS:
        ax.axvline(100 * p, color="#94a3b8", lw=0.9, ls=":", zorder=0)
    ax.set_xlabel("Nominal coverage  $p$  (%)", fontsize=9.5)
    ax.set_ylabel("Empirical coverage (%)", fontsize=9.5)
    ax.set_title(title, loc="left", fontsize=10.5, pad=8)
    ax.text(0.98, 0.04, definition, transform=ax.transAxes, fontsize=7.8,
            color="#475569", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#e2e8f0", alpha=0.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=8.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="mc1000_multimodal.npz (covariance mode)")
    ap.add_argument("--out", default="calibration_mm.png")
    ap.add_argument("--label", default="", help="optional suffix in the suptitle")
    a = ap.parse_args()

    mu, true, st, cov, cov_total, z = load_npz(a.npz)
    resid = mu - true
    B = mu.shape[0]
    levels = np.linspace(0.05, 0.95, 19)
    assert cov and cov_total is not None, "full-covariance posterior required for Figure 3"

    plt.rcParams["font.sans-serif"] = [FONT]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), dpi=200)
    fig.patch.set_facecolor("white")
    colors = ["#1f77b4", "#d62728"]
    names = [r"marginal $\log\,\tau$", "marginal [M/H]"]

    # ---- (a) marginal ----
    ax = axes[0]
    for j in range(2):
        emp = marginal_calib(resid[:, j], st[:, j], levels)
        ax.plot(levels * 100, emp * 100, "o-", color=colors[j],
                label=names[j], ms=3.8, lw=1.4)
    decorate(ax, "(a) Marginal coverage  (per coordinate)",
             r"$|r_j| \leq \Phi^{-1}((1+p)/2)\,\sqrt{\Sigma_{jj}}$")
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.95)

    # ---- (b) joint (no marginal curves overlaid) ----
    ax = axes[1]
    emp_j = joint_calib(resid, cov_total, levels)
    ax.plot(levels * 100, emp_j * 100, "s-", color="#2ca02c",
            label=r"joint (full $\Sigma$, $\chi^2_2$)", ms=3.8, lw=1.5)
    decorate(ax, "(b) Joint coverage  (full-covariance region)",
             r"$d^2 = r^{\top}\Sigma^{-1}r \leq \chi^2_2(p)$")
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.95)

    supt = ("Calibration — multimodal (%d test sources): "
            "marginal vs joint conventions" % B)
    if a.label:
        supt += "   " + a.label
    fig.suptitle(supt, fontsize=11)
    fig.text(0.5, 0.012,
             "Both panels share the same nominal level p; the three dotted vertical lines mark "
             "p = 68.27 / 95.45 / 99.73%.  Marginal intervals and the joint credible region are distinct quantities.",
             ha="center", va="bottom", fontsize=7.6, color="#475569")
    fig.tight_layout(rect=[0, 0.055, 1, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, facecolor="white", dpi=180)
    plt.close(fig)
    print("[fig3] saved", a.out, os.path.getsize(a.out), "bytes")

    for name, p in [("1sigma", 0.6827), ("2sigma", 0.9545), ("3sigma", 0.9973)]:
        ma = marginal_calib(resid[:, 0], st[:, 0], np.array([p]))[0] * 100
        mb = marginal_calib(resid[:, 1], st[:, 1], np.array([p]))[0] * 100
        jo = joint_calib(resid, cov_total, np.array([p]))[0] * 100
        print("  %-7s nominal %.2f%%  marginal %.2f / %.2f%%  joint %.2f%%"
              % (name, 100 * p, ma, mb, jo))


if __name__ == "__main__":
    main()
