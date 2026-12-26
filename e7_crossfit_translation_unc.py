# -*- coding: utf-8 -*-
"""
e7_crossfit_translation_unc.py

Purpose
-------
Remove the in-sample calibration identified in review comment R4.  The original
e6 script estimated the translation covariance  Sigma_trans = cov(mu_br - mu_mm)
on the *entire* test set and then evaluated the coverage of those same sources.
Here the covariance is estimated by 5-fold cross-fitting: the covariance applied
to fold k is computed from the remaining four folds only.

It also standardises the covariance conventions.  The stored npz contains both
`cov_total_raw` (the unmodified predictive covariance of mm_bridge) and
`cov_total` (a legacy field that already includes an older uniform
Sigma_trans).  All results below use `cov_total_raw + Sigma_trans` exactly once.

Review 2026-11-06 20:32 clarifications implemented here (statistics only, no
change to any reported number):
  * `np.cov` is a CENTRED covariance: the mean displacement b = E[delta] is
    NOT absorbed by it.  b, the uncentred second moment Cov + b b^T and the
    out-of-fold b^(-k) are now computed and stored explicitly.
  * Strict pairing checks (fits_name, images_name, true, mc, finiteness).
  * For modes without `cov_total_raw`, the `cov_total` fallback is accepted
    only after proving from the stored arrays that it equals the raw
    aleatoric+epistemic model covariance (no legacy translation term).
  * Finiteness, symmetry and positive-definiteness checks on every covariance
    used for inversion.
  * `Sigma_trans_mean`, `fold_indices`, `mean_displacement*` and
    `sigma_trans` are stored with explicit names.  The legacy key
    `Sigma_trans` is retained verbatim for e8 backward compatibility.

Three coverage definitions are reported so that they can no longer be confused:
  * marginal k-sigma       : |residual| <= k * sqrt(Sigma_jj)   (1D Gaussian)
  * joint chi2_2 quantile  : Mahalanobis^2 <= 2.296 / 6.180 / 11.829
                             (nominal 68.27 / 95.45 / 99.73 per cent, 2D)
  * joint Mahalanobis <= k : <= 1 / 4 / 9
                             (nominal 39.35 / 86.47 / 98.89 per cent, 2D)

No retraining and no re-inference are required: this is pure post-processing of
the existing MC-1000 npz files.

Usage
-----
    python e7_crossfit_translation_unc.py [result_dir] [n_folds] [seed]
"""
import os
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "result_fix/b_d0p2_bridge_hetero_l0p1_fixed"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42

CHI2 = {1: 2.2957, 2: 6.1797, 3: 11.829}   # chi2_2 quantiles for 68.27/95.45/99.73
# NOTE: 2.2957 -> 68.27%; 6.1797 -> 95.45%; 11.829 -> 99.73%
MAHA = {1: 1.0, 2: 4.0, 3: 9.0}
NOM_MARG = {1: 68.27, 2: 95.45, 3: 99.73}
NOM_JOINT = {1: 68.27, 2: 95.45, 3: 99.73}
NOM_MAHA = {1: 39.35, 2: 86.47, 3: 98.89}


def load(name):
    return np.load(os.path.join(D, name), allow_pickle=True)


def joint_cov(mu, true, Sig, threshold):
    d = true - mu
    S = Sig + 1e-12 * np.eye(2)[None, :, :]
    m = np.einsum("ni,nij,nj->n", d, np.linalg.inv(S), d)
    return 100.0 * float(np.mean(m <= threshold))


def marginal_cov(mu, true, Sig, k):
    sd = np.sqrt(np.clip(np.diagonal(Sig, axis1=1, axis2=2), 1e-12, None))
    return 100.0 * np.mean(np.abs(true - mu) <= k * sd, axis=0)


def report(tag, mu, true, Sig):
    mg = {k: marginal_cov(mu, true, Sig, k) for k in (1, 2, 3)}
    jc = {k: joint_cov(mu, true, Sig, CHI2[k]) for k in (1, 2, 3)}
    mh = {k: joint_cov(mu, true, Sig, MAHA[k]) for k in (1, 2, 3)}
    print("\n--- %s ---" % tag)
    print("  marginal 1/2/3 sigma : " + "  ".join(
        "[%.2f %.2f]" % tuple(mg[k]) for k in (1, 2, 3)) +
        "   (nominal %.2f / %.2f / %.2f)" % tuple(NOM_MARG[k] for k in (1, 2, 3)))
    print("  joint chi2_2         : " + "  ".join("%.2f" % jc[k] for k in (1, 2, 3)) +
        "   (nominal %.2f / %.2f / %.2f)" % tuple(NOM_JOINT[k] for k in (1, 2, 3)))
    print("  joint Maha<=1/4/9    : " + "  ".join("%.2f" % mh[k] for k in (1, 2, 3)) +
        "   (nominal %.2f / %.2f / %.2f)" % tuple(NOM_MAHA[k] for k in (1, 2, 3)))
    return dict(marg=mg, joint=jc, maha=mh)


# ---------------------------------------------------------------------------
mm = load("mc1000_multimodal.npz")
br = load("mc1000_mm_bridge.npz")

# --- strict pairing checks (review 2026-11-06 20:32, item 3) ---------------
for key in ("fits_name", "images_name"):
    assert key in mm.files and key in br.files, "missing %s" % key
    assert np.array_equal(mm[key], br[key]), "%s mismatch across regimes" % key
assert np.allclose(mm["true"], br["true"], rtol=0, atol=1e-8), "label mismatch"
assert int(mm["mc"]) == int(br["mc"]), "MC pass count mismatch"
N = len(br["fits_name"])
mu_br, mu_mm, true = br["mu"], mm["mu"], br["true"]
assert mu_br.shape == mu_mm.shape == (N, 2)
for name, arr in (("mu_br", mu_br), ("mu_mm", mu_mm), ("true", true)):
    assert np.isfinite(arr).all(), "non-finite %s" % name
print("[pairing] fits_name / images_name / true / mc identical; all arrays finite")

delta = mu_br - mu_mm
assert "cov_total_raw" in br.files
Sig_raw = br["cov_total_raw"].astype(float)
assert np.isfinite(Sig_raw).all()
assert np.allclose(Sig_raw, np.swapaxes(Sig_raw, 1, 2), atol=1e-10)
assert (np.linalg.eigvalsh(Sig_raw) > 0).all()

# --- mean displacement and centred / uncentred second moments --------------
# np.cov returns the CENTRED covariance.  The systematic mean displacement is
# therefore NOT absorbed by it (review 2026-11-06 20:32, item 1 / P0).
delta_mean = delta.mean(0)
Sigma_full = np.cov(delta, rowvar=False)                # centred covariance
Sigma_second = Sigma_full + np.outer(delta_mean, delta_mean)
print("[ok] aligned sources N=%d, folds=%d, seed=%d" % (N, K, SEED))
print("Sigma_trans (full-sample, in-sample, CENTRED, dex^2):\n%s" % Sigma_full)
print("mean(delta) = %s  (NOT absorbed by the centred covariance; "
      "reported separately)" % delta_mean)
print("uncentred second moment E[dd^T] = Cov + bb^T (dex^2):\n%s" % Sigma_second)

# ---- in-sample reference (reproduces e6) ---------------------------------
res_insample = report("e6 in-sample: cov_total_raw + full-sample Sigma_trans",
                      mu_br, true, Sig_raw + Sigma_full[None, :, :])

# ---- 5-fold cross-fitting -------------------------------------------------
rng = np.random.default_rng(SEED)
folds = np.array_split(rng.permutation(N), K)
Sig_new = np.empty((N, 2, 2), dtype=float)
S_folds, b_folds, S_second_folds = [], [], []
for f in folds:
    keep = np.ones(N, dtype=bool)
    keep[f] = False
    assert not (set(f.tolist()) & set(np.flatnonzero(keep).tolist())), \
        "fold k contributes to its own covariance estimator"
    d = delta[keep]
    bias = d.mean(0)                                   # out-of-fold mean displacement
    S = np.cov(d, rowvar=False)                        # centred, out-of-fold
    b_folds.append(bias)
    S_folds.append(S)
    S_second_folds.append(S + np.outer(bias, bias))    # full second moment
    Sig_new[f] = Sig_raw[f] + S[None, :, :]
S_folds = np.array(S_folds)
b_folds = np.array(b_folds)
S_second_folds = np.array(S_second_folds)
S_mean = S_folds.mean(0)
S_std = S_folds.std(0, ddof=1)
assert np.isfinite(Sig_new).all()
assert np.allclose(Sig_new, np.swapaxes(Sig_new, 1, 2), atol=1e-10)
assert (np.linalg.eigvalsh(Sig_new) > 0).all()
print("\n[fold] out-of-fold mean displacement b^(-k) (dex):\n%s" % b_folds)
print("[fold] b^(-k) age range [%+.6f, %+.6f], met range [%+.6f, %+.6f]" %
      (b_folds[:, 0].min(), b_folds[:, 0].max(),
       b_folds[:, 1].min(), b_folds[:, 1].max()))
print("\nSigma_trans per fold (mean +/- sd across folds):\n%s" % S_mean)
print("fold-to-fold sd:\n%s" % S_std)
print("relative sd of diagonal elements: %s" % (S_std.diagonal() / S_mean.diagonal()))

res_cross = report("CROSS-FITTED: cov_total_raw + out-of-fold Sigma_trans",
                   mu_br, true, Sig_new)
print("\n[delta vs in-sample] marginal 1 sigma: %s" %
      (res_cross["marg"][1] - res_insample["marg"][1]))
print("[delta vs in-sample] joint 68.3%%: %+.2f pt" %
      (res_cross["joint"][1] - res_insample["joint"][1]))

# ---- coverage of every inference regime under one convention --------------
modes = ["multimodal", "spectrum_only", "image_only", "mm_bridge", "bridge_only"]
print("\n\n================ UNIFIED COVERAGE TABLE (n=%d) ================" % N)
rows = []
for mode in modes:
    p = os.path.join(D, "mc1000_%s.npz" % mode)
    if not os.path.exists(p):
        continue
    z = load("mc1000_%s.npz" % mode)
    m, t = z["mu"], z["true"]
    if mode == "mm_bridge":
        S = Sig_new
    elif "cov_total_raw" in z.files:
        S = z["cov_total_raw"].astype(float)
    else:
        # Review 2026-11-06 20:32, item 4: a filename is not proof.  Accept the
        # fallback only if the stored arrays show that this cov_total contains
        # NO legacy translation term, i.e. diag(S) == sigma_alea^2+sigma_epi^2.
        S = z["cov_total"].astype(float)
        sa = z["sigma_alea"].astype(float)
        se = z["sigma_epi"].astype(float)
        model_diag = sa ** 2 + se ** 2
        err = float(np.abs(np.diagonal(S, axis1=1, axis2=2) - model_diag).max())
        assert err < 1e-5, (
            "%s: cov_total is not the raw model covariance (max|diag - "
            "(alea^2+epi^2)| = %.3g); refusing to mix conventions" % (mode, err))
        print("[cov-convention] %-14s no cov_total_raw; verified cov_total "
              "= alea+epi only (max err %.2e)" % (mode, err))
    assert np.isfinite(S).all() and (np.linalg.eigvalsh(S) > 0).all()
    mg = {k: marginal_cov(m, t, S, k) for k in (1, 2, 3)}
    jc = {k: joint_cov(m, t, S, CHI2[k]) for k in (1, 2, 3)}
    mh = {k: joint_cov(m, t, S, MAHA[k]) for k in (1, 2, 3)}
    rows.append(dict(mode=mode,
                     scatter_age=float((t[:, 0] - m[:, 0]).std()),
                     scatter_met=float((t[:, 1] - m[:, 1]).std()),
                     m1_age=mg[1][0], m1_met=mg[1][1],
                     m2_age=mg[2][0], m2_met=mg[2][1],
                     m3_age=mg[3][0], m3_met=mg[3][1],
                     j1=jc[1], j2=jc[2], j3=jc[3],
                     h1=mh[1], h2=mh[2], h3=mh[3]))
df = pd.DataFrame(rows)
with pd.option_context("display.width", 220, "display.max_columns", 30,
                       "display.float_format", lambda v: "%.2f" % v):
    print(df.to_string(index=False))
df.to_csv(os.path.join(D, "fig5_unified_coverage.csv"), index=False)

# ---- persist cross-fitted products under NEW names (never overwrite) ------
np.savez(os.path.join(D, "Sigma_trans_crossfit.npz"),
         Sigma_trans=S_mean,                 # legacy key: e8 reads it verbatim
         Sigma_trans_mean=S_mean,           # explicit name: SUMMARY ONLY
         Sigma_trans_folds=S_folds,
         Sigma_trans_second_folds=S_second_folds,
         Sigma_trans_insample=Sigma_full,
         Sigma_second_full=Sigma_second,
         mean_displacement=delta_mean,
         mean_displacement_folds=b_folds,
         fold_indices=np.array(folds, dtype=object),
         N=N, folds=K, seed=SEED,
         note="5-fold out-of-fold CENTRED covariance of "
              "(mu_mm_bridge - mu_multimodal). Sigma_trans / Sigma_trans_mean "
              "is the fold AVERAGE reported for summary only; each object uses "
              "its own fold-specific matrix. The mean displacement is NOT "
              "absorbed by the centred covariance and is stored separately. "
              "Add the fold-specific matrix to cov_total_raw exactly once.")
sig_new = np.sqrt(np.clip(np.diagonal(Sig_new, axis1=1, axis2=2), 1e-12, None))
sig_raw = np.sqrt(np.clip(np.diagonal(Sig_raw, axis1=1, axis2=2), 1e-12, None))
# sigma_alea / sigma_epi keep their original MC-Dropout decomposition and do
# NOT sum to sigma_total below; sigma_trans is the diagonal of the ADDED
# empirical covariance, not a third independent physical noise source.
sigma_trans = np.sqrt(np.clip(sig_new ** 2 - sig_raw ** 2, 0.0, None))
fixed = dict(mu=mu_br, sigma_alea=br["sigma_alea"], sigma_epi=br["sigma_epi"],
             sigma_total=sig_new, sigma_total_raw=sig_raw,
             sigma_trans=sigma_trans, cov_total_raw=Sig_raw,
             true=true, images_name=br["images_name"],
             fits_name=br["fits_name"], mc=int(br["mc"]),
             cov=int(br.get("cov", 1)), t_nu=br.get("t_nu", np.nan),
             cov_total=Sig_new,
             rho_total=Sig_new[:, 0, 1] / np.sqrt(
                 Sig_new[:, 0, 0] * Sig_new[:, 1, 1] + 1e-12),
             trans_unc_applied=1, crossfitted=1)
np.savez(os.path.join(D, "mc1000_mm_bridge_transfixed_crossfit.npz"), **fixed)
pd.DataFrame({
    "fits_name": br["fits_name"], "true_age": true[:, 0], "true_met": true[:, 1],
    "mu_age": mu_br[:, 0], "mu_met": mu_br[:, 1],
    "sigma_total_age": sig_new[:, 0], "sigma_total_met": sig_new[:, 1],
    "rho_total": fixed["rho_total"],
}).to_csv(os.path.join(D, "mc1000_mm_bridge_transfixed_crossfit_predictions.csv"),
          index=False)
print("\n[save] Sigma_trans_crossfit.npz / mc1000_mm_bridge_transfixed_crossfit.npz"
      " / fig5_unified_coverage.csv -> %s" % D)
