# -*- coding: utf-8 -*-
"""
e8_verify_oof_folds.py
======================
Audit script for the out-of-fold ("case B") Sigma_trans calibration reported
in Section 4.8 / Figure 5 of GalSpecFusion.

It reproduces, line by line, the fold construction and out-of-fold covariance
estimation of e7_crossfit_translation_unc.py (L102-L121) and persists the
auditable records that e7 only printed or left implicit:

  1. fold_of_source : which of the 5 folds each of the N objects belongs to
  2. fold_indices   : the exact index arrays of each fold and of the four
                      complementary folds used to estimate Sigma_trans^(-k)
  3. S_folds        : the five per-fold 2x2 covariances
  4. per-fold 1-sigma marginal and joint chi2_2 coverage
  5. pooled coverage, cross-checked against fig5_unified_coverage.csv

It also verifies that the recomputed S_folds are bit-for-bit identical to the
ones e7 already stored in Sigma_trans_crossfit.npz, and computes the residual
cross term Cov(r_native, dmu) requested as an optional diagnostic.

Pure post-processing of stored MC-1000 arrays. No retraining, no re-inference,
no GPU.

Usage
-----
    python e8_verify_oof_folds.py [result_dir]

Defaults to result_fix/b_d0p2_bridge_hetero_l0p1_fixed (the main run).
"""
import os
import sys
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "result_fix/b_d0p2_bridge_hetero_l0p1_fixed"
K, SEED = 5, 42
CHI2_1 = 2.2957          # chi2_2 quantile for nominal 68.27% (same as e7)


def load(name):
    return np.load(os.path.join(D, name), allow_pickle=True)


def marginal_1sigma(mu, true, Sig):
    sd = np.sqrt(np.clip(np.diagonal(Sig, axis1=1, axis2=2), 1e-12, None))
    return 100.0 * np.mean(np.abs(true - mu) <= sd, axis=0)


def joint_chi2(mu, true, Sig, threshold):
    d = true - mu
    S = Sig + 1e-12 * np.eye(2)[None, :, :]
    q = np.einsum("ni,nij,nj->n", d, np.linalg.inv(S), d)
    return 100.0 * float(np.mean(q <= threshold))


# ---------------------------------------------------------------- data -----
mm = load("mc1000_multimodal.npz")
br = load("mc1000_mm_bridge.npz")
assert list(mm["fits_name"]) == list(br["fits_name"]), "source ordering mismatch"
assert np.allclose(mm["true"], br["true"]), "label mismatch between regimes"

N = len(br["fits_name"])
mu_br = br["mu"].astype(float)          # image-only via translation bridge
mu_mm = mm["mu"].astype(float)          # native multimodal (real spectrum)
true = br["true"].astype(float)
delta = mu_br - mu_mm                  # prediction displacement, no labels used
Sig_raw = br["cov_total_raw"].astype(float)
assert "cov_total_raw" in br.files

print("[data] N=%d  folds=%d  seed=%d  dir=%s" % (N, K, SEED, D))

# ------------------------------------------- reproduce e7 L103-L112 --------
rng = np.random.default_rng(SEED)
perm = rng.permutation(N)
fold_ids = np.array_split(perm, K)                       # e7 L104
fold_of_source = np.empty(N, dtype=np.int16)
for k, f in enumerate(fold_ids):
    fold_of_source[f] = k

keep_ids = []                                            # complementary folds
S_folds = []
Sig_new = np.empty((N, 2, 2), dtype=float)
for k, f in enumerate(fold_ids):
    keep = np.ones(N, dtype=bool)
    keep[f] = False                                      # e7 L108-L109
    assert not (set(f.tolist()) & set(np.flatnonzero(keep).tolist())), \
        "fold k contributes to its own covariance estimator"
    S = np.cov(delta[keep], rowvar=False)                # e7 L110
    S_folds.append(S)
    keep_ids.append(np.flatnonzero(keep))
    Sig_new[f] = Sig_raw[f] + S[None, :, :]              # e7 L112
S_folds = np.array(S_folds)
S_mean = S_folds.mean(0)
S_std = S_folds.std(0, ddof=1)
rel_sd = S_std.diagonal() / S_mean.diagonal()

print("[folds] fold sizes = %s" % [len(f) for f in fold_ids])
print("[folds] Sigma_trans mean across folds (dex^2):\n%s" % S_mean)
print("[folds] relative sd of diagonal elements = %s" % rel_sd)

# ------------------------------------------- cross-check against e7 ---------
z = np.load(os.path.join(D, "Sigma_trans_crossfit.npz"), allow_pickle=True)
stored_folds = z["Sigma_trans_folds"]
max_abs_err = float(np.abs(S_folds - stored_folds).max())
assert int(z["N"]) == N and int(z["folds"]) == K and int(z["seed"]) == SEED
assert np.allclose(S_mean, z["Sigma_trans"]), "reported mean matrix mismatch"
print("[check] max |S_folds(recomputed) - Sigma_trans_folds(stored)| = %.3e"
      % max_abs_err)

# ------------------------------------------- coverage, per fold ------------
rows = []
for k, f in enumerate(fold_ids):
    m1 = marginal_1sigma(mu_br[f], true[f], Sig_new[f])
    j1 = joint_chi2(mu_br[f], true[f], Sig_new[f], CHI2_1)
    rows.append(dict(
        fold=k + 1, n_eval=len(f), n_fit=len(keep_ids[k]),
        S00=S_folds[k, 0, 0], S01=S_folds[k, 0, 1], S11=S_folds[k, 1, 1],
        m1_age=m1[0], m1_met=m1[1], joint_68=j1,
        max_abs_err_vs_e7=float(np.abs(S_folds[k] - stored_folds[k]).max()),
    ))
df = pd.DataFrame(rows)

m1_all = marginal_1sigma(mu_br, true, Sig_new)
j1_all = joint_chi2(mu_br, true, Sig_new, CHI2_1)
Sigma_full = np.cov(delta, rowvar=False)                 # e6 in-sample only
m1_in = marginal_1sigma(mu_br, true, Sig_raw + Sigma_full[None, :, :])
j1_in = joint_chi2(mu_br, true, Sig_raw + Sigma_full[None, :, :], CHI2_1)

# cross-check with e7's published unified table
csv_path = os.path.join(D, "fig5_unified_coverage.csv")
if os.path.exists(csv_path):
    tab = pd.read_csv(csv_path)
    r = tab.loc[tab["mode"] == "mm_bridge"].iloc[0]
    print("[check] fig5_unified_coverage.csv mm_bridge: "
          "m1=%.6f/%.6f  j1=%.6f" % (r["m1_age"], r["m1_met"], r["j1"]))
    print("[check] this audit pooled:                    "
          "m1=%.6f/%.6f  j1=%.6f" % (m1_all[0], m1_all[1], j1_all))
    print("[check] max discrepancy = %.3e pt" % max(
        abs(r["m1_age"] - m1_all[0]), abs(r["m1_met"] - m1_all[1]),
        abs(r["j1"] - j1_all)))

# ------------------------------------------- cross-term diagnostic ---------
r_native = true - mu_mm
r_bridge = true - mu_br
assert np.allclose(r_bridge, r_native - delta), "r_bridge = r_native - dmu"
cov_rn = np.cov(r_native, rowvar=False)
cov_d = np.cov(delta, rowvar=False)
cov_rb_emp = np.cov(r_bridge, rowvar=False)
C_nd = np.cov(np.hstack([r_native, delta]), rowvar=False)[:2, 2:]
cross = -(C_nd + C_nd.T)                                 # exact cross term
cov_rb_add = cov_rn + cov_d                             # additive approximation
rel = np.abs(cross) / np.abs(np.diag(cov_rb_emp))[None, :]
print("\n[cross-term] Cov(r_native, dmu) (dex^2):\n%s" % C_nd)
print("[cross-term] full cross contribution -(C+C^T):\n%s" % cross)
print("[cross-term] |cross| / diagonal of empirical Cov(r_bridge):\n%s" % rel)
print("[cross-term] empirical Cov(r_bridge):\n%s" % cov_rb_emp)
print("[cross-term] additive proxy Cov(r_native)+Cov(dmu):\n%s" % cov_rb_add)

# ------------------------------------------- persist -----------------------
out_csv = os.path.join(D, "oof_folds_audit.csv")
out_npz = os.path.join(D, "oof_folds_audit.npz")
df.to_csv(out_csv, index=False)
np.savez(
    out_npz,
    fold_of_source=fold_of_source,
    fold_indices=np.array(fold_ids, dtype=object),
    fit_indices=np.array(keep_ids, dtype=object),
    Sigma_trans_folds=S_folds,
    Sigma_trans_mean=S_mean,
    Sigma_trans_insample=Sigma_full,
    per_fold_marg1=np.array([[x["m1_age"], x["m1_met"]] for x in rows]),
    per_fold_joint68=np.array([x["joint_68"] for x in rows]),
    pooled_marg1=m1_all, pooled_joint68=j1_all,
    insample_marg1=m1_in, insample_joint68=j1_in,
    cov_r_native=cov_rn, cov_dmu=cov_d,
    cov_r_native_dmu=C_nd, cross_term=cross,
    cov_r_bridge_emp=cov_rb_emp, cov_r_bridge_add=cov_rb_add,
    N=N, folds=K, seed=SEED, chi2_1=CHI2_1,
    e7_max_abs_err=max_abs_err,
    note="Reproduction of e7_crossfit_translation_unc.py L103-L121; "
         "each fold's Sigma_trans is estimated from the other four folds only.")

with pd.option_context("display.width", 200, "display.max_columns", 20,
                       "display.float_format", lambda v: "%.6f" % v):
    print("\n============ PER-FOLD AUDIT TABLE ============")
    print(df.to_string(index=False))
print("\nPOOLED  marginal 1sigma = %.6f / %.6f   joint 68.27%% = %.6f"
      % (m1_all[0], m1_all[1], j1_all))
print("INSAMPLE marginal 1sigma = %.6f / %.6f   joint 68.27%% = %.6f"
      % (m1_in[0], m1_in[1], j1_in))
print("DELTA (OOF - in-sample) = %+.6f / %+.6f pt   joint %+.6f pt"
      % (m1_all[0] - m1_in[0], m1_all[1] - m1_in[1], j1_all - j1_in))
print("\n[save] %s\n[save] %s" % (out_csv, out_npz))
