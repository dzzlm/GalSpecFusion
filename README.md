# GalSpecFusion

Code for *GalSpecFusion: Residual Gated Fusion of Frozen AstroCLIP Encoders for Joint Stellar-Age and Metallicity Regression with Calibrated Uncertainty*, submitted to **Universe** (MDPI).

The model keeps the AstroCLIP encoders (DINOv2 ViT-L for images, GPT-2-style transformer for spectra) frozen, adds an image task adapter, a residual gated fusion block and a lightweight probabilistic head, and returns a full predictive covariance for `(logAge, [M/H])` with aleatoric / epistemic separation from Monte-Carlo dropout.

## Repository layout

```
configs/default.yaml            architecture + training-phase hyper-parameters (read by train_nll.py and infer_mc1000.py)
data/npz_dataset.py             NPZ dataset: image + spectrum + labels, optional Li Ping split
models/
  aion_clip.py                  AION-CLIP fusion model wrapper, AstroCLIP weight loading
  encoders.py                   frozen DINOv2 ViT-L and GPT-2 spectrum encoders
  alignment.py                  cross-modal alignment
  bridge.py                     image -> spectrum translation bridge (framework B)
  fusion.py                     residual gated fusion
  nll_head.py                   Gaussian / Student-t NLL heads, image adapter, MC-dropout helpers
  weight_loader.py              checkpoint key mapping
train_nll.py                    training (diagonal NLL / covariance NLL / MSE baseline)
infer_mc1000.py                 K-fold MC-dropout inference, aleatoric/epistemic decomposition
evaluate.py                     accuracy table, marginal + joint coverage, decomposition
e5_calibration_curve.py         Figure 3: reliability diagram (marginal vs joint)
e7_crossfit_translation_unc.py  5-fold cross-fitted Sigma_trans (removes in-sample calibration)
e8_verify_oof_folds.py          audit of the out-of-fold folds and per-fold covariances
fig5_bridge_calibration.py      Figure 5: bridge calibration, single model / single test set
calib_utils.py                  model-consistent coverage thresholds (chi2_2 for Gaussian, 2*F(2,nu) for Student-t)
CHECKSUMS.sha256                sha256 manifest of the original release package (see note at the end)
```

## Install

```bash
pip install -r requirements.txt
```

`torch>=2.0` with CUDA is recommended; AMP defaults to `bf16` and falls back to `fp32` automatically when bf16 is unavailable. CPU-only runs are possible but slow (ViT-L at 144x144).

## Data

All scripts take a single `.npz` file holding aligned images, spectra and labels. Default keys (`data/npz_dataset.py`):

| key | shape | dtype | meaning |
|---|---|---|---|
| `images_feature` | `(N, H, W, 3)` or `(N, 3, H, W)` | uint8 or float | g, r, z cutouts |
| `fits_feature` | `(N, 4171)` | float32 | rest-frame flux, 4171 pixels |
| `logAge` | `(N,)` | float32 | target 1 |
| `MH` | `(N,)` | float32 | target 2 |

Key names can be overridden via `NPZGalaxyDataset(images_key=..., spectra_key=..., age_key=..., met_key=...)`. Inspect any file first:

```bash
python data/npz_dataset.py /path/to/data.npz
```

The dataset resizes images to 144x144, applies ImageNet normalisation, and tokenises spectra into `190 x 22` patches (4171 flux values zero-padded to 4180).

Two split conventions are available: a seeded random split (default `train_ratio=0.7, val_ratio=0.15`) and `--liping-split`, which reproduces the SDSS DR7 80/10/10 split of the reference work bit-exactly (`random_state=2`, numpy re-implementation of `sklearn.train_test_split`).

Pretrained AstroCLIP weights are **not** included. Place the clean state dict where `--ckpt` points (default `../AstroCLIP-main/astroclip_clean_state_dict.pt`).

## Reproducing the pipeline

Run every command **from the repository root** — `train_nll.py` and `infer_mc1000.py` load `configs/default.yaml` by relative path.

**1. Train** (frozen encoders, covariance NLL, reference split):

```bash
python train_nll.py --npz /path/to/data.npz \
    --ckpt /path/to/astroclip_clean_state_dict.pt \
    --epochs 80 --bs 8 --lr 5e-4 --liping-split --cov --seed 42 \
    --out-dir result
```

Useful switches: `--mse` (deterministic baseline, mutually exclusive with `--cov`), `--no-pretrain` / `--pretrain-unfrozen` (pretraining ablation), `--gate-bias`, `--gate-lr-scale`, `--bridge-lambda 0.1` (framework B bridge), `--likelihood t --t-nu 4` (Student-t), `--amp-dtype {bf16,fp16,fp32}`, `--early-stop {sum,mm}`. Defaults are the reference configuration; see `--help` for the full list.

**2. MC-dropout inference** (1000 draws):

```bash
python infer_mc1000.py --ckpt-pt result/best_nll.pt \
    --npz /path/to/data.npz --ckpt /path/to/astroclip_clean_state_dict.pt \
    --mc 1000 --bs 16 --liping-split --seed 42 --out-dir result
```

Writes `result/mc1000_<mode>.npz` and `result/mc1000_predictions.csv` for each mode in `--modes` (default `multimodal image_only spectrum_only`; `mm_bridge` / `bridge_only` require a checkpoint trained with `--bridge-lambda>0`, and `mm_bridge` needs `--sigma-trans-npz` to fold the translation covariance into the predictive covariance).

**3. Metrics and coverage:**

```bash
python evaluate.py --out-dir result            # add --cmp-dir other_result to diff two runs
```

**4. Figures and the cross-fitted calibration:**

```bash
python e5_calibration_curve.py --npz result/mc1000_multimodal.npz --out result/calibration_mm.png
python e7_crossfit_translation_unc.py result 5 42     # [result_dir] [n_folds] [seed]
python e8_verify_oof_folds.py result                  # [result_dir]
python fig5_bridge_calibration.py                     # reads result_fix/b_d0p2_bridge_hetero_l0p1_fixed/
```

Step 4 is pure post-processing of the stored MC arrays: no retraining, no GPU. Note that `e7`, `e8` and `fig5` default to the directory `result_fix/b_d0p2_bridge_hetero_l0p1_fixed`; pass your own directory, or edit `D` at the top of `fig5_bridge_calibration.py`, which is the only script without a CLI for it. `e7` writes `Sigma_trans_crossfit.npz`, which is the file to pass to `infer_mc1000.py --sigma-trans-npz` when the bridge mode should be calibrated out of sample.

## Coverage conventions

Coverage is always evaluated against the quantiles of the predictive distribution the model actually asserts (`calib_utils.py`):

- Gaussian, marginal: `|r_j| <= k * sqrt(Sigma_jj)`, `k = 1, 2, 3`.
- Gaussian, joint 2D: `r^T Sigma^-1 r <= chi2_2(p)`, i.e. `2.2957 / 6.1797 / 11.829` for 68.27 / 95.45 / 99.73 per cent.
- Student-t(2, nu): `d^2 ~ 2 F(2, nu)`; thresholds differ from the Gaussian ones, and using chi2_2 thresholds on a t model systematically under-reports coverage.

Marginal and joint coverage are deliberately reported in separate panels.

## Notes on this snapshot

- `CHECKSUMS.sha256` is the manifest of the **full original release package**. It covers 77 files, including experiment directories (`bptclass_stratified_20261124/`, `independent_calibration_20261113/`) and the manifest `split_manifest.npz` that are **not** part of this code snapshot. Of the 22 listed entries that exist here, 21 match byte-for-byte; the exception is this `README.md`, which was rewritten for the repository. Byte fidelity is preserved by `.gitattributes` (`* -text`), so a Windows clone does not rewrite CRLF and break the checksums.
- Paths in the source are the ones used for the paper runs (absolute server paths, `result_fix/...` output directories). They are CLI arguments in `train_nll.py`, `infer_mc1000.py`, `evaluate.py`, `e5_calibration_curve.py`, `e7` and `e8`; only `fig5_bridge_calibration.py` hard-codes its directory.
