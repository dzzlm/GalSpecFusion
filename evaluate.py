# -*- coding: utf-8 -*-
"""
evaluate.py — 校准 + 多模态对比 + (协方差 vs 对角) 方法对比

读取 infer_mc1000.py 的输出 (mc1000_<mode>_predictions.csv / .npz), 产出:
  1. 精度对比 (自动评估目录下存在的模式: multimodal / image_only /
     spectrum_only / mm_bridge / bridge_only; 缺失模式的 csv 自动跳过)
     → 体现"为什么要用多模态": MM 应同时优于 SP 与 IMG
  2. 校准: 对角模式→边际 1/2/3σ 经验覆盖 vs 名义值;
           协方差模式→额外给联合 2D 椭圆覆盖 (χ²_2, 含 age-metallicity 相关)
  3. aleatoric / epistemic 分解 (MM 模式)
  4. 方法对比: 协方差 NLL 与基准对角 NLL 的对比 (--cmp-dir 指向另一版 result/);
     不再与李萍外部 baseline 直接比 (本工作聚焦方法本身有效性)。

用法:
    python evaluate.py --out-dir result [--cmp-dir /path/to/另一版/result]
"""
import argparse, os, sys
import numpy as np
import pandas as pd

NOMINAL = {1: 68.27, 2: 95.45, 3: 99.73}
# 联合 2D 椭圆 (χ²_2) 名义覆盖: P = 1 - exp(-k²/2)
JOINT_NOMINAL = {1: (1 - np.exp(-0.5)) * 100,
                 2: (1 - np.exp(-2.0)) * 100,
                 3: (1 - np.exp(-4.5)) * 100}


def r2(t, p):
    d = t - p
    return 1 - (d ** 2).sum() / (((t - t.mean()) ** 2).sum() + 1e-8)


def joint_coverage(npz_path):
    """协方差模式专属: 联合 2D 椭圆覆盖 (χ²_2), 返回 {k:(经验%,名义%)} 或 None"""
    if not os.path.exists(npz_path):
        return None
    d = np.load(npz_path)
    if 'cov_total' not in d:
        return None
    mu = d['mu']; cov = d['cov_total']; t = d['true']
    inv = np.linalg.inv(cov)
    diff = t - mu
    md = np.einsum('bi,bij,bj->b', diff, inv, diff)  # Mahalanobis² (B,)
    out = {}
    for k in (1, 2, 3):
        out[k] = (float(np.mean(md <= k * k)) * 100, JOINT_NOMINAL[k])
    return out


def load_mode(out_dir, mode):
    path = os.path.join(out_dir, f'mc1000_{mode}_predictions.csv')
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def mode_metrics(df):
    rows = []
    for pi, pn in enumerate(['age', 'met']):
        t = df[f'true_{pn}'].values
        mu = df[f'mu_{pn}'].values
        st = df[f'sigma_total_{pn}'].values
        sa = df[f'sigma_alea_{pn}'].values
        se = df[f'sigma_epi_{pn}'].values
        res = t - mu
        sd = float(np.std(res)); mae = float(np.mean(np.abs(res)))
        keep = np.abs(res - res.mean()) <= 3 * res.std()
        sd_c = float(np.std(res[keep]))
        rcov = {}
        for k in (1, 2, 3):
            rcov[k] = float(np.mean(np.abs(res) <= k * st) * 100)
        rows.append({
            'param': pn, 'scatter_raw': sd, 'scatter_3s': sd_c,
            'mae': mae, 'r2': r2(t, mu),
            'cov1': rcov[1], 'cov2': rcov[2], 'cov3': rcov[3],
            'mean_sigma_total': float(st.mean()),
            'mean_sigma_alea': float(sa.mean()),
            'mean_sigma_epi': float(se.mean()),
        })
    return rows


def is_cov_run(out_dir):
    # 任一已存在的模式 npz 都可判定协方差标志;
    # 不再硬性要求 multimodal 必须存在 (消融可能只跑 bridge_only/mm_bridge)
    for m in ('multimodal', 'image_only', 'spectrum_only', 'mm_bridge', 'bridge_only'):
        npz = os.path.join(out_dir, f'mc1000_{m}.npz')
        if os.path.exists(npz):
            d = np.load(npz)
            return bool(d.get('cov', 0)) and 'cov_total' in d
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='result',
                   help='本版推理结果目录 (含 mc1000_*.npz/.csv)')
    p.add_argument('--cmp-dir', default=None,
                   help='另一版 result/ (协方差↔对角 对比用); 例如本版对角时指向协方差版')
    a = p.parse_args()

    modes = ['multimodal', 'image_only', 'spectrum_only', 'mm_bridge', 'bridge_only']
    dfs = {m: load_mode(a.out_dir, m) for m in modes}
    present = [m for m in modes if dfs[m] is not None]
    cov_run = is_cov_run(a.out_dir)

    print("\n" + "=" * 78)
    print(f"  AION-CLIP + NLL + 1000 MC Dropout — 评估结果  ({'满协方差' if cov_run else '对角'} Σ)")
    print("=" * 78)

    # ---- 表 1: 三模式精度对比 (体现为什么要用多模态) ----
    print("\n【表1】三模式精度对比 (测试集, 点估计 μ)")
    print(f"  {'模式':14s} {'参数':12s} {'σ(raw)':>9s} {'σ(3σ截)':>9s} "
          f"{'R²':>7s} {'MAE':>7s} {'meanσtot':>9s}")
    for m in present:
        for r in mode_metrics(dfs[m]):
            print(f"  {m:14s} {r['param']:12s} {r['scatter_raw']:9.4f} "
                  f"{r['scatter_3s']:9.4f} {r['r2']:7.4f} {r['mae']:7.4f} "
                  f"{r['mean_sigma_total']:9.4f}")

    # 多模态增益判定
    if 'multimodal' in present and 'spectrum_only' in present:
        mm = {r['param']: r for r in mode_metrics(dfs['multimodal'])}
        sp = {r['param']: r for r in mode_metrics(dfs['spectrum_only'])}
        img = {r['param']: r for r in mode_metrics(dfs.get('image_only'))} if 'image_only' in present else {}
        print("\n  [多模态增益] MM 同时优于 SP 与 IMG 即证明融合价值:")
        for pn in ['age', 'met']:
            beat_sp = mm[pn]['scatter_raw'] < sp[pn]['scatter_raw']
            beat_img = (pn in img) and (mm[pn]['scatter_raw'] < img[pn]['scatter_raw'])
            print(f"    {pn:12s}: MM σ={mm[pn]['scatter_raw']:.4f} | "
                  f"SP σ={sp[pn]['scatter_raw']:.4f} ({'✅MM优' if beat_sp else '❌SP优'}) | "
                  f"IMG σ={img[pn]['scatter_raw']:.4f} ({'✅MM优' if beat_img else 'N/A'})")

    # ---- 表 2: 校准 (NLL σ 自标定) ----
    print("\n【表2】校准: 经验覆盖 vs 名义值 (MM 模式, σ_total)")
    print(f"  {'参数':12s} {'1σ 经验':>9s} {'名义':>7s} {'2σ 经验':>9s} {'名义':>7s} "
          f"{'3σ 经验':>9s} {'名义':>7s}")
    if 'multimodal' in present:
        for r in mode_metrics(dfs['multimodal']):
            print(f"  {r['param']:12s} {r['cov1']:9.2f} {NOMINAL[1]:7.2f} "
                  f"{r['cov2']:9.2f} {NOMINAL[2]:7.2f} {r['cov3']:9.2f} {NOMINAL[3]:7.2f}")
    for m in present:
        if m == 'multimodal':
            continue
        print(f"  — {m} —")
        for r in mode_metrics(dfs[m]):
            print(f"    {r['param']:12s} 1σ={r['cov1']:.2f}% 2σ={r['cov2']:.2f}% "
                  f"3σ={r['cov3']:.2f}%")

    # 协方差模式: 联合 2D 椭圆覆盖 (χ²_2)
    if cov_run and 'multimodal' in present:
        jc = joint_coverage(os.path.join(a.out_dir, 'mc1000_multimodal.npz'))
        if jc:
            print("\n  [联合 2D 椭圆覆盖 (χ²_2, 含 age–metallicity 相关)] MM 模式:")
            print(f"    {'kσ':>4s} {'经验覆盖':>10s} {'名义覆盖':>10s}")
            for k in (1, 2, 3):
                ev, nv = jc[k]
                print(f"    {k}σ  {ev:9.2f}% {nv:10.2f}%")

    # ---- 表 3: aleatoric / epistemic 分解 (MM) ----
    print("\n【表3】不确定性分解 (MM 模式): aleatoric=数据噪声, epistemic=模型")
    print(f"  {'参数':12s} {'meanσtot':>9s} {'meanσalea':>9s} {'meanσepi':>9s} "
          f"{'epi占比%':>9s}")
    if 'multimodal' in present:
        for r in mode_metrics(dfs['multimodal']):
            tot = r['mean_sigma_total']; alea = r['mean_sigma_alea']; epi = r['mean_sigma_epi']
            epi_pct = 100 * epi / tot if tot > 0 else 0
            print(f"  {r['param']:12s} {tot:9.4f} {alea:9.4f} {epi:9.4f} {epi_pct:9.2f}")
    if cov_run and 'multimodal' in present:
        npz = np.load(os.path.join(a.out_dir, 'mc1000_multimodal.npz'))
        if 'rho_total' in npz:
            rho = float(np.mean(npz['rho_total']))
            print(f"  [平均 age–metallicity 相关系数 ρ] = {rho:+.3f}  "
                  f"(协方差 NLL 显式建模了两者误差的相关)")

    # ---- 表 4: 协方差 vs 对角 方法对比 ----
    print("\n【表4】方法对比: 满协方差 NLL vs 基准对角 NLL (MM 模式)")
    if a.cmp_dir:
        cmp_dfs = {m: load_mode(a.cmp_dir, m) for m in modes}
        cmp_present = [m for m in modes if cmp_dfs[m] is not None]
        if 'multimodal' in cmp_present:
            self_mm = {r['param']: r for r in mode_metrics(dfs['multimodal'])}
            cmp_mm = {r['param']: r for r in mode_metrics(cmp_dfs['multimodal'])}
            print(f"  {'参数':12s} {'本版 σ(raw)':>12s} {'对比版 σ(raw)':>13s} "
                  f"{'Δσ':>9s} {'本版R²':>8s} {'对比版R²':>8s}")
            for pn in ['age', 'met']:
                s0 = self_mm[pn]['scatter_raw']; s1 = cmp_mm[pn]['scatter_raw']
                print(f"  {pn:12s} {s0:12.4f} {s1:13.4f} {s0-s1:+9.4f} "
                      f"{self_mm[pn]['r2']:8.4f} {cmp_mm[pn]['r2']:8.4f}")
            print("  ✓ 协方差版若持平/略优对角版, 且联合校准更准, 即证明建模相关 ρ 有效且不损精度。")
        else:
            print("  对比目录缺少 multimodal 结果, 跳过。")
    else:
        print("  (未指定 --cmp-dir; 协方差↔对角 对比请在另一版 result/ 上跑 "
              "evaluate.py --cmp-dir 指向本目录)")
        if 'multimodal' in present:
            mm = {r['param']: r for r in mode_metrics(dfs['multimodal'])}
            print(f"  本版 MM (raw): age σ={mm['age']['scatter_raw']:.4f} "
                  f"met σ={mm['met']['scatter_raw']:.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
