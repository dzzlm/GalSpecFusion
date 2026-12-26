# -*- coding: utf-8 -*-
"""
calib_utils.py — 覆盖率的"模型自洽"阈值

为什么要这个模块
----------------
覆盖率必须用**模型自己声明的预测分布**的分位点来算, 否则换了似然只是在搬数字:

  高斯模型 N(μ, Σ):      d² = rᵀΣ⁻¹r ~ χ²₂
                        → 名义 α 的临界值 = χ²₂ 的 α 分位 (68.27% → 2.2957)
                        → 边际半宽 = 1.0σ, 2.0σ, 3.0σ

  Student-t 模型 t₂(μ, Σ, ν): d² ~ 2·F(2, ν)
                        → 名义 α 的临界值 = 2·F⁻¹_{2,ν}(α)
                        → 边际半宽 = |t_ν| 的 α 分位 (≠ 1σ/2σ/3σ)

用 χ²₂ 阈值去评一个 t 模型会**系统性低估**覆盖率 (t 尾巴更重), 得出"改似然反而更差"
的假结论。所以训练用 t、评估也必须用 t 的阈值。

纯 numpy (无 scipy 依赖):
  F_{2,ν} 的 CDF:  1 - (ν/(ν+2x))^{ν/2}
  F_{2,ν} 的逆:    x = (ν/2)·((1-α)^{-2/ν} - 1)
  |t_ν| 的分位:    蒙特卡洛 (一次性, 结果缓存)

用法
----
    from calib_utils import joint_thresh, marg_mult, NOMINAL

    THR  = joint_thresh(None)      # 高斯: {'1sigma': 2.2957, ...}
    THR  = joint_thresh(4.0)       # t(ν=4): {'1sigma': 3.101, ...}
    mult = marg_mult(None)         # (1.0, 2.0, 3.0)
    mult = marg_mult(4.0)          # (1.19, 2.87, 5.55) 之类
"""
import numpy as np

NOMINAL = {'1sigma': 0.6827, '2sigma': 0.9545, '3sigma': 0.9973}
LEVELS = ('1sigma', '2sigma', '3sigma')

# 高斯 (χ²₂) 临界值, 硬编码以便无依赖运行
CHI2_2 = {'1sigma': 2.2957, '2sigma': 6.1801, '3sigma': 11.8298}

_T_CACHE = {}


def f2_cdf(x, nu):
    """F(2, ν) 的 CDF。"""
    return 1.0 - (nu / (nu + 2.0 * np.asarray(x))) ** (nu / 2.0)


def f2_ppf(alpha, nu):
    """F(2, ν) 的逆 CDF。nu → ∞ 时退化为 χ²₂ 分位。"""
    return 0.5 * nu * ((1.0 - alpha) ** (-2.0 / nu) - 1.0)


def joint_thresh(nu=None):
    """联合 (2D) 覆盖的 d² 临界值。nu=None → 高斯 (χ²₂); 给定 ν → 2·F⁻¹_{2,ν}。"""
    if nu is None or not np.isfinite(nu):
        return dict(CHI2_2)
    return {k: float(2.0 * f2_ppf(NOMINAL[k], nu)) for k in LEVELS}


def _t_abs_quantile(alpha, nu, n=2_000_000, seed=12345):
    """|t_ν| 的 alpha 分位 (蒙特卡洛, 纯 numpy)。缓存。"""
    key = (round(alpha, 6), round(nu, 4))
    if key in _T_CACHE:
        return _T_CACHE[key]
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    g = rng.chisquare(nu, n) / nu
    q = float(np.quantile(np.abs(z / np.sqrt(g)), alpha))
    _T_CACHE[key] = q
    return q


def marg_mult(nu=None):
    """边际覆盖的半宽倍数 (乘以 σ_scale)。nu=None → (1, 2, 3)。"""
    if nu is None or not np.isfinite(nu):
        return (1.0, 2.0, 3.0)
    return tuple(_t_abs_quantile(NOMINAL[k], nu) for k in LEVELS)


def describe(nu=None):
    """一行说明当前阈值来源, 便于写进 summary 防止口径混淆。"""
    if nu is None or not np.isfinite(nu):
        return 'thresholds: Gaussian (chi2_2, 2.2957/6.1801/11.8298)'
    t = joint_thresh(nu)
    m = marg_mult(nu)
    return (f'thresholds: Student-t nu={nu:g} (2*F^-1_2,nu = '
            f'{t["1sigma"]:.3f}/{t["2sigma"]:.3f}/{t["3sigma"]:.3f}; '
            f'marginal mult = {m[0]:.3f}/{m[1]:.3f}/{m[2]:.3f})')


if __name__ == '__main__':
    print(describe(None))
    for nu in (3.0, 4.0, 5.0, 8.0, 30.0):
        print(describe(nu))
