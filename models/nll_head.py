"""
NLL 概率回归头 + 标准对角高斯 NLL 损失 + 满协方差矩阵 NLL 损失

对应 GalspecCNN 的标准高斯 NLL 改动:
    loss = 0.5 * Σ_i [(y_i − μ_i)² / σ_i² + log σ_i² + log 2π]   (对角, β=1.0)
或满协方差版:
    loss = 0.5 * [(y−μ)ᵀ Σ⁻¹ (y−μ) + log|Σ| + 2 log 2π]          (协方差, β=1.0)
β 固定为 1.0 (标准形式), σ / Σ 由网络预测并自标定 (MLE)。

对角模式: 每个参数 (age, metallicity) 输出 (μ, log σ²) 共 4 通道。
协方差模式: 输出 (μ_age, μ_met, L11, L21, L22) 共 5 通道, Σ = L Lᵀ (含相关 ρ)。
推理时配合 MC Dropout 可分解 aleatoric (数据噪声) / epistemic (模型) 不确定性。

================================================================================
v2 数值稳定性修复 (2026-10-16) —— 解决 AMP(fp16) 下 NLL 第 7 epoch 变 nan
================================================================================
现象: E6 指标完全正常 (MM age σ=0.2085 R²=0.690), E7 单个 batch 起 loss=nan,
      随后整 epoch 参数被污染 → 全部 nan。

根因 (fp16 下溢→上溢链):
    log_var.clamp(-10, 4)      →  小值被压到 -10
    log_var.exp()              →  exp(-10)=4.54e-5  <  fp16 最小正规数 6.1e-5
                               →  fp16 下溢为 0
    var = 0 + VAR_EPS(1e-6)    →  VAR_EPS 在 fp16 也是非正规数, 同样下溢为 0
                               →  var 实际为 0
    maha = diff² / var         →  1/0 → inf (或极大值)
    loss = 0.5*(inf + ...)     →  inf  →  backward: inf*0 / inf-inf → nan
    →  梯度 nan →  参数 nan →  不可逆污染

修复三件套:
  (1) upcast_fp32  : 所有 NLL 内部计算强制 fp32, 与外部 autocast 解耦;
                     在最外层把最终 loss 转回原 dtype, AMP 图与 GradScaler 不受影响。
  (2) 收紧下限      : LOG_VAR_MIN : -10 → -8 (σ² 下限 3.35e-4, 1/σ²≈2985);
                     VAR_EPS    : 1e-6 → 1e-4 (fp16 可正规表示);
                     新增 MIN_VAR 硬地板, 双保险。
  (3) 相关中间量也用 fp32 算 (det / logdet / maha), 消除协方差模式在 fp16 下
      det 极小导致的 overflow。
================================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# log σ² 裁剪范围, 防止数值爆炸 / 消失
# v2: 下限从 -10 收紧到 -8 —— exp(-8)=3.35e-4, 1/σ²≈2985,
#     配合标准化后的残差 (典型 |diff| ≲ 3) 得 maha ≲ 2.7e4,
#     仍低于 fp16 上限 65504, 且给 fp32 路径留足安全余量。
LOG_VAR_MIN = -8.0
LOG_VAR_MAX = 4.0

# v2: VAR_EPS 从 1e-6 提到 1e-4 —— fp16 最小正规数 ≈ 6.1e-5,
#     1e-6 在 fp16 下会下溢为 0, 等于没加; 1e-4 可正规表示。
VAR_EPS = 1e-4

# v2: σ² 硬地板 (双保险): var = max(exp(clamp(log_var)), MIN_VAR)
#     MIN_VAR = exp(LOG_VAR_MIN) = 3.3546e-4
MIN_VAR = math.exp(LOG_VAR_MIN)

# NLL 内部计算 dtype: 强制 fp32, 与外部 autocast 无关
_NLL_DTYPE = torch.float32


def _as_fp32(*tensors):
    """把张量 (们) 提升到 fp32, 返回 (提升后张量..., 原始 dtype)。
    若输入已是 fp32 则返回原对象 (零拷贝), dtype 记为 None 表示无需回退。"""
    out, orig = [], None
    for t in tensors:
        if t.dtype in (torch.float16, torch.bfloat16):
            if orig is None:
                orig = t.dtype
            out.append(t.float())
        else:
            out.append(t)
    return out, orig


def _restore(x: torch.Tensor, orig_dtype) -> torch.Tensor:
    """把 fp32 结果转回原始 dtype (保持 AMP 计算图一致)。
    在 fp32 里做 .mean() 后再降精度, 避免 fp16 累加溢出。"""
    if orig_dtype is not None:
        return x.to(orig_dtype)
    return x


def standard_gaussian_nll(mu: torch.Tensor,
                          log_var: torch.Tensor,
                          targets: torch.Tensor,
                          clamp: bool = True,
                          sum_over_params: bool = False) -> torch.Tensor:
    """
    标准对角高斯负对数似然 (β=1.0)  —— v2 数值稳定版

    Args:
        mu:      (B, 2) 预测均值
        log_var: (B, 2) 预测 log σ²
        targets: (B, 2) 真实值
    Returns:
        scalar loss (对 B×2 取平均)
    """
    # ---- (1) 全程 fp32, 隔离 fp16 下溢/上溢 ----
    (mu, log_var, targets_32), orig_dtype = _as_fp32(mu, log_var, targets)

    if clamp:
        log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)

    # ---- (2) 双保险的方差下限 ----
    var = log_var.exp() + VAR_EPS
    var = var.clamp_min(MIN_VAR)          # 硬地板, 杜绝 1/0

    diff = targets_32 - mu
    maha = (diff ** 2) / var
    loss = 0.5 * (maha + log_var + math.log(2 * math.pi))

    # ---- (3) fp32 下求均值后再降精度 ----
    result = loss.sum(dim=-1).mean() if sum_over_params else loss.mean()
    return _restore(result, orig_dtype)


def standard_gaussian_nll_per_param(mu, log_var, targets, clamp=True):
    """返回每个参数的平均 NLL (用于诊断), shape (2,) —— v2 数值稳定版"""
    (mu, log_var, targets_32), orig_dtype = _as_fp32(mu, log_var, targets)

    if clamp:
        log_var = log_var.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
    var = log_var.exp() + VAR_EPS
    var = var.clamp_min(MIN_VAR)

    diff = targets_32 - mu
    maha = (diff ** 2) / var
    loss = 0.5 * (maha + log_var + math.log(2 * math.pi))
    return _restore(loss.mean(dim=0), orig_dtype)   # (2,)


# ---------------------------------------------------------------------------
# 协方差矩阵 NLL (满 2×2 Σ, 含 age–metallicity 相关 ρ)
# 头输出 (μ_age, μ_met, L11, L21, L22); Σ = L Lᵀ (L 下三角, 保证半正定)
#   a = softplus(L11)+eps > 0,  c = softplus(L22)+eps > 0,  b = L21 (可正可负)
#   Σ = [[a²,   a·b ],
#        [a·b, b²+c²]]   ;  det = (a·c)² ;  logdet = 2(log a + log c)
# ---------------------------------------------------------------------------
COV_EPS = 1e-3
# 防御性裁剪: 原始 L 参数裁剪到 ±30, 软加性只挡住病理性极值
# (softplus(30)≈30, 远超过合理 σ 上限; 正常训练范围内的值完全不受影响)。
# Σ=L·Lᵀ 参数化本身已保证 PD 与有限 logdet, 此裁剪仅作训练鲁棒性保险。
L_PARAM_CLAMP = 30.0
# v2: 协方差模式下 a / c 的硬地板 (fp32 下的 log(a) 安全值)
L_DIAG_MIN = 1e-3


def _L_to_abc(L_params: torch.Tensor, eps: float = COV_EPS):
    """L 参数 → (a, b, c), 全程 fp32, a/c 带地板。"""
    L_params = L_params.clamp(-L_PARAM_CLAMP, L_PARAM_CLAMP)
    a = (F.softplus(L_params[..., 0]) + eps).clamp_min(L_DIAG_MIN)
    b = L_params[..., 1]
    c = (F.softplus(L_params[..., 2]) + eps).clamp_min(L_DIAG_MIN)
    return a, b, c


def multivariate_gaussian_nll(mu: torch.Tensor,
                              L_params: torch.Tensor,
                              targets: torch.Tensor,
                              eps: float = COV_EPS) -> torch.Tensor:
    """
    满协方差高斯 NLL (β=1.0, d=2) —— v2 数值稳定版

    Args:
        mu:      (B, 2) 预测均值
        L_params:(B, 3) 下三角 Cholesky 参数 [L11, L21, L22]
        targets: (B, 2) 真实值
    Returns:
        scalar loss (对 B 取平均)
    """
    # ---- 全程 fp32: det=(a·c)² 在 fp16 下极易下溢 → 1/det 上溢 ----
    (mu, L_params, targets_32), orig_dtype = _as_fp32(mu, L_params, targets)

    a, b, c = _L_to_abc(L_params, eps)
    det = (a * a) * (c * c)                       # (a·c)²  > 0
    det = det.clamp_min(MIN_VAR * MIN_VAR)        # 硬地板防 1/det 上溢
    logdet = 2.0 * (torch.log(a) + torch.log(c))

    dx = targets_32[:, 0] - mu[:, 0]
    dy = targets_32[:, 1] - mu[:, 1]
    # maha = (1/det)[(b²+c²)·dx² − 2ab·dx·dy + a²·dy²]
    maha = ((b * b + c * c) * dx * dx
            - 2.0 * a * b * dx * dy
            + a * a * dy * dy) / det
    loss = 0.5 * (maha + logdet + 2.0 * math.log(2 * math.pi))

    return _restore(loss.mean(), orig_dtype)


# ---------------------------------------------------------------------------
# Student-t 满协方差 NLL (ν 固定) —— 重尾似然, 与高斯**嵌套** (ν→∞ 复原高斯)
#
# 动机 (E5 过覆盖诊断):
#   高斯似然只有一个"尺度"旋钮, 必须同时解释"中心宽度"和"尾部质量"。当残差重尾
#   (光谱的坏红移/AGN/双星) 时, 唯一的出路是把所有人的 σ 一起抬高 → 1σ 过覆盖
#   (实测 83.4% vs 名义 68.3%)。Student-t 用 ν 单独解释尾部, 尺度只负责中心。
#
# 密度 (p=2):
#   p(r) = Γ((ν+p)/2) / (Γ(ν/2)(νπ)^{p/2} |Σ|^{1/2}) · (1 + d²/ν)^{-(ν+p)/2}
# 损失:
#   L = 0.5·logdet(Σ) + ((ν+p)/2)·log(1 + d²/ν) - const
#   const = lnΓ((ν+p)/2) - lnΓ(ν/2) - (p/2)·ln(νπ)
# ν→∞ 时: 0.5·logdet + 0.5·d² + (p/2)ln(2π) —— 精确退回高斯 (已数值验证)。
# ---------------------------------------------------------------------------
def multivariate_student_t_nll(mu: torch.Tensor,
                               L_params: torch.Tensor,
                               targets: torch.Tensor,
                               nu: float = 4.0,
                               eps: float = COV_EPS) -> torch.Tensor:
    """
    Student-t 满协方差 NLL (ν 固定, 不可学习 —— 固定 ν 更稳且更好解释)。

    Args:
        mu:      (B, 2) 预测均值
        L_params:(B, 3) 下三角 Cholesky 参数 [L11, L21, L22]
        targets: (B, 2) 真实值
        nu:      自由度; 建议 3/5/8 扫描, nu>=200 等价高斯
    Returns:
        scalar loss (对 B 取平均)
    """
    (mu, L_params, targets_32), orig_dtype = _as_fp32(mu, L_params, targets)

    a, b, c = _L_to_abc(L_params, eps)
    det = (a * a) * (c * c)
    det = det.clamp_min(MIN_VAR * MIN_VAR)
    logdet = 2.0 * (torch.log(a) + torch.log(c))

    dx = targets_32[:, 0] - mu[:, 0]
    dy = targets_32[:, 1] - mu[:, 1]
    maha = ((b * b + c * c) * dx * dx
            - 2.0 * a * b * dx * dy
            + a * a * dy * dy) / det

    p = 2.0
    const = (math.lgamma(0.5 * (nu + p)) - math.lgamma(0.5 * nu)
             - 0.5 * p * math.log(nu * math.pi))
    loss = 0.5 * logdet + 0.5 * (nu + p) * torch.log1p(maha / nu) - const

    return _restore(loss.mean(), orig_dtype)


def cov_from_L(L_params: torch.Tensor, eps: float = COV_EPS) -> torch.Tensor:
    """下三角参数 → 对称协方差矩阵 Σ (..., 2, 2) —— v2 全程 fp32"""
    (L_params,), orig_dtype = _as_fp32(L_params)
    a, b, c = _L_to_abc(L_params, eps)
    S11 = a * a
    S12 = a * b
    S22 = b * b + c * c
    out = torch.stack([torch.stack([S11, S12], -1),
                       torch.stack([S12, S22], -1)], -2)
    return _restore(out, orig_dtype)


def marginal_sigma_from_L(L_params: torch.Tensor,
                          eps: float = COV_EPS) -> torch.Tensor:
    """协方差矩阵边际 σ (age, met), shape (..., 2) —— v2 全程 fp32"""
    (L_params,), orig_dtype = _as_fp32(L_params)
    a, b, c = _L_to_abc(L_params, eps)
    sig_age = a
    sig_met = torch.sqrt(b * b + c * c)
    out = torch.stack([sig_age, sig_met], -1)
    return _restore(out, orig_dtype)


# ---------------------------------------------------------------------------
# v2 新增: 通用安全包装 + 健康检查工具
# ---------------------------------------------------------------------------
def safe_nll(nll_fn, mu, rest, targets, **kw):
    """
    NaN/Inf 防护包装: 调用 nll_fn, 若结果非有限则返回 (loss, ok=False)。

    在训练循环里应写成:
        loss_mm, ok = safe_nll(standard_gaussian_nll, mu_mm, rest_mm, tgt)
        if not ok:
            logger.warning("[skip] non-finite MM NLL at step %d", step)
            opt.zero_grad(); continue
    前置检查在 fp32 下完成, 避免 fp16 假性 inf 误判。

    Returns:
        (loss_tensor, is_finite: bool)
    """
    loss = nll_fn(mu, rest, targets, **kw)
    ok = bool(torch.isfinite(loss).all())
    if not ok:
        # 兜底返回一个 0 损失 (会被调用方 skip), 保证类型一致
        return torch.zeros((), dtype=loss.dtype, device=loss.device), False
    return loss, True


def check_finite(module: nn.Module, name: str = "module"):
    """返回 module 中非有限的参数名列表 (空列表 = 健康)。"""
    bad = []
    for n, p in module.named_parameters():
        if p is not None and not torch.isfinite(p).all():
            bad.append(f"{name}.{n}")
    return bad


def clamp_log_var_stats(log_var: torch.Tensor) -> dict:
    """诊断用: 统计 log_var 有多少比例被 clamp 打到边界 (判断 σ 是否被压死)。"""
    with torch.no_grad():
        lv = log_var.detach()
        n = lv.numel()
        return {
            'frac_at_min': float((lv <= LOG_VAR_MIN + 1e-6).sum()) / max(n, 1),
            'frac_at_max': float((lv >= LOG_VAR_MAX - 1e-6).sum()) / max(n, 1),
            'min': float(lv.min()), 'max': float(lv.max()),
            'mean': float(lv.mean()),
        }


class ImageAdapter(nn.Module):
    """图像 Task Adapter: 冻结 DINOv2 特征 → 残差适配到 SDSS 回归任务
    (与 train_nll.ImageAdapter 一致, 抽到此处便于推理脚本复用)"""
    def __init__(self, dim=1024, hidden=512, p=0.4):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, dim))
    def forward(self, x):
        return x + self.adapter(x)


class NLLHead(nn.Module):
    """
    概率回归头

    对角模式 (cov=False, mse=False): 输出 (μ_age, logσ²_age, μ_met, logσ²_met) → 4 通道
    协方差模式 (cov=True,  mse=False): 输出 (μ_age, μ_met, L11, L21, L22)     → 5 通道
        Σ = L Lᵀ (L 下三角, 半正定), 含 age–metallicity 相关 ρ
    确定性模式 (mse=True): 输出 (μ_age, μ_met) → 2 通道, 仅点估计 (无不确定性)

    Dropout 在推理时保持开启即为 MC Dropout 的来源之一。
    forward 返回 (mu, rest): rest 对角为 log_var(B,2), 协方差为 L_params(B,3);
        mse 模式 rest=None (确定性, 无 σ)。

    v2 修复: rest 分支输出后即做 clamp 到 [LOG_VAR_MIN, LOG_VAR_MAX]
    (对角模式) / ±L_PARAM_CLAMP (协方差模式), 使**前向输出本身**就处于安全区,
    而不是等到 loss 里才保护 —— 这样 MC Dropout 推理端拿到的 σ 也一定有限。
    """

    def __init__(self, input_dim: int, hidden_dims: list = [128], p: float = 0.4,
                 cov: bool = False, mse: bool = False):
        super().__init__()
        self.cov = cov
        self.mse = mse
        out_ch = 2 if mse else (5 if cov else 4)
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.GELU(), nn.Dropout(p)]
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(in_dim, out_ch)

    def forward(self, x: torch.Tensor):
        """
        Args:   x: (B, D) 融合特征
        Returns: (mu (B,2), rest) ; mse 模式 rest=None
        """
        z = self.out(self.net(x))
        mu = z[:, :2]
        if self.mse:
            return mu, None
        rest = z[:, 2:]
        # v2: 输出端即 clamp, 保证下游 (loss / 推理 / metrics) 拿到的一定有限
        if self.cov:
            rest = rest.clamp(-L_PARAM_CLAMP, L_PARAM_CLAMP)
        else:
            rest = rest.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        return mu, rest


class NLLSlimMLP(nn.Module):
    """单模态 baseline 头 (image_only / spectrum_only): NLL / 确定性 MSE 版 SlimMLP"""

    def __init__(self, in_dim: int, p: float = 0.4, cov: bool = False, mse: bool = False):
        super().__init__()
        self.mse = mse
        self.cov = cov
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(p),
            nn.Linear(128, 2 if mse else (5 if cov else 4)))

    def forward(self, x):
        z = self.net(x)
        mu = z[:, :2]
        if self.mse:
            return mu, None
        rest = z[:, 2:]
        # v2: 输出端 clamp (与 NLLHead 一致)
        if self.cov:
            rest = rest.clamp(-L_PARAM_CLAMP, L_PARAM_CLAMP)
        else:
            rest = rest.clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        return mu, rest


class NLLResidualGatedFusion(nn.Module):
    """
    残差门控融合 (光谱为主干 + 图像残差补充) 的 NLL 版

    与 train_v6.ResidualGatedFusion 结构一致, 仅把最终 head 从 Linear→2
    改为 NLLHead。forward 返回 (mu, rest) (rest 同 NLLHead 约定)。
    """

    def __init__(self, dim: int = 1024, fusion_dim: int = 512, p: float = 0.4,
                 cov: bool = False, mse: bool = False):
        super().__init__()
        self.img_proj = nn.Sequential(nn.Linear(dim, fusion_dim), nn.GELU(), nn.Dropout(p))
        self.spec_proj = nn.Sequential(nn.Linear(dim, fusion_dim), nn.GELU(), nn.Dropout(p))
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, fusion_dim), nn.GELU(), nn.Dropout(p),
            nn.Linear(fusion_dim, fusion_dim), nn.Sigmoid())
        self.head = NLLHead(fusion_dim, [128], p, cov=cov, mse=mse)

    def forward(self, img_emb, spec_emb):
        img_proj = self.img_proj(img_emb)
        spec_proj = self.spec_proj(spec_emb)
        gate = self.gate(torch.cat([img_emb, spec_emb], dim=-1))   # (B, fusion_dim)
        fused = spec_proj + gate * img_proj    # 光谱主干 + 图像残差补充
        return self.head(fused)


class ImageToSpectrumBridge(nn.Module):
    """
    Image→Spectrum 翻译桥 (框架 B: uncertainty-aware modality translation)

    输入:  i_e = adapter(encode_image(img)) ∈ ℝ^D   (D = align_dim)
    输出(hetero=True):  (ŝ_e, log_var)  —— ŝ_e ∈ ℝ^D 是与真实光谱嵌入 s_e 同空间的合成光谱;
                        log_var ∈ ℝ^B 是逐源翻译不确定性(标量, 各嵌入维同方差)。
    输出(hetero=False, 向后兼容):  ŝ_e

    结构:  net: Linear(D, H) → GELU → Dropout(p) → Linear(H, D)
          var_head(hetero): Linear(D, H//2) → GELU → Dropout(p) → Linear(H//2, 1)
    - 训练目标(hetero=True): 异方差高斯 NLL —— 图像易→log_var 小, 图像难/罕见形态→log_var 大。
    - 训练目标(hetero=False): L_bridge = ||ŝ_e − s_e||² (MSE 重建)。
    - 仅当 --bridge-lambda > 0 启用; 默认 0 ⇒ 完全不影响原 A / 单模态行为。
    """

    def __init__(self, dim: int = 1024, hidden: int = None, p: float = 0.4, hetero: bool = True):
        super().__init__()
        if hidden is None:
            hidden = dim
        self.hetero = hetero
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(hidden, dim))
        if hetero:
            self.var_head = nn.Sequential(
                nn.Linear(dim, max(hidden // 2, 8)), nn.GELU(), nn.Dropout(p),
                nn.Linear(max(hidden // 2, 8), 1))

    def forward(self, i_e: torch.Tensor):
        s_hat = self.net(i_e)
        if not self.hetero:
            return s_hat
        log_var = self.var_head(i_e).squeeze(-1)          # (B,)
        return s_hat, log_var
