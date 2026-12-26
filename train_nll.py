# -*- coding: utf-8 -*-
"""
train_nll.py — 在 AION-CLIP 融合架构上加入标准高斯 NLL 概率回归头 + 1000 次 MC Dropout 推理

相比 train_v6 (确定性 MSE 头), 本脚本只改"头 + 损失":
  - 头: 对角模式输出 (μ, log σ²) 共 4 通道; 协方差模式 (--cov) 输出 (μ, L11, L21, L22) 共 5 通道
  - 损失: 标准对角高斯 NLL (β=1.0) 或 满协方差高斯 NLL (--cov, β=1.0, 含 age-metallicity 相关 ρ)
  - 推理: infer_mc1000.py 用 MC Dropout 分解 aleatoric(数据噪声) / epistemic(模型) 不确定性

数据 / 划分: 沿用李萍的 SDSS DR7 样本 + 她的精确划分 (--liping-split 复现 80/10/10, random_state=2)
            → 与李萍 baseline (age σ=0.1506, met σ=0.1402) 直接可比。

架构 (体现 AstroCLIP 预训练): 冻结的 AstroCLIP 编码器 (DINOv2 ViT-L + GPT-2) 提供图像/光谱特征,
                      仅训练 图像 Task Adapter + 残差门控融合 + 轻量 NLL 头。

三种模式 (体现为什么要用多模态):
  multimodal    图像 + 真实光谱  → 最高精度
  image_only    仅图像 (+Adapter) → 光谱缺失场景 baseline
  spectrum_only 仅光谱           → 光谱单模态 baseline
  MM 同时优于 SP 与 IMG 即证明多模态融合的增益。

用法 (服务器):
    python train_nll.py --npz /path/to/data.npz \
        --ckpt /path/to/astroclip_clean_state_dict.pt \
        --epochs 80 --bs 8 --liping-split [--cov]

================================================================================
v2 数值稳定性修复 (2026-10-16) —— 解决 E7 出现 nan
================================================================================
E6 指标完全正常 (MM age σ=0.2085 R²=0.690), E7 单个 batch 起 loss=nan,
随后参数被污染 → 全 nan。根因是标准高斯 NLL 的 maha 项 (diff²/σ²) 在
AMP(fp16) 下 σ² 下溢为 0 → 1/σ² 上溢为 inf → backward 得 nan。

本版修复 (共 6 处, 见各处 [v2-FIX-n] 注释):
  [v2-FIX-1] NLL 内部强制 fp32 (在 nll_head.py 内完成 upcast, 此处无需改调用)
  [v2-FIX-2] 收紧 log_var clamp (-10→-8) + VAR_EPS 1e-6→1e-4 + MIN_VAR 硬地板
             (nll_head.py 内)
  [v2-FIX-3] 对角模式默认改用 bf16 AMP (指数位同 fp32, 不会 inf); 无 bf16 支持时
             自动回退 fp32。新增 --no-amp / --amp-dtype {bf16,fp16,fp32} 开关。
  [v2-FIX-4] 训练循环加 loss / grad 有限性检查, 非有限 batch 直接 skip, 不再污染整轮
  [v2-FIX-5] 每 epoch 结束检查参数健康度; 若出现非有限参数则回滚到上一个 best 权重
             (止损: 不再让一个坏 batch 毁掉后面所有 epoch)
  [v2-FIX-6] 修复 metrics / validate 的健壮性: 空张量保护 (修 "std(): degrees of freedom
             is <= 0" 警告来源), 以及 mse 模式 rest=None 的处理。
================================================================================
"""
import argparse, logging, yaml, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np


def set_seed(seed):
    """固定随机种子 (numpy/torch/cuda/cudnn), 保证训练与 MC Dropout 推理可复现。"""
    if seed is None:
        return
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


from models import AIONCLIPFusion
from models.nll_head import (standard_gaussian_nll, multivariate_gaussian_nll,
                             multivariate_student_t_nll,
                             marginal_sigma_from_L, NLLResidualGatedFusion,
                             NLLSlimMLP, ImageToSpectrumBridge, safe_nll, check_finite,
                             LOG_VAR_MIN, LOG_VAR_MAX, L_PARAM_CLAMP)
from data import create_npz_dataloaders

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class Standardizer:
    """训练集 Z-score 标准化 (只对训练集拟合, 避免泄漏)"""
    def __init__(self, ages, mets):
        self.age_m, self.age_s = float(ages.mean()), float(ages.std()) + 1e-8
        self.met_m, self.met_s = float(mets.mean()), float(mets.std()) + 1e-8
    def encode(self, x):
        return torch.stack([(x[:, 0] - self.age_m) / self.age_s,
                            (x[:, 1] - self.met_m) / self.met_s], dim=1)
    def decode(self, x):
        return torch.stack([x[..., 0] * self.age_s + self.age_m,
                            x[..., 1] * self.met_s + self.met_m], dim=-1)


class ImageAdapter(nn.Module):
    """图像 Task Adapter: 冻结 DINOv2 特征 → 残差适配到 SDSS 回归任务"""
    def __init__(self, dim=1024, hidden=512, p=0.4):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, dim))
    def forward(self, x):
        return x + self.adapter(x)


def remove_abnor(pred, tgt):
    residual = tgt - pred
    # [v2-FIX-6] 残差含 nan/inf 时直接原样返回, 避免 mask 全 False 导致下游空张量
    if not torch.isfinite(residual).all():
        return pred, tgt, torch.ones_like(residual, dtype=torch.bool)
    mean = residual.mean(); sd = residual.std()
    mask = (residual < mean + 3 * sd) & (residual > mean - 3 * sd)
    # [v2-FIX-6] 若 3σ mask 后样本过少 (numel <= 1), 跳过截尾直接用全样本,
    #   否则 torch.std 自由度为 0 → nan (原日志里那条 UserWarning 的来源)
    if mask.sum() <= 1:
        return pred, tgt, torch.ones_like(residual, dtype=torch.bool)
    return pred[mask], tgt[mask], mask


def compute_single(p, t):
    """[v2-FIX-6] 统一在 fp32 + CPU 上算统计量, 且对空/单元素张量做保护"""
    p = p.detach().float().reshape(-1)
    t = t.detach().float().reshape(-1)
    n = int(t.numel())
    if n == 0:
        return {'std': float('nan'), 'mae': float('nan'),
                'mse': float('nan'), 'r2': float('nan'), 'n': 0}
    d = p - t
    # 自由度 >= 2 才计算样本标准差, 否则返回 nan (不再触发 warning)
    if n >= 2:
        std_v = float(torch.std(d))
        sst = float(((t - t.mean()) ** 2).sum())
        r2 = float(1 - float((d ** 2).sum()) / (sst + 1e-8))
    else:
        std_v = float('nan')
        r2 = float('nan')
    return {'std': std_v,
            'mae': float(torch.abs(d).mean()),
            'mse': float((d ** 2).mean()),
            'r2': r2,
            'n': n}


def decode_sigma(rest, cov):
    """[v2-FIX-6] 由 rest 解出预测 σ (B,2) 并保证有限; rest=None 返回 None"""
    if rest is None:
        return None
    if cov:
        return marginal_sigma_from_L(rest)
    # 对角: rest 为 log_var, 已 clamp; clamp 用 nll_head 的同一组常数
    return rest.clamp(LOG_VAR_MIN, LOG_VAR_MAX).exp().sqrt()


def metrics(mu_norm, rest, target_orig, std, cov=False):
    """点估计 μ 精度 (反标准化后) + 平均预测 σ (校准代理)
    rest: 对角模式为 log_var(B,2); 协方差模式为 L_params(B,3); mse 模式为 None"""
    p = std.decode(mu_norm); t = target_orig
    r = {}
    sig = decode_sigma(rest, cov)      # None (mse) / (B,2)
    for i, n in enumerate(['age', 'metallicity']):
        pi, ti = p[:, i], t[:, i]
        raw = compute_single(pi, ti)
        pc, tc, _ = remove_abnor(pi, ti)
        clean = compute_single(pc, tc)
        if sig is None:
            mps = raw['std']           # 无预测 σ 时退回实测 std (占位)
        else:
            si = sig[:, i].detach().float().reshape(-1)
            sfin = si[torch.isfinite(si)]
            mps = float(sfin.mean()) if sfin.numel() > 0 else float('nan')
        r[n] = {'raw': raw, 'clean': clean, 'mean_pred_sigma': mps}
    return r


def fmt_m(name, m):
    a, m_ = m['age'], m['metallicity']
    ar, mr = a['raw'], m_['raw']
    return (f"{name:9s} | age σ={ar['std']:.4f} R²={ar['r2']:.3f} "
            f"σpred={a['mean_pred_sigma']:.3f} | "
            f"met σ={mr['std']:.4f} R²={mr['r2']:.3f} "
            f"σpred={m_['mean_pred_sigma']:.3f}")


def fmt_m_both(name, m):
    lines = []
    for n in ['age', 'metallicity']:
        raw, clean = m[n]['raw'], m[n]['clean']
        lines.append(
            f"    {n:12s} raw: σ={raw['std']:.4f} R²={raw['r2']:.4f} "
            f"MAE={raw['mae']:.4f} σpred={m[n]['mean_pred_sigma']:.4f} | "
            f"clean: σ={clean['std']:.4f} R²={clean['r2']:.4f} "
            f"(n={clean['n']}/{raw['n']})")
    return f"  {name}:\n" + "\n".join(lines)


def validate(model, gated, adapter, img_head, sp_head, loader, std, device,
             cov=False, mse=False):
    """[v2-FIX-6] validate 全程 fp32 + 收集时过滤非有限值, 保证报告指标干净"""
    was_training = model.training
    model.eval(); gated.eval(); adapter.eval()
    img_head.eval(); sp_head.eval()
    out = {}
    with torch.no_grad():
        for mode in ['multimodal', 'image_only', 'spectrum_only']:
            mu_l, rest_l, at = [], [], []
            for b in loader:
                img = b['image'].to(device); spec = b['spectrum'].to(device)
                with torch.autocast(device_type='cuda' if 'cuda' in device else 'cpu',
                                    dtype=torch.float32, enabled=False):
                    if mode == 'multimodal':
                        i_e = adapter(model.encode_image(img))
                        s_e = model.encode_spectrum(spec)
                        mu, rest = gated(i_e, s_e)
                    elif mode == 'image_only':
                        i_e = adapter(model.encode_image(img))
                        mu, rest = img_head(i_e)
                    else:
                        s_e = model.encode_spectrum(spec)
                        mu, rest = sp_head(s_e)
                mu = mu.float()
                mu_l.append(mu)
                if not mse and rest is not None:
                    rest_l.append(rest.float())   # MSE 模式 rest=None, 不收集
                at.append(b['labels'].to(device).float())
            mu = torch.cat(mu_l); tgt = torch.cat(at)
            rest = torch.cat(rest_l) if rest_l else None
            # [v2-FIX-6] 过滤非有限样本, 避免个别坏点把整段指标变 nan
            keep = torch.isfinite(mu).all(dim=1) & torch.isfinite(tgt).all(dim=1)
            if rest is not None:
                keep = keep & torch.isfinite(rest).all(dim=1)
            n_bad = int((~keep).sum())
            if n_bad > 0:
                logger.warning(f"[validate/{mode}] drop {n_bad} non-finite rows "
                               f"({n_bad}/{mu.shape[0]})")
            if keep.sum() == 0:
                logger.error(f"[validate/{mode}] all rows non-finite, metrics=nan")
                mu = torch.zeros(0, 2, device=device); tgt = torch.zeros(0, 2, device=device)
                rest = None if rest is None else torch.zeros(0, rest.shape[1], device=device)
            else:
                mu, tgt = mu[keep], tgt[keep]
                rest = rest[keep] if rest is not None else None
            out[mode] = metrics(mu, rest, tgt, std, cov=cov)
    if was_training:
        model.train(); gated.train(); adapter.train()
        img_head.train(); sp_head.train()
    return out


def make_amp_dtype(name, device, cov):
    """[v2-FIX-3] 选择 AMP dtype。

    - cov 模式强制 fp32 (协方差 NLL 的 det 极小 → maha overflow)
    - 对角模式优先 bf16: 指数位与 fp32 相同 (8 位), 不会像 fp16 那样在
      σ²≈4.5e-5 处下溢为 0; 精度损失对回归任务可忽略
    - GPU 不支持 bf16 (V100/2080Ti 等) 时自动回退 fp32, 并在日志中说明
    """
    if name == 'fp32' or cov:
        if cov and name != 'fp32':
            logger.info("cov 模式强制 fp32 (协方差 NLL det 极小, fp16/bf16 均有 overflow 风险)")
        return torch.float32, False
    if name == 'fp16':
        return torch.float16, True
    if name == 'bf16':
        if 'cuda' in device and torch.cuda.is_bf16_supported():
            return torch.bfloat16, True
        logger.warning("当前 GPU 不支持 bf16 → 自动回退 fp32 (速度会慢但稳定)")
        return torch.float32, False
    return torch.float32, False


def train_nll(npz_path, ckpt_path, epochs=80, bs=8, lr=5e-4, device='cuda',
              liping_split=False, cov=False, out_dir='result', no_amp=False,
              mse=False, no_pretrain=False, pretrain_unfrozen=False,
              gate_bias=0.0, gate_lr_scale=1.0, aux_w_max=0.3, aux_w_min=0.1,
              early_stop='sum', amp_dtype='bf16', skip_bad_batch=True,
              grad_clip=5.0, seed=None, dropout=0.4,
              likelihood='gauss', t_nu=4.0, head_wd=0.15, bridge_lambda=0.0,
              bridge_hetero=True, diag_nll_sum=False):
    if diag_nll_sum and (cov or mse or likelihood != 'gauss'):
        raise ValueError('--diag-nll-sum 仅用于 diagonal Gaussian NLL (不加 --cov/--mse)')
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)   # 必须在模型构建(参数初始化)与 DataLoader(shuffle)之前
    with open('configs/default.yaml') as f: cfg = yaml.safe_load(f)
    model = AIONCLIPFusion(cfg).to(device)
    if no_pretrain:
        logger.info("=== FROM-SCRATCH 模式 (E3): 不加载 AstroCLIP 预训练权重, "
                    "编码器随机初始化 + 全量训练 ===")
    elif pretrain_unfrozen:
        model.load_astroclip_weights(ckpt_path)
        logger.info("=== PRETRAIN-UNFROZEN 模式 (E3-bis 受控消融): 加载 AstroCLIP 权重 "
                    "+ 全量解冻编码器 (与 --no-pretrain 同可训容量, 仅初始化不同) ===")
    else:
        model.load_astroclip_weights(ckpt_path)
        logger.info("=== PRETRAIN-FROZEN 模式 (主实验/E1/E2): 加载 AstroCLIP 权重 "
                    "+ 冻结编码器 (仅末 2 block 可训) ===")
    align_dim = model.align_dim

    # ---- 图像 adapter + 头 (3 模式) ----
    # mse=True: 确定性 MSE 回归头 (2 通道, 仅点估计); cov 与 mse 互斥
    adapter = ImageAdapter(dim=align_dim, p=dropout).to(device)
    gated = NLLResidualGatedFusion(dim=align_dim, fusion_dim=512, p=dropout,
                                   cov=cov, mse=mse).to(device)  # MM
    img_head = NLLSlimMLP(align_dim, p=dropout, cov=cov, mse=mse).to(device)   # image_only baseline
    sp_head = NLLSlimMLP(align_dim, p=dropout, cov=cov, mse=mse).to(device)    # spectrum_only baseline

    # ---- 框架 B: 图像→光谱翻译桥 (仅当 --bridge-lambda > 0 启用) ----
    # 训练目标(hetero=True): 异方差高斯 NLL —— Bridge 同时输出 ŝ_e 与逐源 log σ²_trans(x),
    #   图像易→log_var 小, 图像难/罕见形态→log_var 大; 推理时把逐源翻译不确定度并入预测协方差。
    # 训练目标(hetero=False): L_bridge = ||Bridge(i_e) − s_e||² (MSE 重建, 向后兼容)。
    bridge = None
    if bridge_lambda and bridge_lambda > 0:
        bridge = ImageToSpectrumBridge(dim=align_dim, p=dropout, hetero=bridge_hetero).to(device)
        logger.info(f"=== 框架 B: 启用 ImageToSpectrumBridge (λ_bridge={bridge_lambda:g}, "
                    f"hetero={bridge_hetero}) ===")

    # ---- 似然选择 (E5 过覆盖修正) ----
    # gauss: 原行为 (标准高斯 NLL, β=1.0)
    # t:     Student-t 重尾似然 (ν 固定), 残差重尾时不再靠"整体抬高 σ"吸收尾部
    # 注意: 用 t 训练后, 覆盖率评估必须用 t 的临界值 (calib_utils.joint_thresh(nu)),
    #       否则会系统性低估覆盖率, 得出"改似然更差"的假结论。
    if likelihood == 't':
        if not cov:
            raise SystemExit('--likelihood t 目前只支持满协方差模式 (加 --cov); '
                             '对角高斯版未实现 t 似然')
        nll_fn = multivariate_student_t_nll
        nll_kw = {'nu': float(t_nu)}
        logger.info(f"=== 似然: Student-t (nu={t_nu:g}, 满协方差) ===")
    else:
        nll_fn = multivariate_gaussian_nll if cov else standard_gaussian_nll
        nll_kw = {'sum_over_params': True} if (diag_nll_sum and not cov) else {}
        logger.info("=== 似然: 标准高斯 (β=1.0) ===")
    logger.info(f"=== 头/融合层 weight_decay = {head_wd:g} "
                f"({'关掉 —— 避免 L2 把 Cholesky 尺度参数拉向 softplus(0)=0.693' if head_wd == 0 else ('原行为' if head_wd == 0.15 else '自定义')}) ===")

    # ---- 门控初始偏置 (E4 后续调优旋钮) ----
    # 门控 = sigmoid(...): 默认 bias=0 → 初始门开度 0.5 (一半图像残差一开始就混入).
    # 负偏置 (如 -2 → 开度 0.12) 让模型从"接近纯光谱主干"出发, 自行学习图像残差开合
    # (highway network 式 carry bias)。gate_bias=0.0 时行为与原版完全一致。
    gate_params = list(gated.gate.parameters())
    gate_ids = set(id(p) for p in gate_params)
    if gate_bias != 0.0:
        with torch.no_grad():
            # gate = Sequential(Linear, GELU, Dropout, Linear, Sigmoid):
            # [-1] 是 Sigmoid (无 bias), bias 在 [-2] = Sigmoid 前那层 Linear
            gated.gate[-2].bias.fill_(gate_bias)
        logger.info(f"门控初始偏置 gate_bias={gate_bias} → 初始门开度 "
                    f"sigmoid={1.0 / (1.0 + math.exp(-gate_bias)):.3f}")

    # ---- 编码器可训练性 + 参数组 ----
    ENC_LR_FACTOR = 0.1  # 全量训练编码器时用较低 LR 稳定收敛 (head/fusion 保持主 lr)
    if no_pretrain or pretrain_unfrozen:
        # 全量可训分支: 从零 (随机初始化) 或 预训练+解冻 (E3-bis)
        # —— 两者可训容量一致, 唯一差异为编码器初始化 (随机 vs AstroCLIP 预训练)
        model.unfreeze_encoders()
        enc_params = (list(model.image_encoder.parameters())
                      + list(model.spectrum_encoder.parameters()))
        enc_ids = set(id(p) for p in enc_params)
        # 注意: adapter/gated/img_head/sp_head 是 model 外的独立模块, 必须显式加入,
        # 否则不进 optimizer → 静默不训练 (E3 服务器版有此bug的教训: 随机头不可能有好结果).
        rest_params = ([p for p in model.parameters() if id(p) not in enc_ids]
                       + [p for p in (list(adapter.parameters()) + list(gated.parameters())
                                      + list(img_head.parameters()) + list(sp_head.parameters())
                                      + (list(bridge.parameters()) if bridge is not None else []))
                          if id(p) not in gate_ids])
        param_groups = [
            {'params': enc_params, 'lr': lr * ENC_LR_FACTOR, 'weight_decay': 0.15},
            {'params': rest_params, 'lr': lr, 'weight_decay': head_wd},
            {'params': gate_params, 'lr': lr * gate_lr_scale, 'weight_decay': head_wd},
        ]
        n_enc = sum(p.numel() for p in enc_params) / 1e6
        n_rest = sum(p.numel() for p in rest_params) / 1e6
        tag = 'from-scratch' if no_pretrain else 'pretrain-unfrozen'
        logger.info(f"Trainable (fully-trainable, {tag}): encoder={n_enc:.1f}M (lr*{ENC_LR_FACTOR}), "
                    f"rest(head/adapter/fusion/bridge)={n_rest:.1f}M (lr)")
    else:
        # 预训练: 冻结编码器, 仅训末 2 个 block + cross_attn/mlp + 头 (与 v6 一致)
        model.freeze_encoders()
        for p in model.image_encoder.cross_attention.parameters(): p.requires_grad = True
        for p in model.image_encoder.mlp.parameters(): p.requires_grad = True
        for blk in model.image_encoder.backbone.blocks[-2:]:
            for p in blk.parameters(): p.requires_grad = True
        for blk in model.spectrum_encoder.backbone.blocks[-2:]:
            for p in blk.parameters(): p.requires_grad = True

        img_blk = [p for blk in model.image_encoder.backbone.blocks[-2:]
                   for p in blk.parameters() if p.requires_grad]
        sp_blk = [p for blk in model.spectrum_encoder.backbone.blocks[-2:]
                  for p in blk.parameters() if p.requires_grad]
        low_lr = set(id(p) for p in img_blk + sp_blk)
        other = ([p for p in model.parameters()
                  if p.requires_grad and id(p) not in low_lr and id(p) not in gate_ids]
                 + [p for p in (list(adapter.parameters()) + list(gated.parameters())
                                + list(img_head.parameters()) + list(sp_head.parameters())
                                + (list(bridge.parameters()) if bridge is not None else []))
                    if id(p) not in gate_ids])
        param_groups = [
            {'params': other, 'lr': lr, 'weight_decay': head_wd},
            {'params': img_blk, 'lr': lr * 0.01, 'weight_decay': 0.15},
            {'params': sp_blk, 'lr': lr * 0.01, 'weight_decay': 0.15},
            {'params': gate_params, 'lr': lr * gate_lr_scale, 'weight_decay': head_wd},
        ]
        n_other = sum(p.numel() for p in other) / 1e6
        n_low = sum(p.numel() for p in img_blk + sp_blk) / 1e6
        logger.info(f"Trainable: head/adapter/fusion={n_other:.1f}M, "
                    f"encoder末2层={n_low:.1f}M")

    train_loader, val_loader, test_loader = create_npz_dataloaders(
        npz_path, bs, liping_split=liping_split)
    train_ages = train_loader.dataset.ages[train_loader.dataset.indices]
    train_mets = train_loader.dataset.mets[train_loader.dataset.indices]
    std = Standardizer(train_ages, train_mets)

    opt = AdamW(param_groups)
    # [fix] CosineAnnealingLR 的 T_max 不能为 0: epochs=1 时 epochs-1=0 会触发
    #        ZeroDivisionError。用 max(epochs-1, 1) 兜底, epochs>=2 (含正式 80)
    #        时行为不变 (T_max=epochs-1)。
    sched = SequentialLR(opt, [LinearLR(opt, start_factor=0.1, end_factor=1.0,
                                      total_iters=500),
                               CosineAnnealingLR(opt, max(epochs - 1, 1))], [1])

    # [v2-FIX-3] AMP dtype 选择: 对角模式默认 bf16 (不会 inf), cov 强制 fp32,
    #            --no-amp 等价于强制 fp32。GradScaler 仅 fp16 需要 (bf16/fp32 不需要)。
    amp_name = 'fp32' if no_amp else amp_dtype
    amp_torch_dtype, use_amp = make_amp_dtype(amp_name, device, cov)
    scaler = GradScaler() if (use_amp and amp_torch_dtype == torch.float16) else None
    logger.info(f"AMP: dtype={amp_torch_dtype}, enabled={use_amp}, "
                f"GradScaler={'on' if scaler is not None else 'off'}")
    all_params = [p for g in opt.param_groups for p in g['params']]
    grad_acc = max(1, 16 // bs)

    best, patience, no_imp = -float('inf'), 8, 0
    best_metrics, best_epoch = None, 0
    n_skipped_total = 0

    for epoch in range(epochs):
        model.train(); gated.train(); adapter.train()
        img_head.train(); sp_head.train()
        total_loss = 0.0; n_steps = 0; opt.zero_grad()
        n_skip = 0
        pbar = tqdm(train_loader, desc=f"E{epoch+1}/{epochs}")

        for step, batch in enumerate(pbar):
            img = batch['image'].to(device); spec = batch['spectrum'].to(device)
            tgt = std.encode(batch['labels']).to(device)

            # [v2-FIX-4] 前向 + 损失: 用 autocast(dtype=...) 指定 dtype;
            #   bf16 无 inf 风险, fp16 有风险但 NLL 内部已 upcast fp32 兜底
            amp_ctx = torch.autocast(device_type='cuda' if 'cuda' in device else 'cpu',
                                     dtype=amp_torch_dtype, enabled=use_amp)
            with amp_ctx:
                i_e = adapter(model.encode_image(img))
                s_e = model.encode_spectrum(spec)
                mu_mm, rest_mm = gated(i_e, s_e)
                if mse:
                    loss_mm = F.mse_loss(mu_mm, tgt)
                    ok_mm = bool(torch.isfinite(loss_mm).all())
                else:
                    loss_mm, ok_mm = safe_nll(nll_fn, mu_mm, rest_mm, tgt, **nll_kw)

                aux_w = max(aux_w_min, aux_w_max * (1 - epoch / epochs))
                mu_img, rest_img = img_head(i_e)
                mu_sp, rest_sp = sp_head(s_e)
                if mse:
                    loss_img = F.mse_loss(mu_img, tgt)
                    loss_sp = F.mse_loss(mu_sp, tgt)
                    ok_img = ok_sp = True
                else:
                    loss_img, ok_img = safe_nll(nll_fn, mu_img, rest_img, tgt, **nll_kw)
                    loss_sp, ok_sp = safe_nll(nll_fn, mu_sp, rest_sp, tgt, **nll_kw)

                # 框架 B: 图像→光谱翻译 (仅辅助训练, 不影响 MM 主干路径)
                # 关键修复 [2026-10-31]:
                #   (1) i_e 必须 .detach() —— 否则 bridge 的异方差梯度(原 D*log_var 项量级 10³)
                #       回灌共享 adapter/encoder, 连带把主 NLL 头方差拖向 0 (塌缩→-∞→梯度非有限→每步 skip)。
                #   (2) 异方差高斯 NLL 必须按维度归一化: 0.5*(log_var + mean_sq/var), mean_sq=Σ(ŝ−s)²/D。
                #       否则 D*log_var 项让 bridge 梯度比主损失大 ~500×, 同样崩。
                #   修正后 bridge 梯度回到 O(1), 作为纯辅助项 (λ=0.1 贡献 ~0.05)。
                if bridge is not None:
                    i_e_br = i_e.detach()   # 桥是独立监督任务, 不 reshape 共享编码器
                    if getattr(bridge, 'hetero', False):
                        s_e_bridge, log_var = bridge(i_e_br)
                        var = log_var.clamp(-10.0, 10.0).exp()          # (B,)
                        D = s_e_bridge.shape[-1]
                        # 逐维平均的异方差高斯 NLL (各嵌入维同方差, 逐源方差 var_i):
                        #   0.5*(log_var_i + mean_sq_i/var_i), mean_sq_i = Σ_d(ŝ_d−s_d)² / D
                        #   —— 省略常数项 0.5*D*log(2π); 图像易→log_var 小, 难/罕见形态→log_var 大。
                        sq = ((s_e_bridge - s_e) ** 2).sum(dim=-1)       # (B,)
                        mean_sq = sq / D
                        # [防御 2026-10-31] 防止嵌入量级过大时 mean_sq/var 溢出 → 梯度 Inf:
                        #   比值夹到 [0, 1e4], 并对非有限值做 nan_to_num, 杜绝参数爆炸。
                        ratio = (mean_sq / var).clamp(max=1e4)
                        loss_bridge = (0.5 * (log_var + ratio)).mean()
                        loss_bridge = torch.nan_to_num(loss_bridge,
                                                      nan=0.0, posinf=1e4, neginf=-1e4)
                    else:
                        s_e_bridge = bridge(i_e_br)
                        loss_bridge = F.mse_loss(s_e_bridge, s_e)
                    ok_bridge = bool(torch.isfinite(loss_bridge).all())
                else:
                    loss_bridge = torch.zeros((), device=device, dtype=torch.float32)
                    ok_bridge = True

                loss = (loss_mm + aux_w * loss_img + aux_w * loss_sp
                        + bridge_lambda * loss_bridge) / grad_acc

            # [v2-FIX-4] 非有限 batch 直接跳过, 不 backward / 不 step
            #   —— 这是"坏 batch 不再污染一整轮"的关键。判据横跨三个头,
            #   任一为非有限就整体跳过 (避免用 0 损失假装正常)。
            bad = (not ok_mm) or (not ok_img) or (not ok_sp) or (not ok_bridge) \
                  or (not bool(torch.isfinite(loss).all()))
            if bad:
                n_skip += 1; n_skipped_total += 1
                opt.zero_grad(set_to_none=True)
                pbar.set_postfix({'l': 'skip', 'skipped': n_skip})
                if n_skip <= 5:      # 只前几次打日志, 防止刷屏
                    logger.warning(f"  [skip] non-finite loss @E{epoch+1} step{step} "
                                   f"(mm_ok={ok_mm}, img_ok={ok_img}, sp_ok={ok_sp}, br_ok={ok_bridge})")
                if skip_bad_batch:
                    continue
                else:
                    logger.error("skip_bad_batch=False → 退出训练 (便于定位首个坏 batch)")
                    return None

            if scaler is not None:
                scaler.scale(loss).backward()
                if (step + 1) % grad_acc == 0:
                    scaler.unscale_(opt)
                    # [v2-FIX-4] grad norm 也检查, 非有限则跳过本次 step
                    gnorm = torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                    if not torch.isfinite(gnorm):
                        logger.warning(f"  [skip] non-finite grad norm @step{step}")
                        opt.zero_grad(set_to_none=True)
                        scaler.update()
                        continue
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if (step + 1) % grad_acc == 0:
                    gnorm = torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                    if not torch.isfinite(gnorm):
                        logger.warning(f"  [skip] non-finite grad norm @step{step}")
                        opt.zero_grad(set_to_none=True)
                        continue
                    opt.step(); opt.zero_grad(set_to_none=True)

            total_loss += loss.item() * grad_acc
            n_steps += 1
            pbar.set_postfix({'l': f'{loss.item()*grad_acc:.3f}',
                              'br': f'{loss_bridge.item():.3f}' if bridge is not None else '',
                              'skip': n_skip if n_skip else ''})

        # [v2-FIX-5] epoch 末参数健康检查: 一旦出现非有限参数, 回滚到上一个 best
        bad_p = check_finite(model, 'model') + check_finite(gated, 'gated') \
                + check_finite(adapter, 'adapter') + check_finite(img_head, 'img_head') \
                + check_finite(sp_head, 'sp_head') \
                + (check_finite(bridge, 'bridge') if bridge is not None else [])
        if bad_p:
            logger.error(f"  [FATAL] {len(bad_p)} non-finite params detected: "
                         f"{bad_p[:5]}{' ...' if len(bad_p) > 5 else ''}")
            ckpt_name = 'best_mse.pt' if mse else 'best_nll.pt'
            best_path = os.path.join(out_dir, ckpt_name)
            if os.path.exists(best_path):
                ck = torch.load(best_path, map_location=device)
                model.load_state_dict(ck['model'])
                gated.load_state_dict(ck['gated'])
                adapter.load_state_dict(ck['adapter'])
                img_head.load_state_dict(ck['img_head'])
                sp_head.load_state_dict(ck['sp_head'])
                if bridge is not None and ck.get('bridge') is not None:
                    bridge.load_state_dict(ck['bridge'])
                logger.error(f"  → 已回滚到 best epoch {ck.get('epoch','?')} 的权重, 继续训练")
            else:
                logger.error("  → 无 best checkpoint 可回滚, 终止训练")
                break

        sched.step()
        v = validate(model, gated, adapter, img_head, sp_head, val_loader, std,
                     device, cov=cov, mse=mse)

        # 早停信号: 默认三模式点估计 R² 之和; --early-stop mm 时仅按 multimodal 选 best epoch
        # (E4 发现 sum 口径对 MM 单独不一定最优 — 混杂之一, 此开关用于隔离)
        def _r2sum(d):
            s = 0.0
            for p in ['age', 'metallicity']:
                r2 = d[p]['raw']['r2']
                if r2 == r2 and abs(r2) != float('inf'):   # 过滤 nan/inf
                    s += r2
            return s

        if early_stop == 'mm':
            score = _r2sum(v['multimodal'])
        else:
            score = sum(_r2sum(v[m]) for m in v)

        mm_age = v['multimodal']['age']['raw']['std']
        sp_age = v['spectrum_only']['age']['raw']['std']
        mm_met = v['multimodal']['metallicity']['raw']['std']
        sp_met = v['spectrum_only']['metallicity']['raw']['std']
        gap_age = mm_age - sp_age
        gap_met = mm_met - sp_met

        mean_loss = total_loss / max(n_steps, 1)
        logger.info(f"\nE{epoch+1:3d} | train_loss={mean_loss:.4f}"
                    f"{f' (skipped {n_skip} batches)' if n_skip else ''}")
        logger.info(f"  {fmt_m('MM', v['multimodal'])}")
        logger.info(f"  {fmt_m('IMG', v['image_only'])}")
        logger.info(f"  {fmt_m('SP', v['spectrum_only'])}")
        logger.info(f"  → score(R²和)={score:.4f} | "
                    f"MM-SP ageσ={gap_age:+.4f}({'MM优' if gap_age<0 else 'SP优'}) "
                    f"metσ={gap_met:+.4f}({'MM优' if gap_met<0 else 'SP优'})")

        if score > best:
            best, no_imp, best_epoch = score, 0, epoch + 1
            best_metrics = v
            ckpt_name = 'best_mse.pt' if mse else 'best_nll.pt'
            torch.save({'model': model.state_dict(), 'gated': gated.state_dict(),
                        'adapter': adapter.state_dict(),
                        'img_head': img_head.state_dict(),
                        'sp_head': sp_head.state_dict(),
                        'bridge': bridge.state_dict() if bridge is not None else None,
                        'std_stats': {'age_m': std.age_m, 'age_s': std.age_s,
                                      'met_m': std.met_m, 'met_s': std.met_s},
                        'metrics': v, 'epoch': epoch + 1,
                        'liping_split': liping_split, 'cov': cov, 'mse': mse,
                        'hparams': {'gate_bias': gate_bias,
                                    'gate_lr_scale': gate_lr_scale,
                                    'aux_w_max': aux_w_max,
                                    'aux_w_min': aux_w_min,
                                    'early_stop': early_stop,
                                    'amp_dtype': str(amp_torch_dtype),
                                    'likelihood': likelihood,
                                    't_nu': float(t_nu) if likelihood == 't' else None,
                                    'head_wd': head_wd,
                                    'dropout': dropout,
                                    'bridge_lambda': bridge_lambda,
                                    'bridge_hetero': bool(bridge_hetero and bridge is not None)}},
                       os.path.join(out_dir, ckpt_name))
            logger.info(f"  ✓ saved best ({ckpt_name}, score={score:.4f})")
        else:
            no_imp += 1
            if no_imp >= patience:
                logger.info(f"  Early stop ({patience} epochs no improvement)")
                break

    if n_skipped_total:
        logger.warning(f"本轮共跳过 {n_skipped_total} 个非有限 batch "
                       f"(若占比高, 请检查数据是否含 nan 或调小 lr)")

    # ---- 最终测试 ----
    ckpt_name = 'best_mse.pt' if mse else 'best_nll.pt'
    ck = torch.load(os.path.join(out_dir, ckpt_name), map_location=device)
    model.load_state_dict(ck['model'])
    gated.load_state_dict(ck['gated'])
    adapter.load_state_dict(ck['adapter'])
    img_head.load_state_dict(ck['img_head'])
    sp_head.load_state_dict(ck['sp_head'])
    if bridge is not None and ck.get('bridge') is not None:
        bridge.load_state_dict(ck['bridge'])
    ck_cov = bool(ck.get('cov', False))
    v_test = validate(model, gated, adapter, img_head, sp_head, test_loader, std,
                     device, cov=ck_cov, mse=mse)

    logger.info("\n" + "=" * 70)
    tag = "确定性 MSE" if mse else "NLL"
    logger.info(f"  BEST EPOCH = {best_epoch}  |  FINAL TEST ({tag}, 点估计 μ)")
    logger.info("=" * 70)
    for mode in ['multimodal', 'image_only', 'spectrum_only']:
        logger.info(fmt_m_both(mode, v_test[mode]))
    mm_a = v_test['multimodal']['age']['raw']['std']
    sp_a = v_test['spectrum_only']['age']['raw']['std']
    mm_m = v_test['multimodal']['metallicity']['raw']['std']
    sp_m = v_test['spectrum_only']['metallicity']['raw']['std']
    logger.info(f"\n  [多模态增益] MM age σ={mm_a:.4f} vs SP age σ={sp_a:.4f} "
                f"(差 {mm_a-sp_a:+.4f}, {'✅ MM 优于 SP' if mm_a<sp_a else '❌ MM 仍不优于 SP'})")
    logger.info(f"  [多模态增益] MM met σ={mm_m:.4f} vs SP met σ={sp_m:.4f} "
                f"(差 {mm_m-sp_m:+.4f}, {'✅ MM 优于 SP' if mm_m<sp_m else '❌ MM 仍不优于 SP'})")
    logger.info("  [李萍 baseline 确定性] age σ=0.1506, met σ=0.1402 (无不确定性估计)")
    logger.info("  → 下一步: python infer_mc1000.py 做 1000 次 MC Dropout 推理 + 不确定性分解")
    return v_test


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--npz', required=True, help='SDSS DR7 数据 npz (raw 图像+光谱+标签)')
    p.add_argument('--ckpt', default='../AstroCLIP-main/astroclip_clean_state_dict.pt',
                   help='AstroCLIP 干净权重')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--liping-split', action='store_true',
                   help='对齐李萍划分 (80/10/10, random_state=2) 做严谨对比')
    p.add_argument('--cov', action='store_true',
                   help='协方差矩阵 NLL (满 2×2 Σ, 含 age-metallicity 相关 ρ); '
                        '默认对角标准高斯 NLL')
    p.add_argument('--mse', action='store_true',
                   help='确定性 MSE 回归 baseline (仅点估计 μ, 无不确定性); 与 --cov 互斥')
    p.add_argument('--no-amp', action='store_true',
                   help='禁用混合精度 (强制 fp32); cov 训练默认自动 fp32')
    # [v2-FIX-3] 新增: AMP 精度选择。fp16 是本次 nan 的物理根源 (σ² 下溢),
    #           默认改 bf16 —— 指数位与 fp32 一致, 不会下溢/上溢
    p.add_argument('--amp-dtype', choices=['bf16', 'fp16', 'fp32'], default='bf16',
                   help='AMP 精度 (默认 bf16, 数值最稳); fp16 为旧行为(易 nan); '
                        'fp32 等于关 AMP')
    # [v2-FIX-4] 新增: 是否跳过非有限 batch (默认开)
    p.add_argument('--skip-bad-batch', dest='skip_bad_batch', action='store_true',
                   default=True, help='跳过 loss/grad 非有限的 batch (默认开)')
    p.add_argument('--no-skip-bad-batch', dest='skip_bad_batch', action='store_false',
                   help='遇到非有限 batch 直接退出 (用于定位首个坏 batch)')
    p.add_argument('--grad-clip', type=float, default=5.0, help='梯度裁剪范数上限')
    p.add_argument('--seed', type=int, default=None,
                   help='随机种子 (None=不固定); 固定后训练可复现, 用于 reproducibility')
    p.add_argument('--dropout', type=float, default=0.4,
                   help='NLL 头/adapter/门控 dropout 率 (默认 0.4 = 原行为)')
    p.add_argument('--no-pretrain', action='store_true',
                   help='从零训练 (E3 预训练 vs 从零): 不加载 AstroCLIP 权重, 编码器随机初始化并全量训练')
    p.add_argument('--pretrain-unfrozen', action='store_true',
                   help='E3-bis 受控消融: 加载 AstroCLIP 权重但全量解冻编码器 (与 --no-pretrain '
                        '同可训容量, 唯一差异为初始化), 用于干净隔离「预训练」效应')
    p.add_argument('--gate-bias', type=float, default=0.0,
                   help='门控初始偏置 (E4 调优): sigmoid 初始门开度 = 1/(1+e^-bias). 负值(如 -2)'
                        '→ 从"接近纯光谱主干"出发自行学开门 (highway 式); 0.0 = 原行为(门≈0.5)')
    p.add_argument('--gate-lr-scale', type=float, default=1.0,
                   help='门控参数学习率倍率 (E4 调优): >1 让门学得快, <1 让门稳定; 1.0 = 原行为')
    p.add_argument('--aux-w-max', type=float, default=0.3,
                   help='单模态辅助损失初始权重 (线性衰减到 aux-w-min); 默认 0.3 = 原行为')
    p.add_argument('--aux-w-min', type=float, default=0.1,
                   help='单模态辅助损失末段权重; 默认 0.1 = 原行为')
    p.add_argument('--diag-nll-sum', action='store_true',
                   help='仅在 diagonal Gaussian NLL 下将两目标损失求和；默认关闭，保持原实现')
    p.add_argument('--early-stop', choices=['sum', 'mm'], default='sum',
                   help="best epoch 选择口径: 'sum'=三模式 R² 之和 (默认/原行为); "
                        "'mm'=仅按 multimodal R² 之和 (E4 混杂隔离用)")
    p.add_argument('--out-dir', default='result')
    # ---- E5 过覆盖修正: 似然 + 头部权重衰减 ----
    p.add_argument('--likelihood', choices=['gauss', 't'], default='gauss',
                   help="似然: 'gauss'=标准高斯 (原行为, β=1.0); 't'=Student-t 重尾似然 "
                        "(需 --cov, ν 由 --t-nu 固定)")
    p.add_argument('--t-nu', type=float, default=4.0,
                   help='Student-t 自由度 ν (固定不学); 建议扫 3/5/8, >=200 等价高斯')
    p.add_argument('--head-wd', type=float, default=0.15,
                   help='头/适配器/融合层的 weight_decay (编码器仍固定 0.15). '
                        '默认 0.15 = 原行为; 设 0 可去掉对 Cholesky 尺度参数的 L2 先验 '
                        '(L2 把 L11 拉向 0 ⇒ σ 拉向 softplus(0)=ln2≈0.693, 会顶大 σ)')
    p.add_argument('--bridge-lambda', type=float, default=0.0,
                   help='框架 B: 图像→光谱翻译桥 (ImageToSpectrumBridge) 的重建损失权重 λ. '
                        '0.0 = 不启用 (原行为); 建议 0.1。')
    p.add_argument('--no-bridge-hetero', action='store_true',
                   help='框架 B: 关闭异方差头(仅 MSE 重建桥, 向后兼容旧 checkpoint)。'
                        '默认开启 hetero —— Bridge 同时输出 ŝ_e 与逐源 log σ²_trans(x)。')
    a = p.parse_args()
    train_nll(a.npz, a.ckpt, a.epochs, a.bs, a.lr, a.device, a.liping_split,
              a.cov, a.out_dir, a.no_amp, a.mse, a.no_pretrain, a.pretrain_unfrozen,
              a.gate_bias, a.gate_lr_scale, a.aux_w_max, a.aux_w_min, a.early_stop,
              a.amp_dtype, a.skip_bad_batch, a.grad_clip, a.seed, a.dropout,
              a.likelihood, a.t_nu, a.head_wd, a.bridge_lambda,
              bridge_hetero=(not a.no_bridge_hetero),
               diag_nll_sum=a.diag_nll_sum)
