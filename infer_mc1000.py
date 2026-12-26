# -*- coding: utf-8 -*-
"""
infer_mc1000.py — 1000 次 MC Dropout 推理 + 不确定性分解

加载 train_nll.py 的 best_nll.pt, 在测试集上做 K 次 (默认 1000) MC Dropout 前向:
  - 保持 dropout 开启 (model.train() + 各头 train())
  - AstroCLIP 编码器仅含 LayerNorm (无 Dropout / BatchNorm), train() 与 eval() 对其等价;
    随机性只来自 adapter / 门控 / NLL 头等任务模块的 Dropout

逐源分解 (方差分解定律, 每个参数独立):
  σ²_aleatoric = mean_k(σ²_k)          数据噪声 (由网络预测的 σ², 已自标定)
  σ²_epistemic = var_k(μ_k)            模型不确定性 (MC 样本间 μ 的方差)
  σ²_total     = σ²_aleatoric + σ²_epistemic
  点估计 μ      = mean_k(μ_k)

输出 (result/):
  mc1000_<mode>.npz   原始数值阵列
  mc1000_predictions.csv  宽表 (每源 × 每参数 × {μ,σ_alea,σ_epi,σ_tot})
  (mode ∈ multimodal / image_only / spectrum_only / mm_bridge / bridge_only)
  mm_bridge = 框架 B: 缺失光谱时用 Bridge(i_e) 合成光谱喂入 gated 融合 (需训练时 --bridge-lambda>0);
             推理时通过 --sigma-trans-npz 将经验翻译协方差 Σ_trans 原生并入预测协方差
             (Σ = Σ_alea + Σ_epi + Σ_trans), 仅作用于该模式, 非全局温度缩放式重标定

用法:
    python infer_mc1000.py --ckpt-pt result/best_nll.pt \
        --npz /path/to/data.npz --ckpt /path/to/astroclip_clean_state_dict.pt \
        --mc 1000 --bs 16 --liping-split
"""
import argparse, logging, os, sys, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch, torch.nn.functional as F
import numpy as np
import pandas as pd

from models import AIONCLIPFusion
from models.nll_head import NLLResidualGatedFusion, NLLSlimMLP, ImageAdapter, ImageToSpectrumBridge

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed):
    """固定随机种子, 使 MC Dropout 的 dropout mask 采样可复现。"""
    if seed is None:
        return
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Standardizer:
    """兼容桩: 仅用于反序列化 train_nll.py 旧 checkpoint 中的 'std' 实例。
    推理端实际只用 std_stats 标量, 此类不会被调用。"""
    def __init__(self, age_m=0.0, age_s=1.0, met_m=0.0, met_s=1.0):
        self.age_m, self.age_s = age_m, age_s
        self.met_m, self.met_s = met_m, met_s
    def encode(self, x):
        raise NotImplementedError
    def decode(self, x):
        raise NotImplementedError


@torch.no_grad()
def mc_collect(mode, model, gated, adapter, img_head, sp_head, bridge, loader, device, K):
    """对单个模式做 K 次 MC 前向, 返回 (mu_stack, rest_stack)
       mu_stack:  (K, B, 2)
       rest_stack:对角模式 (K, B, 2) log σ²; 协方差模式 (K, B, 3) L_params

       mode 取值:
         multimodal     : 真实光谱 s_e 喂 gated (全模态, 主干)
         mm_bridge      : 框架 B — 缺失光谱时用 Bridge(i_e) 合成 ŝ_e 喂 gated
         bridge_only    : 框架 B 消融 — 仅用 Bridge 合成 ŝ_e 直接送光谱头预测, 不经 gated/不叠图像残差
         image_only     : 独立图像头 (无 Bridge)
         spectrum_only  : 独立光谱头
       缺失光谱的 mm_bridge / bridge_only 模式要求 bridge 不为 None。"""
    mu_list, rest_list, b_logvar = [], [], []
    for _ in range(K):
        m_b, r_b = [], []
        logvar_batches = []   # 该 pass 内各 batch 的逐源 log_var, 末尾拼成 (N,)
        for batch in loader:
            img = batch['image'].to(device); spec = batch['spectrum'].to(device)
            with torch.no_grad():
                if mode == 'multimodal':
                    i_e = adapter(model.encode_image(img))
                    s_e = model.encode_spectrum(spec)
                    mu, rest = gated(i_e, s_e)
                elif mode == 'mm_bridge':
                    if bridge is None:
                        raise RuntimeError("mode='mm_bridge' 需要 ImageToSpectrumBridge 权重 "
                                           "(训练时须 --bridge-lambda > 0); 当前 checkpoint 无 bridge")
                    i_e = adapter(model.encode_image(img))
                    if getattr(bridge, 'hetero', False):
                        s_e_star, log_var = bridge(i_e)   # ŝ_e 与逐源 log σ²_trans(x)
                        logvar_batches.append(log_var.detach().cpu())
                    else:
                        s_e_star = bridge(i_e)          # 框架 B: 合成光谱替代真实光谱
                    mu, rest = gated(i_e, s_e_star)
                elif mode == 'bridge_only':
                    # 框架 B 消融: 仅用 Bridge 合成 ŝ_e 直接送光谱头预测, 不经过 gated、不叠图像残差
                    # 等价于李萍 M₂ 式 "图像→合成光谱→直接预测"; 用于拆解 mm_bridge 增益来源。
                    if bridge is None:
                        raise RuntimeError("mode='bridge_only' 需要 ImageToSpectrumBridge 权重")
                    i_e = adapter(model.encode_image(img))
                    if getattr(bridge, 'hetero', False):
                        s_e_star, log_var = bridge(i_e)
                    else:
                        s_e_star = bridge(i_e)
                    mu, rest = sp_head(s_e_star)
                elif mode == 'image_only':
                    i_e = adapter(model.encode_image(img))
                    mu, rest = img_head(i_e)
                else:
                    s_e = model.encode_spectrum(spec)
                    mu, rest = sp_head(s_e)
            m_b.append(mu.cpu()); r_b.append(rest.cpu())
        mu_list.append(torch.cat(m_b, 0))
        rest_list.append(torch.cat(r_b, 0))
        if logvar_batches:   # 关键修复: 每个 pass 先把各 batch 沿样本维拼成 (N,), 再跨 pass stack 成 (K,N)
            b_logvar.append(torch.cat(logvar_batches, 0))
        if (_ + 1) % 1 == 0 or _ == 0:
            logger.info(f"    [{mode}] MC pass {_+1}/{K}")
    bridge_logvar = torch.stack(b_logvar, 0) if b_logvar else None   # (K,N) 或 None
    return torch.stack(mu_list, 0), torch.stack(rest_list, 0), bridge_logvar


def decompose(mu_stack, rest_stack, cov=False):
    """方差分解 (每个参数独立 / 协方差模式含相关)

    对角: σ²_alea = mean_k(σ²_k); σ²_epi = var_k(μ_k); σ²_tot = 和
    协方差: Σ_alea = mean_k(Σ_k); Σ_epi = cov_k(μ_k); Σ_tot = 和 (均满 2×2)

    返回 np arrays: mu(B,2), sigma_*(B,2) 边际 σ; 协方差模式额外 cov_*(B,2,2), rho_total(B,)
    """
    mu_point = mu_stack.mean(0)                     # (B,2)
    if cov:
        from models.nll_head import cov_from_L
        Sig_k = cov_from_L(rest_stack)              # (K,B,2,2)
        alea_var = Sig_k.mean(0)                    # (B,2,2)
        # epistemic: μ 在 K 个 MC 样本上的协方差 (B,2,2)
        mu_t = mu_stack.transpose(0, 1)             # (B,K,2)
        dev = mu_t - mu_t.mean(1, keepdim=True)
        epi_var = (dev.transpose(1, 2) @ dev) / mu_t.shape[1]   # /K, unbiased=False
        tot_var = alea_var + epi_var
        out = {
            'mu': mu_point.numpy(),
            'sigma_alea': np.sqrt(np.diagonal(alea_var, axis1=1, axis2=2)),
            'sigma_epi': np.sqrt(np.diagonal(epi_var, axis1=1, axis2=2)),
            'sigma_total': np.sqrt(np.diagonal(tot_var, axis1=1, axis2=2)),
            'cov_alea': alea_var.numpy(),
            'cov_epi': epi_var.numpy(),
            'cov_total': tot_var.numpy(),
        }
        d0 = tot_var.numpy()[:, 0, 0]; d1 = tot_var.numpy()[:, 1, 1]
        rho = tot_var.numpy()[:, 0, 1] / np.sqrt(d0 * d1 + 1e-12)
        out['rho_total'] = rho
    else:
        var_k = rest_stack.clamp(-10, 4).exp()      # (K,B,2) σ²
        alea_var = var_k.mean(0)                    # (B,2)
        epi_var = mu_stack.var(0, unbiased=False)   # (B,2)
        tot_var = alea_var + epi_var
        out = {
            'mu': mu_point.numpy(),
            'sigma_alea': alea_var.sqrt().numpy(),
            'sigma_epi': epi_var.sqrt().numpy(),
            'sigma_total': tot_var.sqrt().numpy(),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt-pt', default='result/best_nll.pt')
    p.add_argument('--npz', required=True)
    p.add_argument('--ckpt', default='../AstroCLIP-main/astroclip_clean_state_dict.pt')
    p.add_argument('--mc', type=int, default=1000)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--liping-split', action='store_true')
    p.add_argument('--modes', nargs='+',
                   default=['multimodal', 'image_only', 'spectrum_only'])
    p.add_argument('--out-dir', default='result')
    p.add_argument('--num-workers', type=int, default=0,
                   help='DataLoader worker 数; 推断建议 0 避免 nohup 多进程死锁')
    p.add_argument('--seed', type=int, default=None,
                   help='随机种子 (None=不固定); MC Dropout 采样可复现')
    p.add_argument('--dropout', type=float, default=0.4,
                   help='MC Dropout 率; 若 ckpt hparams 已存 dropout 则以其为准 (推荐不传, 自动匹配训练)')
    p.add_argument('--split', default='test', choices=['test', 'val'],
                   help='推理划分: test (默认) 或 val (用于校准拟合, 请配独立 --out-dir)')
    p.add_argument('--sigma-trans-npz', default=None,
                   help='框架 B: 经验翻译协方差 Σ_trans 的 npz (键 Sigma_trans, 2×2)。'
                        '仅在 mm_bridge 模式并入预测协方差, 使缺失光谱预测诚实标定。'
                        '不传则 mm_bridge 协方差不含翻译不确定度(过自信, 仅供对照)。')
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    set_seed(a.seed)
    with open('configs/default.yaml') as f: cfg = yaml.safe_load(f)
    device = a.device

    # ---- 模型 ----
    model = AIONCLIPFusion(cfg).to(device)
    model.load_astroclip_weights(a.ckpt)
    align_dim = model.align_dim

    # 先加载 checkpoint, 据此决定协方差通道数 (必须在构建各头之前!)
    # 训练端 gated/img_head/sp_head 均按 cov 标志构建 (5 通道 vs 4 通道),
    # 若先以默认 cov=False 构建再 load 5 通道 ck 会 size mismatch。
    ck = torch.load(a.ckpt_pt, map_location=device)
    cov = bool(ck.get('cov', False))
    # 似然口径随 checkpoint 走: t 模型必须让下游知道 ν, 否则覆盖率会用 χ²₂ 阈值而低估
    _hp = ck.get('hparams', {}) or {}
    _tn = _hp.get('t_nu', None)
    t_nu_ck = float(_tn) if _tn is not None else float('nan')   # nan = 高斯
    # dropout 率随 checkpoint 走: MC Dropout 推理前向必须用训练时的 p, 否则不确定度失真
    # (旧 ckpt 未存 dropout 时退回 --dropout 参数, 默认 0.4 —— 此时务必显式传 --dropout!)
    _ckpt_dropout = _hp.get('dropout', None)
    dropout_use = float(_ckpt_dropout) if _ckpt_dropout is not None else a.dropout
    logger.info(f"  checkpoint: cov(满协方差 NLL)={cov}  "
                f"likelihood={_hp.get('likelihood', 'gauss')}  "
                f"t_nu={t_nu_ck}  head_wd={_hp.get('head_wd', 'n/a')}  "
                f"dropout={dropout_use}{'' if _ckpt_dropout is not None else ' (来自 --dropout, ckpt 未存)'}")

    adapter = ImageAdapter(align_dim, p=dropout_use).to(device)
    gated = NLLResidualGatedFusion(align_dim, fusion_dim=512, p=dropout_use, cov=cov).to(device)
    img_head = NLLSlimMLP(align_dim, p=dropout_use, cov=cov).to(device)
    sp_head = NLLSlimMLP(align_dim, p=dropout_use, cov=cov).to(device)
    # 框架 B: 若 checkpoint 含 bridge 权重则加载 (用于 mm_bridge 缺失光谱推理)
    # hetero 标志随 checkpoint 走; 旧 checkpoint 无 var_head, load_state_dict(strict=False) 容错。
    bridge = None
    if ck.get('bridge') is not None:
        _bh = bool(_hp.get('bridge_hetero', False))
        bridge = ImageToSpectrumBridge(align_dim, p=dropout_use, hetero=_bh).to(device)
        bridge.load_state_dict(ck['bridge'], strict=False)
        logger.info(f"  已加载 ImageToSpectrumBridge 权重 (hetero={_bh}, 框架 B: 缺失光谱推理可用)")

    model.load_state_dict(ck['model'])
    gated.load_state_dict(ck['gated'])
    adapter.load_state_dict(ck['adapter'])
    img_head.load_state_dict(ck['img_head'])
    sp_head.load_state_dict(ck['sp_head'])
    if bridge is not None:
        bridge.load_state_dict(ck['bridge'])

    # 框架 B: 经验翻译协方差 Σ_trans —— 在带真实光谱的 held-out 上估得 (apply_trans_unc.py --mode estimate),
    # 推理时(仅 mm_bridge 模式)原生并入预测协方差 Σ = Σ_alea + Σ_epi + Σ_trans。
    # 这是对"图像→光谱模态翻译"引入的已知误差项做诚实传播, 不是全局温度缩放式重标定。
    Sigma_trans = None
    if a.sigma_trans_npz:
        st = np.load(a.sigma_trans_npz)
        Sigma_trans = np.array(st['Sigma_trans'], dtype=float)
        assert Sigma_trans.shape == (2, 2), f"Sigma_trans 必须为 2×2, 实际 {Sigma_trans.shape}"
        logger.info(f"  已加载翻译协方差 Σ_trans (框架 B mm_bridge 推理将并入预测协方差):\n{Sigma_trans}")
    if Sigma_trans is None and bridge is not None and getattr(bridge, 'hetero', False):
        logger.warning("  [!] hetero Bridge 但缺少 --sigma-trans-npz: 缺失光谱预测将不含逐源翻译不确定度 "
                       "(Σ_trans_global 形状锚缺失)。请提供经验翻译协方差 npz。")
    # 反标准化尺度 (只用显式保存的标量, 不依赖任何自定义类的反序列化)
    ss = ck.get('std_stats')
    if ss is None:
        raise KeyError("checkpoint 缺少 std_stats 标量, 无法反标准化; 请重新训练以生成干净的 best_nll.pt")
    # 注意: 反标准化 = z*std + mean (Standardizer.decode), 二者都需保留!
    age_m, met_m = float(ss.get('age_m', 0.0)), float(ss.get('met_m', 0.0))
    age_s, met_s = float(ss['age_s']), float(ss['met_s'])

    # ---- 数据 (test / val) ----
    from data import create_npz_dataloaders
    _, val_loader, test_loader = create_npz_dataloaders(
        a.npz, a.bs, liping_split=a.liping_split, num_workers=a.num_workers,
        cache=True)
    loader = val_loader if a.split == 'val' else test_loader
    ds = loader.dataset
    split_idx = ds.indices
    logger.info(f"  推理划分: {a.split} (N={len(split_idx)})")
    raw = np.load(a.npz, allow_pickle=True)
    img_names = np.array(raw['images_name'])[split_idx] if 'images_name' in raw else split_idx
    fits_names = np.array(raw['fits_name'])[split_idx] if 'fits_name' in raw else split_idx
    true_age = ds.ages[split_idx]; true_met = ds.mets[split_idx]
    true = np.stack([true_age, true_met], 1)  # (B,2) 原始尺度

    # ---- MC Dropout: 开启 dropout ----
    model.train(); gated.train(); adapter.train()
    img_head.train(); sp_head.train()

    summary_rows = []
    for mode in a.modes:
        logger.info(f"=== MC Dropout 推理: {mode} (K={a.mc}) ===")
        mu_stack, rest_stack, bridge_logvar = mc_collect(
            mode, model, gated, adapter, img_head, sp_head, bridge, loader, device, a.mc)
        d = decompose(mu_stack, rest_stack, cov=cov)
        # 反标准化到原始 dex 尺度: mu = z*std + mean; σ 只需 *std (线性变换不改变离散尺度)
        scale = np.array([age_s, met_s])  # (2,)
        loc = np.array([age_m, met_m])    # (2,) 均值偏移 (漏加会导致点估计整体偏移)
        mu = d['mu'] * scale + loc
        sigma_alea = d['sigma_alea'] * scale
        sigma_epi = d['sigma_epi'] * scale
        sigma_total = d['sigma_total'] * scale
        out = {'mu': mu, 'sigma_alea': sigma_alea, 'sigma_epi': sigma_epi,
               'sigma_total': sigma_total, 'true': true}

        # 协方差模式: 矩阵按 outer(scale,scale) 缩放, 额外存 cov_total / rho_total
        if cov:
            S = scale[:, None] * scale[None, :]            # (2,2)
            cov_total = d['cov_total'] * S
            # 框架 B: 仅 mm_bridge 模式, 原生并入经验翻译协方差 Σ_trans
            # (Σ = Σ_alea + Σ_epi + Σ_trans); 同时保留未加翻译不确定度的 raw 版本供对照。
            # - hetero Bridge: Σ_trans(x_i) = scale_i · Σ_trans_global, scale_i = exp(mean log_var_i)/V̄
            #   (逐源标定: 图像易→scale 小, 图像难→scale 大; 全体均值锚定到 Σ_trans_global)。
            # - 非 hetero (旧 ckpt): 常数 Σ_trans (向后兼容)。
            if mode == 'mm_bridge' and Sigma_trans is not None:
                out['cov_total_raw'] = cov_total.copy()
                if bridge_logvar is not None:
                    mean_logvar = bridge_logvar.float().mean(0)        # (B,) torch
                    trans_scale = mean_logvar.exp().clamp(1e-2, 1e2)
                    trans_scale = trans_scale / trans_scale.mean()      # 锚定均值=1 → 全体Σ_trans=Σ_trans_global
                    trans_scale = trans_scale.detach().cpu().numpy()    # → (B,) numpy, 与 cov_total/Sigma_trans 同类型
                    cov_total = cov_total + trans_scale[:, None, None] * Sigma_trans
                else:
                    cov_total = cov_total + Sigma_trans
            # Review 2026-11-06 20:32: symmetrise, then derive sigma_total and
            # rho_total from the FINAL covariance.  The archived npz files were
            # written before this fix, so their sigma_total is the raw model
            # sigma while cov_total already includes Sigma_trans.  Every
            # published coverage is recomputed from cov_total_raw by e7/e10
            # and is therefore unaffected; no re-inference is required.
            cov_total = 0.5 * (cov_total + np.swapaxes(cov_total, 1, 2))
            out['sigma_total_raw'] = out['sigma_total'].copy()
            out['cov_total'] = cov_total
            out['sigma_total'] = np.sqrt(np.clip(
                np.diagonal(cov_total, axis1=1, axis2=2), 1e-12, None))
            out['rho_total'] = cov_total[:, 0, 1] / np.sqrt(
                cov_total[:, 0, 0] * cov_total[:, 1, 1] + 1e-12)

        # 保存 npz
        npz_payload = dict(mu=out['mu'], sigma_alea=out['sigma_alea'],
                           sigma_epi=out['sigma_epi'], sigma_total=out['sigma_total'],
                           true=out['true'], images_name=img_names,
                           fits_name=fits_names, mc=a.mc, cov=int(cov),
                           t_nu=t_nu_ck)   # nan = 高斯; 有限值 = Student-t 自由度
        if 'sigma_total_raw' in out:
            npz_payload['sigma_total_raw'] = out['sigma_total_raw']
        if cov:
            npz_payload['cov_total'] = out['cov_total']
            npz_payload['rho_total'] = out['rho_total']
            if 'cov_total_raw' in out:
                npz_payload['cov_total_raw'] = out['cov_total_raw']
        np.savez(os.path.join(a.out_dir, f'mc1000_{mode}.npz'), **npz_payload)

        # 宽表 CSV
        df = pd.DataFrame({
            'images_name': img_names, 'fits_name': fits_names,
            'true_age': true[:, 0], 'true_met': true[:, 1],
            'mu_age': out['mu'][:, 0], 'mu_met': out['mu'][:, 1],
            'sigma_alea_age': out['sigma_alea'][:, 0], 'sigma_alea_met': out['sigma_alea'][:, 1],
            'sigma_epi_age': out['sigma_epi'][:, 0], 'sigma_epi_met': out['sigma_epi'][:, 1],
            'sigma_total_age': out['sigma_total'][:, 0], 'sigma_total_met': out['sigma_total'][:, 1],
        })
        if cov:
            df['rho_total'] = out['rho_total']
        df.to_csv(os.path.join(a.out_dir, f'mc1000_{mode}_predictions.csv'), index=False)
        # 汇总 (全样本 + 3σ 截尾)
        for pi, pn in enumerate(['age', 'met']):
            res = true[:, pi] - out['mu'][:, pi]
            sd = float(np.std(res)); mae = float(np.mean(np.abs(res)))
            keep = np.abs(res - res.mean()) <= 3 * res.std()
            sd_c = float(np.std(res[keep])); mae_c = float(np.mean(np.abs(res[keep])))
            summary_rows.append({
                'mode': mode, 'param': pn, 'mc': a.mc,
                'scatter_raw': sd, 'mae_raw': mae, 'n_raw': len(res),
                'scatter_3s': sd_c, 'mae_3s': mae_c, 'n_3s': int(keep.sum()),
                'mean_sigma_total': float(out['sigma_total'][:, pi].mean()),
                'mean_sigma_alea': float(out['sigma_alea'][:, pi].mean()),
                'mean_sigma_epi': float(out['sigma_epi'][:, pi].mean()),
            })
            logger.info(f"  {mode:12s} {pn:12s} scatter_raw={sd:.4f} scatter_3s={sd_c:.4f} "
                        f"σtot={out['sigma_total'][:,pi].mean():.4f} "
                        f"(alea={out['sigma_alea'][:,pi].mean():.4f}, "
                        f"epi={out['sigma_epi'][:,pi].mean():.4f})")

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(a.out_dir, 'mc1000_summary.csv'), index=False)
    logger.info(f"\n✓ 完成. 结果在 {a.out_dir}/ (mc1000_*.npz / *_predictions.csv / mc1000_summary.csv)")
    logger.info("  下一步: python evaluate.py 做校准 + 多模态对比 + 与李萍 baseline 比较")


if __name__ == "__main__":
    main()
