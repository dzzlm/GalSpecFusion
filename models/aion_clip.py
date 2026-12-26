"""
AION-CLIP 融合模型主文件 (精确对齐 AstroCLIP checkpoint)

架构: 双编码器 (DINOv2 ViT-L + GPT-2 Spectrum Transformer)
     + 图像→光谱桥接 + 多模态融合 + 回归头

权重加载: 因为 encoder 内部子模块命名与 checkpoint 完全一致,
           load_astroclip_weights() 可实现 1:1 参数匹配。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
import logging

from .encoders import ImageEncoder, SpectrumEncoder
from .bridge import ImageToSpectrumBridge
from .fusion import MultimodalFusion, RegressionHead

logger = logging.getLogger(__name__)


class AIONCLIPFusion(nn.Module):
    """
    AION-CLIP 融合模型

    预测模式:
      multimodal:  图像 + 真实光谱 → 最高精度
      image_only:  图像 + Bridge 模拟光谱 → 适用光谱缺失场景
      spectrum_only: 仅光谱 → baseline
    """

    def __init__(self, config: dict):
        super().__init__()

        # ---- 兼容完整 YAML 配置 ----
        if 'model' in config:
            config = config['model']

        # ---- 图像编码器 (DINOv2 ViT-L, ~300M params) ----
        img_cfg = config['image_encoder']
        self.image_encoder = ImageEncoder(
            img_size=img_cfg.get('img_size', 144),
            patch_size=img_cfg.get('patch_size', 12),
            in_channels=img_cfg.get('in_channels', 3),
            embed_dim=img_cfg.get('embed_dim', 1024),
            depth=img_cfg.get('depth', 24),
            num_heads=img_cfg.get('num_heads', 16),
            align_dim=img_cfg.get('align_dim', 1024),
        )

        # ---- 光谱编码器 (GPT-2, ~50M params) ----
        spec_cfg = config['spectrum_encoder']
        self.spectrum_encoder = SpectrumEncoder(
            input_dim=spec_cfg.get('input_dim', 22),
            embed_dim=spec_cfg.get('embed_dim', 768),
            max_len=spec_cfg.get('max_len', 800),
            depth=spec_cfg.get('depth', 6),
            num_heads=spec_cfg.get('num_heads', 12),
            align_dim=spec_cfg.get('align_dim', 1024),
        )

        self.align_dim = img_cfg.get('align_dim', 1024)

        # ---- CLIP 可学习温度 ----
        self.logit_scale = nn.Parameter(
            torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

        # ---- 图像→光谱桥接 (李萍论文) ----
        bridge_cfg = config['spec_bridge']
        self.spec_bridge = ImageToSpectrumBridge(
            img_feature_dim=self.align_dim,
            spectrum_dim=bridge_cfg.get('output_dim', 1024),
            hidden_dims=bridge_cfg.get('hidden_dims', [1024, 1024, 1024]),
        )

        # ---- 多模态融合 + 回归 ----
        fus_cfg = config['fusion']
        self.fusion = MultimodalFusion(
            image_dim=self.align_dim,
            spectrum_dim=self.align_dim,
            fusion_dim=fus_cfg.get('fusion_dim', 512),
            method=fus_cfg.get('method', 'cross_attention'),
            num_heads=fus_cfg.get('num_heads', 8),
            dropout=fus_cfg.get('dropout', 0.1),
            regression_hidden=config['regression'].get('hidden_dims', [256, 128]),
            regression_output=config['regression'].get('output_dim', 2),
        )

        # ---- 单模态回归头 (baseline) ----
        self.spectrum_regressor = RegressionHead(self.align_dim, [128, 64], 2)
        self.image_regressor = RegressionHead(self.align_dim, [128, 64], 2)

    # =================================================================
    # 前向传播
    # =================================================================

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """编码图像 → 对齐嵌入"""
        aligned, _ = self.image_encoder(images)
        return aligned

    def encode_spectrum(self, spectra: torch.Tensor) -> torch.Tensor:
        """编码光谱 → 对齐嵌入 (spectra: (B, L, 22))"""
        aligned, _ = self.spectrum_encoder(spectra)
        return aligned

    def forward_multimodal(self, images, spectra) -> Dict[str, torch.Tensor]:
        """图像+真实光谱 融合预测"""
        img_emb = self.encode_image(images)
        spec_emb = self.encode_spectrum(spectra)
        preds = self.fusion(img_emb, spec_emb)
        return {'predictions': preds, 'image_embedding': img_emb,
                'spectrum_embedding': spec_emb}

    def forward_image_only(self, images) -> Dict[str, torch.Tensor]:
        """仅图像+Bridge 预测"""
        img_emb = self.encode_image(images)
        sim_spec = self.spec_bridge(images)
        preds = self.fusion(img_emb, sim_spec)
        return {'predictions': preds, 'image_embedding': img_emb,
                'simulated_spectrum': sim_spec}

    def forward_spectrum_only(self, spectra) -> Dict[str, torch.Tensor]:
        """仅光谱预测"""
        spec_emb = self.encode_spectrum(spectra)
        preds = self.spectrum_regressor(spec_emb)
        return {'predictions': preds, 'spectrum_embedding': spec_emb}

    # =================================================================
    # 损失计算
    # =================================================================

    def compute_contrastive_loss(self, images, spectra) -> torch.Tensor:
        """CLIP InfoNCE 对比损失"""
        img_emb = F.normalize(self.encode_image(images), dim=-1)
        spec_emb = F.normalize(self.encode_spectrum(spectra), dim=-1)
        logits = img_emb @ spec_emb.T * self.logit_scale.exp()
        labels = torch.arange(logits.shape[0], device=logits.device)
        return (F.cross_entropy(logits, labels) +
                F.cross_entropy(logits.T, labels)) / 2

    def compute_bridge_loss(self, images, spectra) -> torch.Tensor:
        """Bridge: 模拟光谱特征 → 逼近真实光谱编码器输出"""
        with torch.no_grad():
            real_spec = self.encode_spectrum(spectra)
        sim_spec = self.spec_bridge(images)
        return F.mse_loss(sim_spec, real_spec)

    def compute_regression_loss(self, images, spectra, targets,
                                 mode='multimodal', mask=None
                                ) -> Tuple[torch.Tensor, Dict]:
        """回归损失"""
        if mode == 'multimodal':
            out = self.forward_multimodal(images, spectra)
        elif mode == 'image_only':
            out = self.forward_image_only(images)
        elif mode == 'spectrum_only':
            out = self.forward_spectrum_only(spectra)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        loss = self.fusion.regression_head.compute_loss(
            out['predictions'], targets, mask)
        with torch.no_grad():
            metrics = self._compute_metrics(out['predictions'], targets, mask)
        return loss, metrics

    def _compute_metrics(self, preds, targets, mask=None) -> Dict:
        names = ['age', 'metallicity']
        m = {}
        for i, n in enumerate(names):
            p, t = preds[:, i], targets[:, i]
            if mask is not None:
                v = mask[:, i].bool(); p = p[v]; t = t[v]
            if len(p) == 0: continue
            m[f'{n}_mse'] = F.mse_loss(p, t).item()
            m[f'{n}_mae'] = F.l1_loss(p, t).item()
            m[f'{n}_std'] = torch.std(p - t).item()
            ssr = ((t - p)**2).sum()
            m[f'{n}_r2'] = (1 - ssr / ((t - t.mean())**2).sum() + 1e-8).item()
        return m

    # =================================================================
    # 权重加载 (1:1 key 匹配, 因为 encoder 子模块与 ckpt 完全对齐)
    # =================================================================

    def load_astroclip_weights(self, ckpt_path: str, strict: bool = False):
        """
        加载 AstroCLIP 干净权重 (astroclip_clean_state_dict.pt)

        因为 encoder 内部使用了 backbone/cross_attention/mlp 子模块,
        key 名与 checkpoint 完全一致, 可实现 1:1 匹配。
        """
        logger.info(f"Loading AstroCLIP weights: {ckpt_path}")
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                f"无法加载 {ckpt_path}: {e}\n"
                "请确保使用干净权重文件 (astroclip_clean_state_dict.pt)。")

        # 剥离 Lightning "model." 前缀
        if any(k.startswith("model.") for k in ckpt.keys()):
            ckpt = {k.removeprefix("model."): v for k, v in ckpt.items()}

        model_state = self.state_dict()
        matched, mismatched = 0, 0

        for key, target in model_state.items():
            if key in ckpt and ckpt[key].shape == target.shape:
                model_state[key] = ckpt[key]
                matched += 1
            else:
                mismatched += 1

        logger.info(f"Loaded {matched}/{len(model_state)} params "
                    f"({mismatched} skipped)")

        # 打印关键模块匹配情况
        for mod in ['image_encoder', 'spectrum_encoder']:
            m = sum(1 for k in model_state if mod in k and k in ckpt)
            t = sum(1 for k in model_state if mod in k)
            logger.info(f"  {mod}: {m}/{t} matched")

        self.load_state_dict(model_state, strict=False)

    def freeze_encoders(self):
        for p in self.image_encoder.parameters(): p.requires_grad = False
        for p in self.spectrum_encoder.parameters(): p.requires_grad = False

    def unfreeze_encoders(self):
        for p in self.image_encoder.parameters(): p.requires_grad = True
        for p in self.spectrum_encoder.parameters(): p.requires_grad = True
