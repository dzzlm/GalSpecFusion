"""
多模态融合与回归模块

参考:
- 李萍论文 第4.5节 "多模态注意力回归模型"
- AION-1 第7.2节 "attentive pooling"
- AstroCLIP 第3.3节 "cross-attention alignment"

融合策略:
1. Cross-Attention Fusion: 图像特征作为query, 光谱特征作为key/value (推荐)
2. Gated Fusion: 可学习的门控权重融合
3. Concat Fusion: 简单拼接后过MLP
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossAttentionFusion(nn.Module):
    """
    交叉注意力融合 (推荐方法)
    
    参考: 李萍论文的多头注意力融合 + AION-1的attentive pooling
    
    设计:
    - 图像特征作为Query
    - 光谱特征作为Key/Value
    - 用注意力机制自动学习哪些光谱特征对参数预测最重要
    - 相比李萍论文的简单加权, 这里使用交叉注意力实现更深层的交互
    """
    
    def __init__(self, image_dim: int = 512, spectrum_dim: int = 512,
                 fusion_dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        # 输入投影
        self.image_proj = nn.Linear(image_dim, fusion_dim)
        self.spectrum_proj = nn.Linear(spectrum_dim, fusion_dim)
        
        # 交叉注意力: image attends to spectrum
        self.cross_attn = nn.MultiheadAttention(
            fusion_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # 自注意力: 增强融合特征
        self.self_attn = nn.MultiheadAttention(
            fusion_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # LayerNorm
        self.norm1 = nn.LayerNorm(fusion_dim)
        self.norm2 = nn.LayerNorm(fusion_dim)
        self.norm3 = nn.LayerNorm(fusion_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 4, fusion_dim),
            nn.Dropout(dropout),
        )
        
        self.fusion_dim = fusion_dim
    
    def forward(self, image_features: torch.Tensor,
                spectrum_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image_features: (B, D_img) 图像特征
            spectrum_features: (B, D_spec) 光谱特征 (真实或模拟)
        Returns:
            fused: (B, D_fusion) 融合特征
        """
        # 投影
        img = self.image_proj(image_features).unsqueeze(1)    # (B, 1, D)
        spec = self.spectrum_proj(spectrum_features).unsqueeze(1)  # (B, 1, D)
        
        # 交叉注意力: image(query) attend to spectrum(key/value)
        cross_out, attn_weights = self.cross_attn(img, spec, spec)
        cross_out = self.norm1(img + cross_out)
        
        # 自注意力增强
        self_out, _ = self.self_attn(cross_out, cross_out, cross_out)
        self_out = self.norm2(cross_out + self_out)
        
        # FFN
        ffn_out = self.ffn(self_out)
        fused = self.norm3(self_out + ffn_out)
        
        return fused.squeeze(1)  # (B, D)
    
    def get_attention_weights(self, image_features: torch.Tensor,
                               spectrum_features: torch.Tensor) -> torch.Tensor:
        """获取注意力权重 (用于可解释性分析)"""
        img = self.image_proj(image_features).unsqueeze(1)
        spec = self.spectrum_proj(spectrum_features).unsqueeze(1)
        _, attn_weights = self.cross_attn(img, spec, spec)
        return attn_weights


class GatedFusion(nn.Module):
    """
    门控融合
    
    可学习的门控权重自动决定图像和光谱特征的贡献比例
    """
    
    def __init__(self, image_dim: int = 512, spectrum_dim: int = 512,
                 fusion_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spectrum_proj = nn.Sequential(
            nn.Linear(spectrum_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # 门控网络: 计算图像和光谱的权重
        self.gate = nn.Sequential(
            nn.Linear(image_dim + spectrum_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 2),
            nn.Softmax(dim=-1),
        )
        
        self.fusion_dim = fusion_dim
    
    def forward(self, image_features: torch.Tensor,
                spectrum_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image_features: (B, D_img)
            spectrum_features: (B, D_spec)
        Returns:
            fused: (B, D_fusion)
        """
        img_proj = self.image_proj(image_features)
        spec_proj = self.spectrum_proj(spectrum_features)
        
        # 计算门控权重
        gate_input = torch.cat([image_features, spectrum_features], dim=-1)
        weights = self.gate(gate_input)  # (B, 2)
        
        # 加权融合
        w_img = weights[:, 0:1]
        w_spec = weights[:, 1:2]
        
        fused = w_img * img_proj + w_spec * spec_proj
        
        return fused


class RegressionHead(nn.Module):
    """
    回归头: 预测星系年龄和金属丰度
    
    设计:
    - 共享的MLP进行多任务回归
    - 可以预测 age 和 metallicity 同时输出
    - 支持不确定性加权 (参考Kendall et al. 2018)
    """
    
    def __init__(self, input_dim: int = 512, hidden_dims: list = [256, 128],
                 output_dim: int = 2, dropout: float = 0.2,
                 activation: str = "gelu"):
        super().__init__()
        
        act_fn = nn.GELU() if activation == "gelu" else nn.ReLU()
        
        layers = []
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                act_fn,
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(in_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # 可学习的任务不确定性权重
        # log_sigma^2 for age and metallicity
        self.log_vars = nn.Parameter(torch.zeros(output_dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, D) 融合特征
        Returns:
            predictions: (B, 2) [age_pred, metallicity_pred]
        """
        return self.network(x)
    
    def compute_loss(self, predictions: torch.Tensor,
                     targets: torch.Tensor,
                     mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算多任务回归损失 (不确定性加权)
        
        Args:
            predictions: (B, 2) [age, metallicity]
            targets: (B, 2) [age, metallicity]
            mask: (B, 2) 可选的数据掩码
        Returns:
            loss: 标量
        """
        # 每个任务的加权MSE
        losses = []
        for i in range(predictions.shape[-1]):
            diff = predictions[:, i] - targets[:, i]
            if mask is not None:
                diff = diff * mask[:, i]
            
            # 不确定性加权: L = 0.5 * exp(-log_var) * MSE + 0.5 * log_var
            precision = torch.exp(-self.log_vars[i])
            task_loss = 0.5 * precision * (diff ** 2).mean() + 0.5 * self.log_vars[i]
            losses.append(task_loss)
        
        return sum(losses)
    
    def get_uncertainty(self):
        """获取每个任务的不确定性估计"""
        return torch.exp(self.log_vars).detach()


class MultimodalFusion(nn.Module):
    """
    多模态融合模块 (统一接口)
    
    支持三种融合策略:
    - "cross_attention": 交叉注意力融合 (推荐)
    - "gated": 门控融合
    - "concat": 简单拼接
    """
    
    def __init__(self, image_dim: int = 512, spectrum_dim: int = 512,
                 fusion_dim: int = 512, method: str = "cross_attention",
                 num_heads: int = 8, dropout: float = 0.1,
                 regression_hidden: list = [256, 128],
                 regression_output: int = 2):
        super().__init__()
        
        self.method = method
        
        # 融合策略
        if method == "cross_attention":
            self.fusion = CrossAttentionFusion(
                image_dim, spectrum_dim, fusion_dim, num_heads, dropout
            )
        elif method == "gated":
            self.fusion = GatedFusion(
                image_dim, spectrum_dim, fusion_dim, dropout
            )
        elif method == "concat":
            # 简单拼接
            self.fusion = nn.Sequential(
                nn.Linear(image_dim + spectrum_dim, fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim),
                nn.GELU(),
            )
        
        # 回归头
        self.regression_head = RegressionHead(
            fusion_dim, regression_hidden, regression_output, dropout
        )
    
    def forward(self, image_features: torch.Tensor,
                spectrum_features: torch.Tensor,
                return_fused_only: bool = False
               ) -> torch.Tensor:
        """
        Args:
            image_features: (B, D_img)
            spectrum_features: (B, D_spec)
            return_fused_only: 如果True, 只返回融合特征
        Returns:
            predictions 或 fused_features
        """
        fused = self.fusion(image_features, spectrum_features)
        
        if return_fused_only:
            return fused
        
        predictions = self.regression_head(fused)
        return predictions
    
    def compute_loss(self, predictions: torch.Tensor,
                     targets: torch.Tensor,
                     mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算回归损失"""
        return self.regression_head.compute_loss(predictions, targets, mask)
