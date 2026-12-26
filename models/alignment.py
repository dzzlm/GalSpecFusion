"""
跨模态对比对齐模块 (AstroCLIP CLIP-style)

参考: AstroCLIP (Parker et al. 2024)
- 通过InfoNCE对比损失对齐图像和光谱嵌入
- 使用Cross-Attention + 可学习查询向量
- 支持同时使用真实光谱和模拟光谱的联合对齐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CrossModalAttention(nn.Module):
    """
    AstroCLIP风格的跨模态Cross-Attention
    
    使用可学习查询向量q对编码器输出tokens进行交叉注意力,
    从而生成共享嵌入空间的统一表示。
    
    参考: AstroCLIP Section 3.3, 公式(9)
    """
    
    def __init__(self, encoder_dim: int, shared_dim: int = 512,
                 num_heads: int = 8, num_queries: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        
        self.shared_dim = shared_dim
        self.num_queries = num_queries
        
        # 可学习查询向量 (AstroCLIP核心设计)
        self.query = nn.Parameter(torch.zeros(1, num_queries, shared_dim))
        
        # 多头交叉注意力
        self.cross_attn = nn.MultiheadAttention(
            shared_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # 输入投影 (将编码器输出映射到共享维度)
        self.input_proj = nn.Linear(encoder_dim, shared_dim)
        
        # LayerNorm
        self.norm1 = nn.LayerNorm(shared_dim)
        self.norm2 = nn.LayerNorm(shared_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(shared_dim, shared_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim * 4, shared_dim),
            nn.Dropout(dropout),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.trunc_normal_(self.query, std=0.02)
    
    def forward(self, encoder_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_tokens: (B, N, D_enc) 编码器输出的所有tokens
        Returns:
            aligned_embed: (B, shared_dim) 对齐后的嵌入
        """
        B = encoder_tokens.shape[0]
        
        # 投影到共享维度
        tokens = self.input_proj(encoder_tokens)  # (B, N, D_shared)
        
        # 扩展可学习查询向量
        queries = self.query.expand(B, -1, -1)     # (B, 1, D_shared)
        
        # 交叉注意力: query attend to encoder tokens
        attn_out, attn_weights = self.cross_attn(
            queries, tokens, tokens
        )  # (B, 1, D_shared)
        
        # 残差连接 + FFN
        attn_out = self.norm1(queries + attn_out)
        ffn_out = self.ffn(attn_out)
        aligned = self.norm2(attn_out + ffn_out)
        
        # 输出: (B, 1, D_shared) → (B, D_shared)
        return aligned.squeeze(1)


class CrossModalAlignment(nn.Module):
    """
    CLIP-style 跨模态对齐模块
    
    包含:
    1. 图像侧Cross-Attention (image tokens → shared space)
    2. 光谱侧Cross-Attention (spectrum tokens → shared space)
    3. InfoNCE对比损失
    """
    
    def __init__(self, image_dim: int = 768, spectrum_dim: int = 512,
                 shared_dim: int = 512, num_heads: int = 8,
                 temperature: float = 0.07):
        super().__init__()
        
        self.shared_dim = shared_dim
        self.temperature = nn.Parameter(torch.tensor(temperature))
        
        # 图像侧对齐
        self.image_align = CrossModalAttention(
            image_dim, shared_dim, num_heads
        )
        
        # 光谱侧对齐
        self.spectrum_align = CrossModalAttention(
            spectrum_dim, shared_dim, num_heads
        )
        
        # 可学习的logit_scale (CLIP标准做法)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / temperature)))
    
    def forward(self, image_tokens: torch.Tensor,
                spectrum_tokens: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image_tokens: (B, N_img, D_img) 图像encoder输出的所有tokens
            spectrum_tokens: (B, N_spec, D_spec) 光谱encoder输出的所有tokens
        Returns:
            image_aligned: (B, D_shared)
            spectrum_aligned: (B, D_shared)
        """
        image_aligned = self.image_align(image_tokens)
        spectrum_aligned = self.spectrum_align(spectrum_tokens)
        
        return image_aligned, spectrum_aligned
    
    def compute_contrastive_loss(self, image_embeds: torch.Tensor,
                                  spectrum_embeds: torch.Tensor,
                                  temperature: Optional[float] = None
                                 ) -> torch.Tensor:
        """
        计算InfoNCE对比损失
        
        参考: AstroCLIP 公式(1), Radford et al. (2021)
        
        Args:
            image_embeds: (B, D) L2归一化后的图像嵌入
            spectrum_embeds: (B, D) L2归一化后的光谱嵌入
            temperature: 温度参数
        Returns:
            loss: 标量
        """
        if temperature is None:
            temperature = self.temperature
        
        # L2归一化
        image_embeds = F.normalize(image_embeds, dim=-1)
        spectrum_embeds = F.normalize(spectrum_embeds, dim=-1)
        
        # 计算余弦相似度矩阵
        logits = torch.matmul(image_embeds, spectrum_embeds.T) * torch.exp(self.logit_scale)
        
        # 对称的InfoNCE损失
        labels = torch.arange(logits.shape[0], device=logits.device)
        
        loss_i = F.cross_entropy(logits, labels)         # image → spectrum
        loss_s = F.cross_entropy(logits.T, labels)       # spectrum → image
        
        loss = (loss_i + loss_s) / 2.0
        
        return loss
    
    def compute_similarity(self, image_embeds: torch.Tensor,
                           spectrum_embeds: torch.Tensor
                          ) -> torch.Tensor:
        """计算图像-光谱余弦相似度矩阵"""
        image_embeds = F.normalize(image_embeds, dim=-1)
        spectrum_embeds = F.normalize(spectrum_embeds, dim=-1)
        return torch.matmul(image_embeds, spectrum_embeds.T)
