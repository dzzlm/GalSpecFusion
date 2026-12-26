"""
编码器模块: 精确对齐 AstroCLIP checkpoint 的架构

实际架构 (从 astroclip_clean_state_dict.pt 逆向):
  Image Encoder  = DINOv2 ViT-L/12 (embed_dim=1024, patch=12, 3ch)
                   + cross_attention (query + MultiheadAttention)
                   + mlp (2-layer FFN)
  Spectrum Encoder = GPT-2 style Transformer (embed_dim=768, 6 blocks)
                     + cross_attention (query + separate Q/K/V proj)
                     + mlp (2-layer FFN)

Key 命名: image_encoder.backbone.* / spectrum_encoder.backbone.*
          image_encoder.cross_attention.* / spectrum_encoder.cross_attention.*
          image_encoder.mlp.* / spectrum_encoder.mlp.*
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


# ==============================================================================
# DINOv2 ViT 子模块 (精确对齐 AstroCLIP checkpoint)
# ==============================================================================

class DINOv2Attention(nn.Module):
    """DINOv2 注意力: fused QKV projection + proj + layer scale"""

    def __init__(self, dim: int, num_heads: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class DINOv2Mlp(nn.Module):
    """DINOv2 MLP: fc1(fc1 + GELU) + fc2"""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class LayerScale(nn.Module):
    """层缩放: 包装 nn.Parameter 使 key 为 .gamma (对齐 checkpoint)"""
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * self.gamma


class DINOv2SubBlock(nn.Module):
    """
    DINOv2 子块: norm1 → attn → ls1*residual → norm2 → mlp → ls2*residual
    Key 结构: blocks.{block_idx}.{sub_idx}.norm1 / attn.qkv / attn.proj / ls1.gamma / ...
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = DINOv2Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = DINOv2Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2Block(nn.Module):
    """
    DINOv2 块: 包含多个 DINOv2SubBlock
    ckpt key: blocks.{block_idx}.{block_idx*10+j}.*
    """
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 block_idx: int = 0, num_sub_blocks: int = 6):
        super().__init__()
        offset = block_idx * 6   # ckpt 连续编号: block.0 → 0-5, block.1 → 6-11, ...
        for j in range(num_sub_blocks):
            setattr(self, str(offset + j),
                    DINOv2SubBlock(dim, num_heads, mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for j in sorted(self._modules.keys(), key=int):
            x = self._modules[j](x)
        return x


class DINOv2ViTBackbone(nn.Module):
    """
    DINOv2 ViT-L 主干网络 (image_encoder.backbone)

    Key 结构:
      backbone.cls_token, backbone.pos_embed, backbone.mask_token
      backbone.patch_embed.proj.weight/bias
      backbone.blocks.{i}.{j}.norm1/norm2/attn.qkv/attn.proj/ls1.gamma/ls2.gamma/...
      backbone.norm
    """

    def __init__(self, img_size: int = 144, patch_size: int = 12,
                 in_channels: int = 3, embed_dim: int = 1024,
                 depth: int = 24, num_heads: int = 16,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        num_patches = (img_size // patch_size) ** 2

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size,
            stride=patch_size, bias=True)

        # DINOv2 将 24 层组织为 4 个 block, 每个 block 6 个 sub-block
        sub_per_block = 6
        num_blocks = depth // sub_per_block
        self.blocks = nn.ModuleList([
            DINOv2Block(embed_dim, num_heads, mlp_ratio,
                        block_idx=i, num_sub_blocks=sub_per_block)
            for i in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 144, 144) 或 (B, C, H, W)
        Returns:
            tokens: (B, num_patches+1, embed_dim)
        """
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed.proj(x)    # Conv2d: (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2) # (B, num_patches, embed_dim)

        # Add cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add position embedding
        x = x + self.pos_embed

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return x


class CrossAttentionHead(nn.Module):
    """
    AstroCLIP 跨模态注意力头

    图像侧: image_encoder.cross_attention
      - query [1, 1, dim]
      - multihead_attn (fused in_proj_weight/bias, out_proj)
      - layernorm

    光谱侧: spectrum_encoder.cross_attention
      - query [1, 1, dim]
      - multihead_attn (separate q_proj_weight, k_proj_weight, v_proj_weight, out_proj)
      - layernorm
      注意: q 输入 dim=1024, k/v 输入 dim=768
    """

    def __init__(self, query_dim: int, kv_dim: int, num_heads: int = 16,
                 separate_qkv: bool = False):
        """
        Args:
            query_dim: query 和输出维度
            kv_dim: key/value 输入维度
            separate_qkv: True=光谱侧(Q/K/V分离), False=图像侧(fused in_proj)
        """
        super().__init__()
        self.separate_qkv = separate_qkv
        self.query = nn.Parameter(torch.zeros(1, 1, query_dim))

        if separate_qkv:
            # 光谱侧: Q 从 query_dim, K/V 从 kv_dim
            self.multihead_attn = nn.Module()
            self.multihead_attn.q_proj_weight = nn.Parameter(
                torch.zeros(query_dim, query_dim))
            self.multihead_attn.k_proj_weight = nn.Parameter(
                torch.zeros(query_dim, kv_dim))
            self.multihead_attn.v_proj_weight = nn.Parameter(
                torch.zeros(query_dim, kv_dim))
            self.multihead_attn.in_proj_bias = nn.Parameter(
                torch.zeros(3 * query_dim))
            self.multihead_attn.out_proj = nn.Linear(query_dim, query_dim)
            self.num_heads = num_heads
        else:
            # 图像侧: fused in_proj
            self.multihead_attn = nn.MultiheadAttention(
                query_dim, num_heads, batch_first=True)

        self.layernorm = nn.LayerNorm(query_dim)

    def forward(self, kv_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            kv_tokens: (B, N_kv, kv_dim) 编码器输出的 tokens
        Returns:
            aligned: (B, query_dim) 对齐后的表示
        """
        B = kv_tokens.shape[0]
        q = self.query.expand(B, -1, -1)  # (B, 1, query_dim)

        if self.separate_qkv:
            # 光谱侧: 手动计算 multi-head attention
            h = self.num_heads
            d = q.shape[-1] // h
            dk = kv_tokens.shape[-1] // h

            q_proj = F.linear(q, self.multihead_attn.q_proj_weight)
            bias_q, bias_k, bias_v = self.multihead_attn.in_proj_bias.chunk(3)
            q_proj = q_proj + bias_q

            k_proj = F.linear(kv_tokens, self.multihead_attn.k_proj_weight) + bias_k
            v_proj = F.linear(kv_tokens, self.multihead_attn.v_proj_weight) + bias_v

            q_proj = q_proj.reshape(B, 1, h, d).permute(0, 2, 1, 3)
            k_proj = k_proj.reshape(B, -1, h, d).permute(0, 2, 1, 3)
            v_proj = v_proj.reshape(B, -1, h, d).permute(0, 2, 1, 3)

            attn = (q_proj @ k_proj.transpose(-2, -1)) * (d ** -0.5)
            attn = attn.softmax(dim=-1)
            out = (attn @ v_proj).transpose(1, 2).reshape(B, 1, -1)
            out = self.multihead_attn.out_proj(out)
        else:
            out, _ = self.multihead_attn(q, kv_tokens, kv_tokens)

        out = self.layernorm(q + out)
        return out.squeeze(1)  # (B, query_dim)


class AlignMLP(nn.Module):
    """对齐后的 MLP 投影: image_encoder.mlp / spectrum_encoder.mlp"""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Linear(dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = F.gelu(x)
        x = self.decoder(x)
        return x


# ==============================================================================
# Image Encoder (完整, 精确匹配 checkpoint key 名)
# ==============================================================================

class ImageEncoder(nn.Module):
    """
    图像编码器 = DINOv2 ViT-L + cross_attention + mlp

    Key 前缀: image_encoder.
      image_encoder.backbone.*
      image_encoder.cross_attention.*
      image_encoder.mlp.*
    """

    def __init__(self, img_size: int = 144, patch_size: int = 12,
                 in_channels: int = 3, embed_dim: int = 1024,
                 depth: int = 24, num_heads: int = 16,
                 mlp_ratio: float = 4.0, align_dim: int = 1024):
        super().__init__()
        self.backbone = DINOv2ViTBackbone(
            img_size, patch_size, in_channels, embed_dim, depth, num_heads, mlp_ratio)
        self.cross_attention = CrossAttentionHead(
            align_dim, embed_dim, num_heads, separate_qkv=False)
        self.mlp = AlignMLP(align_dim, align_dim * 4)
        self.embed_dim = embed_dim
        self.align_dim = align_dim

    def forward(self, x: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, 144, 144) RGB 图像 (g,r,z bands)
        Returns:
            embedding: (B, align_dim) 对齐后嵌入
            tokens: (B, N+1, embed_dim) backbone 输出 tokens
        """
        tokens = self.backbone(x)                    # (B, N+1, 1024)
        aligned = self.cross_attention(tokens[:, 1:]) # 只用 patch tokens
        aligned = self.mlp(aligned)                  # (B, 1024)
        return aligned, tokens


# ==============================================================================
# Spectrum Encoder (完整, 精确匹配 checkpoint key 名)
# ==============================================================================

class GPT2Attention(nn.Module):
    """
    自定义 GPT-2 注意力: key 名对齐 checkpoint
    ckpt: attention.attention.weight/bias + attention.projection.weight/bias
    """
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.attention = nn.Linear(dim, dim * 3, bias=True)     # fused QKV
        self.projection = nn.Linear(dim, dim, bias=True)         # output
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.attention(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.projection(x)


class GPT2Block(nn.Module):
    """GPT-2 风格 Transformer block (spectrum_encoder.backbone.blocks.{i})"""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(dim)
        self.attention = GPT2Attention(dim, num_heads)
        self.layernorm2 = nn.LayerNorm(dim)
        self.mlp = nn.Module()
        self.mlp.encoder = nn.Linear(dim, int(dim * mlp_ratio), bias=True)
        self.mlp.decoder = nn.Linear(int(dim * mlp_ratio), dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.layernorm1(x))
        residual = x
        x = self.layernorm2(x)
        x = self.mlp.encoder(x)
        x = F.gelu(x)
        x = self.mlp.decoder(x)
        return residual + x


class PosEmbed(nn.Module):
    """包装 nn.Parameter 使 key 为 .weight (对齐 ckpt)"""
    def __init__(self, max_len: int, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(max_len, embed_dim))


class SpectrumBackbone(nn.Module):
    """
    GPT-2 风格光谱 Transformer 主干网络

    Key 结构:
      backbone.data_embed.weight/bias       [768, 22] → 输入22维→768维
      backbone.position_embed.weight         [800, 768]
      backbone.blocks.{i}.layernorm1/layernorm2/attention/mls
      backbone.final_layernorm
      backbone.head (用于掩码建模, 推理时不用)
    """

    def __init__(self, input_dim: int = 22, embed_dim: int = 768,
                 max_len: int = 800, depth: int = 6, num_heads: int = 12,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.data_embed = nn.Linear(input_dim, embed_dim, bias=True)
        self.position_embed = PosEmbed(max_len, embed_dim)

        self.blocks = nn.ModuleList([
            GPT2Block(embed_dim, num_heads, mlp_ratio)
            for _ in range(depth)
        ])

        self.final_layernorm = nn.LayerNorm(embed_dim)

        # 掩码建模用的输出头 (对齐 key 名, 推理时不使用)
        self.head = nn.Linear(embed_dim, input_dim, bias=True)

        self.embed_dim = embed_dim
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 22) 光谱 patches [flux, ivar 展平后的序列]
        Returns:
            tokens: (B, L, 768)
        """
        B, L, _ = x.shape
        L = min(L, self.max_len)

        x = self.data_embed(x[:, :L])            # (B, L, 768)
        x = x + self.position_embed.weight[:L].unsqueeze(0)

        for block in self.blocks:
            x = block(x)

        x = self.final_layernorm(x)
        return x


class SpectrumEncoder(nn.Module):
    """
    光谱编码器 = GPT-2 Transformer + cross_attention + mlp

    Key 前缀: spectrum_encoder.
      spectrum_encoder.backbone.*
      spectrum_encoder.cross_attention.*  (Q 1024-dim, K/V 768-dim)
      spectrum_encoder.mlp.*
    """

    def __init__(self, input_dim: int = 22, embed_dim: int = 768,
                 max_len: int = 800, depth: int = 6, num_heads: int = 12,
                 mlp_ratio: float = 4.0, align_dim: int = 1024):
        super().__init__()
        self.backbone = SpectrumBackbone(
            input_dim, embed_dim, max_len, depth, num_heads, mlp_ratio)
        # 光谱侧 cross_attention: Q=1024/16=64, K/V=768
        # num_heads=16 (1024 整除), 而非 backbone 的 12
        self.cross_attention = CrossAttentionHead(
            align_dim, embed_dim, num_heads=16, separate_qkv=True)
        self.mlp = AlignMLP(align_dim, align_dim * 4)
        self.embed_dim = embed_dim
        self.align_dim = align_dim

    def forward(self, x: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, 22) 光谱 patches
        Returns:
            embedding: (B, align_dim)
            tokens: (B, L, 768)
        """
        tokens = self.backbone(x)                        # (B, L, 768)
        aligned = self.cross_attention(tokens)           # (B, 1024)
        aligned = self.mlp(aligned)                      # (B, 1024)
        return aligned, tokens
