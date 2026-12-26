"""
图像→光谱特征转换桥接模块

参考: 李萍 (MMLforGalAM) - 第4.3节 "模拟光谱特征生成模型"

核心思想:
- 许多星系只有测光图像而没有观测光谱
- 使用2D CNN从图像中生成与真实光谱特征匹配的模拟光谱特征
- 模拟光谱特征可替代真实光谱特征用于多模态融合

融合策略改进:
- 原论文使用简单的2D CNN
- 本实现结合AION-1的图像tokenizer思想和AstroCLIP的嵌入对齐:
  冻结的图像编码器提取图像特征 → Bridge网络 → 模拟光谱特征 (与光谱编码器输出对齐)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ResidualBlock(nn.Module):
    """残差块 (参考ResNet)"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ImageFeatureExtractor(nn.Module):
    """
    图像特征提取器 (2D CNN)

    参考: 李萍论文 第4.4节 "图像特征提取模型"

    从测光图像中提取与年龄和金属丰度相关的特征,
    这些特征可用于:
    1. 单独预测星系参数
    2. 输入Bridge生成模拟光谱特征

    NOTE: AstroCLIP 图像编码器是 3ch (g,r,z), 非 SDSS 5ch.
          在训练时, 如果使用 SDSS 5ch 数据需要先做通道映射或扩展 ViT 输入层。
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1: 144 → 72
            nn.Conv2d(in_channels, base_channels, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
            
            # Block 2: 72 → 36
            ResidualBlock(base_channels, base_channels * 2, 2),
            ResidualBlock(base_channels * 2, base_channels * 2),
            
            # Block 3: 36 → 18
            ResidualBlock(base_channels * 2, base_channels * 4, 2),
            ResidualBlock(base_channels * 4, base_channels * 4),
            
            # Block 4: 18 → 9
            ResidualBlock(base_channels * 4, base_channels * 8, 2),
            ResidualBlock(base_channels * 8, base_channels * 8),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = base_channels * 8
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 星系图像
        Returns:
            features: (B, feature_dim) 图像特征
        """
        x = self.features(x)
        x = self.avgpool(x)
        return x.flatten(1)


class ImageToSpectrumBridge(nn.Module):
    """
    图像→光谱特征转换桥接
    
    设计思路 (融合李萍 + AION-1 + AstroCLIP):
    
    1. 从图像中提取特征 (2D CNN, 参考李萍论文)
    2. 映射到与光谱编码器输出相同的维度
    3. 使用MSE损失使模拟光谱特征逼近真实光谱编码器输出
    4. 可选: 加入对比损失使图像→光谱的映射与真实对齐保持一致
    
    这样设计的优势:
    - 对于缺乏光谱的星系, 可以用Bridge生成的模拟光谱特征替代
    - 模拟特征与真实光谱编码器输出在同一嵌入空间
    - 可以同时享受图像和(模拟)光谱的多模态融合优势
    """
    
    def __init__(self, img_feature_dim: int = 1024, spectrum_dim: int = 1024,
                 hidden_dims: list = [2048, 2048, 1024],
                 dropout: float = 0.2):
        super().__init__()

        # 图像特征提取器 (3ch 输入, 适配 AstroCLIP g,r,z)
        self.img_extractor = ImageFeatureExtractor(in_channels=3)
        
        # 特征映射网络: 图像特征 → 模拟光谱特征
        layers = []
        in_dim = self.img_extractor.feature_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        
        # 最终投影到光谱特征维度
        layers.append(nn.Linear(in_dim, spectrum_dim))
        
        self.mapper = nn.Sequential(*layers)
        
        # 输出维度与光谱编码器保持一致
        self.output_dim = spectrum_dim
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W) 星系图像
        Returns:
            simulated_spec_features: (B, spectrum_dim) 模拟光谱特征
        """
        img_features = self.img_extractor(images)
        simulated_spec = self.mapper(img_features)
        return simulated_spec
    
    def compute_bridge_loss(self, simulated_spec: torch.Tensor,
                            real_spec_features: torch.Tensor,
                            loss_type: str = "mse") -> torch.Tensor:
        """
        计算桥接损失 (模拟光谱特征 vs 真实光谱特征)
        
        Args:
            simulated_spec: (B, D) 模拟光谱特征
            real_spec_features: (B, D) 真实光谱编码器输出的特征
            loss_type: "mse" | "cosine" | "combined"
        Returns:
            loss: 标量
        """
        if loss_type == "mse":
            return F.mse_loss(simulated_spec, real_spec_features)
        elif loss_type == "cosine":
            return 1.0 - F.cosine_similarity(simulated_spec, real_spec_features, dim=-1).mean()
        elif loss_type == "combined":
            mse_loss = F.mse_loss(simulated_spec, real_spec_features)
            cos_loss = 1.0 - F.cosine_similarity(simulated_spec, real_spec_features, dim=-1).mean()
            return mse_loss + 0.1 * cos_loss
        else:
            return F.mse_loss(simulated_spec, real_spec_features)
