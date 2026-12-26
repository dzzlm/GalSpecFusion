"""
AstroCLIP 权重加载与转换工具

从 astroclip.ckpt 中提取权重并适配到 AION-CLIP 融合模型
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, Optional, List, Tuple

logger = logging.getLogger(__name__)


def inspect_astroclip_ckpt(ckpt_path: str) -> Dict:
    """
    检查AstroCLIP checkpoint的结构
    
    帮助你理解ckpt中的key命名规则和shapes
    """
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    info = {'keys': [], 'shapes': {}}
    
    if 'state_dict' in ckpt:
        state = ckpt['state_dict']
    elif 'model' in ckpt:
        state = ckpt['model']
    else:
        state = ckpt
    
    info['total_keys'] = len(state)
    
    # 按前缀分组
    groups = {}
    for key in state.keys():
        # 提取顶层前缀
        prefix = key.split('.')[0] if '.' in key else key
        if prefix not in groups:
            groups[prefix] = []
        groups[prefix].append(key)
    
    info['key_groups'] = groups
    
    # 关键模块的shapes
    important_patterns = ['image', 'spectrum', 'vit', 'spec', 'encoder', 'projection']
    for pattern in important_patterns:
        matching = [k for k in state.keys() if pattern in k.lower()]
        if matching:
            info['shapes'][pattern] = {
                k: list(state[k].shape) for k in matching[:5]
            }
    
    return info


def create_weight_mapping(astroclip_state: Dict, model_state: Dict) -> Dict[str, str]:
    """
    创建 AstroCLIP → AION-CLIP 的权重映射
    
    基于以下假设的key命名:
    
    AstroCLIP ckpt:
        - image_encoder.* (ViT)
        - spectrum_encoder.* (1D Transformer)
        - image_projection.* / spectrum_projection.*
    
    AION-CLIP model:
        - image_encoder.* (ViT)
        - spectrum_encoder.* (1D Transformer)
    """
    mapping = {}
    
    # 直接匹配 (相同名称)
    for model_key in model_state.keys():
        if model_key in astroclip_state:
            if astroclip_state[model_key].shape == model_state[model_key].shape:
                mapping[model_key] = model_key
    
    # 前缀映射 (处理名称差异)
    prefix_mappings = [
        # AstroCLIP → AION-CLIP
        ('image_encoder.', 'image_encoder.'),
        ('spectrum_encoder.', 'spectrum_encoder.'),
        ('img_encoder.', 'image_encoder.'),
        ('spec_encoder.', 'spectrum_encoder.'),
        ('vision_encoder.', 'image_encoder.'),
        ('backbone.', 'image_encoder.'),  # 常见命名
    ]
    
    for old_prefix, new_prefix in prefix_mappings:
        for model_key in model_state.keys():
            if model_key.startswith(new_prefix):
                old_key = old_prefix + model_key[len(new_prefix):]
                if old_key in astroclip_state:
                    if astroclip_state[old_key].shape == model_state[model_key].shape:
                        mapping[old_key] = model_key
    
    return mapping


def load_astroclip_weights_advanced(model: nn.Module, ckpt_path: str,
                                     strict: bool = False,
                                     verbose: bool = True) -> Tuple[int, int, int]:
    """
    高级权重加载: 自动映射 + 形状检查
    
    Returns:
        (matched, mismatched_shape, missing) 计数
    """
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    # 提取state_dict
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt
    
    model_state = model.state_dict()
    
    # 创建映射
    mapping = create_weight_mapping(state_dict, model_state)
    
    if verbose:
        logger.info(f"Found {len(mapping)} direct matches")
        logger.info(f"Mapping preview: {list(mapping.items())[:5]}")
    
    # 应用映射
    matched = 0
    mismatched = 0
    missing = 0
    
    new_state = {}
    for model_key, model_param in model_state.items():
        if model_key in mapping:
            old_key = mapping[model_key]
            old_param = state_dict[old_key]
            
            if old_param.shape == model_param.shape:
                new_state[model_key] = old_param
                matched += 1
            else:
                # 形状不匹配 → 尝试插值或部分复制
                if verbose:
                    logger.warning(
                        f"Shape mismatch: {model_key} "
                        f"(model={list(model_param.shape)}, "
                        f"ckpt={list(old_param.shape)})"
                    )
                
                # 尝试: 如果是ViT patch_embed.proj, 可能是通道数不同
                if 'patch_embed' in model_key and 'proj' in model_key:
                    adapted = adapt_conv_weights(old_param, model_param.shape)
                    if adapted is not None:
                        new_state[model_key] = adapted
                        matched += 1
                        if verbose:
                            logger.info(f"  → Adapted {model_key}")
                    else:
                        new_state[model_key] = model_param
                        mismatched += 1
                else:
                    new_state[model_key] = model_param
                    mismatched += 1
        else:
            # 缺失的key → 保持随机初始化
            new_state[model_key] = model_param
            missing += 1
    
    # 加载
    model.load_state_dict(new_state, strict=strict)
    
    if verbose:
        logger.info(f"Weight loading result: "
                    f"{matched} matched, {mismatched} shape-mismatched, {missing} missing")
        if missing > 0 and missing < 10:
            missing_keys = [k for k in model_state if k not in mapping]
            logger.info(f"Missing keys: {missing_keys}")
    
    return matched, mismatched, missing


def adapt_conv_weights(old_weight: torch.Tensor,
                       target_shape: tuple) -> Optional[torch.Tensor]:
    """
    适配卷积层权重 (处理通道数差异)
    
    例如: AstroCLIP 使用 3通道 (g,r,z) 而 AION-CLIP 使用 5通道 (u,g,r,i,z)
    
    策略:
    - 如果旧权重通道数 < 目标通道数, 复制已有通道并初始化为新通道
    - 如果旧权重通道数 > 目标通道数, 截取前N个通道
    """
    if len(old_weight.shape) != 4:  # 只处理 Conv2d
        return None
    
    old_out, old_in, kh, kw = old_weight.shape
    target_out, target_in, _, _ = target_shape
    
    if old_in == target_in and old_out == target_out:
        return old_weight
    
    new_weight = torch.zeros(target_shape, dtype=old_weight.dtype)
    
    # 处理输出通道
    out_channels = min(old_out, target_out)
    # 处理输入通道
    in_channels = min(old_in, target_in)
    
    new_weight[:out_channels, :in_channels] = old_weight[:out_channels, :in_channels]
    
    # 如果目标通道多于原始通道, 用已有通道的均值填充
    if target_in > old_in:
        mean_channel = old_weight[:out_channels].mean(dim=1, keepdim=True)
        for c in range(old_in, target_in):
            new_weight[:out_channels, c:c+1] = mean_channel
    
    return new_weight
