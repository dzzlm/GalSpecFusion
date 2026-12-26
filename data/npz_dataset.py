"""
从 npz 直接加载数据的 Dataset (不依赖任何文件匹配)

npz 由预处理流水线生成, 内部已对齐:
  图像数组 + 光谱数组 + 标签(age/met) + 文件名

用法:
    python npz_dataset.py /media/wll/disk2/zwy/clip/AstroCLIP-main/data_2000.npz
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

# AstroCLIP 光谱编码器参数
SPECTRUM_NUM_FLUX = 4171
SPECTRUM_PATCH_FEAT = 22
SPECTRUM_PATCH_SIZE = 190
SPECTRUM_PADDED = 4180

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def inspect_npz(path: str):
    """查看 npz 内部结构"""
    data = np.load(path, allow_pickle=True)
    print(f"npz 路径: {path}")
    print(f"内部 keys: {list(data.keys())}")
    for k in data.keys():
        v = data[k]
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            print(f"  {k}: type={type(v).__name__}, value={v}")
    data.close()


class NPZGalaxyDataset(Dataset):
    """
    从 npz 加载星系数据 — 图像+光谱+标签已完全对齐

    npz 内部 key 映射 (可通过 inspect_npz 查看实际名称):
      images_key  → (N, 128, 128, 3) uint8 或 float32 图像
      spectra_key → (N, 4171) float32 光谱
      age_key     → (N,) float32 logAge
      met_key     → (N,) float32 MH

    输出:
      image:    (3, 144, 144) float32, ImageNet 归一化
      spectrum: (190, 22) float32, tokenized
      labels:   (2,) [logAge, MH]
    """

    TARGET_SIZE = 144

    def __init__(self, npz_path: str, split: str = 'train',
                 train_ratio: float = 0.7, val_ratio: float = 0.15,
                 images_key: str = 'images_feature',
                 spectra_key: str = 'fits_feature',
                 age_key: str = 'logAge',
                 met_key: str = 'MH',
                 seed: int = 42,
                 liping_split: bool = False,
                 cache: bool = False):
        self.data = np.load(npz_path, allow_pickle=True)
        # 预处理缓存: 仅在推理(MC Dropout 同测试集重复 1000 轮)时开启,
        # 避免每个 epoch/每轮重复 cv2.resize; 训练时务必 False 以免爆内存。
        self._use_cache = cache
        self._cache = {} if cache else None

        # ---- 加载所有数组 ----
        self.images   = self.data[images_key]                      # (N, H, W, C) 或 (N, C, H, W)
        self.spectra  = self.data[spectra_key]                     # (N, 4171)
        self.ages     = self.data[age_key].astype(np.float32)      # (N,)
        self.mets     = self.data[met_key].astype(np.float32)      # (N,)

        N = len(self.images)
        logger.info(f"NPZ 加载: {N} 条样本")

        # ---- 自动检测图像格式 ----
        if self.images.ndim == 4:
            if self.images.shape[-1] == 3:          # (N, H, W, 3) HWC
                self._img_fmt = 'hwc'
            elif self.images.shape[1] == 3:         # (N, 3, H, W) CHW
                self._img_fmt = 'chw'
            else:
                self._img_fmt = 'hwu'              # (N, H, W) 灰度
                logger.warning("图像似乎是单通道灰度, 将 repeat 为 3 通道")
        else:
            raise ValueError(f"图像维度异常: {self.images.shape}")

        logger.info(f"  图像格式: {self._img_fmt}, shape={self.images.shape}")
        logger.info(f"  光谱: {self.spectra.shape}")
        logger.info(f"  age 范围: [{self.ages.min():.2f}, {self.ages.max():.2f}]")
        logger.info(f"  MH  范围: [{self.mets.min():.2f}, {self.mets.max():.2f}]")

        # ---- 数据集划分 ----
        if liping_split:
            # 对齐李萍论文: train_test_split(random_state=2), 80/10/10
            # 用 numpy 逐位复现 sklearn train_test_split (shuffle=True 默认):
            #   rng.permutation(n) 后 test 取前 ceil(test_size*n) 个, train 取其余
            # 已用 sklearn 在 N=36278 及多个 N 上验证逐位一致 (_verify_split.py)
            def _tt_split(n, test_size, rs):
                rng = np.random.RandomState(rs)
                perm = rng.permutation(n)
                n_test = int(np.ceil(test_size * n))
                n_train = n - n_test
                return perm[n_test:n_test + n_train], perm[:n_test]  # train, test

            train_idx, temp_idx = _tt_split(N, 0.2, 2)
            val_pos, test_pos = _tt_split(len(temp_idx), 0.5, 2)
            val_idx = temp_idx[val_pos]
            test_idx = temp_idx[test_pos]
            splits = {'train': train_idx, 'val': val_idx, 'test': test_idx}
            logger.info(f"  使用李萍划分 (80/10/10, random_state=2, numpy 复现 sklearn)")
            logger.info(f"    train={len(train_idx)} / val={len(val_idx)} / test={len(test_idx)}")
        else:
            rng = np.random.RandomState(seed)
            indices = rng.permutation(N)
            n_train = int(N * train_ratio)
            n_val   = int(N * val_ratio)
            splits = {'train': indices[:n_train],
                      'val':   indices[n_train:n_train + n_val],
                      'test':  indices[n_train + n_val:]}

        self.indices = splits[split]
        logger.info(f"  [{split}]: {len(self.indices)} samples")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if self._use_cache and idx in self._cache:
            return self._cache[idx]
        i = self.indices[idx]

        # ---- 图像 ----
        img = self.images[i].astype(np.float32)

        if self._img_fmt == 'hwc':
            if img.max() > 1.0:
                img = img / 255.0          # uint8 → [0,1]
            # HWC → resize → (144,144,3) → CHW
            import cv2
            img = cv2.resize(img, (self.TARGET_SIZE, self.TARGET_SIZE))
            img = torch.from_numpy(img).permute(2, 0, 1)
        elif self._img_fmt == 'chw':
            if img.max() > 1.0:
                img = img / 255.0
            img = torch.from_numpy(img)
            # resize if needed
            if img.shape[1] != self.TARGET_SIZE:
                import cv2
                img_hwc = img.permute(1, 2, 0).numpy()
                img_hwc = cv2.resize(img_hwc, (self.TARGET_SIZE, self.TARGET_SIZE))
                img = torch.from_numpy(img_hwc).permute(2, 0, 1)
        else:  # hwu
            if img.max() > 1.0:
                img = img / 255.0
            import cv2
            img = cv2.resize(img, (self.TARGET_SIZE, self.TARGET_SIZE))
            img = np.repeat(img[:, :, None], 3, axis=2)
            img = torch.from_numpy(img).permute(2, 0, 1)

        img = (img - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) / \
               torch.tensor(IMAGENET_STD).view(3, 1, 1)

        # ---- 光谱 Tokenization ----
        flux = self.spectra[i].astype(np.float32)
        padded = np.zeros(SPECTRUM_PADDED, dtype=np.float32)
        padded[:SPECTRUM_NUM_FLUX] = flux
        spec_tokens = torch.from_numpy(
            padded.reshape(SPECTRUM_PATCH_SIZE, SPECTRUM_PATCH_FEAT))

        # ---- 标签 ----
        labels = torch.tensor([self.ages[i], self.mets[i]], dtype=torch.float32)

        sample = {'image': img, 'spectrum': spec_tokens, 'labels': labels}
        if self._use_cache:
            self._cache[idx] = sample
        return sample

    def __del__(self):
        if hasattr(self, 'data'):
            self.data.close()

    @staticmethod
    def collate_fn(batch):
        return {
            'image':    torch.stack([b['image'] for b in batch]),
            'spectrum': torch.stack([b['spectrum'] for b in batch]),
            'labels':   torch.stack([b['labels'] for b in batch]),
        }


def create_npz_dataloaders(npz_path: str, batch_size: int = 32,
                           num_workers: int = 2,
                           cache: bool = False,
                           **kwargs
                          ) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """一键创建 npz 版本的 train/val/test DataLoader"""
    train_ds = NPZGalaxyDataset(npz_path, split='train', cache=cache, **kwargs)
    val_ds   = NPZGalaxyDataset(npz_path, split='val', cache=cache, **kwargs)
    test_ds  = NPZGalaxyDataset(npz_path, split='test', cache=cache, **kwargs)

    dl_kwargs = dict(collate_fn=NPZGalaxyDataset.collate_fn,
                     num_workers=num_workers, pin_memory=True)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **dl_kwargs),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **dl_kwargs),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **dl_kwargs),
    )


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("用法: python npz_dataset.py <path_to_npz>")
        print("  先查看 npz 结构:")
        print("    python -c \"from data.npz_dataset import inspect_npz; inspect_npz('data_2000.npz')\"")
        sys.exit(1)

    path = sys.argv[1]
    inspect_npz(path)

    print("\n构建 Dataset...")
    ds = NPZGalaxyDataset(path, split='train')
    sample = ds[0]
    print(f"  单样本: image={list(sample['image'].shape)}, "
          f"spectrum={list(sample['spectrum'].shape)}, "
          f"labels={sample['labels'].tolist()}")

    loader, _, _ = create_npz_dataloaders(path, batch_size=4)
    batch = next(iter(loader))
    print(f"  批量:   image={list(batch['image'].shape)}, "
          f"spectrum={list(batch['spectrum'].shape)}, "
          f"labels={list(batch['labels'].shape)}")

    print("  ✓ npz 数据管线验证通过")
