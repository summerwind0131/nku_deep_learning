"""Fashion-MNIST 数据加载、分层划分与张量预加载支持。"""
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class TensorDatasetView:
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return self.images.size(0)


class TensorBatchLoader:
    """基于内存/显存张量的批迭代器，消除 s=1 场景下的 DataLoader 开销。"""

    def __init__(self, images, labels, batch_size, shuffle=False, generator=None):
        self.dataset = TensorDatasetView(images, labels)
        self.images, self.labels = images, labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator

    def __len__(self):
        return (self.images.size(0) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = self.images.size(0)
        if self.batch_size >= n:
            yield self.images, self.labels
            return
        if self.shuffle:
            perm = torch.randperm(n, generator=self.generator)
            if self.images.device.type != "cpu":
                perm = perm.to(self.images.device)
            images = self.images.index_select(0, perm)
            labels = self.labels.index_select(0, perm)
        else:
            images, labels = self.images, self.labels
        for start in range(0, n, self.batch_size):
            yield images[start:start + self.batch_size], labels[start:start + self.batch_size]


def resolve_preload_mode(preload, num_workers):
    if preload == "auto":
        return "device" if num_workers == 0 else "none"
    if preload != "none" and num_workers > 0:
        raise ValueError("--preload device/cpu 仅在 --num-workers 0 时使用")
    return preload


def _tensor_from_dataset(dataset, indices, target_device):
    images = dataset.data.unsqueeze(1).float().div_(255.0)
    labels = dataset.targets.long()
    if indices is not None:
        idx = torch.tensor(indices, dtype=torch.long)
        images, labels = images.index_select(0, idx), labels.index_select(0, idx)
    return images.to(target_device), labels.to(target_device)


def get_data_loaders(data_dir, batch_size, split_seed=42, train_seed=42,
                     num_workers=0, pin_memory=False, preload="auto", device=None):
    mode = resolve_preload_mode(preload, num_workers)
    eval_bs = min(max(batch_size, 512), 2048)

    full_ds = datasets.FashionMNIST(root=data_dir, train=True,
                                    transform=transforms.ToTensor(), download=True)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False,
                                    transform=transforms.ToTensor(), download=True)
    train_idx, val_idx = train_test_split(
        list(range(len(full_ds))), test_size=10000,
        random_state=split_seed, stratify=full_ds.targets.numpy(),
    )
    train_gen = torch.Generator().manual_seed(train_seed)

    if mode in ("device", "cpu"):
        target = device if (mode == "device" and device is not None) else torch.device("cpu")
        tr_x, tr_y = _tensor_from_dataset(full_ds, train_idx, target)
        va_x, va_y = _tensor_from_dataset(full_ds, val_idx, target)
        te_x, te_y = _tensor_from_dataset(test_ds, None, target)
        return (
            TensorBatchLoader(tr_x, tr_y, batch_size, shuffle=True, generator=train_gen),
            TensorBatchLoader(tr_x, tr_y, eval_bs),
            TensorBatchLoader(va_x, va_y, eval_bs),
            TensorBatchLoader(te_x, te_y, eval_bs),
        )

    train_ds, val_ds = Subset(full_ds, train_idx), Subset(full_ds, val_idx)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   generator=train_gen, num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(train_ds, batch_size=eval_bs, shuffle=False,
                   num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(val_ds, batch_size=eval_bs, shuffle=False,
                   num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(test_ds, batch_size=eval_bs, shuffle=False,
                   num_workers=num_workers, pin_memory=pin_memory),
    )


if __name__ == "__main__":
    tr, _, va, te = get_data_loaders(Path(__file__).resolve().parent / "data", batch_size=64)
    print("训练集：", len(tr.dataset), "验证集：", len(va.dataset), "测试集：", len(te.dataset))
