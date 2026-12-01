"""Dataset loading and a fixed, class-balanced image pool.

We do NOT extract features for the full dataset. We pick a fixed pool
(e.g. 1500 train + 300 test images per class) with a fixed seed. Later steps
draw the per-experiment train/val/test splits from this pool.
"""
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import Dataset

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "cifar10": datasets.CIFAR10,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(image_size):
    """Resize, force 3 channels (MobileNetV2 expects RGB), ImageNet-normalise."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Lambda(lambda im: im.convert("RGB")),  # grayscale -> 3 channels
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_raw(name, data_dir, train):
    """Return a torchvision dataset (PIL images) and its labels as a numpy array."""
    ds = DATASETS[name](root=data_dir, train=train, download=True)
    labels = np.array(ds.targets)
    return ds, labels


def pick_pool_indices(labels, per_class, seed):
    """Pick `per_class` random indices for every class (fixed seed)."""
    rng = np.random.RandomState(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        n = min(per_class, len(idx))
        chosen.append(rng.choice(idx, size=n, replace=False))
    return np.sort(np.concatenate(chosen))


class TransformedSubset(Dataset):
    """Apply the image transform lazily to a chosen subset of a dataset."""

    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, _ = self.base[int(self.indices[i])]
        return self.transform(img)
