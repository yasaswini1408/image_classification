"""Frozen MobileNetV2 feature extraction with disk caching (1280-d per image)."""
import os
import numpy as np
# torch / torchvision are imported lazily inside the functions that need them,
# so loading a cached feature file works without them.


def get_backbone(device):
    """MobileNetV2 with ImageNet weights, classifier removed -> 1280-d output."""
    import torch.nn as nn
    from torchvision import models
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = nn.Identity()
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model


def extract(model, dataset, device, batch_size=256):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    with torch.no_grad():
        return _extract(model, dataset, device, batch_size, DataLoader, tqdm)


def _extract(model, dataset, device, batch_size, DataLoader, tqdm):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    feats = []
    for x in tqdm(loader, desc="extracting"):
        feats.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def cache_path(cfg):
    return os.path.join(cfg["cache_dir"], f"{cfg['dataset']}_pool.npz")


def build_feature_cache(cfg, force=False):
    """Extract features for the fixed pool once and save to cache/<dataset>_pool.npz."""
    path = cache_path(cfg)
    if os.path.exists(path) and not force:
        print(f"Cache exists: {path} (use --force to rebuild)")
        return path
    import torch
    from .data import build_transform, load_raw, pick_pool_indices, TransformedSubset
    os.makedirs(cfg["cache_dir"], exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = get_backbone(device)
    tf = build_transform(cfg["image_size"])

    out = {}
    for split, is_train, per_class in [
        ("train", True, cfg["pool_train_per_class"]),
        ("test", False, cfg["pool_test_per_class"]),
    ]:
        base, labels = load_raw(cfg["dataset"], cfg["data_dir"], train=is_train)
        idx = pick_pool_indices(labels, per_class, cfg["pool_seed"])
        X = extract(model, TransformedSubset(base, idx, tf), device)
        out[f"X_{split}"] = X
        out[f"y_{split}"] = labels[idx]
        print(f"{split}: features {X.shape}")
    np.savez_compressed(path, **out)
    print(f"Saved {path}")
    return path


def load_feature_cache(cfg):
    d = np.load(cache_path(cfg))
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"]
