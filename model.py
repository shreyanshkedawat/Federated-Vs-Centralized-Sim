"""
Unified data utilities supporting multiple vision datasets.

Datasets supported (expand easily via DATASET_REGISTRY):
    - cifar10  (10 classes, RGB 32x32)
    - cifar5   (subset of CIFAR10: cat,deer,dog,frog,horse → 5 classes)
    - mnist    (10 classes, grayscale 28x28 padded to 32x32, RGB expanded)
    - femnist  (EMNIST byclass: 62 classes, grayscale 28x28 padded to 32x32, RGB expanded)
"""

from typing import Tuple, List, Optional
import numpy as np
from torchvision.datasets import CIFAR10, EMNIST, MNIST
import matplotlib.pyplot as plt

# ---------- Dataset Registry & Generic Client Sampling ----------

DATASET_REGISTRY = {
    "cifar10": {
        "num_classes": 10,
        "loader": lambda root, train: CIFAR10(root=root, train=train, transform=None, download=True),
        "subset": None,  # use all classes
        "channels": 3,
        "size": (32, 32),
        "expand_rgb": False,
        "pad_to_32": False
    },
    "cifar5": {
        "num_classes": 5,
        "loader": lambda root, train: CIFAR10(root=root, train=train, transform=None, download=True),
        "subset": [3, 4, 5, 6, 7],  # cat,deer,dog,frog,horse
        "channels": 3,
        "size": (32, 32),
        "expand_rgb": False,
        "pad_to_32": False
    },
    "mnist": {
        "num_classes": 10,
        "loader": lambda root, train: MNIST(root=root, train=train, transform=None, download=True),
        "subset": None,
        "channels": 1,
        "size": (28, 28),
        "expand_rgb": True,
        "pad_to_32": True
    },
    "femnist": {
        "num_classes": 62,
        "loader": lambda root, train: EMNIST(root=root, split='byclass', train=train, transform=None, download=True),
        "subset": None,
        "channels": 1,
        "size": (28, 28),
        "expand_rgb": True,
        "pad_to_32": True
    }
}

# Simple cache per dataset & split
_DATA_CACHE: dict = {name: {"train": None, "test": None} for name in DATASET_REGISTRY.keys()}


def _load_and_cache(dataset: str, train: bool, data_dir: str) -> List[Tuple[np.ndarray, int]]:
    split_key = "train" if train else "test"
    if _DATA_CACHE[dataset][split_key] is not None:
        return _DATA_CACHE[dataset][split_key]
    cfg = DATASET_REGISTRY[dataset]
    ds = cfg["loader"](data_dir, train)
    samples: List[Tuple[np.ndarray, int]] = []
    subset = cfg["subset"]
    for i in range(len(ds)):
        img, lbl = ds[i]
        if subset is not None and lbl not in subset:
            continue
        arr = np.array(img, dtype=np.float32) / 255.0
        # Padding if required
        if cfg["pad_to_32"]:
            h, w = cfg["size"]
            pad_h = 32 - h
            pad_w = 32 - w
            top = pad_h // 2
            bottom = pad_h - top
            left = pad_w // 2
            right = pad_w - left
            arr = np.pad(arr, ((top, bottom), (left, right)), constant_values=0)
        # Expand grayscale to RGB if requested
        if cfg["expand_rgb"] and arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[2] == 3:
            pass
        elif arr.ndim == 2:
            # Ensure final shape (H,W,1) then repeat
            arr = np.stack([arr, arr, arr], axis=-1)
        # Final shape (32,32,3) expected -> flatten
        arr = arr.reshape(-1)
        # Remap subset labels if subset
        if subset is not None:
            lbl = subset.index(lbl)
        samples.append((arr, lbl))
    _DATA_CACHE[dataset][split_key] = samples
    return samples


def generate_samples_from_dataset(dataset: str = "cifar5", n_samples: int = 50, train: bool = True,
                         data_dir: str = './data') -> Tuple[np.ndarray, np.ndarray]:
    """Generic client data sampler returning flattened images and labels.

    Args:
        dataset: one of DATASET_REGISTRY keys
        n_samples: number of samples to draw (with replacement if needed)
        train: select train or test split
        data_dir: root directory for downloads

    Returns:
        X: (n_samples, 3072) flattened 32x32x3
        y: (n_samples,) int labels
    """
    if dataset not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(DATASET_REGISTRY.keys())}")
    samples = _load_and_cache(dataset, train, data_dir)
    if len(samples) == 0:
        raise RuntimeError(f"No samples loaded for dataset {dataset} (after subset filtering).")
    replace = len(samples) < n_samples
    idx = np.random.choice(len(samples), size=n_samples, replace=replace)
    X = np.stack([samples[i][0] for i in idx])
    y = np.array([samples[i][1] for i in idx])
    return X, y



def plot_generated(X, y):
    """Visualize sample images (assumes flattened 32x32x3)."""
    plt.figure(figsize=(12, 7))
    sample_size = min(20, len(X))
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    for i in range(min(20, sample_size)):
        idx = sample_idx[i]
        img = X[idx].reshape(32, 32, 3)  # Reshape flattened image
        plt.subplot(4, 5, i+1)
        # If all channels equal treat as grayscale
        if np.allclose(img[:, :, 0], img[:, :, 1]) and np.allclose(img[:, :, 1], img[:, :, 2]):
            plt.imshow(img[:, :, 0], cmap='gray')
        else:
            plt.imshow(img)
        plt.title(f"L:{int(y[idx])}")
        plt.axis('off')
    plt.suptitle("Sample Client Data")
    plt.tight_layout()

def get_num_classes(dataset: str) -> int:
    return DATASET_REGISTRY[dataset]["num_classes"]