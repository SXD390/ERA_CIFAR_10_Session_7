\
from typing import Tuple
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import datasets
from torch.utils.data import DataLoader
import cv2

# CIFAR-10 RGB means/stds (float in [0,1])
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

# Albumentations needs fill_value in uint8 space (0-255) BEFORE normalization
FILL_VALUE = tuple(int(m*255) for m in CIFAR10_MEAN)

def get_transforms(img_size: int = 32):
    train_tfms = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.9, border_mode=cv2.BORDER_REFLECT_101),
        A.CoarseDropout(
            max_holes=1, max_height=16, max_width=16,
            min_holes=1, min_height=16, min_width=16,
            fill_value=FILL_VALUE, mask_fill_value=None, p=0.5
        ),
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2(),
    ])
    test_tfms = A.Compose([
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2(),
    ])
    return train_tfms, test_tfms

class AlbumentationsCIFAR10(datasets.CIFAR10):
    def __init__(self, root, train: bool, transform=None, download: bool = True):
        super().__init__(root=root, train=train, download=download)
        self.albu_transform = transform

    def __getitem__(self, idx):
        img, label = self.data[idx], self.targets[idx]
        # convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.albu_transform:
            augmented = self.albu_transform(image=img)
            img = augmented["image"]
        return img, label

def get_loaders(root: str = "./data", batch_size: int = 128, num_workers: int = 1) -> Tuple[DataLoader, DataLoader]:
    train_tfms, test_tfms = get_transforms()
    train_ds = AlbumentationsCIFAR10(root, train=True, transform=train_tfms, download=True)
    test_ds  = AlbumentationsCIFAR10(root, train=False, transform=test_tfms, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
