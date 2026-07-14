"""PneumoniaMNIST data loader from .npz format.

Loads the pre-downloaded and augmented PneumoniaMNIST dataset,
creates PyTorch Dataset objects for train/val/test splits.
"""

import os
from typing import Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from torchvision import transforms


class PneumoniaMNISTDataset(Dataset):
    """PyTorch Dataset for PneumoniaMNIST loaded from .npz file.
    
    Args:
        images: Numpy array of images (N, 28, 28).
        labels: Numpy array of labels (N,) or (N, 1).
        transform: Optional torchvision transform pipeline.
    """
    
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Optional[transforms.Compose] = None,
    ):
        self.images = images
        self.labels = labels.flatten().astype(np.int64)
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img = self.images[index]
        label = int(self.labels[index])
        
        # Convert to PIL Image for transforms
        img = Image.fromarray(img, mode='L')
        
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        
        return img, label


class PneumoniaMNISTLoader:
    """Loader for PneumoniaMNIST .npz files.
    
    Handles loading raw numpy arrays and creating Dataset/DataLoader objects.
    
    Args:
        npz_path: Path to the .npz file.
    """
    
    def __init__(self, npz_path: str = "data/pneumoniamnist.npz"):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Dataset not found at: {npz_path}")
        
        data = np.load(npz_path)
        self.train_images = data['train_images']
        self.train_labels = data['train_labels'].flatten()
        self.val_images = data['val_images']
        self.val_labels = data['val_labels'].flatten()
        self.test_images = data['test_images']
        self.test_labels = data['test_labels'].flatten()
        
        self.num_classes = len(np.unique(self.train_labels))
        self.class_names = ["Normal", "Pneumonia"]
    
    def get_train_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return raw training images and labels."""
        return self.train_images, self.train_labels
    
    def get_val_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return raw validation images and labels."""
        return self.val_images, self.val_labels
    
    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return raw test images and labels."""
        return self.test_images, self.test_labels
    
    def get_dataset(
        self,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ) -> PneumoniaMNISTDataset:
        """Create a PyTorch Dataset for the specified split.
        
        Args:
            split: One of 'train', 'val', 'test'.
            transform: Optional transform pipeline.
        
        Returns:
            PneumoniaMNISTDataset instance.
        """
        if split == "train":
            return PneumoniaMNISTDataset(self.train_images, self.train_labels, transform)
        elif split == "val":
            return PneumoniaMNISTDataset(self.val_images, self.val_labels, transform)
        elif split == "test":
            return PneumoniaMNISTDataset(self.test_images, self.test_labels, transform)
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'.")
    
    def get_client_dataset(
        self,
        indices: List[int],
        transform: Optional[transforms.Compose] = None,
    ) -> PneumoniaMNISTDataset:
        """Create a dataset for a specific client using given indices.
        
        Args:
            indices: List of training sample indices for this client.
            transform: Optional transform pipeline.
        
        Returns:
            PneumoniaMNISTDataset for the client's data partition.
        """
        client_images = self.train_images[indices]
        client_labels = self.train_labels[indices]
        return PneumoniaMNISTDataset(client_images, client_labels, transform)
    
    def get_dataloader(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool = True,
        transform: Optional[transforms.Compose] = None,
        num_workers: int = 0,
    ) -> DataLoader:
        """Create a DataLoader for the specified split.
        
        Args:
            split: One of 'train', 'val', 'test'.
            batch_size: Batch size.
            shuffle: Whether to shuffle data.
            transform: Optional transform pipeline.
            num_workers: Number of data loading workers.
        
        Returns:
            PyTorch DataLoader.
        """
        dataset = self.get_dataset(split, transform)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
        )
    
    def summary(self) -> dict:
        """Return a summary of the dataset."""
        return {
            "train_size": len(self.train_images),
            "val_size": len(self.val_images),
            "test_size": len(self.test_images),
            "num_classes": self.num_classes,
            "image_shape": self.train_images.shape[1:],
            "class_distribution_train": {
                name: int(np.sum(self.train_labels == i))
                for i, name in enumerate(self.class_names)
            },
        }
