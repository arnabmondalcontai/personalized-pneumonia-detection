"""Image preprocessing and augmentation pipelines for PneumoniaMNIST."""

from torchvision import transforms


def get_train_transforms() -> transforms.Compose:
    """Training transforms with augmentation.
    
    Returns:
        Compose pipeline: ToTensor → Normalize.
        (Augmentations already applied to .npz at dataset level.)
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_eval_transforms() -> transforms.Compose:
    """Evaluation/inference transforms (no augmentation).
    
    Returns:
        Compose pipeline: ToTensor → Normalize.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_inference_transforms(image_size: int = 28) -> transforms.Compose:
    """Transforms for user-uploaded images during inference.
    
    Args:
        image_size: Target size for the image.
    
    Returns:
        Compose pipeline: Resize → Grayscale → ToTensor → Normalize.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
