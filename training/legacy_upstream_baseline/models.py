"""
PyTorch model architecture definitions, transfer learning utilities, and parameter calculators.

Supports 4 comparative baseline architectures for plant disease classification:
- MobileNetV3-Large
- EfficientNet-B0
- ResNet18
- DenseNet121
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    DenseNet121_Weights,
)

# Supported architecture registry
SUPPORTED_MODELS = [
    "mobilenet_v3_large",
    "efficientnet_b0",
    "resnet18",
    "densenet121",
]


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Calculates trainable and total parameters of a PyTorch module.

    Args:
        model (nn.Module): PyTorch neural network.

    Returns:
        Tuple[int, int]: (trainable_params, total_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable_params, total_params


def estimate_model_size_mb(model: nn.Module) -> float:
    """
    Estimates the memory size of the model parameters in megabytes (MB).

    Args:
        model (nn.Module): PyTorch model.

    Returns:
        float: Size in MB (assuming 32-bit float parameters).
    """
    total_params = sum(p.numel() for p in model.parameters())
    return (total_params * 4.0) / (1024.0 * 1024.0)


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """
    Freezes all feature extractor parameters of the model, keeping only the final classifier head trainable.

    Args:
        model (nn.Module): Model instance.
        model_name (str): Canonical model identifier.
    """
    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze only the final classifier head
    model_name = model_name.lower()
    if model_name == "mobilenet_v3_large":
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif model_name == "efficientnet_b0":
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif model_name == "resnet18":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif model_name == "densenet121":
        for param in model.classifier.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unsupported model_name '{model_name}' for backbone freezing.")


def unfreeze_backbone(model: nn.Module) -> None:
    """
    Unfreezes all parameters across the entire model for fine-tuning.

    Args:
        model (nn.Module): Model instance.
    """
    for param in model.parameters():
        param.requires_grad = True


def get_model(
    model_name: str,
    num_classes: int = 8,
    pretrained: bool = True,
    freeze_backbone_flag: bool = True
) -> Tuple[nn.Module, str]:
    """
    Factory function to construct pretrained CNN models adapted for 8-class classification.

    Args:
        model_name (str): Identifier among ['mobilenet_v3_large', 'efficientnet_b0', 'resnet18', 'densenet121'].
        num_classes (int): Number of target output classes. Defaults to 8.
        pretrained (bool): Whether to load ImageNet pre-trained weights.
        freeze_backbone_flag (bool): Whether to freeze backbone layers initially.

    Returns:
        Tuple[nn.Module, str]: (model, formatted_display_name)
    """
    name_clean = model_name.lower().strip()

    if name_clean == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        display_name = "MobileNetV3-Large"

    elif name_clean == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        display_name = "EfficientNet-B0"

    elif name_clean == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        display_name = "ResNet18"

    elif name_clean == "densenet121":
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        display_name = "DenseNet121"

    else:
        raise ValueError(
            f"Model '{model_name}' not supported. Choose from: {SUPPORTED_MODELS}"
        )

    if freeze_backbone_flag:
        freeze_backbone(model, name_clean)

    return model, display_name


if __name__ == "__main__":
    print("Testing models factory module...")
    for mname in SUPPORTED_MODELS:
        mdl, disp_name = get_model(mname, num_classes=8, pretrained=False, freeze_backbone_flag=True)
        tr_p, tot_p = count_parameters(mdl)
        size_mb = estimate_model_size_mb(mdl)
        print(f"[{disp_name}] Trainable Params: {tr_p:,} / Total Params: {tot_p:,} | Model Size: {size_mb:.2f} MB")
    print("Models module test successful!")
