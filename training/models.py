"""
Model factory, exact ImageNet pretrained weight registry, transfer-learning helpers,
and programmatic classifier-head / parameter-count verification for Experiment V2.

Supported architectures (7-class Tomato-Village leakage-free benchmark):
  1. MobileNetV3-Large -> MobileNet_V3_Large_Weights.IMAGENET1K_V2
  2. EfficientNet-B0   -> EfficientNet_B0_Weights.IMAGENET1K_V1
  3. ResNet18          -> ResNet18_Weights.IMAGENET1K_V1
  4. DenseNet121       -> DenseNet121_Weights.IMAGENET1K_V1
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
)

SUPPORTED_MODELS: List[str] = [
    "mobilenet_v3_large",
    "efficientnet_b0",
    "resnet18",
    "densenet121",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mobilenet_v3_large": {
        "display_name": "MobileNetV3-Large",
        "weights_enum": MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        "weights_identifier": "MobileNet_V3_Large_Weights.IMAGENET1K_V2",
        "expected_head_in_features": 1280,
        "head_description": "classifier[0..2] retained (960->1280 Hardswish+Dropout(0.2)), classifier[3] replaced with Dropout(p)+Linear(1280, num_classes)",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "weights_enum": EfficientNet_B0_Weights.IMAGENET1K_V1,
        "weights_identifier": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "expected_head_in_features": 1280,
        "head_description": "classifier replaced with Dropout(p)+Linear(1280, num_classes)",
    },
    "resnet18": {
        "display_name": "ResNet18",
        "weights_enum": ResNet18_Weights.IMAGENET1K_V1,
        "weights_identifier": "ResNet18_Weights.IMAGENET1K_V1",
        "expected_head_in_features": 512,
        "head_description": "fc replaced with Dropout(p)+Linear(512, num_classes)",
    },
    "densenet121": {
        "display_name": "DenseNet121",
        "weights_enum": DenseNet121_Weights.IMAGENET1K_V1,
        "weights_identifier": "DenseNet121_Weights.IMAGENET1K_V1",
        "expected_head_in_features": 1024,
        "head_description": "classifier replaced with Dropout(p)+Linear(1024, num_classes)",
    },
}


@dataclass
class ModelSpecSummary:
    model_name: str
    display_name: str
    num_classes: int
    pretrained: bool
    weights_identifier: str
    weights_url: str
    head_in_features: int
    head_out_features: int
    head_description: str
    trainable_params_phase1: int
    total_params: int
    model_size_fp32_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable_params, total_params


def estimate_model_size_mb(model: nn.Module) -> float:
    """Estimate FP32 parameter memory footprint in megabytes (1024^2 bytes)."""
    total_params = sum(p.numel() for p in model.parameters())
    return (total_params * 4.0) / (1024.0 * 1024.0)


def get_classifier_module(model: nn.Module, model_name: str) -> nn.Module:
    """Return the architecture-specific classifier head module."""
    name_clean = model_name.lower().strip()
    if name_clean in ("mobilenet_v3_large", "efficientnet_b0", "densenet121"):
        return model.classifier  # type: ignore[return-value]
    if name_clean == "resnet18":
        return model.fc  # type: ignore[return-value]
    raise ValueError(f"Unsupported model_name '{model_name}'")


def set_backbone_batchnorm_mode(
    model: nn.Module,
    model_name: str,
    eval_mode: bool,
) -> int:
    """
    Put all BatchNorm layers outside the classifier head into eval() mode (during Phase 1
    frozen training) or train() mode (during Phase 2 full fine-tuning).

    Returns the number of backbone BatchNorm layers configured.
    """
    head_module = get_classifier_module(model, model_name)
    head_submodule_ids = {id(m) for m in head_module.modules()}

    toggled = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and id(module) not in head_submodule_ids:
            if eval_mode:
                module.eval()
            else:
                module.train()
            toggled += 1
    return toggled


def freeze_backbone(model: nn.Module, model_name: str, freeze_bn_stats: bool = True) -> None:
    """
    Freeze all feature-extractor parameters, keep backbone BatchNorm layers in eval mode
    (if freeze_bn_stats=True) so running stats do not drift, and leave the full
    architecture-specific classifier head trainable for Phase 1.

    Note: Preserves MobileNetV3-Large's canonical classifier[0..2] projection module
    alongside the added Dropout(0.3)+Linear(1280, 7) head in classifier[3].
    """
    for param in model.parameters():
        param.requires_grad = False

    head_module = get_classifier_module(model, model_name)
    for param in head_module.parameters():
        param.requires_grad = True

    if freeze_bn_stats:
        set_backbone_batchnorm_mode(model, model_name, eval_mode=True)


def unfreeze_backbone(model: nn.Module, model_name: Optional[str] = None) -> None:
    """Unfreeze all parameters and restore BatchNorm training mode for Phase 2 fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    if model_name is not None:
        set_backbone_batchnorm_mode(model, model_name, eval_mode=False)
    else:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.train()


def verify_phase_state(
    model: nn.Module,
    model_name: str,
    frozen_phase: bool,
    freeze_backbone_bn_in_phase1: bool = True,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """
    Verify parameter requires_grad flags, BatchNorm training/eval modes, and optimizer parameter sets.
    Fails loudly via AssertionError if any invariant is violated.
    """
    head_module = get_classifier_module(model, model_name)
    head_param_ids = {id(p) for p in head_module.parameters()}
    head_submodule_ids = {id(m) for m in head_module.modules()}

    backbone_trainable = 0
    head_frozen = 0
    expected_trainable_ids = set()

    for p in model.parameters():
        in_head = id(p) in head_param_ids
        if frozen_phase:
            if in_head:
                if not p.requires_grad:
                    head_frozen += 1
                else:
                    expected_trainable_ids.add(id(p))
            else:
                if p.requires_grad:
                    backbone_trainable += 1
        else:
            if not p.requires_grad:
                head_frozen += 1
            else:
                expected_trainable_ids.add(id(p))

    if backbone_trainable > 0 or head_frozen > 0:
        raise AssertionError(
            f"Phase state violation for {model_name} (frozen_phase={frozen_phase}): "
            f"backbone_trainable={backbone_trainable}, unexpected_frozen={head_frozen}"
        )

    bn_train_count = 0
    bn_eval_count = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and id(m) not in head_submodule_ids:
            if m.training:
                bn_train_count += 1
            else:
                bn_eval_count += 1

    if frozen_phase and freeze_backbone_bn_in_phase1:
        if bn_train_count != 0:
            raise AssertionError(
                f"Phase-1 BatchNorm violation for {model_name}: "
                f"{bn_train_count} backbone BatchNorm layers remain in train() mode."
            )
    elif not frozen_phase and model.training:
        if bn_eval_count != 0:
            raise AssertionError(
                f"Phase-2 BatchNorm violation for {model_name}: "
                f"{bn_eval_count} backbone BatchNorm layers remain in eval() mode during training."
            )

    if optimizer is not None:
        opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if opt_param_ids != expected_trainable_ids:
            raise AssertionError(
                f"Optimizer parameter mismatch for {model_name} (frozen_phase={frozen_phase}): "
                f"opt_count={len(opt_param_ids)}, expected={len(expected_trainable_ids)}"
            )

    return {
        "frozen_phase": frozen_phase,
        "trainable_tensors": len(expected_trainable_ids),
        "backbone_bn_train": bn_train_count,
        "backbone_bn_eval": bn_eval_count,
    }


def _extract_final_linear(model: nn.Module, model_name: str) -> nn.Linear:
    name_clean = model_name.lower().strip()
    if name_clean == "mobilenet_v3_large":
        head = model.classifier[3]  # type: ignore[index]
    elif name_clean in ("efficientnet_b0", "densenet121"):
        head = model.classifier
    elif name_clean == "resnet18":
        head = model.fc
    else:
        raise ValueError(f"Unsupported model '{model_name}'")

    if isinstance(head, nn.Sequential):
        linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
        if len(linears) != 1:
            raise AssertionError(
                f"Expected 1 Linear layer inside head Sequential for {model_name}, found {len(linears)}"
            )
        return linears[0]
    if isinstance(head, nn.Linear):
        return head
    raise AssertionError(f"Unexpected classifier head type {type(head)} for {model_name}")


def verify_model_architecture(
    model: nn.Module,
    model_name: str,
    num_classes: int = 7,
    img_size: int = 224,
) -> Tuple[int, int, int, int]:
    """
    Programmatically verify classifier-head dimensions, parameter counts, and dummy forward output shape.

    Returns:
        (head_in_features, head_out_features, trainable_params, total_params)
    """
    spec = MODEL_SPECS[model_name]
    final_linear = _extract_final_linear(model, model_name)

    if final_linear.in_features != spec["expected_head_in_features"]:
        raise AssertionError(
            f"{model_name}: expected head in_features={spec['expected_head_in_features']}, "
            f"got {final_linear.in_features}"
        )
    if final_linear.out_features != num_classes:
        raise AssertionError(
            f"{model_name}: expected head out_features={num_classes}, "
            f"got {final_linear.out_features}"
        )

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(2, 3, img_size, img_size, device=device)
            out = model(dummy)
        if tuple(out.shape) != (2, num_classes):
            raise AssertionError(
                f"{model_name}: expected output shape (2, {num_classes}), got {tuple(out.shape)}"
            )
    finally:
        model.train(was_training)

    trainable_p, total_p = count_parameters(model)
    if total_p <= 0 or trainable_p <= 0:
        raise AssertionError(
            f"{model_name}: invalid parameter counts trainable={trainable_p}, total={total_p}"
        )

    return final_linear.in_features, final_linear.out_features, trainable_p, total_p


def build_model(
    model_name: str,
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone_flag: bool = True,
    dropout_p: float = 0.3,
    img_size: int = 224,
) -> Tuple[nn.Module, ModelSpecSummary]:
    """
    Construct a pretrained CNN adapted to num_classes without silent fallback to random init.
    """
    name_clean = model_name.lower().strip()
    if name_clean not in MODEL_SPECS:
        raise ValueError(
            f"Model '{model_name}' not supported. Choose from: {SUPPORTED_MODELS}"
        )

    spec = MODEL_SPECS[name_clean]
    weights_enum = spec["weights_enum"] if pretrained else None

    try:
        if name_clean == "mobilenet_v3_large":
            model = tv_models.mobilenet_v3_large(weights=weights_enum)
            in_features = model.classifier[3].in_features
            model.classifier[3] = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
        elif name_clean == "efficientnet_b0":
            model = tv_models.efficientnet_b0(weights=weights_enum)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
        elif name_clean == "resnet18":
            model = tv_models.resnet18(weights=weights_enum)
            in_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
        elif name_clean == "densenet121":
            model = tv_models.densenet121(weights=weights_enum)
            in_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
        else:
            raise ValueError(f"Unhandled model '{name_clean}'")
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                f"Failed to load pretrained weights '{spec['weights_identifier']}' for "
                f"'{name_clean}'. Refusing to silently fall back to random initialization."
            ) from exc
        raise

    if freeze_backbone_flag:
        freeze_backbone(model, name_clean)

    head_in, head_out, tr_p, tot_p = verify_model_architecture(
        model, name_clean, num_classes=num_classes, img_size=img_size
    )

    summary = ModelSpecSummary(
        model_name=name_clean,
        display_name=spec["display_name"],
        num_classes=num_classes,
        pretrained=pretrained,
        weights_identifier=spec["weights_identifier"] if pretrained else "NONE (random_init)",
        weights_url=getattr(spec["weights_enum"], "url", "") if pretrained else "",
        head_in_features=head_in,
        head_out_features=head_out,
        head_description=spec["head_description"],
        trainable_params_phase1=tr_p,
        total_params=tot_p,
        model_size_fp32_mb=estimate_model_size_mb(model),
    )
    return model, summary
