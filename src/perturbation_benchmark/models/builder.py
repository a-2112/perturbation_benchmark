from pathlib import Path

import torch
from torch import nn

from .segformer import SegFormer
from .unet import UNet


AVAILABLE_MODELS = ("unet", "segformer")
SEGFORMER_VARIANTS = ("B0", "B1", "B2", "B3", "B4", "B5")


def create_model(
    model_name: str,
    variant: str = "B2",
    *,
    inference: bool = False,
    n_channels: int = 2,
    n_classes: int = 2,
) -> nn.Module:
    """
    Construct a U-Net or SegFormer model.

    Parameters
    ----------
    model_name:
        Either "unet" or "segformer".
    variant:
        SegFormer variant B0-B5. Ignored for U-Net.
    inference:
        If True, stochastic components are disabled.
    n_channels:
        Number of input channels.
    n_classes:
        Number of output classes.
    """
    model_name = model_name.lower().strip()

    if model_name == "unet":
        return UNet(
            n_channels=n_channels,
            n_classes=n_classes,
            use_dropout=not inference,
        )

    if model_name == "segformer":
        if variant not in SEGFORMER_VARIANTS:
            raise ValueError(
                f"Unknown SegFormer variant '{variant}'. "
                f"Choose from: {', '.join(SEGFORMER_VARIANTS)}."
            )

        return SegFormer(
            n_channels=n_channels,
            n_classes=n_classes,
            variant=variant,
            drop_rate=0.0,
            attn_drop=0.0,
            drop_path_rate=0.0 if inference else 0.1,
            decoder_drop=0.0 if inference else 0.1,
        )

    raise ValueError(
        f"Unknown model '{model_name}'. "
        f"Choose from: {', '.join(AVAILABLE_MODELS)}."
    )


def load_model(
    model_name: str,
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    variant: str = "B2",
    n_channels: int = 2,
    n_classes: int = 2,
) -> nn.Module:
    """
    Construct a deterministic model and load its checkpoint.
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = create_model(
        model_name=model_name,
        variant=variant,
        inference=True,
        n_channels=n_channels,
        n_classes=n_classes,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    # Supports both a directly saved state_dict and a checkpoint dictionary.
    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model