"""
Device utilities for CPU, CUDA, and DirectML support
"""

import torch
import warnings


def get_device(device_preference="auto"):
    """
    Get the best available device based on preference.

    Args:
        device_preference: "auto", "cpu", "cuda", or "directml"

    Returns:
        torch.device: The selected device
    """
    if device_preference == "auto":
        # Try CUDA first
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            return device

        # Try DirectML (Windows only)
        try:
            import torch_directml
            device = torch_directml.device()
            print("Using DirectML device")
            return device
        except ImportError:
            pass

        # Fallback to CPU
        device = torch.device("cpu")
        print("Using CPU device")
        return device

    elif device_preference == "cuda":
        if not torch.cuda.is_available():
            warnings.warn("CUDA not available, falling back to CPU")
            return torch.device("cpu")
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        return device

    elif device_preference == "directml":
        try:
            import torch_directml
            device = torch_directml.device()
            print("Using DirectML device")
            return device
        except ImportError:
            warnings.warn("DirectML not available, falling back to CPU")
            return torch.device("cpu")

    elif device_preference == "cpu":
        device = torch.device("cpu")
        print("Using CPU device")
        return device

    else:
        raise ValueError(f"Unknown device preference: {device_preference}")


def move_to_device(obj, device):
    """
    Move tensor, model, or collection of tensors to device.

    Args:
        obj: Tensor, model, or dict/list of tensors
        device: Target device

    Returns:
        obj moved to device
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, torch.nn.Module):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(item, device) for item in obj)
    else:
        return obj


def get_device_info():
    """
    Get information about available devices.

    Returns:
        dict: Information about available devices
    """
    info = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "directml": False,
    }

    if info["cuda"]:
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_device_count"] = torch.cuda.device_count()

    try:
        import torch_directml
        info["directml"] = True
    except ImportError:
        pass

    return info
