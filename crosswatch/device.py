"""Pick the best available device: CUDA GPU > Apple Silicon GPU (MPS) > CPU."""
import os

# Let PyTorch run any op that MPS lacks on the CPU instead of crashing (must be set before importing torch).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def use_amp(device: torch.device) -> bool:
    """Mixed precision only on CUDA (MPS autocast is still patchy)."""
    return device.type == "cuda"


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
