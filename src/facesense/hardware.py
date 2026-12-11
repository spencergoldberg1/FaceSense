"""Find out what this machine can train on."""

import os
import platform

import torch


def _works(device):
    """A GPU can be visible but unusable (old card, wrong driver), so run a small operation."""
    try:
        x = torch.ones(8, 8, device=device)
        return (x @ x).sum().item() == 512
    except RuntimeError:
        return False


def detect():
    """Describe the hardware and which device training will use."""
    info = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cpu_count": os.cpu_count(),
        "platform": f"{platform.system()} {platform.machine()}",
        "in_container": os.path.exists("/.dockerenv"),
        "gpus": [],
    }
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_properties(i)
            info["gpus"].append(
                {"name": gpu.name, "memory_gb": round(gpu.total_memory / 1024**3, 1)}
            )

    if info["cuda_available"] and _works("cuda"):
        info["device"], info["reason"] = "cuda", "NVIDIA GPU with CUDA is working"
    elif info["mps_available"] and _works("mps"):
        info["device"], info["reason"] = "mps", "Apple GPU (Metal) is working"
    else:
        info["device"] = "cpu"
        if info["cuda_available"]:
            info["reason"] = "a GPU was found but failed a test operation; using the CPU"
        elif info["cuda_build"] is None:
            info["reason"] = "this PyTorch build has no CUDA support; using the CPU"
        else:
            info["reason"] = "no NVIDIA GPU is visible; using the CPU"
    return info
