"""Pick the compute device: CUDA GPU on the server, CPU on the laptop, without changing any code."""
from __future__ import annotations

import os
import platform

import torch


def get_device(preference: str = "auto") -> torch.device:
    """preference: "auto" (CUDA if available, else CPU), "cpu", "cuda" or "cuda:N"."""
    if preference == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if preference.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(preference)


def describe_device(device: torch.device) -> dict:
    """Facts about the device, saved with every run so results can be traced to the hardware."""
    info = {"device": str(device), "host": platform.node(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count()}
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        info.update(gpu_name=props.name, gpu_total_gb=round(total / 1e9, 2),
                    gpu_free_gb=round(free / 1e9, 2), cudnn=torch.backends.cudnn.version())
    return info
