"""Best-effort local CPU, memory, GPU, thermal, and battery discovery."""
from __future__ import annotations
import os
import platform
import shutil
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

@dataclass(frozen=True)
class HardwareSnapshot:
    platform: str
    architecture: str
    processor: str
    logical_cpu_count: int
    physical_cpu_count: Optional[int]
    total_memory_bytes: Optional[int]
    available_memory_bytes: Optional[int]
    gpu_available: bool
    gpu_name: Optional[str]
    gpu_memory_total_bytes: Optional[int]
    gpu_memory_free_bytes: Optional[int]
    gpu_backend: Optional[str]
    cpu_temperature_c: Optional[float]
    gpu_temperature_c: Optional[float]
    battery_percent: Optional[float]
    battery_plugged: Optional[bool]
    power_source: str
    probe_errors: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["probe_errors"] = list(self.probe_errors)
        return result

def _memory_info() -> Tuple[Optional[int], Optional[int]]:
    try:
        import psutil
        m = psutil.virtual_memory()
        return int(m.total), int(m.available)
    except Exception:
        pass
    if hasattr(os, "sysconf"):
        try:
            size = int(os.sysconf("SC_PAGE_SIZE"))
            return size * int(os.sysconf("SC_PHYS_PAGES")), size * int(os.sysconf("SC_AVPHYS_PAGES"))
        except (ValueError, OSError, TypeError):
            pass
    return None, None

def _cpu_counts() -> Tuple[int, Optional[int]]:
    logical = os.cpu_count() or 1
    try:
        import psutil
        return logical, psutil.cpu_count(logical=False)
    except Exception:
        return logical, None

def _temperatures() -> Tuple[Optional[float], Optional[float]]:
    cpu: List[float] = []
    gpu: List[float] = []
    try:
        import psutil
        sensors = psutil.sensors_temperatures(fahrenheit=False) or {}
        for name, entries in sensors.items():
            for entry in entries:
                value = getattr(entry, "current", None)
                if value is None:
                    continue
                label = (getattr(entry, "label", "") or "").lower()
                key = name.lower()
                if "gpu" in key or "gpu" in label or "amdgpu" in key:
                    gpu.append(float(value))
                elif any(x in key for x in ("cpu", "core", "k10temp", "zenpower", "acpitz")):
                    cpu.append(float(value))
    except Exception:
        pass
    return max(cpu) if cpu else None, max(gpu) if gpu else None

def _battery() -> Tuple[Optional[float], Optional[bool]]:
    try:
        import psutil
        b = psutil.sensors_battery()
        if b is not None:
            return float(b.percent), bool(b.power_plugged)
    except Exception:
        pass
    return None, None

def _gpu(errors: List[str]) -> Tuple[bool, Optional[str], Optional[int], Optional[int], Optional[str]]:
    try:
        import torch
        if torch.cuda.is_available():
            index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(index)
            total = int(getattr(props, "total_memory", 0)) or None
            free = None
            try:
                free, _ = torch.cuda.mem_get_info(index)
                free = int(free)
            except Exception:
                pass
            return True, str(props.name), total, free, "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return True, "Apple Metal (MPS)", None, None, "mps"
    except ImportError:
        return False, None, None, None, None
    except Exception as exc:
        errors.append("gpu_probe:" + type(exc).__name__)
    return False, None, None, None, None

def detect_hardware() -> HardwareSnapshot:
    """Inspect this host locally. Optional dependencies are strictly optional."""
    errors: List[str] = []
    total, available = _memory_info()
    logical, physical = _cpu_counts()
    cpu_temp, gpu_temp = _temperatures()
    battery_percent, plugged = _battery()
    gpu, gpu_name, gpu_total, gpu_free, backend = _gpu(errors)
    if not gpu and shutil.which("nvidia-smi"):
        errors.append("nvidia_smi_present_but_no_supported_torch_backend")
    power = ("ac" if plugged else "battery") if plugged is not None else "unknown"
    return HardwareSnapshot(
        platform=platform.system(), architecture=platform.machine(),
        processor=platform.processor() or "unknown", logical_cpu_count=logical,
        physical_cpu_count=physical, total_memory_bytes=total,
        available_memory_bytes=available, gpu_available=gpu, gpu_name=gpu_name,
        gpu_memory_total_bytes=gpu_total, gpu_memory_free_bytes=gpu_free,
        gpu_backend=backend, cpu_temperature_c=cpu_temp,
        gpu_temperature_c=gpu_temp, battery_percent=battery_percent,
        battery_plugged=plugged, power_source=power, probe_errors=tuple(errors))
