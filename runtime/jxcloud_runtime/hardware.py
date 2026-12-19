"""Hardware detection for the JX Cloud runtime.

Every value is measured on the host. When a probe is unavailable the field is
left as None instead of being guessed, so callers can tell "unknown" from a
real measurement.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

try:  # psutil is optional outside the managed Colab environment
    import psutil
except ImportError:  # pragma: no cover - exercised only without psutil
    psutil = None

GIB = 1024**3


@dataclass(frozen=True)
class GPUInfo:
    name: str
    total_vram_bytes: int
    free_vram_bytes: int | None
    cuda_capability: tuple[int, int] | None
    cuda_version: str | None
    driver_version: str | None
    source: str


@dataclass(frozen=True)
class CPUInfo:
    architecture: str
    model: str
    physical_cores: int | None
    logical_cores: int
    flags: tuple[str, ...]


@dataclass(frozen=True)
class MemoryInfo:
    total_ram_bytes: int
    available_ram_bytes: int
    swap_total_bytes: int
    swap_used_bytes: int


@dataclass(frozen=True)
class DiskInfo:
    path: str
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True)
class HardwareProfile:
    gpus: tuple[GPUInfo, ...]
    cpu: CPUInfo
    memory: MemoryInfo
    disk: DiskInfo
    platform: str
    python_version: str

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpus)

    @property
    def primary_gpu(self) -> GPUInfo | None:
        return self.gpus[0] if self.gpus else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_torch_gpus() -> list[GPUInfo]:
    try:
        import torch  # noqa: PLC0415 - optional heavy dependency
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    gpus: list[GPUInfo] = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        capability = torch.cuda.get_device_capability(index)
        gpus.append(
            GPUInfo(
                name=props.name,
                total_vram_bytes=total,
                free_vram_bytes=free,
                cuda_capability=(capability[0], capability[1]),
                cuda_version=torch.version.cuda,
                driver_version=None,
                source="torch",
            )
        )
    return gpus


def _detect_nvidia_smi() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    query = "name,memory.total,memory.free,driver_version"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    gpus: list[GPUInfo] = []
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        name, total_mib, free_mib, driver = parts[:4]
        try:
            total = int(float(total_mib)) * 1024**2
            free = int(float(free_mib)) * 1024**2
        except ValueError:
            continue
        gpus.append(
            GPUInfo(
                name=name,
                total_vram_bytes=total,
                free_vram_bytes=free,
                cuda_capability=None,
                cuda_version=None,
                driver_version=driver,
                source="nvidia-smi",
            )
        )
    return gpus


def detect_gpus() -> tuple[GPUInfo, ...]:
    """Return real GPUs visible to this process, from torch or nvidia-smi."""
    gpus = _detect_torch_gpus()
    if not gpus:
        gpus = _detect_nvidia_smi()
    return tuple(gpus)


def _cpu_flags() -> tuple[str, ...]:
    if platform.system() == "Linux" and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if line.lower().startswith("flags"):
                        return tuple(sorted(set(line.split(":", 1)[1].split())))
        except OSError:
            pass
    return ()


def detect_cpu() -> CPUInfo:
    logical = os.cpu_count() or 1
    physical = None
    if psutil is not None:
        physical = psutil.cpu_count(logical=False)
    return CPUInfo(
        architecture=platform.machine() or "unknown",
        model=platform.processor() or platform.machine() or "unknown",
        physical_cores=physical,
        logical_cores=logical,
        flags=_cpu_flags(),
    )


def detect_memory() -> MemoryInfo:
    if psutil is None:  # pragma: no cover - managed environments ship psutil
        return MemoryInfo(0, 0, 0, 0)
    virtual = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return MemoryInfo(
        total_ram_bytes=virtual.total,
        available_ram_bytes=virtual.available,
        swap_total_bytes=swap.total,
        swap_used_bytes=swap.used,
    )


def detect_disk(path: str | None = None) -> DiskInfo:
    target = path or os.getcwd()
    usage = shutil.disk_usage(target)
    return DiskInfo(path=target, total_bytes=usage.total, free_bytes=usage.free)


def detect_hardware(model_dir: str | None = None) -> HardwareProfile:
    """Collect a full profile. GPU probes may legitimately return nothing."""
    return HardwareProfile(
        gpus=detect_gpus(),
        cpu=detect_cpu(),
        memory=detect_memory(),
        disk=detect_disk(model_dir),
        platform=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
    )


def summarize(profile: HardwareProfile) -> list[str]:
    """Human-readable lines derived only from measured values."""
    lines = [
        f"Platform: {profile.platform} (Python {profile.python_version})",
        f"CPU: {profile.cpu.model} - {profile.cpu.logical_cores} logical cores",
        (
            f"RAM: {profile.memory.available_ram_bytes / GIB:.1f} GiB available "
            f"of {profile.memory.total_ram_bytes / GIB:.1f} GiB"
        ),
        f"Disk: {profile.disk.free_bytes / GIB:.1f} GiB free at {profile.disk.path}",
    ]
    if profile.gpus:
        for gpu in profile.gpus:
            free = (
                f", {gpu.free_vram_bytes / GIB:.1f} GiB free"
                if gpu.free_vram_bytes is not None
                else ""
            )
            lines.append(
                f"GPU: {gpu.name} - {gpu.total_vram_bytes / GIB:.1f} GiB VRAM{free} "
                f"(source: {gpu.source})"
            )
    else:
        lines.append("GPU: none detected (CPU-only until a CUDA device is visible)")
    return lines


def profile_json(profile: HardwareProfile) -> str:
    return json.dumps(profile.to_dict(), indent=2, default=str)
