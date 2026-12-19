"""Tests for hardware detection: only invariants, never assumed hardware."""

from __future__ import annotations

import json

from jxcloud_runtime.hardware import (
    GIB,
    detect_cpu,
    detect_hardware,
    detect_memory,
    profile_json,
    summarize,
)


def test_cpu_and_memory_are_measured() -> None:
    cpu = detect_cpu()
    memory = detect_memory()
    assert cpu.logical_cores >= 1
    assert cpu.architecture
    assert memory.total_ram_bytes > 0
    assert 0 <= memory.available_ram_bytes <= memory.total_ram_bytes


def test_profile_is_internally_consistent() -> None:
    profile = detect_hardware()
    assert profile.has_gpu == bool(profile.gpus)
    assert profile.primary_gpu is (profile.gpus[0] if profile.gpus else None)
    for gpu in profile.gpus:
        assert gpu.total_vram_bytes > 0
    assert profile.disk.total_bytes > 0


def test_summary_and_json_reflect_the_profile() -> None:
    profile = detect_hardware()
    lines = summarize(profile)
    assert any(line.startswith("Platform:") for line in lines)
    assert any(line.startswith("CPU:") for line in lines)
    assert any(line.startswith("GPU:") for line in lines)
    parsed = json.loads(profile_json(profile))
    assert parsed["memory"]["total_ram_bytes"] == profile.memory.total_ram_bytes
    assert parsed["platform"] == profile.platform
    if profile.gpus:
        assert parsed["gpus"][0]["name"] == profile.gpus[0].name
