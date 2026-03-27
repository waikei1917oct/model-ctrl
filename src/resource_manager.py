from __future__ import annotations

import re
import subprocess
from pathlib import Path

from frameworks.llama_cpp.llama_cpp import check_vram, wait_for_vram_clear


class ResourceManager:
    """Centralized host resource monitor for CPU, RAM, and GPUs."""

    def refresh(self) -> None:
        """No-op cache refresh hook for now; methods query live state."""
        return None

    def get_vram(self) -> dict:
        return check_vram()

    def wait_for_vram_clear(self, timeout: int = 30) -> bool:
        return wait_for_vram_clear(timeout=timeout)

    def is_vram_available(self, required_mb: int) -> bool:
        vram = self.get_vram()
        if not vram:
            return True
        return int(vram.get("free_mb", 0)) >= required_mb

    def get_cpu_model(self) -> str:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return "unknown"

    def get_cpu_freq(self) -> str:
        try:
            values = []
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("cpu mhz"):
                    values.append(float(line.split(":", 1)[1].strip()))
            if values:
                return f"{(sum(values) / len(values)) / 1000:.2f} GHz"
        except Exception:
            pass
        return "N/A"

    def get_cpu_temp(self) -> str:
        try:
            thermal_root = Path("/sys/class/thermal")
            temps = []
            if thermal_root.exists():
                for entry in thermal_root.glob("thermal_zone*/temp"):
                    try:
                        value = int(entry.read_text().strip())
                        if value > 0:
                            temps.append(value / 1000)
                    except Exception:
                        continue
            if temps:
                return f"{max(temps):.1f} C"
        except Exception:
            pass
        return "N/A"

    def get_memory_usage(self) -> str:
        try:
            mem_total = None
            mem_available = None
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_total = int(re.findall(r"\d+", line)[0])
                elif line.startswith("MemAvailable:"):
                    mem_available = int(re.findall(r"\d+", line)[0])
            if mem_total and mem_available is not None:
                used = mem_total - mem_available
                used_gib = used / 1024 / 1024
                total_gib = mem_total / 1024 / 1024
                return f"{used_gib:.1f} GiB / {total_gib:.1f} GiB"
        except Exception:
            pass
        return "N/A"

    def get_gpu_status(self) -> list[dict]:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode != 0:
                return []
            gpus = []
            for line in result.stdout.strip().splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) != 6:
                    continue
                used = int(parts[4])
                total = int(parts[5])
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "utilization": f"{parts[2]}%",
                        "temperature": f"{parts[3]} C",
                        "memory_used": f"{used} MiB",
                        "memory_total": f"{total} MiB",
                        "memory_percent": f"{round(used / total * 100) if total else 0}%",
                    }
                )
            return gpus
        except Exception:
            return []

    def get_summary(self) -> dict:
        gpus = self.get_gpu_status()
        items = [
            f"cpu: {self.get_cpu_model()}",
            f"cpu freq: {self.get_cpu_freq()}",
            f"cpu temp: {self.get_cpu_temp()}",
            f"memory: {self.get_memory_usage()}",
        ]
        if gpus:
            items.append("")
            items.append("gpus:")
            for gpu in gpus:
                items.append(f"gpu{gpu['index']}: {gpu['name']}")
                items.append(
                    f"load {gpu['utilization']} | temp {gpu['temperature']} | vram {gpu['memory_used']} / {gpu['memory_total']} ({gpu['memory_percent']})"
                )
        else:
            items.append("")
            items.append("gpus: not available")
        return {
            "title": "System",
            "cpu_model": self.get_cpu_model(),
            "cpu_freq": self.get_cpu_freq(),
            "cpu_temp": self.get_cpu_temp(),
            "memory": self.get_memory_usage(),
            "gpus": gpus,
            "items": items,
        }
