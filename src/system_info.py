"""Catat perangkat yang dipakai untuk komputasi (untuk dicantumkan di notebook dan paper).
Tidak mencatat nama host, nama pengguna, atau path."""
import os
import platform
import subprocess


def _first_line(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except Exception:
        return None


def cpu_model():
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def memory_gb():
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        return None


def compute_environment():
    import sklearn
    import timm
    import torch
    environment = {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()}",
                   "cpu": cpu_model(), "cpu_logical_cores": os.cpu_count(), "ram_gb": memory_gb(),
                   "torch": torch.__version__, "timm": timm.__version__, "scikit_learn": sklearn.__version__,
                   "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        environment.update({"gpu": properties.name, "gpu_count": torch.cuda.device_count(),
                            "gpu_memory_gb": round(properties.total_memory / 1024 ** 3, 1),
                            "gpu_driver": _first_line(["nvidia-smi", "--query-gpu=driver_version",
                                                       "--format=csv,noheader"])})
    return environment


if __name__ == "__main__":
    import json
    print(json.dumps(compute_environment(), indent=1))
