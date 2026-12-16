"""Run metadata and durable, line-oriented output."""

import hashlib
import json
import platform
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

from caliper.config import Config


def _query(*args: str) -> str | None:
    try:
        return subprocess.run(
            args, check=True, text=True, capture_output=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment(config: Config) -> dict:
    status = _query("git", "status", "--porcelain")
    info = {
        "profile": config.profile,
        "os": platform.platform(),
        "python": platform.python_version(),
        "git_commit": _query("git", "rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "cuda": None,
        "cuda_driver_version": None,
        "gpu": None,
        "vram_mib": None,
        "bf16_supported": None,
    }
    device = _query(
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    )
    if device:
        name, memory, capability, driver = map(str.strip, device.splitlines()[0].split(","))
        info.update(
            gpu=name,
            vram_mib=int(memory) if memory.isdigit() else None,
            driver=driver,
            compute_capability=capability,
        )
        if capability.replace(".", "", 1).isdigit():
            info["bf16_supported"] = float(capability) >= 8
    # Driver compatibility is distinct from the CUDA version used to build torch.
    xml = _query("nvidia-smi", "-q", "-x")
    if xml:
        try:
            report = ET.fromstring(xml)
            info["cuda_driver_version"] = report.findtext("cuda_umd_version") or report.findtext(
                "cuda_version"
            )
        except ET.ParseError:
            pass
    if info["torch"]:
        try:
            import torch

            info["cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                info.update(
                    gpu=torch.cuda.get_device_name(0),
                    vram_mib=torch.cuda.get_device_properties(0).total_memory // (1024**2),
                    bf16_supported=torch.cuda.get_device_capability(0)[0] >= 8,
                )
        except (ImportError, OSError, RuntimeError) as exc:
            info["torch_error"] = str(exc)
    return info


def create_run(
    config: Config, system: str, questions: Path | None = None, *, allow_dirty: bool = False
) -> Path:
    info = environment(config)
    if config.refuse_dirty and info["dirty"] is not False and not allow_dirty:
        raise ValueError("Unclean or unavailable git state. Commit changes or use --allow-dirty.")
    info["allow_dirty"] = allow_dirty
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    label = questions.stem if questions else "none"
    path = Path("runs") / f"{stamp}_{system}_{label}_{config.profile}"
    path.mkdir(parents=True)
    resolved = asdict(config)
    resolved["root"] = str(config.root)
    (path / "config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    (path / "env.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (path / "log.txt").write_text(f"{stamp} {system} {config.profile}\n", encoding="utf-8")
    if questions:
        digest = hashlib.sha256(questions.read_bytes()).hexdigest()
        (path / "questions.sha256").write_text(digest + "\n", encoding="ascii")
    return path


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
