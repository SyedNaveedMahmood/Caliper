import hashlib
import json
from dataclasses import replace

import pytest
import yaml

from caliper import runlog
from caliper.config import load_config


def test_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_DATA", str(tmp_path))
    task = tmp_path / "task.yaml"
    task.write_text("model:\n  batch_size: 2\nseed: 42\nmode: example\ntask:\n  name: local\n")
    config = load_config("dev", "mvtec_ad", task)
    assert config.model["batch_size"] == 2 and config.model["dtype"] == "float16"
    assert config.root == tmp_path and config.seed == 42
    assert config.task == {"mode": "example", "name": "local"}
    assert config.backend("carpet") == "none"
    assert config.backend("metal_nut") == "classical"
    assert load_config().model["batch_size"] == 1


@pytest.mark.parametrize("bad", ["[]", "seed: abc", "subset: null", "profile: lab"])
def test_invalid_task(tmp_path, bad):
    task = tmp_path / "bad.yaml"
    task.write_text(bad)
    with pytest.raises((TypeError, ValueError)):
        load_config(task=task)


def test_run_files(tmp_path, monkeypatch):
    config = load_config()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runlog, "_query", lambda *args: None)
    monkeypatch.setattr(runlog, "_version", lambda name: None)
    questions = tmp_path / "example.jsonl"
    questions.write_bytes(b"{}\n")
    run = runlog.create_run(config, "example", questions)
    env = json.loads((run / "env.json").read_text())
    assert env["profile"] == "dev" and env["gpu"] is None and env["dirty"] is None
    assert yaml.safe_load((run / "config.yaml").read_text())["seed"] == config.seed
    assert (run / "questions.sha256").read_text().strip() == hashlib.sha256(b"{}\n").hexdigest()
    path = run / "predictions.jsonl"
    for i in range(2):
        runlog.append_jsonl(path, {"i": i})
        assert len(path.read_text().splitlines()) == i + 1
    assert (run / "log.txt").exists()


def test_dirty_guard(tmp_path, monkeypatch):
    config = replace(load_config(), refuse_dirty=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runlog, "environment", lambda cfg: {"dirty": True})
    with pytest.raises(ValueError, match="allow-dirty"):
        runlog.create_run(config, "test")
    run = runlog.create_run(config, "test", allow_dirty=True)
    assert json.loads((run / "env.json").read_text())["allow_dirty"]


def test_gpu_metadata_without_torch(monkeypatch):
    monkeypatch.setattr(runlog, "_version", lambda name: None)
    monkeypatch.setattr(
        runlog, "_query", lambda *args: "GPU, 8192, 7.5, 617" if args[0] == "nvidia-smi" else ""
    )
    info = runlog.environment(load_config())
    assert info["vram_mib"] == 8192 and info["bf16_supported"] is False
    assert info["dirty"] is False


def test_driver_version_without_torch(monkeypatch):
    def query(*args):
        if "-x" in args:
            return "<nvidia_smi_log><cuda_umd_version>13.4</cuda_umd_version></nvidia_smi_log>"
        return None

    monkeypatch.setattr(runlog, "_query", query)
    monkeypatch.setattr(runlog, "_version", lambda name: None)
    info = runlog.environment(load_config())
    assert info["cuda_driver_version"] == "13.4" and info["cuda"] is None
