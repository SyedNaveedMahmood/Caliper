# Caliper

Research code for **Caliper**, a multimodal LLM that measures an industrial defect before judging it against a written specification, and **SpecInspect**, the benchmark that tests this.

Phase 0 includes the local environment and MVTec AD validation commands. Real-data acceptance is pending.

| File | What it is |
| --- | --- |
| [`proposal.md`](proposal.md) | Research proposal: questions, hypotheses, model design, go/no-go gates |
| [`experimental_plan.md`](experimental_plan.md) | Phase-by-phase execution plan with schemas, commands and acceptance criteria |
| [`AGENTS.md`](AGENTS.md) | Working rules for coding agents |

Development and smoke tests run on an 8 GB RTX 2060 Super; every reported number comes from the lab PC. See [deviations](reports/deviations.md) for pending checks.

## Getting started

Use Python 3.10+ in a fresh virtual environment. Run commands from the repository root.
Activate with `.venv\\Scripts\\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux after creating the environment.

```sh
python -m venv .venv
# Activate the environment here.
python -m pip install -e ".[dev]"
python -m caliper.cli env-report --machine dev
ruff check .
pytest -q
```

The report writes resolved settings, a log and `env.json` to a UTC-stamped directory under `runs/`. Unavailable libraries and hardware fields are null. Tests use temporary files, CPU and synthetic data only. Leave the optional research dependencies and the lock for later phases.

## MVTec AD

Use the [official download form](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and observe the non-commercial licence. Extract the original AD categories under `$CALIPER_DATA/mvtec_ad/` (default `./data/mvtec_ad/`). For dev, include `metal_nut`, `hazelnut` and `carpet`. Each should directly contain `train/good`, `test/good`, `test/<defect_type>` and `ground_truth/<defect_type>` as proposed in experimental plan §4.3. Verify the extracted paths before proceeding.

```sh
python -m caliper.cli check-data --data mvtec_ad
```

This validates the tree and counts files. On first success it fixes 10 anomalous and 5 good test images per category in `configs/machine/dev_subset.json`. Never regenerate the manifest. For synthetic fixtures use a temporary working directory with separate configs, as in the tests.
