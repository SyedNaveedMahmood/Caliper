# Caliper

Research code for **Caliper**, a multimodal LLM that measures an industrial defect before judging it against a written specification, and **SpecInspect**, the benchmark that tests this.

Phases 0 and 1 cover the environment, MVTec AD validation, geometry and ground truth. Real-data acceptance is pending.

| File | What it is |
| --- | --- |
| [`proposal.md`](proposal.md) | Research proposal: questions, hypotheses, model design, go/no-go gates |
| [`experimental_plan.md`](experimental_plan.md) | Phase-by-phase execution plan with schemas, commands and acceptance criteria |
| [`AGENTS.md`](AGENTS.md) | Working rules for coding agents |

Development and smoke tests run on an 8 GB RTX 2060 Super; every reported number comes from the lab PC. See [deviations](reports/deviations.md) for pending checks.

## Getting started

Use Python 3.10+ in a fresh virtual environment. Run commands from the repository root.
After creating the environment, activate it with `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux.

```sh
python -m venv .venv
# Activate the environment here.
python -m pip install -e ".[dev]"
python -m caliper.cli env-report --machine dev
ruff check .
pytest -q
```

The report writes resolved settings, a log and `env.json` to a UTC-stamped directory under `runs/`. Unavailable libraries and hardware fields are null. Default tests use temporary files, CPU and synthetic data only. Run `pytest -q -m data` to exercise `check-data` and `build-gt` against the fixed real subset with a temporary Parquet destination. Leave the optional research dependencies and the lock for later phases.

## MVTec AD

Use the [official download form](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and observe the non-commercial licence. Extract the original AD categories under `$CALIPER_DATA/mvtec_ad/` (default `./data/mvtec_ad/`). For dev, include `metal_nut`, `hazelnut` and `carpet`. Each should directly contain `train/good`, `test/good`, `test/<defect_type>` and `ground_truth/<defect_type>` as proposed in experimental plan §4.3. Verify the extracted paths before proceeding.

```sh
python -m caliper.cli check-data --data mvtec_ad
```

This validates the tree and counts files. On first success it fixes 10 anomalous and 5 good test images per category in `configs/machine/dev_subset.json`. Never regenerate the manifest. For synthetic fixtures use a temporary working directory with separate configs, as in the tests.

## Build and inspect ground truth

```sh
python -m caliper.cli build-gt --data mvtec_ad --machine dev
python -m caliper.cli objectmask-sheet --data mvtec_ad --category metal_nut
python -m caliper.cli gt-sheet --data mvtec_ad
```

- `build-gt` writes `$CALIPER_DATA/_derived/gt/mvtec_ad.parquet`. It prints the tiny-only count and per-category distributions. Rebuilding replaces this table, so use a separate data root per machine.
- `objectmask-sheet` previews the selected images. The full human check uses 20 images per category on the lab PC with `--machine lab`. Category overrides live in `configs/data/mvtec_ad.yaml`. Derived masks are cached under `_derived/objectmask/<backend>/`.
- `gt-sheet` draws measurements on ten seeded examples. Both commands write PNGs to `_derived/sheets/<profile>/`. Cyan marks the estimated object, orange the annotated defect. A dash means undefined.

### Measurement conventions

At native resolution, Feret uses pixel centres. Components smaller than 16 pixels contribute to area only. A nonempty anomalous mask with no counted component has `tiny_only=true`. An empty anomalous annotation raises an error. Edge distance uses the closest inner boundary pixel centre. Texture ratios use image width and area, with no edge distance.

The size band uses the Feret diameter of the component largest by area, including tiny-only defects. Good images have no size band. Skeleton lengths are provisional. The `_eroded` and `_dilated` columns use a two-pixel defect perturbation. Each `_object_*_delta` is the perturbed ratio minus the original, holding the defect fixed. Object disks include integer offsets within 2% of the original object Feret diameter. Undefined changes are null.

## Localised defect and object-mask review

```sh
python -m caliper.cli defect-type-sheet --data mvtec_ad --machine dev
python -m pip install -e ".[dino]"
python -m caliper.cli compare-objectmasks --data mvtec_ad --machine dev
```

The type sheet reads three seeded test images per defect directory across the available categories. The complete review needs all 15 categories. The output `mvtec_ad_defect_types.png` has numbered groups and file stems, with exact image IDs in the adjacent JSON. It never modifies the manifest. Human decisions go under `defect_types` in `configs/data/mvtec_ad.yaml`. Omitted flags are pending review.

The comparison needs a CUDA-enabled PyTorch build. First use downloads the official ViT-S/14 weights and the pinned Meta Hub code. It evaluates each backend on the same metal nut and hazelnut test samples and all their train/good images. Masks are reused by backend and image ID. The command keeps both sets of raw measurements separate from the main ground-truth table.

Find the sheets, `mvtec_ad_comparison.json` and per-backend Parquet files in `$CALIPER_DATA/_derived/sheets/dev/`. Each paired sheet contains the test subset and three seeded training examples. The left image uses classical segmentation and the right uses DINOv2 PCA. Validity means the automated checks passed. Inspect the contours for missing foreground and included background before choosing a backend. See experimental plan §§3.1, 5.3 and 5.4 for exclusions and null conventions.
