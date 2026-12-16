# Caliper: experimental plan

Execution plan for [`proposal.md`](proposal.md). Written so that a coding agent can implement it phase by phase. Rules for agents are in [`AGENTS.md`](AGENTS.md); where the two disagree on *how to work*, `AGENTS.md` wins; where they disagree on *what the science is*, `proposal.md` wins.

| | |
| --- | --- |
| Status | Draft v0.2, 2026-12-16. See the README and reports/deviations.md for implementation status. |
| Reading order | Sections 1 to 3 (ground rules), then the phase you are working on |

**Provenance of what is in this file.** Unless a line cites a paper or repository, every number, default, file layout, prompt and hyperparameter below is *proposed by this plan* and is a starting point, not an established value. External facts that were not re-checked when this file was written are marked **(verify)**; check them against the primary source before relying on them.

## Contents

1. Two machines, two profiles
2. Phase map and gates
3. Definitions used everywhere
4. Phase 0: scaffold and environment
5. Phase 1: geometry and ground truth
6. Phase 2: question generation
7. Phase 3: baseline systems and evaluation
8. Phase 4: pilot run and gate report
9. Phase 5 to 9: benchmark, audit, model, main experiments
10. Statistics and reporting
11. Run matrix
12. Open decisions and known unknowns

---

## 1. Two machines, two profiles

| | Development machine | Lab PC |
| --- | --- | --- |
| GPU | RTX 2060 Super, 8 GB VRAM | To be filled in (`configs/machine/lab.yaml`) |
| Role | Write code, unit tests, smoke tests | Pilot, benchmark build, every experiment, training |
| Profile name | `dev` | `lab` |
| Data | A small subset (section 4.4) | Full datasets |
| Models | Qwen2.5-VL-3B in 4-bit; DINOv2 ViT-S | Qwen2.5-VL-7B and others at full precision if memory allows |
| Output | "The code runs and the tests pass" | Every number that is reported anywhere |

**Rule 1: a number produced under the `dev` profile is never reported, compared against a gate, or put in a table.** The `dev` profile caps image resolution to fit 8 GB, and a resolution cap makes thin defects harder to see. A model could then fail for that reason and not because it cannot measure. Every run directory records its profile; the report scripts refuse `dev` runs.

**Rule 2: one code path.** The two profiles differ only in configuration (model id, quantisation, resolution cap, subset size, batch size). No `if dev:` branches in library code.

**Rule 3: measure memory, do not guess it.** The memory figures in this plan are estimates from model sizes. The first run of any model on either machine logs peak VRAM (`torch.cuda.max_memory_allocated`) and the settings used, and the config is adjusted from the measurement.

Notes for the 8 GB card:

- RTX 20-series cards have no native bfloat16. Use `torch.float16`. If a model produces NaNs in fp16, record it and move on; correctness is established on the lab PC.
- Load MLLMs with 4-bit weights (bitsandbytes NF4, compute dtype float16) and batch size 1.
- Qwen2.5-VL takes `min_pixels` and `max_pixels` to bound the number of visual tokens ([3B model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)). Start `dev` at `max_pixels = 448 * 448` and raise it only while peak VRAM stays under about 7 GB.
- If the machine runs Windows and bitsandbytes will not load, use WSL2 or skip the MLLM smoke test and run it with the 3B model in fp16 at a lower resolution cap.

---

## 2. Phase map and gates

| Phase | What | Machine | Ends at |
| --- | --- | --- | --- |
| 0 | Scaffold, environment, data layout | dev | `pytest` green; `env-report` works on both machines |
| 1 | Geometry and ground truth from masks | dev (CPU) | Geometry unit tests pass on synthetic shapes |
| 2 | Question generation, label-noise filter | dev (CPU) | Pilot question file validates against the schema |
| 3 | Systems: zero-shot MLLM, oracle, tool pipeline, controls; evaluator | dev for smoke | `smoke` command passes end to end on 20 questions |
| 4 | **Pilot** on the lab PC | lab | Gate report; **human decision** |
| 5 | SpecInspect full build | lab (CPU-heavy) | Benchmark v1, data card, 95% hand-check agreement |
| 6 | E1 audit, E2 error decomposition | lab | H1 and H2 verdicts |
| 7 | Caliper model, stages 1 and 2 | dev for code path with dummy backbone; lab for training | Trained checkpoints, 3 seeds |
| 8 | E3 main comparison, E4 ablations | lab | H3 verdict; **human decision** |
| 9 | E5 to E8 | lab | H4a, H4b, H5 verdicts; cost table |

**Stop points.** After phase 4 and after phase 8 the work stops until a person has read the report. An agent must not start phase 5 or phase 9 on its own.

**Before phase 4:** the question about overlap with Qwen-AD and RADAR (proposal section 12) should have an answer from Dr. Kashiani. This is a human task, not an agent task.

---

## 3. Definitions used everywhere

### 3.1 Quantities

All quantities are relative, so no millimetre calibration is needed. Computed on binary masks at the native mask resolution of the dataset.

| Symbol | Name | Definition | Range |
| --- | --- | --- | --- |
| `length_ratio` | Longest defect length | Maximum Feret diameter over counted defect components, divided by `ref_length` | 0 to about 1 |
| `area_ratio` | Defect area | Defect pixels divided by `ref_area` | 0 to 1 |
| `count` | Number of defects | Number of 8-connected defect components with area of at least `min_component_px` | 0, 1, 2, ... |
| `edge_distance_ratio` | Distance to the part edge | Minimum Euclidean distance from any counted defect pixel centre to any inner object boundary pixel centre, divided by the object's maximum Feret diameter. Object categories only | 0 to about 0.5 |

Normalisers:

- **Object categories:** `ref_length` = maximum Feret diameter of the object mask; `ref_area` = object-mask pixel count.
- **Texture categories** (MVTec AD: carpet, grid, leather, tile, wood): `ref_length` = image width in pixels; `ref_area` = image pixel count. `edge_distance_ratio` is undefined and no question uses it.

For a binary object mask `O`, the inner boundary is `B = O minus erode(O, 1)` (set difference). A radius-one disk includes the centre and four axial neighbours. Thus a foreground pixel belongs to `B` if any axial neighbour is background, including a hole or a position outside the image. Let `D` contain the pixel centres of all counted defect components. Compute `edge_distance_ratio = min(||p - b||₂ for p in D, b in B) / max_feret(O)`. Distances are unsigned and evaluated at native resolution, including defect pixels outside the estimated object. A defect on the inner boundary has distance zero. Return null for textures or no counted defect. An object of zero Feret diameter is invalid.

At native resolution, `min_component_px = 16`. Compute maximum Feret diameter on the convex hull using pixel centres for both defects and objects. Only counted components contribute to length, skeleton length and edge distance. All defect pixels contribute to area. Without counted components the three length and distance ratios are null. An anomaly with only subthreshold components has `tiny_only = true` and is eligible only for presence and area questions. An empty annotation for an anomaly is an error.

Also record, but do not yet use in questions: `skeleton_length_ratio` (provisional skeleton length of the largest counted component by area over `ref_length`), which is a better length for curved scratches.

The geometric benchmark covers localised defects only. `defect_types.<category>.<type>.geometry_valid` in the dataset YAML is a nullable human decision. An unset value means pending review. Only `metal_nut/flip` is currently marked false. Record all raw values. A false label or an original `area_ratio >= 0.5` (the `whole_object` guard, proposed, 2026-12-16, revisit on full data) limits the image to presence. Otherwise an invalid object mask excludes ratio and edge-distance questions, while count can still be used if the component rules allow it. These restrictions intersect with the tiny-only rule. Never use a failed normaliser to form a decision clause.

### 3.2 Specifications and verdicts

A specification is one or more clauses joined by `any` (reject if any clause is violated) or `all`.

A clause is `(quantity, comparator, threshold)`. The comparator states the **reject** condition:

- `length_ratio > t`, `area_ratio > t`, `count > k`: reject when the defect is too large or too many.
- `edge_distance_ratio < t`: reject when the defect is too close to the edge.

Verdict labels: `FAIL` (rejected), `PASS`, and for systems that support it `REVIEW`. `FAIL` is the positive class for all classification metrics.

### 3.3 Counterfactual pairs and difficulty

For a defect image with true value `v > 0` of some quantity, draw a margin `m` and form two thresholds:

```
t_lo = v / (1 + m)     ->  v > t_lo  ->  FAIL
t_hi = v * (1 + m)     ->  v < t_hi  ->  PASS
```

(For `edge_distance_ratio` the verdicts swap, because the comparator is `<`.)

Round each threshold to two significant figures, then recompute the realised margin `m_real = min(v / t_lo - 1, t_hi / v - 1)`. Assign difficulty from `m_real`:

| Tier | `m_real` |
| --- | --- |
| easy | at least 0.5 |
| medium | 0.2 to under 0.5 |
| hard | 0.1 to under 0.2 |
| (dropped) | under 0.1 |

For `count = c >= 1` the pair is `k_lo = c - 1` (FAIL) and `k_hi = c` (PASS); the difficulty label is `count`.

### 3.4 Label-noise filter

Mask borders are uncertain by a pixel or two. For each image recompute every quantity on the defect mask **eroded** by a 2-pixel disk and **dilated** by a 2-pixel disk. A question survives only if its correct verdict is the same under the original, eroded and dilated masks. A count question survives only if `count` is identical under all three.

Consequence to report, not hide: small defects vanish under erosion and are dropped. The survival rate must be reported per defect-size band (section 10.3).

### 3.5 Metrics

| Metric | Definition |
| --- | --- |
| Balanced accuracy | Mean of recall on `FAIL` and recall on `PASS` |
| Reject F1 | F1 with `FAIL` as positive |
| Counterfactual consistency | Share of pairs where both verdicts are correct |
| Relative error | `abs(pred - gt) / gt`, for `gt > 0`; report median and the share at or under 0.25 |
| Count exact match, count MAE | As named |
| Presence accuracy | Accuracy on "is there any defect?" |
| No-image accuracy | Decision accuracy with the image withheld |
| Parse-failure rate | Share of outputs that could not be parsed. An unparsed output is scored as wrong and counted here |
| Review rate, selective risk | Share of `REVIEW` verdicts; error rate on the rest |

---

## 4. Phase 0: scaffold and environment

### 4.1 Target repository layout

```
caliper/
  AGENTS.md  README.md  proposal.md  experimental_plan.md
  pyproject.toml
  configs/
    machine/dev.yaml  machine/lab.yaml
    data/mvtec_ad.yaml  data/visa.yaml  data/mvtec_loco.yaml
    questions/pilot.yaml  questions/full.yaml
    systems/zeroshot_qwen25vl_3b.yaml  systems/zeroshot_qwen25vl_7b.yaml
    systems/oracle_rule.yaml  systems/oracle_text.yaml  systems/oracle_overlay.yaml
    systems/tool_patchknn_rule.yaml  systems/tool_patchknn_mllm.yaml
    systems/noimage.yaml
  src/caliper/
    cli.py                 # single entry point: python -m caliper.cli <command>
    config.py              # YAML -> dataclasses, merge machine + task configs
    constants.py           # gate and hypothesis thresholds, filter radius, tier bounds (see AGENTS.md rule 3)
    runlog.py              # run directory, env capture, JSONL writers
    data/                  # dataset adapters: one class per dataset
    geometry/              # hard.py (numpy/opencv), soft.py (torch), objectmask.py
    questions/             # schema.py, templates.py, generate.py, filter.py
    systems/               # base.py, mllm.py, oracle.py, tool_patchknn.py, rules.py
    eval/                  # parse.py, metrics.py, stats.py, report.py, gates.py
    model/                 # phase 7: backbone.py, decoder.py, meas_tokens.py, caliper.py, losses.py
    synth/                 # phase 7: parametric synthetic defects
  tests/
  runs/                    # git-ignored
  data/                    # git-ignored; or point CALIPER_DATA elsewhere
```

### 4.2 Environment

- Python 3.10 or newer; one virtual environment per machine.
- Phase 0 and 1 use `numpy`, `opencv-python`, `scikit-image`, `pyyaml`, `pyarrow` (Parquet), `pytest` and `ruff`. Full project packages include `torch`, `torchvision`, `transformers`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`, `peft`, `numpy`, `scipy`, `opencv-python`, `scikit-image`, `pandas`, `pyyaml`, `tqdm`, `pytest`, `ruff`.
- Leave dependencies unpinned until the Phase 3 smoke test passes, then write the lock with `pip freeze > requirements.<profile>.lock` and commit it.
- The [Qwen2.5-VL 3B model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) recommends a current source build of `transformers` without specifying a numeric minimum.

### 4.3 Data locations

Datasets are never committed. The root is the environment variable `CALIPER_DATA` (default `./data`). Expected trees **(verify against each download; adapters must fail loudly if the tree differs)**:

```
$CALIPER_DATA/mvtec_ad/<category>/train/good/*.png
$CALIPER_DATA/mvtec_ad/<category>/test/<defect_type|good>/*.png
$CALIPER_DATA/mvtec_ad/<category>/ground_truth/<defect_type>/<stem>_mask.png

$CALIPER_DATA/visa/<category>/Data/Images/{Normal,Anomaly}/*.JPG
$CALIPER_DATA/visa/<category>/Data/Masks/Anomaly/*.png
$CALIPER_DATA/visa/split_csv/1cls.csv

$CALIPER_DATA/mvtec_loco/<category>/test/{good,logical_anomalies,structural_anomalies}/*.png
$CALIPER_DATA/mvtec_loco/<category>/ground_truth/<anomaly_kind>/<stem>/*.png
```

Sources **(verify URLs)**: [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and MVTec LOCO from the MVTec research datasets pages; VisA from the `amazon-science/spot-diff` repository; ShiftBench from `github.com/v-Farhad/ShiftBench`.

VisA masks may encode several defect classes as different pixel values; binarise as `mask > 0` and record that choice.

### 4.4 The `dev` subset

`configs/machine/dev.yaml` restricts every dataset adapter to a fixed, seeded subset: 3 MVTec AD categories (`metal_nut`, `hazelnut`, `carpet`: two objects and one texture), 10 defect images and 5 good images each. The subset list is written to `configs/machine/dev_subset.json` only on first validation of real MVTec AD and never regenerated. Synthetic tests use temporary directories and never create or commit the real manifest. Without data, exercise the commands on synthetic fixtures and leave real-data acceptance pending.

### 4.5 Commands that must exist at the end of phase 0

```
python -m caliper.cli env-report --machine dev        # GPU, VRAM, torch/cuda versions, bf16 support, git hash
python -m caliper.cli check-data --data mvtec_ad      # verifies the tree and counts files
pytest -q                                             # nothing needs a GPU or a dataset
```

**Acceptance:** all three succeed on the development machine; `env-report` output is saved to `runs/<id>/env.json`.

---

## 5. Phase 1: geometry and ground truth

### 5.1 Hard geometry (`geometry/hard.py`)

Deterministic CPU NumPy and OpenCV, except for `skimage.morphology.skeletonize`. Sum distances between 8-adjacent skeleton pixels, counting each pair once (1 axial, sqrt(2) diagonal). This code defines the ground truth, the oracle, and inference-time measurement for every pipeline, so it is the most heavily tested file in the repository.

```python
@dataclass(frozen=True)
class Measurement:
    length_ratio: float | None
    area_ratio: float
    count: int
    edge_distance_ratio: float | None      # None for texture categories or no defect
    skeleton_length_ratio: float | None
    ref_length: float
    ref_area: float
    largest_component_area_px: int

def measure(defect: np.ndarray, obj: np.ndarray | None, *, min_component_px: int = 16) -> Measurement: ...
def max_feret(mask: np.ndarray) -> float: ...           # convex hull, max pairwise distance
def components(mask: np.ndarray, min_px: int) -> list[np.ndarray]: ...   # 8-connectivity
def erode(mask, r=2) / dilate(mask, r=2)                # disk structuring element
```

`obj=None` means a texture category.

### 5.2 Unit tests for geometry (required before anything else is built)

Synthetic masks with answers known in closed form:

| Shape | Expected |
| --- | --- |
| Axis-aligned `w x h` rectangle | Feret `sqrt((w-1)^2 + (h-1)^2)` within 1 px; area `w*h` |
| Disk of radius `r` | Feret `2r` within 1 px; area within 2% of `pi r^2` for `r >= 10` |
| 1-px-wide line of length `L` at 0, 30, 45, 90 degrees | Feret `L` within 1.5 px |
| `n` separated disks | `count == n` |
| Two disks joined by a 1-px bridge | `count == 1` |
| A component of 15 px with `min_component_px = 16` | Included in area only. Test alone and alongside a counted component |
| Skeleton of a straight line at 0, 45, 90 degrees | Pixel-centre path length within 2 px |
| Disk at known distance `d` from a square object's edge | `edge_distance` within 1 px of `d` |
| Empty mask | `count == 0`, `area_ratio == 0`, `length_ratio is None` |
| Rotation by 90 degrees and horizontal flip | All ratios unchanged |
| Uniform rescale by 2 | All ratios unchanged within 2% |

### 5.3 Object masks (`geometry/objectmask.py`)

The datasets ship defect masks, not object outlines. The object mask is a derived, imperfect quantity; treat it as a source of label noise and measure it.

Interface: `object_mask(image, dataset, category, backend) -> np.ndarray | None`, with backends:

1. `none`: texture categories; returns `None`.
2. `classical` (default for the pilot): background estimate from image borders, colour distance, Otsu threshold, largest component, hole fill. Cheap, CPU only.
3. `dinov2_pca`: AnomalyDINO-style foreground masking, verified against [backbones.py](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/backbones.py#L106-L178). Use [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) in fp16, short side 448, bicubic RGB with ImageNet normalisation and trailing crop to whole patches. Fit seeded randomized PCA to the last block's normalized patch tokens in float32. Keep PC1 > 10. If at most 35% of the centre crop (20% margins) passes, use −PC1 > 10. Dilate then close with a 3×3 kernel on the flattened patch column, as in the reference. Restore the grid and expand with nearest neighbours to native size. The [upstream settings](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/utils.py#L125-L144) mask hazelnuts but skip metal nuts. For this diagnostic, apply the same method to both categories and their training images.
4. `sam`: a segment-anything model prompted with the image centre; lab PC only.

Caching: object masks are written once to `$CALIPER_DATA/_derived/objectmask/<backend>/...png` and reused.

**Per-image validity (proposed, 2026-12-16).** Leave both masks untouched. Compute `defect_outside_frac` over all defect pixels, including tiny components (null for no defect). Compute `obj_area_dev = ref_area / median_train_good_ref_area - 1` using the same category and backend. Require one 8-connected object component, outside fraction ≤ 0.02 when defined and absolute area deviation ≤ 0.25. A failed check sets `objectmask_valid=false`. Textures have null object checks. No fallback to image width for objects. Report failures separately on the fixed subset and train/good. Report median and population coefficient of variation (standard deviation divided by mean) of training reference length and area for diagnosis only. Count zero edge distances on all anomalous subset images before eligibility filters. Do not use these diagnostics to tune parameters.

The dev review also samples three distinct images per defect type with the configured seed, independent of the fixed subset. It draws annotations only and leaves the human flags unset. This review and the two object categories' train/good diagnostics are the only additional data access for this phase.

**Quality check (human, 20 images per category on the lab PC with full data).** The 15-image dev subset is for testing the sheet command only. To review masks, write an overlay contact sheet with `python -m caliper.cli objectmask-sheet --data mvtec_ad --category metal_nut`. A category whose masks are visibly wrong on more than 2 of 20 images is either switched to another backend or treated as a texture category (image-width normaliser), and that choice is recorded in `configs/data/<dataset>.yaml`.

Sensitivity check: recompute `length_ratio` and `area_ratio` with the object mask eroded and dilated by 2% of its Feret diameter. In Phase 1 store signed changes (perturbed minus original) for both ratios and directions, with null for undefined or texture cases. In Phase 2 report how many questions would flip. If more than 5% flip, object-mask noise is added to the label-noise filter.

### 5.4 Ground-truth table

`python -m caliper.cli build-gt --data mvtec_ad --machine <profile>` writes `$CALIPER_DATA/_derived/gt/<dataset>.parquet`, one row per test image:

`image_id, dataset, category, defect_type, is_good, height, width, normalizer, objectmask_backend, {q}, {q}_eroded, {q}_dilated` for each quantity `q`, plus `largest_component_area_px`, `size_band` (section 10.3), boolean `tiny_only`, and `{length_ratio,area_ratio}_object_{eroded,dilated}_delta` (section 5.3). The three `skeleton_length_ratio` columns are provisional. Defect perturbations use a 2-pixel disk with the object fixed. Object perturbations keep the defect fixed. Good images have `tiny_only = false`.

Additional columns are nullable boolean `geometry_valid`, boolean `whole_object`, nullable float `defect_outside_frac` and `obj_area_dev`, nullable boolean `object_connected` and `objectmask_valid`, float `ref_length` and `ref_area`, and eligibility indicators `presence_only`, `count_eligible`, `area_eligible`, `length_eligible` and `edge_eligible`. Eligibility indicates which quantities can enter later questions under known exclusions. Unset defect types still require human review. Good-image controls have no defect type decision. See sections 3.1 and 5.3.

**Acceptance:** unit tests pass; on the `dev` subset every anomalous image has `count >= 1` or `tiny_only = True`. Print the tiny-only total and the distribution of each quantity per category. A human looks at 10 random overlays with the numbers drawn on them (`gt-sheet` command).

### 5.5 MVTec LOCO

Do not generate questions from LOCO logical anomalies in phases 1 to 4. Their masks mark the region where a rule is broken and follow per-defect-type conventions described in the dataset's `defects_config.json` **(verify)**; they do not give an object count. Phase 5 includes a manual review of each LOCO defect type to decide which, if any, support measure or count questions. LOCO structural anomalies can be treated like MVTec AD defects.

---

## 6. Phase 2: question generation

### 6.1 Schema (`questions/schema.py`)

One JSON object per line:

```json
{
  "qid": "mvtec_ad/metal_nut/scratch/004|decide_single|length_ratio|lo|t0p0",
  "image_id": "mvtec_ad/metal_nut/test/scratch/004.png",
  "dataset": "mvtec_ad", "category": "metal_nut", "defect_type": "scratch",
  "is_good": false,
  "tier": "decide_single",
  "quantity": "length_ratio",
  "clauses": [{"quantity": "length_ratio", "comparator": ">", "threshold": 0.05}],
  "logic": "any",
  "pair_id": "mvtec_ad/metal_nut/scratch/004|length_ratio",
  "pair_role": "lo",
  "question": "Specification: reject the part if any defect is longer than 5% of the part's longest dimension. ...",
  "answer": {"verdict": "FAIL", "value": 0.081},
  "gt": {"length_ratio": 0.081, "area_ratio": 0.0042, "count": 1, "edge_distance_ratio": 0.12},
  "margin": 0.62, "difficulty": "easy", "size_band": "medium",
  "normalizer": "object_feret",
  "template_id": "len_01", "paraphrase_id": 0,
  "generator_version": "0.1.0"
}
```

`tier` is one of `presence`, `measure`, `count`, `decide_single`, `decide_compound`. `pair_id` and `pair_role` are null for unpaired questions. The example values are illustrative, not real data.

### 6.2 Templates (`questions/templates.py`)

At least three templates per quantity for the pilot; examples:

| Quantity | Template |
| --- | --- |
| `length_ratio` (object) | "Reject the part if any defect is longer than {pct}% of the part's longest dimension." |
| `length_ratio` (texture) | "Reject the sample if any defect is longer than {pct}% of the image width." |
| `area_ratio` | "Reject the part if defects cover more than {pct}% of the part's visible surface." |
| `count` | "Reject the part if it has more than {k} separate defects." |
| `edge_distance_ratio` | "Reject the part if any defect lies closer to the part's edge than {pct}% of the part's longest dimension." |
| compound | "Reject the part if it has more than {k} separate defects, or if any defect is longer than {pct}% of the part's longest dimension." |

Every prompt also carries a fixed **definitions block** so that a model is never penalised for guessing the convention:

```
Definitions. "Length of a defect" is the largest straight-line distance between two points of that defect.
"The part's longest dimension" is the largest straight-line distance between two points of the part.
"Separate defects" are defect regions that do not touch each other.
Percentages are of the part, not of the image, unless the specification says "image".
```

Percent formatting: thresholds are shown as percentages with two significant figures (0.05 becomes "5%", 0.0042 becomes "0.42%").

### 6.3 Generation procedure (`questions/generate.py`)

For each anomalous image and each applicable quantity:

1. Read `v` from the ground-truth table. Skip if undefined.
2. For each difficulty tier, draw `m` uniformly from the tier's range (easy: 0.5 to 1.0), form `t_lo` and `t_hi`, round, recompute `m_real`, re-tier or drop (section 3.3).
3. Apply the label-noise filter (section 3.4).
4. Emit the pair as two `decide_single` questions sharing a `pair_id`.
5. Emit one `measure` question for the quantity and one `presence` question for the image (once per image).

For each good image: one `presence` question (answer: no), and decision questions whose thresholds are sampled from the thresholds already generated for defect images of the same category; the answer is always `PASS`.

Compound questions: combine two clauses on different quantities with `any`; generate the four truth combinations where the ground truth allows it.

Everything is seeded; the generator is a pure function of (ground-truth table, config, seed).

### 6.4 Candidate pool and pilot sample

- `generate --config questions/pilot.yaml` first writes the **candidate pool**: every question that can be generated from MVTec AD before the label-noise filter, with a `survives_filter` flag. Gate B is computed on this pool.
- The **pilot evaluation set** is then sampled from survivors, stratified by category and quantity: 100 counterfactual pairs (200 questions), 200 unpaired `decide_single` questions on defect images, 100 decision questions on good images. Among defect-image questions aim for 40% hard, 30% medium, 30% easy. Add the matching `presence` and `measure` questions for the same images.
- If the pool cannot fill a quota, fill what exists and report the shortfall. Do not relax the filter to fill it.

### 6.5 Tests

- Schema validation of every emitted line.
- For every decision question, re-derive the verdict from `gt` and `clauses` with `systems/rules.py`; it must equal `answer.verdict`.
- Pair invariants: exactly one `lo` and one `hi` per `pair_id`; verdicts differ.
- No `image_id` appears in two splits.
- Determinism: same seed gives byte-identical output.

**Acceptance:** tests pass; the pilot file exists for the `dev` subset; a human reads 30 random questions next to their overlays (`question-sheet` command) and finds no wrong answer.

---

## 7. Phase 3: baseline systems and evaluation

### 7.1 System interface (`systems/base.py`)

```python
class System(Protocol):
    name: str
    def answer(self, q: Question, image: PIL.Image | None, ctx: Context) -> Prediction: ...

@dataclass
class Prediction:
    qid: str
    verdict: Literal["PASS", "FAIL", "REVIEW"] | None
    value: float | None            # measured value, for measure / decide tiers
    present: bool | None           # for the presence tier
    raw_text: str | None           # full model output
    parse_ok: bool
    confidence: float | None       # token probability of the verdict, if available
    interval: tuple[float, float] | None
    latency_s: float
    extra: dict
```

`Context` gives access to normal reference images for the category (for tool pipelines) and to the ground truth **only for systems whose config sets `uses_ground_truth: true`** (oracles). The runner enforces this.

### 7.2 Systems for the pilot

| Config | What it does | Uses GT |
| --- | --- | --- |
| `zeroshot_qwen25vl_3b`, `zeroshot_qwen25vl_7b` | Image plus prompt to the MLLM; parse JSON answer | no |
| `noimage` | Same prompt, image replaced by a note "No image is available"; measures language prior | no |
| `oracle_rule` | GT mask, hard geometry, rule comparator. Must score 100% on decision tiers; anything else is a bug | yes |
| `oracle_text` | GT measurements written into the prompt as text; MLLM gives the verdict. Tests numeric comparison (H2) | yes |
| `oracle_overlay` | GT mask drawn as a contour on the image; MLLM answers. Tests whether localisation is the bottleneck (H2) | yes |
| `tool_patchknn_rule` | Predicted mask from patch-kNN, hard geometry, rule comparator | no |
| `tool_patchknn_mllm` | Same measurements written as text; MLLM gives the verdict | no |

### 7.3 MLLM prompts and parsing

System message: "You are a quality-control inspector. Answer with JSON only."

User message for decision tiers (variant `direct`):

```
{definitions block}
Specification: {spec text}
Look at the image and decide whether the part passes this specification.
Answer with JSON only: {"measured_value": <number, same unit as the specification>, "verdict": "PASS" or "FAIL"}
```

Variant `cot` inserts "First describe the defect and estimate the relevant quantity step by step, then give the JSON on the last line." Both variants are run for every MLLM; results are reported for both, and gates use the better one per model (stated in the report).

Parsing (`eval/parse.py`): take the last JSON object in the output; accept `pass`/`fail` in any case; accept percentages with or without `%` and convert to ratios; anything else is `parse_ok = False`. Unit tests cover at least 20 malformed outputs.

Decoding: greedy, `max_new_tokens = 64` (`direct`) or `384` (`cot`). Confidence: softmax probability of the verdict token over {PASS, FAIL} at its position, when the framework exposes scores.

Minimal loading sketch **(verify class names and arguments against the Qwen2.5-VL model card)**:

```python
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)            # dev profile only
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct", quantization_config=bnb, device_map="auto")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct",
                                          min_pixels=256*28*28, max_pixels=cfg.max_pixels)
```

### 7.4 Tool pipeline: patch-kNN masks (`systems/tool_patchknn.py`)

A minimal reimplementation of the AnomalyDINO idea (few-shot patch nearest-neighbour on DINOv2 features), about 150 lines, so that the repository has no dependency on external research code. Call it "AnomalyDINO-style patch-kNN" in all outputs; do not call it AnomalyDINO unless the official code is used.

1. Backbone: DINOv2 ViT-S/14 (`torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")` **(verify)**), frozen, fp16 on GPU. Lab profile may use ViT-B or ViT-L.
2. Resize so the shorter side is 448 (dev) or 672 (lab), padded to a multiple of 14.
3. Memory bank: L2-normalised patch tokens of `k_ref` normal reference images of the category, seeded choice from `train/good` (`k_ref = 4` by default; also 1 and 16).
4. Score per query patch: one minus the maximum cosine similarity to the bank. Reshape to the patch grid, bilinear upsample to the image size, Gaussian blur with sigma 4 px.
5. Optional foreground gating: multiply by the object mask.
6. Binarise with threshold `tau`, chosen by a named strategy:
   - `normal_max` (primary): `tau` = the maximum pixel score over `n_cal = 8` further normal images of the category (not in the bank). Uses normal data only.
   - `normal_quantile`: the 99.9th percentile of the same pixel scores.
   - `oracle_f1`: the threshold that maximises pixel F1 against ground truth on the test set. **An upper bound that uses test labels; never the primary number**, reported only to show how much of the tool pipeline's error is thresholding.
7. Hard geometry on the binary mask; then the rule comparator or the MLLM-with-numbers variant.

Sanity check before trusting it: pixel-level AUROC on full MVTec AD on the lab PC, compared with the figures in the AnomalyDINO paper for the same number of shots. Record the gap in the report; a large gap means the reimplementation is weaker than the published tool and Gate C would be biased toward "go".

### 7.5 Runner and outputs

```
python -m caliper.cli run --system <cfg> --questions <file.jsonl> --machine <profile> [--limit N] [--resume]
python -m caliper.cli eval --run runs/<id>
python -m caliper.cli smoke --machine dev      # 20 questions through every pilot system, then eval
```

Each run writes `runs/<utc-timestamp>_<system>_<questions>_<profile>/`:

- `config.yaml` (fully resolved), `env.json` (GPU, VRAM, package versions, git commit, dirty flag), `questions.sha256`
- `predictions.jsonl` (one `Prediction` per line, appended and flushed per question, so `--resume` works)
- `metrics.json`, `metrics_by_category.csv`, `metrics_by_band.csv`, `log.txt`, `peak_vram_mb`

**Acceptance for phase 3:** `smoke` passes on the development machine; `oracle_rule` scores 100% on the smoke questions; peak VRAM for each system is recorded.

---

## 8. Phase 4: pilot run and gate report (lab PC)

### 8.1 Procedure

1. Clone, install, `env-report --machine lab`, fill `configs/machine/lab.yaml` from its output.
2. `check-data` for full MVTec AD.
3. `build-gt`, then `objectmask-sheet` and the human check of object masks (section 5.3).
4. `generate --config questions/pilot.yaml` (candidate pool, then the pilot evaluation set).
5. Run, in this order: `oracle_rule` (must be 100%), `zeroshot_qwen25vl_7b` with both prompt variants, `noimage`, `oracle_text`, `oracle_overlay`, `tool_patchknn_rule` with `normal_max` and with `oracle_f1`, `tool_patchknn_mllm`.
6. `python -m caliper.cli gates --runs runs/ --out reports/pilot_gates.md`.

Full precision, no resolution cap beyond the model's own default, unless memory forces one; any cap is stated at the top of the report.

### 8.2 Gates (`eval/gates.py`)

Computed exactly as below. The thresholds are constants in one file and may not be changed without a human editing `proposal.md` first.

| Gate | Computation | Go | No-go |
| --- | --- | --- | --- |
| A | `bal_acc(zero-shot)` on all pilot decision questions; `cf_consistency(zero-shot)` on the 100 pairs. Oracle is `oracle_rule` | `bal_acc < oracle - 10 points` **and** `cf_consistency < 80%` | Otherwise |
| B | On the candidate pool: `survival = survivors / candidates`; `n_hard` = surviving hard-tier questions | `survival >= 60%` **and** `n_hard >= 100` | Otherwise |
| C | `tool_patchknn_rule` with `normal_max` | `bal_acc(hard tier) < oracle - 5 points` **or** `cf_consistency < 90%` | Otherwise |

Because `oracle_rule` is 100% by construction, Gate A's first condition is `bal_acc < 90%`.

### 8.3 What the gate report must contain

- The three gate results with 95% bootstrap intervals, and whether each interval crosses its threshold. A gate whose interval crosses the threshold is reported as **undecided**, not as go or no-go.
- H1 preview: presence accuracy against counterfactual consistency for the zero-shot model.
- H2 preview: `oracle_text` and `oracle_overlay` against zero-shot.
- No-image accuracy (how much is language prior).
- Tool pipeline with `oracle_f1` thresholding next to `normal_max` (how much of its error is thresholding).
- Patch-kNN pixel AUROC against the published AnomalyDINO figure.
- Label-noise survival by defect-size band and by category.
- Parse-failure rates.
- Ten failure examples per system with overlays.
- Every deviation from this plan.

**Then stop.** A person decides what happens next.

---

## 9. Phases 5 to 9

These phases are specified at lower resolution on purpose: their details depend on the pilot. Refine this section after phase 4.

### 9.1 Phase 5: SpecInspect full build

- Add VisA, MVTec AD 2, LOCO structural anomalies; Real-IAD if its terms allow; LOCO logical anomalies only after the per-type review.
- Paraphrases: an open-weight LLM rewrites each template into at least 10 variants; a script checks that every number and comparator survives the rewrite; a person checks at least 500.
- Human-written tier: at least 300 specifications written from scratch by a person looking at the image and the measured values; reported separately.
- Splits: `mvtec_ad` and `visa` as the two cross-dataset training and test sets; MVTec AD 2, LOCO, Real-IAD and the human-written tier are test-only.
- Hand check: a person verifies 300 random questions against overlays. **Gate: at least 95% agreement** (proposed). Below that, fix the generator and repeat.
- Data card: sources, licences, counts per tier, known biases (small defects under-represented because of the filter; relative units).

### 9.2 Phase 6: E1 and E2

- E1: every zero-shot system on every tier, lab profile, both prompt variants.
- E2: `oracle_overlay` and `oracle_text` for every MLLM.
- Output: the H1 and H2 verdicts. **H2 decides the default verdict head for Caliper:** if true measurements as text leave accuracy below 80%, the default becomes the hard comparator and the learned verdict becomes the ablation.

### 9.3 Phase 7: the Caliper model

Design in `proposal.md` section 6. Implementation notes, all proposed:

**Backbone abstraction.** `model/backbone.py` defines `LanguageBackbone` with `embed(input_ids)`, `forward(inputs_embeds, attention_mask, ...) -> hidden states, logits`, `hidden_size`, and a tokenizer with added special tokens. Two implementations: the real MLLM (lab), and `DummyBackbone`, a 2-layer randomly initialised transformer with a 256-token vocabulary (CPU). All unit tests and the `dev` smoke test of the model run on `DummyBackbone`. The 8 GB card never trains the real model.

**Special tokens.** `<DEF>`, `<OBJ>`, `<MEAS>`, and `<INST_1>` to `<INST_K>` with `K = 8`.

**Pass 1.** Input: image tokens, optional reference-image tokens, the specification, and the instruction to emit the clause JSON followed by `<OBJ> <DEF> <INST_1> ... <INST_K>`. Outputs used: the generated clause JSON, and the last-layer hidden states at the locate-token positions.

**Mask decoder.** Version 1 follows LISA: a frozen segment-anything image encoder gives dense features; the hidden state of each locate token passes through a 2-layer MLP into the prompt-embedding space of a trainable SAM-style mask decoder; one mask per locate token. Each instance token also feeds a linear existence head (`s_k`). Which SAM variant to use is an open decision (section 12).

**Instance supervision.** Hungarian matching between the K predicted instance masks and the ground-truth components (cost: Dice plus existence BCE). Unmatched predictions are trained toward `s_k = 0`. Fallback if this is unstable: drop instance tokens and predict a density map whose integral is the count.

**Soft measurement layer (`geometry/soft.py`).** Implements the operators in the proposal with `torch.logsumexp` over `log(M_p + eps) + <p, u>/tau`, on masks at 256 x 256, 16 directions, `tau = 1.0` px as a starting value. Soft extent is biased upward by up to `tau * log(N)`. Required tests: against `geometry/hard.py` on the synthetic shapes of section 5.2, relative error under 5% for shapes whose Feret diameter is at least 16 px at 256 x 256; gradient check with `torch.autograd.gradcheck` in float64. Edge distance: the distance transform is computed on the thresholded object mask with gradients stopped; the soft minimum over defect pixels carries the gradient to the defect mask only.

**Inference-time measurement.** Hard geometry on masks thresholded at 0.5, i.e. the same code as the ground truth. The soft layer is a training device.

**Intervals.** Raw interval per quantity: minimum and maximum of the hard measurement over mask thresholds {0.3, 0.5, 0.7}. Calibration in the style of conformalised quantile regression, in log space: on a held-out calibration split compute `s_i = max(log lo_i - log y_i, log y_i - log hi_i)`; `q` = the `ceil((n+1)(1-alpha))/n` empirical quantile with `alpha = 0.1`; final interval `[lo * exp(-q), hi * exp(q)]`. Count intervals are handled on the integer scale. Coverage on the test split is reported; the guarantee holds only when calibration and test are exchangeable, which is false under shift and is exactly what E6 and E7 examine.

**Measurement tokens (`model/meas_tokens.py`).** Input per quantity: `(log(value + 1e-4), log(lo + 1e-4), log(hi + 1e-4), quantity id)`. Fourier features with 16 frequencies per scalar, concatenated with a learned quantity embedding, then a 2-layer MLP to `hidden_size`. The result replaces the embedding at each `<MEAS>` position.

**Pass 2.** A fresh sequence with **no image tokens**: instruction, the clause JSON from pass 1, then one line per quantity of the form `length_ratio: <MEAS>`. The model generates `{"verdict": ..., "measured": ..., "reason": ...}`. Building pass 2 as a separate sequence is what enforces the bottleneck; no custom attention mask is needed. A unit test asserts that the pass-2 input contains no image tokens and that changing the image while holding the measurements fixed leaves the pass-2 logits unchanged.

**Review rule.** If any clause's threshold lies inside the calibrated interval of its quantity, the final verdict is `REVIEW`, whatever the language model said.

**Hard-comparator variant.** Verdict = `rules.evaluate(clauses, measurements)`; pass 2 is used only for the explanation.

**Losses.** `L = L_mask + L_meas + L_clause + L_verdict + L_cf`, all weights 1.0 to start. `L_mask`: BCE plus Dice on defect, object and matched instance masks. `L_meas`: mean absolute error between `log(soft + 1e-4)` and `log(gt + 1e-4)`. `L_clause`: token cross-entropy on the clause JSON. `L_verdict`: token cross-entropy on pass-2 output. `L_cf`: both members of a counterfactual pair are always in the same batch; add a hinge on the margin between the `FAIL` and `PASS` logits so that the pair is ordered correctly.

**Stages.** Stage 1: decoder, MLPs and locate-token embeddings on `L_mask` only. Stage 2: add LoRA (rank 16, alpha 32 on attention projections, as a starting point) and all losses. Pass 2 during training uses measurements from the model's own masks with probability 0.5 and ground-truth measurements otherwise (to be ablated).

**Synthetic defects (`synth/`).** Parametric and exactly measurable: scratches (polylines with set length and width), blobs (ellipses and thresholded smooth noise with set area), `n` separated instances with set count, placed at a set distance from the object edge. Appearance: pixels copied from another region of the same image with colour jitter (CutPaste style), or a texture from another image blended in (DRAEM style). Each sample comes with its exact mask and measurements. Synthetic data is used for training only, never for evaluation.

**Training data under the cross-dataset protocol.** To test on VisA: train on SpecInspect questions from MVTec AD anomalous test images (the standard auxiliary-data convention in zero-shot anomaly detection) plus synthetic defects on MVTec AD normal images. And the reverse.

**Baselines trained in this phase.** `ft_e2e`: the same backbone, LoRA configuration, data and schedule, trained to output measurement and verdict as text directly from the image, with no mask path. This is the control that decides whether the architecture, and not just fine-tuning, helps.

**Acceptance for the code (dev):** all model unit tests pass on `DummyBackbone`; one training step runs on CPU and decreases the loss on a 4-sample batch over 50 steps (overfit test).
**Acceptance for the model (lab):** stage-1 masks reach a pixel F1 on held-out MVTec AD images that is recorded and compared with the patch-kNN tool; three seeds trained.

### 9.4 Phase 8: E3 and E4

- E3: all systems, both transfer directions, three seeds for trained systems.
- E4 ablations, one change each: pass 2 sees the image; measurements as digit text and not `<MEAS>` tokens; no `L_cf`; no synthetic defects; no reference image; hard comparator; no conformal step (raw intervals); always-ground-truth and always-predicted measurements in pass-2 training.
- Output: the H3 verdict. **Stop for a human decision.** If H3 is rejected, model work stops and the paper is written as benchmark plus baselines.

### 9.5 Phase 9: E5 to E8

- E5: test-only sets (MVTec AD 2, LOCO, Real-IAD, human-written tier).
- E6: ShiftBench. Questions are regenerated from the unshifted MVTec AD masks and attached to the shifted images by the mapping documented in the ShiftBench repository **(verify the mapping and file layout there; not checked when this plan was written)**. For each model: presence accuracy and decision balanced accuracy per shift and severity; the H4a statistic is the difference between the two drops at severities 3 to 5.
- E7: risk-coverage curves from three confidence signals (interval-based review, verdict-token probability, self-reported confidence asked in the prompt); report selective risk at 10%, 20% and 30% review rates and the area under the risk-coverage curve.
- E8: latency per image (median over 200 images after 20 warm-up images), peak VRAM, number of language-model forward passes, for Caliper, `tool_patchknn_mllm`, and an agent baseline.

---

## 10. Statistics and reporting

### 10.1 Uncertainty

- **Bootstrap:** resample *images* with replacement (all questions of an image move together), 10,000 resamples, percentile 95% intervals. For differences between two systems use the paired bootstrap on the same resamples.
- **McNemar's exact test** on paired verdicts for system-against-system claims.
- **Seeds:** three for every trained system; report mean and range; bootstrap within each seed.
- A hypothesis is called supported or rejected only when the interval lies wholly on one side of its threshold; otherwise it is undecided.

### 10.2 Pre-registration

Before phase 8 starts, commit `reports/preregistration.md` containing the hypothesis thresholds (copied from the proposal), the primary metric for each hypothesis, the prompt-variant rule, and the list of systems. Changes after that commit are listed in the paper as deviations.

### 10.3 Breakdowns reported for every experiment

- By category and by dataset.
- By difficulty tier.
- By defect-size band, from the largest component's Feret diameter over `ref_length`: `small` under 0.03, `medium` 0.03 to under 0.10, `large` 0.10 and above (proposed cut-points; revisit after seeing the distribution).
- By quantity.
- By texture against object categories.

### 10.4 What must never happen

- Selecting a prompt variant, threshold strategy or checkpoint on the test split and reporting it as the primary number.
- Reporting a `dev`-profile number.
- Reporting `oracle_f1` thresholding as the tool pipeline's result.
- Filling a missing result with an estimate.

---

## 11. Run matrix

`dev` runs are smoke tests only. "pilot-Q" = pilot evaluation set; "SI" = SpecInspect v1.

| System | Smoke (dev, 20 q) | Pilot (lab, pilot-Q) | E1/E2 (lab, SI) | E3 (lab, SI x 2 directions) | E6 (lab, ShiftBench) |
| --- | --- | --- | --- | --- | --- |
| `oracle_rule` | yes | yes | yes | yes | yes |
| `zeroshot_qwen25vl_3b` | yes | optional | yes | yes | optional |
| `zeroshot_qwen25vl_7b` | spot check if it fits | yes | yes | yes | yes |
| Other zero-shot MLLMs (Qwen3-VL-8B, InternVL) | no | no | yes | yes | yes |
| Inspection MLLMs, if weights exist | no | no | yes | yes | optional |
| `noimage` | yes | yes | yes | no | no |
| `oracle_text`, `oracle_overlay` | yes | yes | yes | no | no |
| `tool_patchknn_rule`, `tool_patchknn_mllm` | yes | yes | yes | yes | yes |
| `ft_e2e` (3 seeds) | dummy backbone only | no | no | yes | yes |
| Caliper (3 seeds) and ablations | dummy backbone only | no | no | yes | full model only |

---

## 12. Open decisions and known unknowns

Decisions a person must make; an agent should ask, not choose.

| # | Decision | Default until decided |
| --- | --- | --- |
| D1 | Lab PC specification (GPU, VRAM, OS, storage, internet) | Unknown; `env-report` fills it in |
| D2 | Primary backbone: Qwen2.5-VL-7B, Qwen3-VL-8B or the lab's choice | Qwen2.5-VL-7B |
| D3 | Dense-feature source and decoder for masks: SAM ViT-B, ViT-H, SAM 2, or the MLLM's own vision features | SAM-style decoder as in LISA; variant open |
| D4 | Object-mask backend per category | `classical`, after the human check |
| D5 | Whether Real-IAD and VisA terms allow redistributing derived questions | Do not redistribute until checked |
| D6 | Use of official AnomalyDINO or MetaUAS code as a second tool baseline | Minimal reimplementation only |
| D7 | Overlap with Qwen-AD and RADAR | Ask Dr. Kashiani before phase 4 |

Known unknowns that could change the plan:

- Whether MVTec AD masks are fine enough for a hard tier at all (Gate B).
- Whether `classical` object masks are good enough for object categories with dark or cluttered backgrounds.
- How ShiftBench files map to MVTec AD masks.
- Whether a 7B MLLM with a SAM-style decoder trains within the lab PC's memory.
- Whether soft-extent bias makes `L_meas` push masks to shrink; watch mask F1 during stage 2.
