# AGENTS.md

Instructions for coding agents working in this repository. Read this file fully before changing anything.

## 1. What this repository is

Research code for **Caliper** (an MLLM that measures an industrial defect before judging it against a written specification) and **SpecInspect** (the benchmark that tests this).

- `proposal.md`: the science. Research questions, hypotheses, model design, gates.
- `experimental_plan.md`: how to build and run it, phase by phase, with schemas, commands and acceptance criteria.
- `AGENTS.md`: how to work here.

See the README for implementation status and `experimental_plan.md` for acceptance criteria.

Precedence when documents disagree: `AGENTS.md` for working rules; `proposal.md` for scientific content; `experimental_plan.md` for everything else. If you find a contradiction, stop and report it; do not pick a side silently.

## 2. Two machines

| Profile | Machine | Purpose |
| --- | --- | --- |
| `dev` | RTX 2060 Super, 8 GB VRAM | Writing code, unit tests, smoke tests |
| `lab` | Lab PC (specification unknown until `env-report` is run there) | Pilot, all experiments, training |

Find out which machine you are on before running anything on a GPU: `python -m caliper.cli env-report`, or `nvidia-smi` if the CLI does not exist yet. If total VRAM is about 8 GB you are on `dev`.

On `dev` you may:

- run `pytest`, linters, CPU-only commands (`build-gt`, `generate`, `eval`, sheet commands);
- run `smoke`, which uses at most 20 questions, the `dev` data subset, a 3B MLLM in 4-bit, and a small DINOv2;
- train and test model code on `DummyBackbone` only.

On `dev` you must not:

- launch any run with `--machine lab`, full datasets, or real-backbone training;
- treat any number you produce as a result. `dev` output proves that code runs, nothing else.

On `lab` the first action is `env-report --machine lab`, then fill `configs/machine/lab.yaml` from what it prints.

## 3. Hard rules

1. **Never fabricate.** No invented results, numbers, citations, dataset facts, repository URLs or API behaviour. If something was not run, say it was not run. If a fact in the plan is marked **(verify)**, check the primary source (model card, dataset README, repository) before relying on it, and correct the plan in the same commit if it was wrong.
2. **No `dev` numbers in any report, table or gate.** Report scripts must refuse runs whose `env.json` says `profile: dev`.
3. **Do not change scientific constants.** Gate thresholds, hypothesis thresholds, the 2-pixel label-noise radius, difficulty-tier boundaries and metric definitions live in `src/caliper/constants.py`, each with a comment pointing to the section of `proposal.md` or `experimental_plan.md` that defines it. Changing one requires a human to edit the document first.
4. **Ground truth is off limits to non-oracle systems.** Only systems whose config sets `uses_ground_truth: true` may read masks or the ground-truth table at prediction time. The runner enforces it; do not work around it.
5. **No tuning on test data.** No prompt, threshold or checkpoint may be selected on the split it is reported on. `oracle_f1` thresholding exists only as a labelled upper bound.
6. **Stop points are real.** After phase 4 (pilot) and phase 8 (H3), write the report and stop. Do not begin the next phase.
7. **Never commit** datasets, images derived from datasets, model weights, `runs/`, `data/`, caches, credentials or tokens. Add them to `.gitignore` in phase 0.
8. **Licences.** MVTec AD, MVTec LOCO, MVTec AD 2 and ShiftBench are CC BY-NC-SA 4.0. VisA and Real-IAD terms are unchecked. Do not write code that uploads or republishes dataset content or derived question files anywhere.
9. **Large downloads need a human.** Do not download a dataset or a model over about 1 GB without being asked to in the current task. Print the command and stop.
10. **Destructive actions need a human.** No `rm -rf` on `runs/`, `data/` or `$CALIPER_DATA`; no force-push; no history rewriting.
11. **Record deviations.** If you cannot follow the plan (a library lacks a feature, a dataset tree differs, memory is short), do the closest safe thing, and write what you changed and why in `reports/deviations.md` and in your final message.

## 4. How to work

- **One phase at a time, in order.** Each phase in `experimental_plan.md` has acceptance criteria. Do not start a phase until the previous one meets them.
- **Tests first for geometry.** `geometry/hard.py` defines the ground truth for the whole project. Write the synthetic-shape tests in section 5.2 of the plan before the implementation.
- **Small commits**, one logical change each, with messages that say what and why. Work on a branch and open a pull request; do not commit to `main` directly unless told to.
- **Before you say a task is done:** `ruff check .`, `pytest -q`, and, if you touched a system or the runner, `python -m caliper.cli smoke --machine dev`. Paste the summary lines in your final message. If something fails, say so.
- **When blocked, ask.** Section 12 of the plan lists decisions that belong to a person. Do not choose for them.

## 5. Code conventions

- Python 3.10+, `src/` layout, package name `caliper`, single CLI entry point `python -m caliper.cli <command>`.
- Type hints on every public function; dataclasses for records; no global mutable state.
- Formatting and linting with `ruff`; tests with `pytest`. Tests must not need a GPU, a dataset or network access. Mark anything that does with `@pytest.mark.gpu` or `@pytest.mark.data` and exclude those marks by default.
- **Configuration is YAML**, loaded into dataclasses by `config.py`. A run's effective config is the merge of `configs/machine/<profile>.yaml`, a data config, and a system or question config. No hydra. No behaviour switched by environment variables other than `CALIPER_DATA` and standard Hugging Face cache variables.
- **One code path for both machines.** Differences between `dev` and `lab` are config values only. No `if profile == "dev"` in library code.
- **Determinism.** Every stochastic step takes an explicit seed from config. Question generation must be byte-identical for the same inputs and seed. Set `torch`, `numpy` and `random` seeds in the runner.
- **Paths** via `pathlib`; the code must run on both Windows and Linux. No shell-specific commands inside Python; no Makefile-only workflows.
- **Geometry** in `geometry/hard.py` uses NumPy and OpenCV on CPU, except for `skimage.morphology.skeletonize` for provisional skeleton length. No torch. `geometry/soft.py` is torch only. They are tested against each other.
- **Third-party research code** is not copied in. Reimplement the small part needed (as with the patch-kNN tool) or ask before adding a submodule. Name reimplementations honestly ("AnomalyDINO-style"), never as the original.
- Keep dependencies few. Adding a package needs a one-line justification in the commit message.

## 6. Data conventions

- Dataset root: `$CALIPER_DATA` (default `./data`). Expected trees are in section 4.3 of the plan. An adapter that finds a different tree raises an error naming the missing path; it does not guess.
- Derived artefacts (object masks, feature caches) go under `$CALIPER_DATA/_derived/` and are safe to delete.
- `image_id` is the POSIX-style path relative to `$CALIPER_DATA`, for example `mvtec_ad/metal_nut/test/scratch/004.png`. It is the join key everywhere.
- Create `configs/machine/dev_subset.json` once from real MVTec AD only. Never regenerate it. Tests use temporary manifests. The 20-image object-mask review runs on full lab data.
- Write ground truth to `$CALIPER_DATA/_derived/gt/<dataset>.parquet` using the component, `tiny_only` and sensitivity rules in plan sections 3.1 and 5.4. Question files and ground-truth tables are generated artefacts. They live in `runs/` or `$CALIPER_DATA/_derived/`, not in git, until a human decides how the benchmark is released.

## 7. Run outputs

Every `run` creates `runs/<UTC timestamp>_<system>_<questions>_<profile>/` containing:

| File | Content |
| --- | --- |
| `config.yaml` | Fully resolved configuration |
| `env.json` | Profile, GPU name, total VRAM, torch/CUDA/transformers versions, git commit, dirty flag, OS |
| `questions.sha256` | Hash of the question file used |
| `predictions.jsonl` | One prediction per line, flushed after each question (enables `--resume`) |
| `metrics.json`, `metrics_by_*.csv` | Written by `eval` |
| `log.txt` | Full log, including peak VRAM |

A run with a dirty git tree is allowed on `dev` and refused on `lab` unless `--allow-dirty` is passed, in which case `env.json` records it.

## 8. Working within 8 GB

- MLLMs: 4-bit NF4 weights, compute dtype `float16`, batch size 1, `max_pixels` capped (start at `448 * 448`), `max_new_tokens` as in the plan.
- No bfloat16 on this card. Do not set `torch_dtype=torch.bfloat16` in any `dev` config.
- Call `torch.cuda.reset_peak_memory_stats()` before and log `torch.cuda.max_memory_allocated()` after each model's first batch. If peak exceeds about 7 GB, lower `max_pixels`; do not switch to CPU offload silently.
- Load one model at a time; delete it and call `torch.cuda.empty_cache()` before loading the next. The smoke command runs systems sequentially for this reason.
- If 4-bit loading fails on this machine (for example bitsandbytes on Windows), record the error in `reports/deviations.md`, and fall back to: WSL2, or the 3B model in fp16 with a lower `max_pixels`. Do not spend more than a short, bounded effort on it; the `dev` machine only needs one MLLM path that runs.
- Model training on `dev` uses `DummyBackbone` on CPU. Never attempt LoRA training of a real MLLM on this card.

## 9. Command reference (to be implemented in the phases noted)

| Command | Phase | Machine | Purpose |
| --- | --- | --- | --- |
| `env-report [--machine P]` | 0 | both | Record hardware and software |
| `check-data --data D` | 0 | both | Validate a dataset tree and count files |
| `build-gt --data D` | 1 | both (CPU) | Ground-truth table from masks |
| `objectmask-sheet`, `gt-sheet`, `question-sheet` | 1, 2 | both (CPU) | Contact sheets for human checks |
| `generate --config C` | 2 | both (CPU) | Candidate pool and question set |
| `run --system S --questions Q --machine P [--limit N] [--resume]` | 3 | both | Produce predictions |
| `eval --run R` | 3 | both (CPU) | Metrics for one run |
| `smoke --machine dev` | 3 | dev | 20 questions through every pilot system |
| `gates --runs DIR --out F` | 4 | lab | Pilot gate report |
| `train --config C` | 7 | lab (dummy backbone on dev) | Caliper and `ft_e2e` training |

## 10. Definition of done, per phase

A phase is done when its acceptance criteria in `experimental_plan.md` are met **and**:

- [ ] `ruff check .` and `pytest -q` pass.
- [ ] New behaviour has tests; geometry and parsing have edge-case tests.
- [ ] Every new command is listed in the README with one example.
- [ ] Anything marked **(verify)** that the phase relied on has been checked, and the plan updated.
- [ ] `reports/deviations.md` is current.
- [ ] The final message states what was run, on which profile, what passed, what failed, and what was not done.

## 11. Stop and ask a human when

- a decision in section 12 of the plan is needed;
- a gate or hypothesis result is in, or looks surprising (for example `oracle_rule` below 100%, zero-shot above 95%, label-noise survival under 30%);
- a dataset tree, licence or model card contradicts the plan;
- a task would need a large download, a paid API, or more than the `dev` machine can do;
- two documents contradict each other;
- you are about to change anything in `constants.py`, `proposal.md`, or the gate logic.

## 12. Known pitfalls

- **The oracle is 100% by construction.** `oracle_rule` uses the same geometry and comparator that generate the answers. Any score under 100% on decision tiers is a bug in generation, filtering or rules.
- **Object masks are not ground truth.** They are derived and noisy. Do not present them as annotations.
- **MVTec LOCO logical anomalies do not give counts.** Do not generate count questions from them without the manual review in phase 5.
- **VisA masks can be multi-valued.** Binarise with `> 0`.
- **Soft extent is biased upward** by up to `tau * log(N)`. It is a training signal only; inference uses hard geometry.
- **Bootstrap over images, not questions.** Questions from one image are correlated.
- **Unparsed model output is wrong, not missing.** Score it as an error and count it.
- **Pairs travel together.** Both members of a counterfactual pair go in the same split and, during training, the same batch.
- **Resolution caps change the task.** A capped MLLM may miss thin defects; that is why `dev` numbers are never results.
- **Reimplemented tools may be weaker than the originals.** Check the patch-kNN tool against published anomaly-localisation numbers before Gate C is read.
