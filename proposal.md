# Caliper: measure-then-judge inspection with multimodal LLMs

**Research proposal for a first ICCV 2027 paper at VISTA Lab (Utah State University)**

| | |
| --- | --- |
| Status | Draft v0.2, 2026-12-16. **Nothing in this document has been run.** |
| Author | Syed Naveed Mahmood |
| Intended advisor | Dr. Hossein Kashiani, VISTA Lab |
| Companion files | [`experimental_plan.md`](experimental_plan.md) (how to execute), [`AGENTS.md`](AGENTS.md) (rules for coding agents) |

How to read the claims in this file:

- **Verified** = taken from a paper, repository or web page, cited inline.
- **Inference** = a reading of verified facts; marked as such.
- **Proposed** = a design or threshold invented for this proposal; untested.

"Caliper" and "SpecInspect" are working names. Neither has had a name-collision check.

---

## 1. Summary

The proposal is a new inspection model, **Caliper**, that measures a defect before it judges it, and a benchmark, **SpecInspect**, that tests exactly that ability.

**The problem.** A factory inspector does not ask "is there an anomaly?". The question is "does this defect violate the specification?", for example "reject if the scratch is longer than 5% of the part width" or "reject if more than two pins are bent". Multimodal LLM (MLLM) inspection benchmarks score detection and multiple-choice description. A literature search in December 2026 found none that scores numeric size, count, or a pass/fail call against a stated tolerance.

**The single claim.** An MLLM that routes its verdict through an explicit in-model measurement step makes specification decisions that are more accurate, and more consistent when the threshold changes, than end-to-end MLLMs and than external tool-calling agents.

**Three deliverables.**

1. *SpecInspect*: measurement, counting and specification-decision questions with numeric ground truth derived from the pixel masks of existing anomaly datasets.
2. *Caliper*: an MLLM with a mask decoder, a geometric measurement layer, and measurement tokens that are fed back into the language model before it gives a verdict of pass, review or fail.
3. *Evidence under shift*: the same questions on ShiftBench images, where defects and masks are unchanged, so the ground truth carries over.

**How much of this is established.**

| Statement | Status |
| --- | --- |
| No MLLM benchmark tests metric or specification-conditioned inspection | Search result as of December 2026; not proof of absence |
| Current MLLMs fail at this task | Hypothesis; the pilot tests it |
| The Caliper architecture | Proposed in this document; untested |
| Caliper beats a simple segment-then-measure tool pipeline | Hypothesis, and the hardest one to pass |

**The decision gate that matters most.** A plain pipeline of segmenter plus geometry code plus an MLLM may close most of the gap alone. If Caliper cannot beat that pipeline on accuracy, consistency or latency, the honest paper is a benchmark with a strong baseline. That is a weaker paper for ICCV than a new model with consistent gains.

---

## 2. Background and motivation

MLLM inspection has moved from detecting a defect to describing it, but not yet to deciding against a tolerance.

**An illustrative case (not real data).** A metal nut has one scratch spanning 8% of the part width. Specification A says "reject if any scratch exceeds 5% of the part width", so the part fails. Specification B says "reject if any scratch exceeds 12%", so the same part passes. A model that answers "fail" to both has found the scratch but has not measured it.

**What the field measures today (verified).**

- [MMAD](https://arxiv.org/abs/2410.09453) (ICLR 2025) has 39,672 multiple-choice questions over 8,366 industrial images. Size and severity appear only as qualitative options.
- [MMR-AD](https://arxiv.org/abs/2604.10971) (CVPR 2026) adds chain-of-thought annotations and boxes.
- [AD-Copilot](https://arxiv.org/abs/2603.13779) reports 82.29% on MMAD 1-shot against 86.65% for human experts, but only 25.30 mIoU on box localisation.
- A 2026 survey ([Jiang et al.](https://doi.org/10.20944/preprints202606.0719.v2)) observes that "linguistically plausible but visually ungrounded responses pass MMAD subtask scoring".
- A second survey ([Pagidi & Gardas, 2026](https://doi.org/10.1007/s10462-026-11622-6)) names measurement and tolerance checking as a gap.

*Inference from these facts:* description accuracy is near the human level while spatial precision is weak. Measurement depends on spatial precision, so it is the place where current models are most likely to fail and where a benchmark would discriminate.

**Why this suits VISTA Lab.**

- The [lab site](https://vistalab-group.github.io/) lists "physical-space reasoning" and "evidence-grounded and uncertainty-aware reasoning" among its directions. No lab paper covers either yet.
- Dr. Kashiani's unpublished MLLM work points the same way. Qwen-AD uses a task-aware mixture of LoRA experts for multi-task anomaly detection ([job-talk slides](https://kashiani.github.io/Doc/Job_Talk_site.pdf)). RADAR is a training-free method for MLLM anomaly understanding under shift ([dissertation](https://open.clemson.edu/all_dissertations/4237/)).
- [ShiftBench](https://arxiv.org/abs/2612.00491) keeps defects and masks unchanged across 16 shifts and five severities. Mask-derived measurements therefore stay valid on its 25,158 images at no labelling cost.

**Why a model and not only a benchmark.** His record is mostly method papers with consistent gains (FreqDebias, DiSa, Hyper-ICL), plus one benchmark (ShiftBench). A benchmark alone would be the lab's second in a row. A benchmark that motivates a new architecture matches the established pattern better. This is a reading of his record, not a stated preference; it is on the list of questions to ask him (section 12).

---

## 3. Related work and the gap

No published work found combines numeric ground truth, specification-conditioned verdicts and an MLLM whose verdict depends on its own measurement. Each piece exists separately.

| Work | What it does | What it leaves open |
| --- | --- | --- |
| [MMAD](https://arxiv.org/abs/2410.09453) (ICLR 2025) | Multiple-choice benchmark for MLLMs on industrial images | No numeric answers; no specification |
| [MMR-AD](https://arxiv.org/abs/2604.10971) (CVPR 2026) | Reasoning benchmark with chain-of-thought and boxes; Anomaly-R1 baseline | Detection and reasoning, not measurement |
| [AD-Copilot](https://arxiv.org/abs/2603.13779) (2026 preprint) | Inspection MLLM built on visual in-context comparison | Evaluated on MMAD-style tasks |
| [Echo](https://arxiv.org/abs/2501.15795) (ASME IDETC/CIE 2025) | Multi-expert MLLM framework; judges defect tolerance qualitatively | No measured quantity behind the judgement |
| [IndusAgent](https://arxiv.org/abs/2605.20682) (2026 preprint) | Qwen3-VL-8B agent with six tools, trained with reinforcement learning | Tools serve detection; no measurement or tolerance task |
| [ADClaw](https://arxiv.org/abs/2611.34591) (2026 preprint) | Programmable visual agent for anomaly detection and understanding | Same |
| [ICME 2026 Grand Challenge](https://arxiv.org/abs/2607.04675) and [MAOL](https://arxiv.org/abs/2609.02266) | Severity grading of defects with vision models | Fixed grades; no stated specification; no language model |
| [LISA](https://doi.org/10.1109/CVPR52733.2024.00915) (CVPR 2024) | An MLLM emits a segmentation token that a mask decoder turns into a mask | General-domain; the mask is the output, not an input to a decision |
| [Concept bottleneck models](https://doi.org/10.48550/arXiv.2007.04612) (ICML 2020) | Predict human-readable concepts first, then decide from the concepts only | Concepts are classifier outputs, not geometry computed from masks |
| Qwen-AD and RADAR (VISTA Lab, unpublished) | Task-aware LoRA experts; inference-time robustness under shift | Content not public; overlap must be checked with Dr. Kashiani |

**The delta this proposal claims.**

1. *Task*: the first MLLM inspection benchmark with numeric ground truth (relative length, area, count, edge distance) and counterfactual specifications, where one image passes under one threshold and fails under another.
2. *Model*: a measurement bottleneck inside the MLLM. The verdict can reach the image only through measured quantities with uncertainty intervals.
3. *Evidence*: specification decisions evaluated under controlled capture shift. Robustness of MLLM anomaly understanding is already studied (RobustMAD, arXiv 2607.16243; RADAR), but not for measured decisions.

**Scoop risk: medium.** The gap is named in a published survey, and agent groups could add measurement tools within months. The search behind this table covered web and arXiv listings to mid-December 2026. It did not cover ICLR 2027 submissions on OpenReview or the AAAI 2027 accepted list. Repeat the near-duplicate search before starting and before submission.

---

## 4. Research questions

- **RQ1 (audit).** How well do current MLLMs and inspection agents measure, count and decide against a stated specification? Do they fail even when they detect the defect?
- **RQ2 (diagnosis).** Which stage loses the decision: locating the defect, measuring it, or comparing the number with the threshold?
- **RQ3 (model).** Does a measurement bottleneck inside the MLLM beat end-to-end fine-tuning and an external tool pipeline trained or built on the same data?
- **RQ4 (generalisation).** Do the gains hold on unseen object categories, unseen datasets and under capture shift?
- **RQ5 (reliability).** Can measurement uncertainty drive a "review" verdict that keeps errors on automatic decisions low?

---

## 5. Hypotheses

Each research question has one hypothesis, with the result that would support it and the result that would reject it.

*Counterfactual consistency* is the share of image pairs (same image, two thresholds either side of the true value) where both verdicts are correct. A model that ignores the threshold scores 0%. Random guessing scores 25%.

| Hypothesis | Supported if | Rejected if |
| --- | --- | --- |
| **H1.** General MLLMs detect defects but do not measure them. | Counterfactual consistency below 50% while defect-presence accuracy on the same images is above 80% | Consistency above 80%, or zero-shot pass/fail accuracy within 10 points of the oracle pipeline |
| **H2.** The loss is in measurement, not in language. | Giving the model the true measurements as text lifts pass/fail accuracy above 90%; drawing the true mask on the image lifts it less than half as much | True measurements as text leave accuracy below 80%. The weak stage is then numeric comparison, and the verdict needs a hard comparator |
| **H3.** A measurement bottleneck beats both alternatives. | Caliper gains at least 20 points of balanced accuracy over the best zero-shot MLLM, and at least 3 points on the hard tier over the tool pipeline, or matches the pipeline at lower latency with higher consistency | The tool pipeline equals or beats Caliper on accuracy, consistency and latency |
| **H4a.** Specification decisions are more shift-fragile than detection. | On ShiftBench at severity 3 to 5, the drop in decision accuracy exceeds the drop in defect-presence accuracy for every model family | The two drops are within 2 points of each other |
| **H4b.** Caliper transfers across datasets. | Training on MVTec AD questions and testing on VisA questions, and the reverse, costs at most 10 points against in-dataset testing | The cross-dataset drop exceeds 20 points |
| **H5.** Measurement intervals give useful abstention. | At a 20% review rate, error on automatic verdicts is at most half the no-review error, and beats abstention by token probability | Interval-based abstention is no better than token probability |

Provenance of thresholds: the 10-point and 80% rejection limits for H1 and the 20-point gain for H3 come from an earlier research pass, which based them on what recent benchmark papers needed to show. **Every other threshold is proposed by this document** and should be fixed with Dr. Kashiani before the main experiments run.

Note on the oracle: an oracle that takes the ground-truth mask, computes geometry and applies a rule comparator scores 100% on template questions by construction. "Within 10 points of the oracle" therefore means "at or above 90%".

---

## 6. Proposed model

Caliper is built on one rule: **the verdict may depend on the image only through measured quantities.** Everything in this section is proposed and untested.

```mermaid
flowchart LR
  IN["Inputs<br/>image, specification text,<br/>optional normal reference"] --> P1["MLLM, pass 1<br/>parses the spec into clauses,<br/>emits locate tokens"]
  P1 --> DEC["Mask decoder<br/>soft masks: defect,<br/>defect instances, whole object"]
  DEC -- masks --> ML["Measurement layer<br/>area, length, count, edge distance,<br/>each with a range"]
  ML --> MT["Measurement tokens<br/>numbers encoded as tokens<br/>the language model can read"]
  MT --> P2["MLLM, pass 2: verdict<br/>sees clauses and measurements only;<br/>outputs pass / review / fail"]
  P1 -- parsed clauses --> P2
```

The image feeds pass 1 and the mask decoder. Pass 2, which gives the verdict, receives only the parsed clauses and the measurement tokens. There is deliberately no edge from the image to pass 2.

### 6.1 Components

1. **Backbone.** An open-weight MLLM, [Qwen2.5-VL-7B](https://doi.org/10.48550/arXiv.2502.13923) first, with LoRA adapters on the language model and a frozen vision encoder. An optional single normal reference image follows the MMAD 1-shot setting.
2. **Clause parser.** The language model rewrites the free-text specification into clauses of the form *quantity, comparator, threshold*. The four quantities are length ratio, area ratio, count and edge distance. Compound specifications become several clauses joined by *and* or *or*.
3. **Locate tokens.** The model emits special tokens for the defect and for the object. Their hidden states prompt a mask decoder (the embedding-as-mask idea from LISA). The decoder returns a soft defect mask, up to K defect instances with existence scores, and a soft object mask.
4. **Measurement layer.** Fixed geometric operators with no learned weights turn the masks into the four quantities. Soft versions are differentiable, so measurement error can train the mask decoder directly.
5. **Uncertainty.** Each quantity is recomputed at three mask thresholds to give an interval. Split conformal prediction on held-out images widens the interval to 90% coverage.
6. **Measurement tokens.** Each quantity, with its lower and upper bound, passes through Fourier features and a two-layer MLP to become one token in the language model's embedding space.
7. **Bottlenecked verdict.** The model generates the verdict in a second pass whose input holds no image tokens, only the clauses and the measurement tokens. The output is pass, review or fail, the measured value in words, and one sentence of reasoning. The verdict is "review" when a threshold falls inside the calibrated interval.

### 6.2 Measurement operators

For a soft defect mask $D$, a soft object mask $O$, pixel positions $p$, unit directions $u_\theta$ over 16 angles, a temperature $\tau$ and instance existence scores $s_k$:

$$a = \frac{\sum_p D_p}{\sum_p O_p}$$

$$E_\theta(M) = \tau \log \sum_p M_p\, e^{\langle p, u_\theta \rangle / \tau} + \tau \log \sum_p M_p\, e^{-\langle p, u_\theta \rangle / \tau}$$

$$\ell = \frac{\max_\theta E_\theta(D)}{\max_\theta E_\theta(O)} \qquad c = \sum_{k=1}^{K} s_k$$

Here $a$ is the area ratio, $E_\theta$ is the soft extent of a mask along one direction, $\ell$ is the length ratio (a smooth version of the maximum Feret diameter), and $c$ is the count. Edge distance is the soft minimum, over defect pixels, of the distance transform of the object mask, divided by the object extent.

The soft extent overestimates the true extent by up to about $\tau \log N$ for $N$ mask pixels. The soft operators are therefore used for training gradients only; at inference the hard operators (the same code that builds the ground truth) run on thresholded masks. See `experimental_plan.md`, section 9.3.

### 6.3 Training

- **Stage 1.** Train the mask decoder and the locate tokens on mask supervision alone.
- **Stage 2.** Train LoRA, decoder and measurement-token encoder jointly on five losses: mask (binary cross-entropy plus Dice), measurement (absolute error in log space), clause (token cross-entropy), verdict (cross-entropy), and a counterfactual pair loss. The pair loss presents one image with two thresholds either side of the true value and requires both verdicts to be right.
- **Data.** Real masks are scarce: MVTec AD has 1,258 anomalous test images and VisA has 1,200, as tabulated in [TokenCLIP](https://arxiv.org/abs/2510.21171). Under a cross-dataset protocol only one of them is available for training. Synthetic defects pasted onto normal images, in the style of [DRAEM](https://doi.org/10.1109/ICCV48922.2021.00822), add unlimited samples whose masks and measurements are exact by construction.

### 6.4 Inference

One forward flow, no tool-selection loop: parse the clauses, decode the masks, compute the quantities and their intervals, inject the measurement tokens, generate the verdict. A threshold inside an interval gives "review"; otherwise the verdict is pass or fail.

### 6.5 What is new compared with the nearest designs

- **Against LISA-style models:** the mask is not the answer. It feeds a geometric layer whose output returns to the language model.
- **Against tool-calling agents:** there is no tool-selection loop, the mask model is trained on measurement error, and the verdict cannot bypass the measurement.
- **Against concept bottleneck models:** the bottleneck holds continuous geometric quantities with intervals, computed from masks, not concept labels from a classifier.

### 6.6 Design choices left to ablation

- A learned verdict against a hard comparator applied to the parsed clauses.
- Measurement tokens against the same numbers written as text digits.
- With and without the reference image.
- One shared LoRA against a mixture of LoRA experts per quantity, the design family Qwen-AD uses. Worth building only if Dr. Kashiani wants shared code.

### 6.7 Known weak points

- Thin scratches may fall below the resolution the vision encoder passes to the decoder.
- Quantities are relative to object size, not millimetres. This matches a fixed-camera line but not a written engineering drawing.
- Texture categories have no object outline; those are normalised by image width.
- Blocking the verdict from the image may cost accuracy when the mask is wrong, because the model cannot recover by looking again. A softer variant lets the verdict see the image but penalises disagreement with the measurement.

---

## 7. Experimental design

Eight experiments answer the five research questions. Full execution detail is in [`experimental_plan.md`](experimental_plan.md).

### 7.1 Building SpecInspect

1. **Sources.** [MVTec AD](https://doi.org/10.1109/CVPR.2019.00982), [VisA](https://doi.org/10.1007/978-3-031-20056-4_23), [MVTec LOCO](https://doi.org/10.1007/s11263-022-01578-9), [MVTec AD 2](https://doi.org/10.1007/s11263-026-02743-0) as the hard set, and [Real-IAD](https://doi.org/10.1109/CVPR52733.2024.02159) if access terms allow.
2. **Object masks.** The datasets provide defect masks only. Object outlines come from a segmenter and are checked by hand on a sample.
3. **Ground truth.** Computed from masks with no manual labelling: maximum Feret diameter per connected component, area fraction, component count, and distance to the object edge.
4. **Label-noise control.** Each mask is eroded and dilated by 2 pixels. A decision question is kept only if its verdict survives both. The size of the remaining margin sets the difficulty tier: easy (threshold at least 50% from the true value), medium (20 to 50%), hard (10 to 20%).
5. **Language.** Templates are paraphrased by an open-weight LLM. At least 500 paraphrases are checked by hand, and at least 300 specifications are written by a person from scratch.
6. **Splits.** By dataset and by category. No image appears in both training and test.

**Caveat on MVTec LOCO (added in v0.2).** LOCO's logical-anomaly masks mark the region where a constraint is violated (for example an empty compartment), using per-defect-type conventions. They do not directly give an object count. LOCO is therefore used first for its structural anomalies only; logical anomalies need a per-defect-type review before any count question is generated from them.

| Tier | Example question | Answer | Metric |
| --- | --- | --- | --- |
| Presence | "Is there any defect on this part?" | Yes or no | Accuracy |
| Measure | "What share of the part's longest dimension does the longest defect span?" | Number | Relative error; share within 25% |
| Count | "How many separate defects are visible?" | Integer | Exact match; mean absolute error |
| Decide, one clause | "Reject if any defect covers more than 2% of the part." | Pass or fail | Balanced accuracy; reject-class F1 |
| Decide, compound | "Reject if there are more than two defects, or any is longer than 10% of the part." | Pass or fail | Same |
| Counterfactual pair | One image, two thresholds either side of the true value | Two verdicts | Share of pairs with both correct |
| No-image control | Any decision question with the image withheld | Pass or fail | Accuracy above chance measures language prior |

Defect-free images are included in every decision tier. They pass under any specification and measure false rejects.

### 7.2 Systems compared

| Group | Systems | Why it is there |
| --- | --- | --- |
| General MLLMs, zero-shot | Qwen2.5-VL-7B, Qwen3-VL-8B, InternVL | The audit of RQ1 |
| Inspection MLLMs | AD-Copilot, Anomaly-R1, if weights are released | Tests whether inspection training already solves it |
| Fine-tuned end to end | Same backbone and LoRA, trained on SpecInspect, no measurement path | The "just fine-tune it" control for H3 |
| Tool pipeline | Masks from [AnomalyDINO](https://doi.org/10.1109/WACV61041.2025.00136) or [MetaUAS](https://doi.org/10.52202/079017-1257), geometry code, MLLM reads the numbers; plus an IndusAgent-style agent | The strongest simple alternative |
| Rule pipeline, no language model | Segmenter plus a hand-written parser for template specifications | Shows where language understanding is needed |
| Oracle | Ground-truth mask plus geometry code | The ceiling |
| Caliper | Full model and its ablations | The proposal |

### 7.3 Experiments

| # | Experiment | Answers | Setup | Success criterion |
| --- | --- | --- | --- | --- |
| E1 | Audit | RQ1, H1 | All zero-shot systems on all tiers | H1 thresholds |
| E2 | Error decomposition | RQ2, H2 | Replace one stage at a time with the truth: the mask drawn on the image, then the measurements as text | H2 thresholds |
| E3 | Main comparison | RQ3, H3 | Train on MVTec AD questions, test on VisA questions, and the reverse; every system | H3 thresholds |
| E4 | Ablations | RQ3 | Remove in turn: the image block, measurement tokens (use digits), the counterfactual loss, synthetic defects, the reference image; swap in the hard comparator | Each removed part costs at least 1 point on the hard tier or on consistency |
| E5 | Generalisation | RQ4, H4b | Test on MVTec AD 2, MVTec LOCO, Real-IAD and the human-written specifications | H4b thresholds |
| E6 | Capture shift | RQ4, H4a | ShiftBench: 16 shifts at five severities; compare the drop in defect-presence accuracy with the drop in decision accuracy | H4a thresholds |
| E7 | Abstention | RQ5, H5 | Risk-coverage curves for three confidence signals: measurement interval, token probability, self-reported confidence | H5 thresholds |
| E8 | Cost | RQ3 | Latency per image, peak memory and number of language-model calls for Caliper, the tool pipeline and the agent | Reported, no threshold |

### 7.4 Statistics

- Three training seeds for every trained system.
- Paired bootstrap 95% confidence intervals, resampling images (not questions), and McNemar's test on paired verdicts.
- Results per category and per defect-size band, so that gains on large defects cannot hide losses on thin ones.
- Hypothesis thresholds are fixed in writing before E3 runs.

---

## 8. Pilot study and go/no-go criteria

A short pilot decides whether the task has a gap worth a paper and whether a new model has room to matter. The code is developed and smoke-tested on the 8 GB development machine; the numbers that decide the gates come from the lab PC at full image resolution.

**What to build.**

1. A script that turns MVTec AD masks into ground-truth length, area, count and edge distance.
2. 500 decision questions, including 100 counterfactual pairs, from templates, with the 2-pixel label-noise filter.
3. Systems: a zero-shot MLLM (Qwen2.5-VL-7B); the oracle pipeline (true mask plus geometry code); the tool pipeline (AnomalyDINO-style masks plus geometry code).
4. The no-image control for the zero-shot model.

**Three gates.**

| Gate | Question | Go | No-go and what follows |
| --- | --- | --- | --- |
| A. Is there a gap? | Does the zero-shot MLLM fail where the oracle succeeds? | Zero-shot is more than 10 points below the oracle on pass/fail, and counterfactual consistency is below 80% | Gap too small to publish. Move to the second-ranked direction: corrupted reference sets for in-context anomaly detection |
| B. Is the ground truth sound? | How many questions survive the label-noise filter? | At least 60% of generated questions survive, with at least 100 in the hard tier | Masks are too coarse for fine thresholds. Drop the hard tier, or re-annotate a subset |
| C. Is there room for a model? | How close is the tool pipeline to the oracle? | The tool pipeline is more than 5 points below the oracle on the hard tier, or its consistency is below 90% | Simple tools nearly solve it. The paper becomes a benchmark with a tool baseline; discuss the venue with Dr. Kashiani |

Gate A's limits come from the earlier research pass. The limits for gates B and C are proposed by this document.

**What the pilot cannot tell.** It does not test Caliper itself. Gate C shows only whether headroom exists above the tool pipeline, not whether the bottleneck design captures it.

---

## 9. Risks and likely reviewer objections

The largest risk is that a segmenter plus geometry code solves the task, which would leave the benchmark standing and the new model unjustified.

| Risk or objection | Severity | Response |
| --- | --- | --- |
| "A segmenter plus geometry code already solves this." | High | Pilot gate C measures it before any model is built. E3 and E8 compare accuracy, consistency and cost. If the pipeline wins, the paper is reframed as benchmark plus baseline |
| Another group publishes a measurement benchmark first | Medium | Repeat the near-duplicate search monthly on papers citing MMAD, MMR-AD and IndusAgent. Counterfactual pairs, shift evaluation and the model remain distinguishing |
| Overlap with Qwen-AD or RADAR | Medium, unknown until asked | Ask Dr. Kashiani before the pilot. Both can serve as baselines if there is no conflict |
| "Relative units are not real specifications." | Medium | State it as a limit. Add the human-written subset. Use real specification sheets if the lab has an industry partner |
| "Templated questions are artificial." | Medium | Paraphrasing, hand checks, and a human-written tier reported separately |
| Mask labels too coarse for fine thresholds | Medium | The 2-pixel filter and pilot gate B; re-annotate a sample to measure annotator disagreement |
| Too few real masks to train on | Medium | Synthetic defects with exact masks; Real-IAD if accessible; report performance against the amount of real data |
| Thin defects below encoder resolution | Medium | High-resolution features into the mask decoder; results by defect-size band |
| "Why a language model at all?" | Medium | The rule pipeline baseline shows where free-form and compound specifications break a parser |
| Half-precision instability on the RTX 2060 Super | Low | The development machine produces no reported numbers; it only checks that code runs |
| Licences | Low | MVTec datasets and ShiftBench are CC BY-NC-SA 4.0, so the benchmark must be non-commercial and share-alike. VisA and Real-IAD terms are still to be checked |

**An untested assumption in the design.** Blocking the verdict from the image may cost accuracy when the mask is wrong. Ablation E4 measures this directly.

---

## 10. Compute, data and resources

Two machines, with a strict division of labour.

| Machine | Role | What it may produce |
| --- | --- | --- |
| Development: RTX 2060 Super, 8 GB VRAM | Write code, unit tests, smoke tests on tiny subsets with small or 4-bit models | Proof that the code runs. **No reported numbers** |
| Lab PC (specification to be filled in) | Pilot, benchmark build, all experiments, Caliper training | Every number in the paper |

Memory expectations for the development machine are estimates from model sizes, not measured runs.

| Task | Development machine (8 GB) | Lab PC |
| --- | --- | --- |
| Ground truth from masks, question generation | CPU | CPU |
| Patch-kNN masks with a small DINOv2 backbone | Fits | Fits |
| Qwen2.5-VL-3B, 4-bit, capped image resolution | Fits (estimate) | Fits |
| Qwen2.5-VL-7B, 4-bit | Tight; batch size 1 and a low resolution cap (estimate) | Fits; full resolution |
| Caliper training (LoRA, mask decoder, token encoder) | Not attempted; a tiny dummy backbone tests the code path | Required |
| ShiftBench evaluation, 25,158 images | Not attempted | Required |

RTX 20-series cards have no native bfloat16 support, so the development profile uses fp16.

**Data.**

- MVTec AD, MVTec LOCO, MVTec AD 2 and ShiftBench: CC BY-NC-SA 4.0.
- VisA and Real-IAD: terms to be checked before redistributing derived questions.
- No new image collection. Human effort goes into checking object outlines, paraphrases and the human-written specifications.

**Code to start from.**

- [MMAD](https://github.com/jam-cc/mmad) for the question format and evaluation harness.
- [ShiftBench](https://github.com/v-Farhad/ShiftBench) for the shifted images.
- AnomalyDINO and MetaUAS for masks in the tool pipeline.
- LISA's released code as the reference for a segmentation token and mask decoder on an MLLM.

**No paid APIs.** Every model in the comparison is open-weight.

---

## 11. Expected contributions and ICCV fit

**Expected contributions, in the order a reviewer would weigh them.**

1. A model whose inspection verdicts are tied to its own measurements, with a calibrated "review" option.
2. A benchmark with numeric ground truth and counterfactual specifications, built from existing masks.
3. A diagnosis of where current MLLMs lose specification decisions.
4. Measurements of specification decisions under controlled capture shift, which the December 2026 search did not find elsewhere.

**Fit with the lab.**

- *Stated directions*: "physical-space reasoning" and "evidence-grounded and uncertainty-aware reasoning" are both on the lab site and both without a lab paper.
- *Published work*: ShiftBench supplies the shift evaluation at no labelling cost. ROADS and PromptMAD are the lab's earlier inspection methods.
- *Unpublished work*: Qwen-AD and RADAR are the natural baselines, or the natural collision. Only Dr. Kashiani can say which.
- *Method style*: a new architecture with ablations and consistent gains across datasets is the form of FreqDebias, DiSa and Hyper-ICL.

**Fit with ICCV (inference).**

- Dataset and model papers on MLLM or multi-sensor inspection have been accepted at the main vision venues: [MMR-AD](https://arxiv.org/abs/2604.10971) at CVPR 2026, [MulSen-AD](https://doi.org/10.1109/CVPR52734.2025.00933) at CVPR 2025, and [Triad](https://doi.org/10.1109/ICCV51701.2025.02035) at ICCV 2025.
- That is evidence about comparable papers, not about this one.
- ICCV fit is medium-high if Caliper beats the tool pipeline. If the margin is small, the work fits a datasets-and-benchmarks track or WACV better.

**What exists at the end.** A paper, the SpecInspect benchmark with its generation scripts, the Caliper code and weights, and an evaluation harness that the lab can reuse for Qwen-AD, RADAR and later inspection models.

---

## 12. Open questions for Dr. Kashiani

- [ ] What do Qwen-AD and RADAR cover, and is anyone already extending them toward measurement, tolerance or agentic inspection?
- [ ] Is a new model expected for a first ICCV submission, or would a benchmark with a strong baseline be acceptable?
- [ ] Does the lab have an industry partner who could share real specification sheets or tolerance rules?
- [ ] Has ShiftBench already been run on MLLM inspectors, and are extensions to it planned?
- [ ] What GPU compute is available on the lab PC, and is there any budget for proprietary-model evaluation?
- [ ] Which backbone does the lab standardise on: Qwen2.5-VL, Qwen3-VL, or another?
- [ ] Who else would be involved (Alipour Talemi, Nouri, the Afghah group), and how is the work split?

---

## 13. References

Every entry with a DOI was checked against OpenAlex on 13 December 2026 for title, authors and venue. The dissertation, the slides, the lab site and RobustMAD were not checked there. Author lists longer than five are shortened with "et al." where the full list was not confirmed. Two unpublished lab works (Qwen-AD, RADAR) are cited through the slides and dissertation that describe them.

- Alipour Talemi, N., Kashiani, H., & Afghah, F. (2026). Hyper-ICL: Attention calibration with hyperbolic anchor distillation for multimodal in-context learning. *Proceedings of the International Conference on Machine Learning*. https://doi.org/10.48550/arXiv.2606.04434
- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*. https://doi.org/10.1561/2200000101
- Bai, S., Chen, K., Liu, X., Wang, J., Ge, W., et al. (2025). *Qwen2.5-VL technical report*. arXiv. https://doi.org/10.48550/arXiv.2502.13923
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2022). Beyond dents and scratches: Logical constraints in unsupervised anomaly detection and localization. *International Journal of Computer Vision*. https://doi.org/10.1007/s11263-022-01578-9
- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2019.00982
- Chen, Z., Chen, H., Imani, M., & Imani, F. (2025). Can multimodal large language models be guided to improve industrial anomaly detection? *ASME International Design Engineering Technical Conferences and Computers and Information in Engineering Conference*. https://doi.org/10.1115/DETC2025-168875
- Damm, S., Laszkiewicz, M., Lederer, J., & Fischer, A. (2025). AnomalyDINO: Boosting patch-based few-shot anomaly detection with DINOv2. *IEEE/CVF Winter Conference on Applications of Computer Vision*. https://doi.org/10.1109/WACV61041.2025.00136
- Gao, B.-B. (2024). MetaUAS: Universal anomaly segmentation with one-prompt meta-learning. *Advances in Neural Information Processing Systems, 37*. https://doi.org/10.52202/079017-1257
- Heckler-Kram, L., Neudeck, J.-H., Scheler, U., König, R., & Steger, C. (2026). The MVTec AD 2 dataset: Advanced scenarios for unsupervised anomaly detection. *International Journal of Computer Vision*. https://doi.org/10.1007/s11263-026-02743-0
- Jiang, X., Guo, Y., Li, J., Liu, Y., Gao, B.-B., et al. (2026). *AD-Copilot: A vision-language assistant for industrial anomaly detection via visual in-context comparison*. arXiv. https://doi.org/10.48550/arXiv.2603.13779
- Jiang, X., Hu, B., Cao, Y., Wang, J., & Zheng, F. (2026). *A survey of recent advances in industrial anomaly detection: From normal-only training to foundation-model priors*. Preprints.org. https://doi.org/10.20944/preprints202606.0719.v2
- Jiang, X., Li, J., Deng, H., Liu, Y., Gao, B.-B., et al. (2025). MMAD: A comprehensive benchmark for multimodal large language models in industrial anomaly detection. *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.2410.09453
- Kashiani, H. (2026a). *Towards generalizable representation learning across domains* [Doctoral dissertation, Clemson University]. https://open.clemson.edu/all_dissertations/4237/
- Kashiani, H. (2026b). *Job talk* [Presentation slides]. https://kashiani.github.io/Doc/Job_Talk_site.pdf
- Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., et al. (2020). Concept bottleneck models. *Proceedings of the International Conference on Machine Learning*. https://doi.org/10.48550/arXiv.2007.04612
- Lai, X., Tian, Z., Chen, Y., Li, Y., Yuan, Y., et al. (2024). LISA: Reasoning segmentation via large language model. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR52733.2024.00915
- Li, W., Zheng, B., Xu, X., Gan, J., Lu, F., et al. (2025). Multi-sensor object anomaly detection: Unifying appearance, geometry, and internal properties. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR52734.2025.00933
- Li, Y., Yuan, S., Wang, H., Li, Q., Liu, M., et al. (2025). Triad: Empowering LMM-based anomaly detection with expert-guided region-of-interest tokenizer and manufacturing process. *Proceedings of the IEEE/CVF International Conference on Computer Vision*. https://doi.org/10.1109/ICCV51701.2025.02035
- Nouri, F., Alipour Talemi, N., Afghah, F., Camp, J., & Kashiani, H. (2026). *ShiftBench: A robustness benchmark for industrial visual anomaly detection under distribution shift*. arXiv. https://doi.org/10.48550/arXiv.2612.00491
- Pagidi, K. R., & Gardas, A. (2026). Vision foundation models for engineering document intelligence and manufacturing inspection: A survey. *Artificial Intelligence Review*. https://doi.org/10.1007/s10462-026-11622-6
- RobustMAD. (2026). arXiv. https://arxiv.org/abs/2607.16243 (title and authors not confirmed)
- Sun, W., Zhang, W., Cao, L., Lu, M., Min, X., et al. (2026). ICME 2026 Grand Challenge on cross-scenario defect detection and fine-grained severity grading for high-precision manufacturing. *IEEE International Conference on Multimedia and Expo Workshops*. https://doi.org/10.1109/ICMEW69720.2026.11720765
- Tan, R., Lin, F., Luo, J., Qiu, M., Cui, K., et al. (2026). *IndusAgent: Agentic reinforcement learning for cross-category industrial anomaly detection*. arXiv. https://doi.org/10.48550/arXiv.2605.20682
- VISTA Lab. (n.d.). *Visual Intelligence Systems for Trustworthy AI*. Utah State University. Retrieved December 13, 2026, from https://vistalab-group.github.io/
- Wang, C., Zhu, W., Gao, B.-B., Gan, Z., Zhang, J., et al. (2024). Real-IAD: A real-world multi-view dataset for benchmarking versatile industrial anomaly detection. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR52733.2024.02159
- Wang, Z., Chen, H., Su, B., Liu, K., Wang, K., et al. (2026). MAOL: Morphology-aware ordinal learning for fine-grained industrial defect severity grading. *IEEE International Conference on Multimedia and Expo Workshops*. https://doi.org/10.1109/ICMEW69720.2026.11720745
- Wu, X., Gao, R., Lin, Y., Hong, Y., Li, C., et al. (2026). *ADClaw: A programmable visual agent for industrial anomaly detection and understanding*. arXiv. https://doi.org/10.48550/arXiv.2611.34591
- Yao, X., Qian, Z., Shi, C., Song, J., & Zhang, C. (2026). MMR-AD: A large-scale multimodal dataset for benchmarking general anomaly detection with multimodal large language models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.48550/arXiv.2604.10971
- Zavrtanik, V., Kristan, M., & Skočaj, D. (2021). DRÆM: A discriminatively trained reconstruction embedding for surface anomaly detection. *Proceedings of the IEEE/CVF International Conference on Computer Vision*. https://doi.org/10.1109/ICCV48922.2021.00822
- Zhou, Q., Gao, B., Pang, G., Wang, X., Chen, J., et al. (2025). *TokenCLIP: Token-wise prompt learning for zero-shot anomaly detection*. arXiv. https://doi.org/10.48550/arXiv.2510.21171
- Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). SPot-the-difference self-supervised pre-training for anomaly detection and segmentation. *European Conference on Computer Vision*. https://doi.org/10.1007/978-3-031-20056-4_23
