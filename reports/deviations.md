# Phase 0 and Phase 1 decisions

Approved amendments to the draft plan

- §3.1 and §5.2 use pixel-centre Feret for objects and defects. Components below 16 pixels contribute only to area. Anomalies with only such components have `tiny_only=true`, zero count and null lengths and edge distance. They qualify only for presence and area questions. §5.4 accepts and counts these images.
- §5.1 and AGENTS §5 permit scikit-image skeletonization. The provisional length sums each 8-neighbour link once. §5.2 tests straight lines within two pixels.
- §4.2 and §5.4 add PyArrow and place Parquet in `$CALIPER_DATA/_derived/gt/` to keep generated tables outside Git.
- §5.3 and §5.4 store signed length and area changes under both 2% object perturbations. Question flips require Phase 2.
- §4.4 reserves the permanent manifest for real data. Tests select into temporary directories. The 15-image dev subset cannot support the §5.3 human review of 20 images per category. That review belongs on the lab PC with full data.
- §4.2 defers the dependency lock until Phase 3 smoke testing. The [3B model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) confirms the pixel arguments but gives no numeric Transformers minimum.

## Implementation choices

- The initial environment used only CPU and development dependencies. The optional DINOv2 diagnostic adds CUDA PyTorch, torchvision, scikit-learn and threadpoolctl. Model inference is fp16 and PCA is float32. The environment report separates the NVIDIA driver's CUDA compatibility from the Torch CUDA build.
- The §4.1 VisA, LOCO, system and question YAML files reserve names only. The only active dataset is MVTec AD. No unverified layout for another dataset is used.
- The default seed is 0. Edge distances use the nearest inner boundary pixel centre. The size band uses the largest component by area including tiny-only cases, and is null for good images. Object perturbations include lattice offsets within the exact fractional radius. An empty anomaly annotation fails validation instead of qualifying as tiny.

## MVTec AD mirror verification

The dev copy came from the [ipythonx Kaggle mirror](https://www.kaggle.com/datasets/ipythonx/mvtec-ad). The local `archive.zip` has SHA-256 `61124d44b1e62ad0dc64e1b6111c7ffcfda20cd36a92f68e14df0a8016cf477b`. Each category was already at the archive root. Extraction to `data/mvtec_ad/` preserved the README and license files. All extracted file sizes and CRCs matched the archive. The adapter needed no changes.

The category and split counts match [Bergmann et al., Table 1, p. 5 of the PDF](https://link.springer.com/content/pdf/10.1007/s11263-020-01400-4.pdf#page=5) in every category. The inventory contains 15 categories, 3,629 training images and 1,725 test images (467 good and 1,258 anomalous) across 73 defect groups. Each anomalous image has a matching mask of the same dimensions, with no unmatched masks. This checks the inventory and archive integrity. It does not establish byte identity with the official release.

The lab PC must use the [official MVTec AD download](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) or pass the same per-category check against Table 1. Compare training, good test, anomalous test and defect-group counts for every category, then verify the one-to-one mask paths and dimensions.

The first successful real-data `check-data` fixed the §4.4 manifest for `metal_nut`, `hazelnut` and `carpet` only. Each contributes ten anomalous and five good test images. Do not regenerate this manifest.

## Localised geometry and object-mask checks

The geometric benchmark covers **localised defects only**. In the first real-data check, flip annotations traced almost the entire nut. The classical foreground also omitted parts of cracked shells. Raw measurements can therefore exceed one. They remain unclipped, with no union of object and defect masks and no change to object normalisation.

- Only `metal_nut/flip` has a human decision of `geometry_valid=false`. All other defect types are unset. The annotation-only contact sheet goes beyond the fixed subset solely for the requested human review. Each group uses three distinct samples seeded by the configured seed, category and type.
- The proposed whole-object guard uses original area ratio ≥ 0.5. A rejected type or a whole-object image is presence-only. A failed object mask excludes ratios and edge distances while leaving eligible counts intact. The Phase 1 table stores these exclusions without generating questions. The thresholds are provisional as of 2026-12-16 and need review on full data.
- The outside fraction includes every annotated pixel. It is null without a defect. The area deviation is signed relative to that backend's train/good median in the same category. Outside fraction above 2%, absolute deviation above 25% or a component count other than one fails the mask. No check changes a mask. Texture-only object checks are null. Edge distance uses the inner boundary pixel centres defined in §3.1.
- The diagnostic processes all train/good images of the two requested object categories in addition to the fixed test subset. It computes population CVs without rejecting outliers. No backend is selected. The historical default is unchanged. Both methods can miss a bent region beyond the visible part. Coarse patch expansion can also include background, so a valid mask still requires visual review.
- Verified the [AnomalyDINO implementation](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/backbones.py#L106-L178) before implementing the foreground step. This is an independent implementation with a fixed PCA seed, native nearest-neighbour expansion and the upstream flattened morphology. The [reference category defaults](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/utils.py#L125-L144) skip metal nuts. Both categories use PCA here for the requested comparison. No kNN system was implemented.
- The initial checkpoint transfer stalled. Retried with byte ranges against [Meta's ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) and verified the file length and multipart ETag. SHA-256 was `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Inference used native PyTorch attention without optional xFormers. The weights and all data-derived diagnostics stay local.

## Pending validation

The real dev build and opt-in check passed, including the tiny-only acceptance rule. Human review of the defect types, GT overlays and backend choice remains open. The 20-image object-mask review per category and full environment check belong on the lab PC.
