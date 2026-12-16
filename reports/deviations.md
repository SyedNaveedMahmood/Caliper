# Phase 0 and Phase 1 decisions

Approved amendments to the draft plan

- §3.1 and §5.2 use pixel-centre Feret for objects and defects. Components below 16 pixels contribute only to area. Anomalies with only such components have `tiny_only=true`, zero count and null lengths and edge distance. They qualify only for presence and area questions. §5.4 accepts and counts these images.
- §5.1 and AGENTS §5 permit scikit-image skeletonization. The provisional length sums each 8-neighbour link once. §5.2 tests straight lines within two pixels.
- §4.2 and §5.4 add PyArrow and place Parquet in `$CALIPER_DATA/_derived/gt/` to keep generated tables outside Git.
- §5.3 and §5.4 store signed length and area changes under both 2% object perturbations. Question flips require Phase 2.
- §4.4 reserves the permanent manifest for real data. Tests select into temporary directories. The 15-image dev subset cannot support the §5.3 human review of 20 images per category. That review belongs on the lab PC with full data.
- §4.2 defers the dependency lock until Phase 3 smoke testing. The [3B model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) confirms the pixel arguments but gives no numeric Transformers minimum.

## Implementation choices

- Only the CPU and development dependencies are installed. Later research packages are optional. The current environment reports the NVIDIA driver's CUDA compatibility separately and leaves unavailable Torch, Torch CUDA and Transformers versions null.
- The §4.1 VisA, LOCO, system and question YAML files reserve names only. The only active dataset is MVTec AD. No unverified layout for another dataset is used.
- The default seed is 0. Edge distances use the nearest inner boundary pixel centre. The size band uses the largest component by area including tiny-only cases, and is null for good images. Object perturbations include lattice offsets within the exact fractional radius. An empty anomaly annotation fails validation instead of qualifying as tiny.

## MVTec AD mirror verification

The dev copy came from the [ipythonx Kaggle mirror](https://www.kaggle.com/datasets/ipythonx/mvtec-ad). The local `archive.zip` has SHA-256 `61124d44b1e62ad0dc64e1b6111c7ffcfda20cd36a92f68e14df0a8016cf477b`. Each category was already at the archive root. Extraction to `data/mvtec_ad/` preserved the README and license files. All extracted file sizes and CRCs matched the archive. The adapter needed no changes.

The category and split counts match [Bergmann et al., Table 1, p. 5 of the PDF](https://link.springer.com/content/pdf/10.1007/s11263-020-01400-4.pdf#page=5) in every category. The inventory contains 15 categories, 3,629 training images and 1,725 test images (467 good and 1,258 anomalous) across 73 defect groups. Each anomalous image has a matching mask of the same dimensions, with no unmatched masks. This checks the inventory and archive integrity. It does not establish byte identity with the official release.

The lab PC must use the [official MVTec AD download](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) or pass the same per-category check against Table 1. Compare training, good test, anomalous test and defect-group counts for every category, then verify the one-to-one mask paths and dimensions.

The first successful real-data `check-data` fixed the §4.4 manifest for `metal_nut`, `hazelnut` and `carpet` only. Each contributes ten anomalous and five good test images. Do not regenerate this manifest.

## Pending validation

The real-image ground-truth build, tiny-only acceptance check, category distributions and human inspection of ten GT overlays remain pending. No full lab environment check or human object-mask review has run.
