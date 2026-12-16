"""AnomalyDINO-style foreground only. No anomaly scores, training or test-time tuning."""

import logging

import cv2
import numpy as np

from caliper.constants import (
    DINO_PATCH,
    DINO_SHORT_SIDE,
    PCA_BORDER,
    PCA_CENTER_MIN,
    PCA_KERNEL,
    PCA_THRESHOLD,
)

BACKBONE = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def foreground(scores: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Apply the sign test, then morphology on the reference's N x 1 layout."""
    grid = scores.reshape(shape)
    rows, cols = (slice(int(n * PCA_BORDER), int(n * (1 - PCA_BORDER))) for n in shape)
    if np.mean(grid[rows, cols] > PCA_THRESHOLD) <= PCA_CENTER_MIN:
        grid = -grid
    column = (grid > PCA_THRESHOLD).astype(np.uint8).reshape(-1, 1)
    kernel = np.ones((PCA_KERNEL, PCA_KERNEL), np.uint8)
    expanded = cv2.dilate(column, kernel)
    return cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, kernel).reshape(shape)


class DinoMask:
    """Load a single frozen fp16 model on first cache miss in a run."""

    def __init__(self, seed: int):
        self.seed = seed
        self.model = None
        self.peak_mib = None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        import torch
        from sklearn.decomposition import PCA
        from threadpoolctl import threadpool_limits
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as tf

        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("dinov2_pca requires CUDA and the dino optional dependencies")
            torch.manual_seed(self.seed)
            # Use a specific revision of Meta's official Hub entry point.
            self.model = (
                torch.hub.load(BACKBONE, "dinov2_vits14", trust_repo=True, skip_validation=True)
                .eval()
                .to("cuda", dtype=torch.float16)
            )
        rgb = tf.to_pil_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        resized = tf.resize(
            rgb, DINO_SHORT_SIDE, interpolation=InterpolationMode.BICUBIC, antialias=True
        )
        values = tf.normalize(tf.to_tensor(resized), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        h, w = (n // DINO_PATCH for n in values.shape[-2:])
        if self.peak_mib is None:
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            batch = values[None, :, : h * DINO_PATCH, : w * DINO_PATCH].to(
                "cuda", dtype=torch.float16
            )
            tokens = self.model.get_intermediate_layers(batch)[0][0].float().cpu().numpy()
        if self.peak_mib is None:
            self.peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
            logging.getLogger(__name__).info(
                "dinov2_vits14 fp16, %s, peak %.1f MiB", tuple(batch.shape), self.peak_mib
            )
        with threadpool_limits(limits=1, user_api="blas"):
            scores = PCA(
                n_components=1, svd_solver="randomized", random_state=self.seed
            ).fit_transform(tokens)
        patches = foreground(scores, (h, w))
        return cv2.resize(patches, image.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
