"""Scientific definitions. Edit the corresponding document before changing a value."""

# Experimental plan §§3.1, 3.4, 5.3 and 10.3.
MIN_COMPONENT_PX = 16
CONNECTIVITY = 8
NOISE_RADIUS_PX = 2
OBJECT_RADIUS_FRACTION = 0.02
WHOLE_OBJECT_AREA = 0.5  # §3.1, proposed, 2026-12-16, revisit on full data
OUTSIDE_LIMIT = 0.02  # §5.3, proposed, 2026-12-16, revisit on full data
AREA_DEV_LIMIT = 0.25  # §5.3, proposed, 2026-12-16, revisit on full data
# §5.3, AnomalyDINO foreground settings, upstream dd35b0f.
PCA_THRESHOLD = 10
PCA_BORDER = 0.20
PCA_CENTER_MIN = 0.35
PCA_KERNEL = 3
DINO_SHORT_SIDE = 448
DINO_PATCH = 14
TYPE_REVIEW_IMAGES = 3
OBJECT_REVIEW_IMAGES = 20
OBJECT_REVIEW_MAX_ERRORS = 2
OBJECT_FLIP_LIMIT = 0.05
SIZE_BOUNDS = (0.03, 0.10)
GT_REVIEW_IMAGES = 10  # §5.4

# Experimental plan §§3.2–3.5. Metric definitions are declarative until evaluation.
POSITIVE_CLASS = "FAIL"
DIFFICULTY_LOWER_BOUNDS = (("hard", 0.10), ("medium", 0.20), ("easy", 0.50))
THRESHOLD_SIGNIFICANT_DIGITS = 2
RELATIVE_ERROR_LIMIT = 0.25
METRIC_DEFINITIONS = (
    ("balanced_accuracy", "Mean of FAIL recall and PASS recall"),
    ("reject_f1", "F1 with FAIL positive"),
    ("counterfactual_consistency", "Share of pairs with both verdicts correct"),
    ("relative_error", "abs(pred - gt) / gt for gt > 0, median and share at or below limit"),
    ("count_exact", "Share of counts exactly correct"),
    ("count_mae", "Mean absolute count error"),
    ("presence_accuracy", "Accuracy on defect presence"),
    ("no_image_accuracy", "Decision accuracy with image withheld"),
    ("parse_failure_rate", "Share unparsed, scored as errors"),
    ("review_rate", "Share of REVIEW verdicts"),
    ("selective_risk", "Error rate on non-reviewed cases"),
)

# Proposal §8 and experimental plan §8.2. No gate evaluation in Phase 0.
ORACLE_ACCURACY = 1.0
GATE_A_GAP = 0.10
GATE_A_CONSISTENCY = 0.80
GATE_B_SURVIVAL = 0.60
GATE_B_HARD_COUNT = 100
GATE_C_GAP = 0.05
GATE_C_CONSISTENCY = 0.90

# Proposal §5, support and rejection criteria.
H1_LOW_CONSISTENCY = 0.50
H1_HIGH_PRESENCE = 0.80
H1_HIGH_CONSISTENCY = 0.80
H1_ORACLE_GAP = 0.10
H2_TEXT_SUPPORT = 0.90
H2_OVERLAY_GAIN_FRACTION = 0.50
H2_TEXT_REJECTION = 0.80
H3_ZERO_SHOT_GAIN = 0.20
H3_HARD_TOOL_GAIN = 0.03
H4A_SEVERITIES = (3, 4, 5)
H4A_DROP_GAP = 0.02
H4B_SUPPORT_DROP = 0.10
H4B_REJECTION_DROP = 0.20
H5_REVIEW_RATE = 0.20
H5_ERROR_FRACTION = 0.50
HAND_CHECK_AGREEMENT = 0.95  # Experimental plan §9.1
