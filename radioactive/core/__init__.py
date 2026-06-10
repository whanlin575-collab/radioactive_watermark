"""
radioactive.core — Provably Radioactive Watermarks for LDMs
============================================================

Three core innovations:
  1. VAE latent injection (Sablayrolles paradigm adapted to LDMs)
  2. Spectral optimal carrier (gradient covariance top eigenvector)
  3. Derivation-operator-aware retention analysis
"""
from .semantic_injector import SemanticRadioactiveInjector
from .latent_carrier import LatentCarrierManager, encode_images_batch
from .radioactivity_detector import (
    DetectionMetrics,
    compute_auc_and_tpr,
    compute_watermark_scores,
    welch_t_test,
    full_detection,
    extract_bits,
    extract_soft_bits,
    compute_bit_accuracy,
    decode_payload_from_images,
    extract_grouped_bits_single_image,
    decode_payload_single_image_witness,
    ownership_attribution,
    summarize_bitwise_channel,
)
from .payload_codec import (
    PayloadCodec,
    PayloadEncoding,
    PayloadDecoding,
    PayloadRegistry,
    normalize_copyright_text,
)
from .spectral_carrier import (
    SpectralCarrierOptimizer,
    compute_halflife,
)
from .distribution_shaper import DistributionShaper
from .draw_detector import DRAWDetector, DRAWDetectionMetrics
