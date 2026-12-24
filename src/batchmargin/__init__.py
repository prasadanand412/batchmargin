from .gradient_audit import GradientAudit, GradientComparison, audit_gradients
from .accumulation import AccumulationPlan, AccumulationResult, plan_accumulation
from .shape_plan import ShapeRecommendation, VariableBatchPlan, plan_variable_batches
from .shape_sampler import ShapeBatchSampler
from .tail_diagnosis import TailBatchTrace, TailMemoryStep, TailPaddingDiagnosis, diagnose_tail_padding
from .tail_padding import TailPaddingDecision, VerifiedTailPadding, verify_tail_padding
from .memory_profile import KnownStorage, MemoryPhase, TrainingMemoryProfile, profile_training_memory
from .oom_explain import OOMExplanation, explain_oom
from .oom_replay import OOMReplayReport, ReplayAttempt, ReplayConfig, replay_oom
from .memory_growth import MemoryGrowthReport, MemorySample, check_memory_growth
from .dataloader import LoaderConfig, LoaderDiagnosis, LoaderReport, LoaderResult, LoaderTrial, benchmark_dataloader
from .prefetch import prefetch_to_device
from .chunked_ce import ChunkedCEAudit, ChunkedCEReport, ChunkedCEResult, ChunkedCETrial, chunked_linear_cross_entropy, tune_chunked_cross_entropy
from .loss_accumulation import (
    LossAccumulationConfig,
    LossAccumulationReport,
    LossAccumulationResult,
    LossAccumulationRun,
    accumulated_cross_entropy_step,
    tune_loss_accumulation,
)
from .length_microbatching import (
    CausalTokenBatch, LengthMicrobatchConfig, LengthMicrobatchReport, LengthMicrobatchResult,
    length_microbatch_step, tune_length_microbatching,
)
from .attention import (
    AttentionBackendAudit, AttentionBackendQuality, AttentionBackendReport,
    AttentionBackendRun, AttentionBackendTrial, attention_backend, tune_attention_backend,
)
from .cuda_graph import CUDAGraphReport, CUDAGraphTrial, cuda_graph_step, tune_cuda_graph
from .resident import ResidentBatches, ResidentBatchReport, ResidentBatchTrial, resident_batches, tune_resident_batches
from .feature_cache import FrozenFeatureCache, cache_frozen_features
from .image_cache import DecodedImageCache
from .packed_image_cache import (
    PackedCacheConfig, PackedCacheReport, PackedCacheResult, PackedCacheTrial,
    PackedImageCache, tune_packed_image_cache,
)
from .adamw import AdamWPairedSpeed, AdamWResult, AdamWTuningReport, tune_adamw
from .adamw_offload import (
    AdamWOffloadReport, AdamWOffloadRun, AdamWOffloadTrial, offloaded_adamw, tune_adamw_state_offload,
)
from .adamw8bit import AdamW8bitQuality, AdamW8bitResult, AdamW8bitReport, tune_adamw8bit
from .checkpoint_writer import BackgroundCheckpointWriter
from .checkpointing import CheckpointResult, CheckpointTuningReport, checkpoint_blocks, tune_checkpointing
from .layout import LayoutResult, LayoutTuningReport, tune_layout
from .precision import PrecisionQuality, PrecisionResult, PrecisionTrial, PrecisionTuningReport, precision_settings, tune_precision
from .cuda import Reading, Recommendation, find_batch_size
from .one_batch import OneBatchReport, OneBatchRun, ParameterCheck, check_one_batch

from .throughput import BatchThroughput, ThroughputReport, ThroughputTrial, benchmark_throughput

from .preflight import PreflightReport, PreflightWorkload, run_preflight
from .tuning import tune
from .reporting import compare_preflight_reports, render_preflight_markdown

__all__ = [
    "GradientAudit",
    "GradientComparison",
    "audit_gradients",
    "AccumulationPlan",
    "AccumulationResult",
    "plan_accumulation",
    "ShapeRecommendation",
    "VariableBatchPlan",
    "plan_variable_batches",
    "ShapeBatchSampler",
    "TailBatchTrace",
    "TailMemoryStep",
    "TailPaddingDiagnosis",
    "diagnose_tail_padding",
    "TailPaddingDecision",
    "VerifiedTailPadding",
    "verify_tail_padding",
    "KnownStorage",
    "MemoryPhase",
    "TrainingMemoryProfile",
    "profile_training_memory",
    "OOMExplanation",
    "explain_oom",
    "OOMReplayReport",
    "ReplayAttempt",
    "ReplayConfig",
    "replay_oom",
    "MemoryGrowthReport",
    "MemorySample",
    "check_memory_growth",
    "PreflightReport",
    "PreflightWorkload",
    "run_preflight",
    "tune",
    "render_preflight_markdown",
    "compare_preflight_reports",
    "LoaderConfig",
    "LoaderDiagnosis",
    "LoaderReport",
    "LoaderResult",
    "LoaderTrial",
    "benchmark_dataloader",
    "prefetch_to_device",
    "ChunkedCEAudit",
    "ChunkedCEReport",
    "ChunkedCEResult",
    "ChunkedCETrial",
    "chunked_linear_cross_entropy",
    "tune_chunked_cross_entropy",
    "LossAccumulationConfig",
    "LossAccumulationReport",
    "LossAccumulationResult",
    "LossAccumulationRun",
    "accumulated_cross_entropy_step",
    "tune_loss_accumulation",
    "CausalTokenBatch",
    "LengthMicrobatchConfig",
    "LengthMicrobatchReport",
    "LengthMicrobatchResult",
    "length_microbatch_step",
    "tune_length_microbatching",
    "AttentionBackendAudit",
    "AttentionBackendQuality",
    "AttentionBackendReport",
    "AttentionBackendRun",
    "AttentionBackendTrial",
    "attention_backend",
    "tune_attention_backend",
    "CUDAGraphReport",
    "CUDAGraphTrial",
    "cuda_graph_step",
    "tune_cuda_graph",
    "ResidentBatches",
    "ResidentBatchReport",
    "ResidentBatchTrial",
    "resident_batches",
    "tune_resident_batches",
    "FrozenFeatureCache",
    "cache_frozen_features",
    "DecodedImageCache",
    "PackedCacheConfig",
    "PackedCacheReport",
    "PackedCacheResult",
    "PackedCacheTrial",
    "PackedImageCache",
    "tune_packed_image_cache",
    "AdamWResult",
    "AdamWPairedSpeed",
    "AdamWTuningReport",
    "tune_adamw",
    "AdamWOffloadReport",
    "AdamWOffloadRun",
    "AdamWOffloadTrial",
    "offloaded_adamw",
    "tune_adamw_state_offload",
    "AdamW8bitQuality",
    "AdamW8bitResult",
    "AdamW8bitReport",
    "tune_adamw8bit",
    "BackgroundCheckpointWriter",
    "CheckpointResult",
    "CheckpointTuningReport",
    "checkpoint_blocks",
    "tune_checkpointing",
    "LayoutResult",
    "LayoutTuningReport",
    "tune_layout",
    "PrecisionQuality",
    "PrecisionResult",
    "PrecisionTrial",
    "PrecisionTuningReport",
    "precision_settings",
    "tune_precision",
    "BatchThroughput",
    "ThroughputReport",
    "ThroughputTrial",
    "benchmark_throughput",
    "OneBatchReport",
    "OneBatchRun",
    "ParameterCheck",
    "Reading",
    "Recommendation",
    "check_one_batch",
    "find_batch_size",
]
