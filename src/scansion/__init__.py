"""SCANSION: Zero-retrain eukaryotic and prokaryotic gene prediction with zero tuning knobs."""

from .api import (
    AnnotationDiagnostics,
    AnnotationResult,
    GenePrediction,
    annotate,
    predict_genes,
)

__version__ = "1.7.1"

__all__ = [
    "AnnotationDiagnostics",
    "AnnotationResult",
    "GenePrediction",
    "annotate",
    "predict_genes",
    "__version__",
]
