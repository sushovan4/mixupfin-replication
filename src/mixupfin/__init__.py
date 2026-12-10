"""mixupfin: mixup barcodes for topology-aware financial decision making."""
from .config import AssetConfig, Config
from .mixup import mixup_barcode_distance, mixup_percentage, mixup_triples
from .stress import StressParams, compute_components, score_components
from .strategy import positions, sizing

__version__ = "0.1.0"
__all__ = ["AssetConfig", "Config", "StressParams", "compute_components", "score_components",
           "positions", "sizing", "mixup_triples", "mixup_percentage", "mixup_barcode_distance"]
