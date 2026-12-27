"""Modul pembacaan dataset primer dan sekunder (Zhao)."""

from data.data_reader import (
    CLASS_NAMES,
    KELAS_JAJANAN,
    KKAL_PER_100G,
    NUM_CLASSES,
    REGRESSION_TARGETS,
    ZHAO_CLASS_NAMES,
    JajananRegressionDataset,
    JajananSegmentationDataset,
    Nutrition5kRegressionDataset,
    ZhaoSegmentationDataset,
)

__all__ = [
    "CLASS_NAMES",
    "ZHAO_CLASS_NAMES",
    "KELAS_JAJANAN",
    "KKAL_PER_100G",
    "NUM_CLASSES",
    "REGRESSION_TARGETS",
    "JajananSegmentationDataset",
    "JajananRegressionDataset",
    "ZhaoSegmentationDataset",
    "Nutrition5kRegressionDataset",
]
