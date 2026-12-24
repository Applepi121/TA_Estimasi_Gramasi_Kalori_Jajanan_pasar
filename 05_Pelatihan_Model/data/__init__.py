"""Modul pembacaan dataset primer dan sekunder (Zhao)."""

from data.data_reader import (
    CLASS_NAMES,
    KELAS_JAJANAN,
    KKAL_PER_100G,
    NUM_CLASSES,
    ZHAO_CLASS_NAMES,
    JajananSegmentationDataset,
    ZhaoSegmentationDataset,
)

__all__ = [
    "CLASS_NAMES",
    "ZHAO_CLASS_NAMES",
    "KELAS_JAJANAN",
    "KKAL_PER_100G",
    "NUM_CLASSES",
    "JajananSegmentationDataset",
    "ZhaoSegmentationDataset",
]
