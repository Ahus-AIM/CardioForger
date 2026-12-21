"""12-lead ECG computed from the electrical state."""

from cardioforger.ecg.config import ECGConfig, illustrative_config
from cardioforger.ecg.leads import ELECTRODES, INDEPENDENT_LEADS, LEADS, twelve_leads
from cardioforger.ecg.projector import ECGProjector

__all__ = [
    "ELECTRODES",
    "INDEPENDENT_LEADS",
    "LEADS",
    "ECGConfig",
    "ECGProjector",
    "illustrative_config",
    "twelve_leads",
]
