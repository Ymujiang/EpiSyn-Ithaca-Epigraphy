"""EpiSyn-Ithaca: Spatio-Temporal Synergistic Network for Ancient Epigraphy."""
from .ithaca_backbone import IthacaConfig, IthacaPyTorch, IthacaWideHeadPT
from .modeling_episyn import EpiSynConfig, EpiSynIthaca
__all__ = ['IthacaConfig', 'IthacaPyTorch', 'IthacaWideHeadPT', 'EpiSynConfig', 'EpiSynIthaca']
