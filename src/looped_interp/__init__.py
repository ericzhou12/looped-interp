"""Interpretability experiments on looped (recurrent-depth) language models."""

from .hooks import LoopTap
from .models import LoopedHandle, ToyLoopedLM, load_ouro, load_toy
from .lens import loop_logits, decision_iteration, kl_to_final
from .sae import TopKSAE, train_sae, fvu, Standardizer

__all__ = [
    "LoopTap",
    "LoopedHandle",
    "ToyLoopedLM",
    "load_ouro",
    "load_toy",
    "loop_logits",
    "decision_iteration",
    "kl_to_final",
    "TopKSAE",
    "train_sae",
    "fvu",
    "Standardizer",
]
