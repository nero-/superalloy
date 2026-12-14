"""The 13 forge-ABI runtime interface modules for superalloy preparation."""

from smelt.components import (
    capacity,
    collectives,
    completion,
    engram,
    grain_sampling,
    logprobs,
    ngram_delivery,
    readiness,
    sampling,
    state,
    state_transfer,
    vision_delivery,
    vision_state,
)

FORGE_ABI_MODULES: tuple[str, ...] = (
    "capacity",
    "collectives",
    "completion",
    "engram",
    "grain_sampling",
    "logprobs",
    "ngram_delivery",
    "readiness",
    "sampling",
    "state",
    "state_transfer",
    "vision_delivery",
    "vision_state",
)

__all__ = [
    "FORGE_ABI_MODULES",
    "capacity",
    "collectives",
    "completion",
    "engram",
    "grain_sampling",
    "logprobs",
    "ngram_delivery",
    "readiness",
    "sampling",
    "state",
    "state_transfer",
    "vision_delivery",
    "vision_state",
]
