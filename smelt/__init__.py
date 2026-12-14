"""smelt — recipe-free preparation orchestrator and forge-ABI contracts for superalloy.

`smelt` owns preparation-time planning, storage lifetime contracts, and the 13
`forge`-ABI runtime interface modules under `smelt.components`. It never imports
external recipe packages or implements model-specific operator logic.
"""

from smelt.components import FORGE_ABI_MODULES

__all__ = ["FORGE_ABI_MODULES"]
__version__ = "0.1.0"
