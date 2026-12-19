"""
Domain models: MWVAE subclasses whose physics() encodes a field's laws.

Each file is a template. Copy one, change FEATURES and physics(), done.
"""

from .battery import BatteryVAE
from .navier_stokes import NavierStokesVAE
from .electrical import OhmJouleVAE

__all__ = ["BatteryVAE", "NavierStokesVAE", "OhmJouleVAE"]
