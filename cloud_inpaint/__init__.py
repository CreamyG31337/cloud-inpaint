"""cloud-inpaint: remove RGB color ghosts from colorized LAS/LAZ point clouds.

Only the RGB values of masked points are modified; all geometry and every
other attribute stays bit-for-bit identical.
"""

from .projection import View, PlaneProjector, SphericalProjector, render_view
from .inpaint import inpaint_image
from .detect import auto_detect_mask
from .cli import main

__version__ = "0.1.0"

__all__ = [
    "View",
    "PlaneProjector",
    "SphericalProjector",
    "render_view",
    "inpaint_image",
    "auto_detect_mask",
    "main",
    "__version__",
]
