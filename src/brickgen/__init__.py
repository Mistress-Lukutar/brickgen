'''
File:   __init__.py
Brief:  BrickGen package root - parametric stud block generator.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

from brickgen.core.builder import build_block
from brickgen.core.models import BlockSettings

__all__ = ["BlockSettings", "build_block", "__version__"]

__version__ = "1.1.1"
