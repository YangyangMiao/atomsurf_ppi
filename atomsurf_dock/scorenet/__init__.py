"""Learned pose selector for SC^2-PCR candidate pools.

The pool contains an acceptable pose for 61.8% of DB5 unbound complexes; picking
it out is a separate problem from generating it, and this package is only the
picking. See ``model.PoseSelector`` for what the network sees and why.
"""
from .model import PoseSelector          # noqa: F401
