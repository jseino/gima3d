"""Public entry points for the frozen GIMA-3D reference implementation."""
__version__ = "1.0.0rc3"


def __getattr__(name):
    if name in {"FrozenDescriptor", "Molecule", "GROUPS", "load_descriptor", "from_qm9_record", "featurize"}:
        from . import api
        return getattr(api, name)
    raise AttributeError(name)


__all__ = ["FrozenDescriptor", "Molecule", "GROUPS", "load_descriptor", "from_qm9_record", "featurize", "__version__"]
