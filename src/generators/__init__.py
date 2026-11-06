"""Factory for the four baselines.

TabDDPM is imported only when it is asked for, because Synthcity lives in
its own environment (see requirements-tabddpm.txt).
"""


def get_generator(name, params=None):
    params = params or {}
    if name in ("gaussian_copula", "ctgan", "tvae"):
        from .sdv_models import SDVGenerator
        return SDVGenerator(name, **params)
    if name == "tabddpm":
        from .tabddpm import TabDDPMGenerator
        return TabDDPMGenerator(**params)
    raise ValueError(f"Unknown generator: {name}")
