"""acoustinv — AI-driven inverse design and selection of viscoelastic acoustic materials.

Pipeline: target noise spectrum + operating temperature band
  -> target absorption curve
  -> inverse model (tandem network / conditional VAE / physics refinement)
  -> physically valid viscoelastic properties + thickness
  -> ranked real polymers from a curated library.
"""

__version__ = "0.1.0"
