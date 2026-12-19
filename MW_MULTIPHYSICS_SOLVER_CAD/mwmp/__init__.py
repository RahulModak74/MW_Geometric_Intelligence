"""MW Multiphysics Solver: physics interfaces as Bayesian priors, one joint manifold = the multiphysics model.

Builds on MW_Framework (MWVAE, constraint, bound, MWTrainer). Uses ../MW_FRAMEWORK (this repository); set MW_FRAMEWORK_ROOT to use another copy.
"""
import os, sys
_root = os.environ.get("MW_FRAMEWORK_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "MW_FRAMEWORK")))
if os.path.isdir(_root) and _root not in sys.path:
    sys.path.insert(0, _root)
__version__ = "0.1.0"
