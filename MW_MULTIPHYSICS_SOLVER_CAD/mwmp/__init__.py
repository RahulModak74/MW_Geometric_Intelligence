"""MW Multiphysics Solver: physics interfaces as Bayesian priors, one joint manifold = the multiphysics model.

Builds on MW_Framework (MWVAE, constraint, bound, MWTrainer). Set MW_FRAMEWORK_ROOT if it is not at ~/MW_Framework.
"""
import os, sys
_root = os.environ.get("MW_FRAMEWORK_ROOT", os.path.expanduser("~/MW_Framework"))
if os.path.isdir(_root) and _root not in sys.path:
    sys.path.insert(0, _root)
__version__ = "0.1.0"
