"""
FronPy: A Python package for frontier analysis

This package was built to facilitate direct maximum likelihood estimation of the
normal-gamma and normal-Nakagami stochastic frontier models using closed-form
expressions for the log-likelihood functions and efficiency predictors in terms of
the parabolic cylinder function, as explored in the paper:

    Stead AD. 2024. Maximum likelihood estimation of normal-gamma and normal-Nakagami
    stochastic frontier models. Journal of Productivity Analysis.
    https://doi.org/10.1007/s11123-024-00742-2

The package however also includes options to estimate other stochastic frontier
specifications, and is useful for anyone who wishes to use Python for stochastic
frontier analysis. All results in the above paper were obtained using this package.

The package produces parameter estimates, standard errors, log-likelihoods,
efficiency predictors, and more in a convenient format.

Example:
--------
>>> import fronpy
>>> electricity = fronpy.dataset('electricity.csv')
>>> nhnmodel = fronpy.estimate(electricity,model='nhn',cost=True)
OLS: log-likelihood 66.4735. The residuals have skewness 0.054 (the direction of inefficiency ...
The OLS point is not a local maximum, since the residuals are skewed in the direction of inefficiency.
Deterministic half-normal frontier (sigma_v = 0): log-likelihood 41.3631.
It is a local maximum of the likelihood at sigma_v = 0: with half-normal inefficiency, some ...
Fit from corrected OLS: converged to log-likelihood 66.8649.
The estimates reported are from the fit from corrected OLS (log-likelihood 66.8649).
Student's t noise: at these estimates the score for alpha is 16.37 > 0, ...
>>> print(nhnmodel.summary())
"""
__version__ = "1.1.0"
from . import funcs

__all__ = [
    'funcs',
]

from .funcs import estimate
from .funcs import dataset
from .funcs import meanefficiency
from .funcs import results_table

def launch_gui():
    from .gui import launch_gui as gui_launch
    gui_launch()