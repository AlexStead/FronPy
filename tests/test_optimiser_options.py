"""estimate()'s algorithm option with algorithms other than BFGS, and the GUI's optimiser settings."""
import numpy as np
import pytest

import fronpy
from fronpy import gui


def _data():
    return fronpy.dataset('electricity.csv')


@pytest.mark.parametrize('algorithm', ['CG', 'Nelder-Mead'])
def test_other_algorithms_with_numerical_hessian(algorithm):
    bfgs = fronpy.estimate(_data(), model='nhn', cost=True, vcov='hessian', fit_sequence=False)
    # (at the default tolerance, Nelder-Mead stops about 0.003 short of the maximum)
    other = fronpy.estimate(_data(), model='nhn', cost=True, vcov='hessian', fit_sequence=False, algorithm=algorithm,
                            tol=1e-7)
    assert other.lnlikelihood == pytest.approx(bfgs.lnlikelihood, abs=1e-3)
    assert np.all(np.isfinite(other.theta_se))


def test_other_algorithm_with_fit_sequence():
    # (the fit sequence's own fits of other models, here normal-exponential and normal-half normal for N-G, must
    # accept the algorithm too)
    bfgs = fronpy.estimate(_data(), model='ng', cost=True, vcov='hessian')
    cg = fronpy.estimate(_data(), model='ng', cost=True, vcov='hessian', algorithm='CG')
    assert cg.lnlikelihood == pytest.approx(bfgs.lnlikelihood, abs=1e-3)


@pytest.mark.parametrize('algorithm', ['L-BFGS-B', 'CG', 'Nelder-Mead'])
def test_default_standard_errors_need_bfgs(algorithm):
    with pytest.raises(ValueError, match="use vcov='hessian'"):
        fronpy.estimate(_data(), model='nhn', cost=True, algorithm=algorithm, fit_sequence=False)


COMPONENTS = list(gui.COMPONENT_CHOICES)
SE = list(gui.SE_CHOICES)


def test_gui_defaults_give_no_options():
    assert gui.optimiser_options(list(gui.ALGORITHM_CHOICES)[0], gui.DEFAULT_TOL, list(gui.GRADIENT_CHOICES)[0],
                                 COMPONENTS[0], SE[0]) == {}


def test_gui_options_passed_on():
    assert gui.optimiser_options('CG', '1e-6', 'Numerical', COMPONENTS[0], SE[1]) == dict(
        algorithm='CG', tol=1e-6, gradient='numerical')
    # (the derivative-free algorithms use no gradient)
    assert gui.optimiser_options('Powell', '', 'Numerical', COMPONENTS[0], SE[1]) == dict(algorithm='Powell')


@pytest.mark.parametrize('args', [
    ('CG', '1e-4', 'Numerical', COMPONENTS[0], SE[0]),          # default standard errors need BFGS
    ('BFGS (default)', 'x', 'Numerical', COMPONENTS[0], SE[0]),  # not a number
    ('BFGS (default)', '0', 'Numerical', COMPONENTS[0], SE[0]),  # not positive
    ('BFGS (default)', '1e-5', 'Analytic (default)', COMPONENTS[2], SE[0]),   # deterministic frontier
])
def test_gui_options_refused(args):
    with pytest.raises(ValueError):
        gui.optimiser_options(*args)
