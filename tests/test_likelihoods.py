import numpy as np
import pytest

from fronpy.funcs import lndensity, lndensity_fft, numerical_lndensity


MODELS = (
    "nhn", "ntn", "nexp", "ng", "nnak", "nr",
    "thn", "ttn", "texp", "tg", "tnak", "tr",
    "lhn", "ltn", "lexp", "lg", "lnak", "lr",
    "chn", "ctn", "cexp", "cg", "cnak", "cr",
)
EPSILON = np.array([-1.1, -0.45, -0.1, 0.2, 0.55, 1.0])
LNSIGMAV = np.log(0.8)
LNSIGMAU = np.log(0.6)
ALPHA = 0.2
MU = 0.15
LN_SHAPE = np.log(1.3)


def parameters(model):
    lnmu = LN_SHAPE if model.endswith(("g", "nak")) else None
    mu = MU if model.endswith("tn") else None
    shape = np.exp(LN_SHAPE) if lnmu is not None else MU / np.exp(LNSIGMAU) if mu is not None else None
    alpha = ALPHA if model.startswith("t") else None
    return lnmu, mu, shape, alpha


@pytest.mark.parametrize("model", MODELS)
def test_fft_matches_quadrature_for_each_model(model):
    lnmu, mu, shape, alpha = parameters(model)
    quadrature = numerical_lndensity(
        EPSILON, LNSIGMAV, LNSIGMAU, shape, model=model, alpha=alpha
    )
    fft = lndensity_fft(
        EPSILON, LNSIGMAV, LNSIGMAU, lnmu, mu, alpha=alpha, model=model, points=12
    )
    np.testing.assert_allclose(fft, quadrature, rtol=0, atol=2e-4)


@pytest.mark.parametrize("model", ("nhn", "ntn", "nexp", "ng", "nnak", "nr"))
def test_closed_form_matches_quadrature_and_fft(model):
    lnmu, mu, shape, _ = parameters(model)
    closed_form = lndensity(
        EPSILON, LNSIGMAV, LNSIGMAU, lnmu, mu, model=model
    )
    quadrature = numerical_lndensity(
        EPSILON, LNSIGMAV, LNSIGMAU, shape, model=model
    )
    fft = lndensity_fft(
        EPSILON, LNSIGMAV, LNSIGMAU, lnmu, mu, model=model, points=12
    )
    np.testing.assert_allclose(closed_form, quadrature, rtol=0, atol=2e-4)
    np.testing.assert_allclose(closed_form, fft, rtol=0, atol=2e-4)
