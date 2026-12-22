"""The mpmath option (undocumented; for checking accuracy): arbitrary-precision N-G and N-NAK log-likelihoods agree with
the closed forms, and the option is refused where it is not implemented."""
import numpy as np
import pytest

import fronpy
from fronpy import funcs


def _data(n=12):
    data = fronpy.dataset('electricity.csv')
    return data[:n]


@pytest.mark.parametrize('model', ['ng', 'nnak'])
def test_mpmath_matches_closed_form(model):
    data = _data()
    k = data.shape[1] - 1
    ones = np.ones((len(data), 1))
    beta = np.linalg.lstsq(data[:, 1:], data[:, 0], rcond=None)[0]
    params = np.concatenate([beta, [np.log(0.1), np.log(0.2), np.log(1.5)]])
    args = dict(model=model, cost=True, lnsigmav_matrix=ones, lnsigmau_matrix=ones, lnmu_matrix=ones)
    closed = funcs.lnlikelihood(params, data, **args)
    precise = float(funcs.lnlikelihood(params, data, mpmath=True, **args))
    assert np.isfinite(closed)
    assert precise == pytest.approx(closed, abs=1e-8)
    assert k == len(beta)


@pytest.mark.parametrize('kwargs', [dict(model='nhn'), dict(model='ng', approximation='fft')])
def test_mpmath_refused_where_not_implemented(kwargs):
    with pytest.raises(NotImplementedError, match='mpmath option is available only'):
        fronpy.estimate(_data(40), cost=True, mpmath=True, **kwargs)
