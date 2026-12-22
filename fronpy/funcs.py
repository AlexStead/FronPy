import sys
import io
import contextlib
import textwrap
import warnings
import numpy as np
import pandas as pd
from formulaic import Formula
import statsmodels.api as sm
from scipy.optimize import minimize
import scipy.optimize
from scipy.stats import norm
import scipy.special
import scipy.stats
import scipy.fft
import scipy.interpolate
import mpmath as mp
from importlib.resources import files as _package_files
np.seterr(all='ignore')

def dataset(filename, dataframe=False):
    """
    Load a dataset from a CSV file within the 'data' directory of the 'fronpy' package.

    This function locates the specified file in the 'data' directory of the package,
    reads it as either a NumPy array or a pandas DataFrame based on the 'dataframe' option.

    Parameters:
    filename (str): The name of the CSV file to load.
    dataframe (bool): If True, reads as a pandas DataFrame. Default is False.

    Returns:
    numpy.ndarray or pandas.DataFrame: The data from the file.

    Raises:
    FileNotFoundError: If the specified file does not exist.
    ValueError: If the file cannot be parsed as a valid CSV.

    Example:
    >>> electricity = fronpy.dataset('electricity.csv')
    >>> print(electricity[:5, :])
    [[-2.11193924e+00  1.00000000e+00 -7.77287338e+00  6.04175605e+01
      -3.59426334e-01  1.65018066e-01]
     [-1.00910571e+00  1.00000000e+00 -7.07972620e+00  5.01225230e+01
       3.86433827e-01  4.21877886e-01]]

    >>> electricity_df = fronpy.dataset('electricity_df.txt', dataframe=True)
    >>> print(electricity_df.head())
       Column1  Column2   Column3  Column4  Column5   Column6
    0 -2.111939     1.0 -7.772873    60.42 -0.359426  0.165018
    1 -1.009106     1.0 -7.079726    50.12  0.386434  0.421878
    """
    path = str(_package_files('fronpy') / 'data' / filename)
    if dataframe:
        return pd.read_csv(path)
    else:
        with open(path, 'r') as file:
            return np.genfromtxt(file, delimiter=',')

def yhat(params,data):
    """
    Computes the estimated frontier (y-hat) for observations based 
    on the given parameter estimates and input data.

    Parameters:
    -----------
    params : array-like
        A 1D array containing the regression coefficients (beta values). 
        These represent the estimated effects of the predictors on the outcome.

    data : array-like, shape (n_samples, n_features + 1)
        A 2D array where the first column typically represents a constant or 
        identifier (not used in the prediction). The remaining columns are 
        the predictor variables (X).

    Returns:
    --------
    y : numpy.ndarray
        A 1D array of predicted values, calculated as the linear combination 
        of the predictors and their corresponding coefficients.
    
    Notes:
    ------
    This function assumes that the predictors in `data` are arranged in columns 
    from the second column onward, excluding the first column. The linear model 
    is defined as:

        y = X @ b

    where:
        - X is the matrix of predictor variables (extracted from `data`),
        - b is the vector of regression coefficients (extracted from `params`),
        - y is the resulting vector of predicted values.

    Example:
    --------
    >>> import numpy as np
    >>> params = np.array([0.5, 1.5])
    >>> data = np.array([[1, 2, 3], [1, 4, 5]])
    >>> yhat(params, data)
    array([ 5.5, 11.5 ])
    """
    k = data.shape[1]-1
    X = data[:,1:k+1]
    b = params[0:k]
    y = (X @ b)
    return y

def residual(params,data):
    """
    Computes the residuals (observed minus predicted values) for the stochastic 
    frontier model.

    Parameters:
    -----------
    params : array-like
        A 1D array containing the estimated coefficients (beta values) for the 
        deterministic component of the model.

    data : array-like, shape (n_samples, n_features + 1)
        A 2D array where the first column contains the observed dependent variable 
        (e.g., output), and the remaining columns represent the covariates (X).

    Returns:
    --------
    epsilon : numpy.ndarray
        A 1D array of residuals, calculated as the difference between the observed 
        dependent variable and the predicted deterministic component of the model.

    Example:
    --------
    >>> import numpy as np
    >>> params = np.array([0.5, 1.5])
    >>> data = np.array([[10, 2, 3], [15, 4, 5]])
    >>> residual(params, data)
    array([4.5, 3.5])
    """
    epsilon = (data[:,0] - yhat(params,data))
    return epsilon

def calculate_star(pval):
    """
    Assigns significance stars based on the p-value for hypothesis testing results.

    Parameters:
    -----------
    pval : float
        The p-value from a statistical test, indicating the probability of observing 
        the test statistic under the null hypothesis.

    Returns:
    --------
    str
        A string representing the significance level:
        - '***' for p-values < 0.01 (highly significant),
        - '**' for p-values < 0.05 (moderately significant),
        - '*' for p-values < 0.1 (weakly significant),
        - '' (empty string) for p-values ≥ 0.1 (not significant).

    Examples:
    --------
    >>> calculate_star(0.005)
    '***'
    >>> calculate_star(0.03)
    '**'
    >>> calculate_star(0.08)
    '*'
    >>> calculate_star(0.15)
    ''
    """
    if pval < 0.01:
        return '***'
    elif pval < 0.05:
        return '**'
    elif pval < 0.1:
        return '*'
    else:
        return ''

calculate_stars = np.vectorize(calculate_star)

def _log_pbdv_asymptotic(v, z):
    """
    log D_v(z) from the large-|z| expansions of the parabolic cylinder function
    (DLMF 12.9.1 and 12.9.3, with D_v(z) = U(-v-1/2, z)), for v < 0:
      z -> +inf: D_v(z)  ~ exp(-z^2/4) z^v sum_s (-1)^s (-v)_(2s) / (s! (2z^2)^s)
      z -> -inf: D_v(-x) ~ sqrt(2 pi)/Gamma(-v) exp(x^2/4) x^(-v-1) sum_s (1+v)_(2s) / (s! (2x^2)^s)
    Returns (log value, size of the smallest term used), the latter bounding the error of
    the (asymptotic) series. Scalars only. (For log D_v(z) - z^2/4 without forming z^2/4, see
    log_pbdv_scaled.)
    """
    x = abs(z)
    p, sign, lead = (-v, -1.0, -z * z / 4 + v * np.log(z)) if z > 0 else \
                    (1 + v, 1.0, 0.5 * np.log(2 * np.pi) - scipy.special.gammaln(-v) + x * x / 4 - (v + 1) * np.log(x))
    term, total, smallest = 1.0, 1.0, 1.0
    for s in range(60):
        nxt = term * sign * (p + 2 * s) * (p + 2 * s + 1) / ((s + 1) * 2 * x * x)
        if abs(nxt) >= abs(term) and s > 0:      # asymptotic series: stop at the smallest term
            break
        term = nxt
        total += term
        smallest = abs(term)
        if smallest < 1e-17 * abs(total):
            break
    return lead + np.log(total), smallest

def log_pbdv(v, z):
    """
    Natural log of the parabolic cylinder function D_v(z) for real v < 0 and real z,
    elementwise. Equal to np.log(scipy.special.pbdv(v, z)[0]) wherever that is finite and
    representable; where pbdv overflows or underflows (|z| more than about 50, as can occur
    in panel models), the large-|z| expansions are used, or mpmath if those are not accurate
    enough.
    """
    v, z = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(z, dtype=float))
    large = np.isfinite(v) & np.isfinite(z) & (v < -_PBDV_LARGE_ORDER)
    if np.any(large):
        # scipy's pbdv is inaccurate for large orders (see _PBDV_LARGE_ORDER): the integral representation
        out = np.full(v.shape, np.nan)
        out[large] = _log_pbdv_scaled_integral(v[large], z[large]) + z[large]**2 / 4
        if np.any(~large):
            out[~large] = log_pbdv(v[~large], z[~large])
        return out if out.ndim else out[()]
    with np.errstate(all='ignore'):
        d = scipy.special.pbdv(v, z)[0]
        out = np.log(d)
    # (scipy's pbdv is also inaccurate, without under- or overflowing, for z above about 38 to 40 - errors in
    # log D of up to 4e-2 at z = 41 - so from _PBDV_LARGE_Z the expansion is used; for z -> -infinity it is
    # accurate until it overflows)
    bad = ~np.isfinite(out) | (np.abs(d) < 1e-250) | (np.abs(d) > 1e250) | (z > _PBDV_LARGE_Z)
    if np.any(bad):
        out = np.array(out, dtype=float)
        integral = []
        for idx in zip(*np.nonzero(bad)) if out.ndim else [()]:
            vi, zi = float(v[idx]), float(z[idx])
            if not (np.isfinite(vi) and np.isfinite(zi)) or vi >= 0:
                continue
            value, error = _log_pbdv_asymptotic(vi, zi)
            if error > 1e-12:
                integral.append(idx)       # (the expansion is not accurate enough: large |v|)
            else:
                out[idx] = value
        if integral:
            rows = tuple(np.array(i) for i in zip(*integral)) if out.ndim else ()
            values = _log_pbdv_scaled_integral(v[rows], z[rows]) + np.atleast_1d(z[rows])**2 / 4
            out[rows] = values if out.ndim else values[0]
    return out

# |z| up to which log_pbdv_scaled subtracts z^2/4 from log_pbdv directly (an absolute rounding error of
# about eps z^2/4, at most about 1.5e-13); beyond it, for z < 0, the expansion is used without forming
# z^2/4. (With a lower threshold, large shapes - |v| comparable to |z|, where the expansion does not
# converge - would need mpmath for every such observation.)
_PBDV_SCALED_DIRECT = 50.0

def log_pbdv_scaled(v, z):
    """
    log D_v(z) - z^2/4 for real v < 0 and real z, elementwise. As z -> -infinity, D_v(z) grows like
    exp(z^2/4), and the closed-form log-densities of the N-G and N-NAK models add log D_v(z) to terms
    of size z^2/4 with the opposite sign: when sigma_v is small relative to the residuals, z is huge
    (of order epsilon/sigma_v) and forming log D_v(z) and z^2/4 separately loses all accuracy. For
    |z| <= _PBDV_SCALED_DIRECT this is log_pbdv(v, z) - z^2/4; beyond it, for z < 0, the large-|z|
    expansion without the factor exp(z^2/4), or mpmath at enough precision if the expansion is not
    accurate enough (large |v|); for z > 0 the two terms have the same sign and are added directly.
    """
    v, z = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(z, dtype=float))
    out = np.full(z.shape, np.nan)
    large = np.isfinite(v) & np.isfinite(z) & (v < -_PBDV_LARGE_ORDER)
    if np.any(large):
        # large orders: the integral representation throughout (see _PBDV_LARGE_ORDER)
        out[large] = _log_pbdv_scaled_integral(v[large], z[large])
        if np.any(~large):
            out[~large] = log_pbdv_scaled(v[~large], z[~large])
        return out
    direct = np.abs(z) <= _PBDV_SCALED_DIRECT
    if np.any(direct):
        out[direct] = log_pbdv(v[direct], z[direct]) - z[direct]**2 / 4
    above = (z > _PBDV_SCALED_DIRECT)
    if np.any(above):
        out[above] = log_pbdv(v[above], z[above]) - z[above]**2 / 4
    below = (z < -_PBDV_SCALED_DIRECT) & np.isfinite(v) & (v < 0)
    if np.any(below):
        # the expansion for z -> -infinity (see _log_pbdv_asymptotic), vectorised, without exp(z^2/4):
        # sum_s (1+v)_(2s) / (s! (2x^2)^s), stopped at the smallest term or at 1e-17 relative
        vb, x = v[below], -z[below]
        p = 1 + vb
        term, total, smallest = np.ones_like(x), np.ones_like(x), np.ones_like(x)
        active = np.ones(x.shape, dtype=bool)
        for s in range(60):
            nxt = term * (p + 2 * s) * (p + 2 * s + 1) / ((s + 1) * 2 * x * x)
            active &= ~((np.abs(nxt) >= np.abs(term)) & (s > 0))
            term = np.where(active, nxt, term)
            total = np.where(active, total + nxt, total)
            smallest = np.where(active, np.abs(nxt), smallest)
            active &= smallest >= 1e-17 * np.abs(total)
            if not np.any(active):
                break
        with np.errstate(invalid='ignore', divide='ignore'):
            values = 0.5 * np.log(2 * np.pi) - scipy.special.gammaln(-vb) - (vb + 1) * np.log(x) + np.log(total)
        inaccurate = (smallest > 1e-12) | ~np.isfinite(values)
        if np.any(inaccurate):
            # the expansion is not accurate enough (large |v|): the integral representation
            values[inaccurate] = _log_pbdv_scaled_integral(vb[inaccurate], -x[inaccurate])
        out[below] = values
    return out

def log_pbdv_tail(v, z):
    """
    log D_v(z) + z^2/4 for real v < 0 and real z > 0, elementwise. As z -> +infinity, D_v(z) falls like
    exp(-z^2/4) z^v, and in the N-G density z = s epsilon/sigma_v + sigma_v/sigma_u is huge when sigma_v is
    large relative to sigma_u: log D_v(z) - z^2/4 (log_pbdv_scaled) is then about -z^2/2, which cancels against
    (sigma_v/sigma_u)^2/2, and is not accurate to less than about eps z^2/2 (the whole log-density at sigma_v/
    sigma_u = 6e8). Instead the density is written with log D_v(z) + z^2/4 (see _closed_form_by_z), computed
    here without forming z^2/4: for z <= _PBDV_SCALED_DIRECT, log_pbdv(v, z) + z^2/4; beyond it, the
    expansion for z -> +infinity without the factor exp(-z^2/4), v ln z + ln sum_s (-1)^s (-v)_(2s) /
    (s! (2z^2)^s), or the integral representation if that is not accurate enough (large |v|), which is also
    used for every z once |v| > _PBDV_LARGE_ORDER.
    """
    v, z = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(z, dtype=float))
    out = np.full(z.shape, np.nan)
    large = np.isfinite(v) & np.isfinite(z) & (v < -_PBDV_LARGE_ORDER)
    if np.any(large):
        out[large] = _log_pbdv_scaled_integral(v[large], z[large], tail=True)
    direct = ~large & ~(z > _PBDV_SCALED_DIRECT)
    if np.any(direct):
        out[direct] = log_pbdv(v[direct], z[direct]) + z[direct]**2 / 4
    above = ~large & (z > _PBDV_SCALED_DIRECT) & np.isfinite(v) & (v < 0)
    if np.any(above):
        # the expansion for z -> +infinity (see _log_pbdv_asymptotic), vectorised, without exp(-z^2/4):
        # stopped at the smallest term or at 1e-17 relative
        va, x = v[above], z[above]
        p = -va
        term, total, smallest = np.ones_like(x), np.ones_like(x), np.ones_like(x)
        active = np.ones(x.shape, dtype=bool)
        for s in range(60):
            nxt = -term * (p + 2 * s) * (p + 2 * s + 1) / ((s + 1) * 2 * x * x)
            active &= ~((np.abs(nxt) >= np.abs(term)) & (s > 0))
            term = np.where(active, nxt, term)
            total = np.where(active, total + nxt, total)
            smallest = np.where(active, np.abs(nxt), smallest)
            active &= smallest >= 1e-17 * np.abs(total)
            if not np.any(active):
                break
        with np.errstate(invalid='ignore', divide='ignore'):
            values = va * np.log(x) + np.log(total)
        inaccurate = (smallest > 1e-12) | ~np.isfinite(values)
        if np.any(inaccurate):
            values[inaccurate] = _log_pbdv_scaled_integral(va[inaccurate], x[inaccurate], tail=True)
        out[above] = values
    return out

def _pbdv_ratio(v, z):
    """
    D_(v-1)(z)/D_v(z) for real v < 0 and real z, elementwise: from log_pbdv_tail for z > _PBDV_SCALED_DIRECT
    (whose difference, unlike that of log_pbdv_scaled, involves no terms of order z^2), else log_pbdv_scaled.
    """
    v, z = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(z, dtype=float))
    out = np.full(z.shape, np.nan)
    above = z > _PBDV_SCALED_DIRECT
    with np.errstate(over='ignore', invalid='ignore'):
        if np.any(above):
            out[above] = np.exp(log_pbdv_tail(v[above] - 1, z[above]) - log_pbdv_tail(v[above], z[above]))
        if np.any(~above):
            out[~above] = np.exp(log_pbdv_scaled(v[~above] - 1, z[~above]) - log_pbdv_scaled(v[~above], z[~above]))
    return out

def _pbdv_shift_ratio(v, a, b, gap):
    """
    exp(b^2/4) D_v(b) / (exp(a^2/4) D_v(a)) for real v < 0 and b >= a, elementwise (in the BC efficiency
    predictions of N-G and N-NAK), where gap = (b^2 - a^2)/2: for a <= _PBDV_SCALED_DIRECT, exp(gap +
    log_pbdv_scaled(v, b) - log_pbdv_scaled(v, a)); beyond it, exp(log_pbdv_tail(v, b) - log_pbdv_tail(v, a)),
    which involves no terms of order a^2 (log_pbdv_scaled is about -a^2/2 there, and gap cancels it).
    """
    v, a, b, gap = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (v, a, b, gap)))
    out = np.full(a.shape, np.nan)
    above = a > _PBDV_SCALED_DIRECT
    with np.errstate(over='ignore', invalid='ignore'):
        if np.any(above):
            out[above] = np.exp(log_pbdv_tail(v[above], b[above]) - log_pbdv_tail(v[above], a[above]))
        if np.any(~above):
            out[~above] = np.exp(gap[~above] + log_pbdv_scaled(v[~above], b[~above])
                                 - log_pbdv_scaled(v[~above], a[~above]))
    return out if out.ndim else out[()]

# Where scipy's pbdv over- or underflows and the large-|z| expansion is not accurate enough (|v| large,
# comparable to |z|: in the N-G and N-NAK models, a large shape and an observation far from the frontier
# relative to sigma_v), log D_v(z) is computed from the integral representation (DLMF 12.5.1)
#     D_{-nu}(z) = exp(-z^2/4)/Gamma(nu) int_0^inf t^(nu-1) exp(-t^2/2 - z t) dt,   nu = -v > 0,
# which is the convolution integral of the N-G (N-NAK) density itself. With w the peak of the integrand,
# t = w e^r and c = w + z (computed without cancellation),
#     log D_{-nu}(z) - z^2/4 = -ln Gamma(nu) + nu ln w - c^2/2 + ln int exp(g(r)) dr,
#     g(r) = nu r - (c + w expm1(r))^2/2 + c^2/2,
# so the large term z^2/4 cancels exactly, and the integral is computed in logs by Gauss-Legendre
# quadrature (_PBDV_INTEGRAL_NODES points) on panels of widths sigma, 2 sigma, 4 sigma, ... on each side
# of the peak (sigma = 1/sqrt(-g''(0)), its width), up to where g has fallen by _PBDV_INTEGRAL_DROP. In
# checks against mpmath (50 digits) for nu from 0.05 to 2000 and z from -1e8 to 200, the error was at
# most 7e-12 for nu >= 1, 5e-11 at nu = 0.3, 4e-10 at nu = 0.05 (3e-6 at nu = 0.01); mpmath itself fails at
# some of these points (it did for nu = 400 and 2000). Each use is counted (_PBDV_INTEGRAL_COUNT), so that
# estimate() can say that it was needed.
# The integral representation is also used for every z once the order is large, |v| > _PBDV_LARGE_ORDER
# (N-G shapes above 20, N-NAK shapes above 10): in checks against mpmath, scipy's pbdv was accurate to
# about 5e-9 in log D_v(z) up to |v| = 20, but its error rose to 1e-7 at |v| = 25, 2e-6 at 40 and 1e-4 at
# 50 (largest near z = 6), enough to bias the log-likelihood and to make the optimiser stop early.
_PBDV_LARGE_ORDER = 20.0
# z above which log_pbdv does not use scipy's pbdv (inaccurate from about z = 38 to 40 on, depending on the
# order, though it neither overflows nor underflows there), but the expansion for z -> +infinity (accurate
# there for every order up to _PBDV_LARGE_ORDER, checked through its smallest term) or the integral
_PBDV_LARGE_Z = 35.0
_PBDV_INTEGRAL_NODES = 20
_PBDV_INTEGRAL_DROP = 60.0
_PBDV_INTEGRAL_PANELS = 40
_PBDV_INTEGRAL_X, _PBDV_INTEGRAL_W = np.polynomial.legendre.leggauss(_PBDV_INTEGRAL_NODES)
_PBDV_INTEGRAL_COUNT = [0]

def _log_pbdv_scaled_integral(v, z, tail=False):
    """
    log D_v(z) - z^2/4 for v < 0 from the integral representation (see the notes above), elementwise (1-d);
    with tail=True, log D_v(z) + z^2/4 (see log_pbdv_tail), -c^2/2 + z^2/2 being computed as -w (z + w/2),
    without cancellation for z > 0.
    """
    nu, z = (np.atleast_1d(np.asarray(a, dtype=float)) for a in np.broadcast_arrays(-np.asarray(v, float),
                                                                                    np.asarray(z, float)))
    _PBDV_INTEGRAL_COUNT[0] += nu.size
    root = np.sqrt(z * z + 4 * nu)
    w = np.where(z <= 0, (-z + root) / 2, 2 * nu / (z + root))       # the peak of the integrand in t
    c = np.where(z <= 0, 2 * nu / (root - z), (z + root) / 2)        # w + z, without cancellation

    def g(r):                     # log integrand in r, relative to its value at the peak (r = 0)
        nu_, w_, c_ = (a.reshape(a.shape + (1,) * (r.ndim - 1)) for a in (nu, w, c))
        if tail:
            # (expanded: for z -> +infinity, c is huge and w tiny, and c + w expm1(r) would round to c)
            return nu_ * r - c_ * w_ * np.expm1(r) - (w_ * np.expm1(r))**2 / 2
        return nu_ * r - (c_ + w_ * np.expm1(r))**2 / 2 + c_**2 / 2

    sigma = 1 / np.sqrt(w * root)                                    # 1/sqrt(-g''(0))
    sides = []
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for direction in (-1.0, 1.0):
            edges = sigma[:, None] * (2.0 ** np.arange(_PBDV_INTEGRAL_PANELS + 1)[None, :] - 1)
            beyond = g(direction * edges) < -_PBDV_INTEGRAL_DROP
            last = np.where(np.any(beyond, axis=1), np.argmax(beyond, axis=1), _PBDV_INTEGRAL_PANELS)
            panels = max(int(np.max(last)), 1)      # (only the panels some value needs are evaluated)
            edges = edges[:, :panels + 1]
            a, b = edges[:, :-1], edges[:, 1:]
            half = (b - a) / 2
            use = np.arange(panels)[None, :] < last[:, None]
            nodes = (a + b)[:, :, None] / 2 + half[:, :, None] * _PBDV_INTEGRAL_X[None, None, :]
            weights = np.where(use[:, :, None], half[:, :, None] * _PBDV_INTEGRAL_W[None, None, :], 0.0)
            terms = g(direction * nodes) + np.log(weights)
            sides.append(scipy.special.logsumexp(terms.reshape(len(nu), -1), axis=1))
    if tail:
        return -scipy.special.gammaln(nu) + nu * np.log(w) - w * (z + w / 2) + np.logaddexp(*sides)
    return -scipy.special.gammaln(nu) + nu * np.log(w) - c * c / 2 + np.logaddexp(*sides)

def _log_rayleigh_g(z):
    """
    log g(z), g(z) = sqrt(2/pi) exp(-z^2/2) - z erfc(z/sqrt(2)), elementwise (the N-R density). For z > 0,
    g(z) = exp(-z^2/2) [sqrt(2/pi) - z erfcx(z/sqrt(2))], and the bracket loses about log10(z^2) digits
    to cancellation, so beyond z = 1e3 it is taken from its expansion sqrt(2/pi)(1/z^2 - 3/z^4 + 15/z^6
    - 105/z^8) (from erfcx(x) ~ (1/(x sqrt(pi))) sum_n (-1)^n (2n - 1)!!/(2x^2)^n).
    """
    z = np.asarray(z, dtype=float)
    out = np.empty(z.shape)
    with np.errstate(all='ignore'):
        neg = z <= 0
        zn = z[neg]
        out[neg] = np.log(np.sqrt(2/np.pi)*np.exp(-zn**2/2) - zn*scipy.special.erfc(zn/np.sqrt(2)))
        mid = (z > 0) & (z <= 1e3)
        zm = z[mid]
        out[mid] = -zm**2/2 + np.log(np.sqrt(2/np.pi) - zm*scipy.special.erfcx(zm/np.sqrt(2)))
        big = z > 1e3
        zb = z[big]
        r = 1/zb**2
        out[big] = -zb**2/2 + np.log(np.sqrt(2/np.pi)*r*(1 - 3*r + 15*r**2 - 105*r**3))
    out[np.isnan(z)] = np.nan
    return out if out.ndim else out[()]

def _closed_form_by_z(model, epsilon, lnsigmav, lnsigmau, lnmu, s):
    """
    The closed-form log-densities of N-G, N-NAK and N-R (see lndensity), elementwise: where |z| <=
    _PBDV_SCALED_DIRECT (for N-R, only where also z <= 0), in their original form, -(epsilon/sigma_v)^2/2
    + z^2/4 + log D_v(z) (N-R: -(epsilon/sigma_v)^2/2 + z^2/2 + log g(z)); elsewhere, with the large terms
    combined exactly and log_pbdv_scaled (_log_rayleigh_g), which stay accurate however small sigma_v is, and
    for N-G with z > 0 with log_pbdv_tail, which stays accurate however large sigma_v is relative to sigma_u.
    """
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in
                                   (epsilon, lnsigmav, lnsigmau, 0.0 if lnmu is None else lnmu)))
    epsilon, lnsigmav, lnsigmau, lnmu = arrays
    sigmav, sigmau, mu = np.exp(lnsigmav), np.exp(lnsigmau), np.exp(lnmu)
    if model == 'ng':
        z = s*epsilon/sigmav+sigmav/sigmau
    elif model == 'nnak':
        sigmasq = 2*mu*sigmav**2+sigmau**2
        z = (s*epsilon*sigmau/sigmav)/np.sqrt(sigmasq)
    else:
        sigma = np.sqrt(2*sigmav**2+sigmau**2)
        z = (s*epsilon*sigmau/sigmav)/sigma
    out = np.empty(z.shape)
    small = ~(np.abs(z) > _PBDV_SCALED_DIRECT)
    if model == 'nr':
        # (for z > 0, the original form computes z (1 - erf(z/sqrt(2))) - which rounds to zero beyond z of
        # about 7.5, so that log g(z) became NaN or wrong for observations above the frontier, and the
        # optimiser failed - so the combined form, with erfcx, is used for every z > 0)
        small &= z <= 0
    out = np.empty(z.shape)
    for part, scaled in ((small, False), (~small, True)):
        if not np.any(part):
            continue
        e, lsv, lsu, lmu, sv, su, m, zp = (a[part] for a in (epsilon, lnsigmav, lnsigmau, lnmu, sigmav, sigmau, mu, z))
        if model == 'ng':
            if scaled:
                # z -> -infinity (sigma_v small): log_pbdv_scaled, the terms of order z^2 combined into
                # s epsilon/sigma_u + (sigma_v/sigma_u)^2/2; z -> +infinity (sigma_v large relative to sigma_u, where
                # those terms are each about z^2/2 and cancel): log_pbdv_tail, with -(epsilon/sigma_v)^2/2
                hi = zp > 0
                values = np.empty(zp.shape)
                if np.any(~hi):
                    e_, lsv_, lsu_, sv_, su_, m_, z_ = (a[~hi] for a in (e, lsv, lsu, sv, su, m, zp))
                    values[~hi] = ((m_-1)*lsv_ - 1/2*np.log(2) - 1/2*np.log(np.pi) - m_*lsu_ + s*e_/su_
                                   + 1/2*(sv_/su_)**2 + log_pbdv_scaled(-m_,z_))
                if np.any(hi):
                    e_, lsv_, lsu_, sv_, m_, z_ = (a[hi] for a in (e, lsv, lsu, sv, m, zp))
                    values[hi] = ((m_-1)*lsv_ - 1/2*np.log(2) - 1/2*np.log(np.pi) - m_*lsu_ - 1/2*(e_/sv_)**2
                                  + log_pbdv_tail(-m_,z_))
                out[part] = values
            else:
                out[part] = ((m-1)*lsv - 1/2*np.log(2) - 1/2*np.log(np.pi)
                             - m*lsu - 1/2*(e/sv)**2
                             + 1/4*(s*e/sv+sv/su)**2
                             + log_pbdv(-m,s*e/sv+sv/su))
        elif model == 'nnak':
            sq = sigmasq[part]
            common = (scipy.special.loggamma(2*m) - scipy.special.loggamma(m)
                      + 1/2*np.log(2) - 1/2*np.log(np.pi) + m*lmu + (2*m-1)*lsv - m*np.log(sq))
            if scaled:
                out[part] = common - m*e**2/sq + log_pbdv_scaled(-2*m,zp)
            else:
                out[part] = (common - 1/2*(e/sv)**2
                             + 1/4*((e*su/sv)/np.sqrt(sq))**2
                             + log_pbdv(-2*m,(s*e*su/sv)/np.sqrt(sq)))
        else:
            sg = sigma[part]
            if scaled:
                out[part] = np.log(sv) - 2*np.log(sg) - e**2/sg**2 + _log_rayleigh_g(zp)
            else:
                out[part] = (np.log(sv)- 2*np.log(sg) - 1/2*(e/sv)**2 + 1/2*zp**2
                             + np.log(np.sqrt(2/np.pi)*np.exp(-1/2*zp**2) - zp*(1-scipy.special.erf(zp/np.sqrt(2)))))
    return out if out.ndim else out[()]

def _replace_nonfinite(values, stable, untrusted=None):
    """Keep `values` where finite (and not `untrusted`, a boolean array); elsewhere use stable() (a function
    returning a full array)."""
    values = np.asarray(values, dtype=float)
    bad = ~np.isfinite(values)
    if untrusted is not None:
        bad = bad | np.broadcast_to(untrusted, values.shape)
    if not np.any(bad):
        return values
    values = np.array(values, dtype=float)
    replacement = np.broadcast_to(stable(), values.shape)
    values[bad] = replacement[bad]
    return values

def _pbdv_untrusted(v, *zs):
    """Where scipy's pbdv(v, z) is not accurate (see _PBDV_LARGE_ORDER and _PBDV_LARGE_Z), for any of the zs."""
    out = np.asarray(v, dtype=float) < -_PBDV_LARGE_ORDER
    for z in zs:
        out = out | (np.asarray(z, dtype=float) > _PBDV_LARGE_Z)
    return out

# --- Characteristic functions, for the FFT approximation (approximation='fft') ---
# The composed error is E = V - sU, with s = 1 for a production frontier and s = -1 for a cost
# frontier, and U = sigma_u Z for unit-scale inefficiency Z. V and U are independent, so
#     cf_E(t) = cf_V(t) cf_Z(-s sigma_u t).
# Each factor is computed in a form that is stable at every frequency on the FFT grid:
#   noise V (scale sigma_v):
#     normal          exp(-u^2/2), with u = sigma_v t
#     Student's t     (sqrt(nu)|u|)^(nu/2) K_{nu/2}(sqrt(nu)|u|) / (Gamma(nu/2) 2^(nu/2 - 1)), nu = 1/alpha
#     logistic        pi u / sinh(pi u)
#     Cauchy          exp(-|u|)
#   unit-scale inefficiency Z, at tau (with w the Faddeeva function, w(z) = exp(-z^2) erfc(-iz)):
#     half normal     w(tau/sqrt(2))
#     N+(a, 1)        exp(-a^2/2) w((tau - ia)/sqrt(2)) / (2 Phi(a)) for a <= 0, and, by
#                     w(z) = 2 exp(-z^2) - w(-z), [2 exp(-tau^2/2 + ia tau) - exp(-a^2/2) w((ia - tau)/sqrt(2))]
#                     / (2 Phi(a)) for a > 0 (w is then only evaluated in the upper half plane)
#     exponential     1/(1 - i tau)
#     gamma(mu, 1)    (1 - i tau)^(-mu)
#     Rayleigh        1 - tau F(tau/2) + i (sqrt(pi)/2) tau exp(-tau^2/4), with F Dawson's integral
#     Nakagami(mu)    see _nakagami_cf.
# For the FFT approximation of the density itself, see lndensity_fft.

_SQRT2 = np.sqrt(2.0)

def noise_cf(t, sigmav, model, alpha=None):
    """Characteristic function of the noise V of `model` (scale sigma_v; 1/alpha d.f. for Student's t) at t."""
    noise = NOISE_DISTRIBUTIONS[model]
    u = np.abs(sigmav * np.asarray(t, dtype=float))
    if noise == 'normal':
        return np.exp(-0.5 * u * u)
    if noise == 'cauchy':
        return np.exp(-u)
    if noise == 'logistic':
        y = np.pi * u
        small = y < 1
        ys = np.where(small, y, 1.0)
        yl = np.where(small, 1.0, y)
        return np.where(small, np.where(ys == 0, 1.0, ys / np.sinh(np.where(ys == 0, 1.0, ys))),
                        np.exp(np.log(2 * yl) - yl - np.log1p(-np.exp(-2 * yl))))
    if noise == 't':
        if alpha is None or not np.all(np.asarray(alpha) >= 0):
            raise ValueError(f"Model '{model}' requires alpha >= 0 (Student's t noise with 1/alpha degrees of freedom; "
                             f"alpha = 0 is the normal limit).")
        shape = np.broadcast_shapes(np.shape(alpha), u.shape)
        u = np.broadcast_to(u, shape)
        a = np.broadcast_to(np.asarray(alpha, dtype=float), shape)
        normal = a == 0
        with np.errstate(divide='ignore', invalid='ignore'):
            nu = 1 / a
            x = np.sqrt(nu) * u
        v = np.broadcast_to(nu / 2, x.shape)
        out = np.ones(x.shape)
        if np.any(normal):
            # alpha = 0: the normal limit (infinite degrees of freedom)
            out[normal] = np.exp(-0.5 * u[normal] ** 2)
        debye = (v >= _T_CF_DEBYE_MIN) & ~normal
        if np.any(debye):
            out[debye] = np.exp(_log_t_cf_debye(v[debye], x[debye]))
        rest = ~debye & ~normal & (x > 0)
        if np.any(rest):
            vr, xr = v[rest], x[rest]
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                values = np.exp(vr * np.log(xr) + np.log(scipy.special.kve(vr, xr)) - xr
                                - scipy.special.gammaln(vr) - (vr - 1) * np.log(2))
            # For v < _T_CF_DEBYE_MIN, kve overflows only for x below about 1e-14, where 1 - cf is of order
            # x^2/(4(v - 1)) (or x^(2v) for v <= 1), so cf = 1 to double precision
            out[rest] = np.where(np.isfinite(values), values, 1.0)
        return out
    raise ValueError(f"No noise characteristic function for model {model}")

# Student's t characteristic function for many degrees of freedom (_log_t_cf_debye)
_T_CF_DEBYE_MIN = 20.0     # v = nu/2 from which the uniform expansion is used (accurate to about 1e-13 there)
_T_CF_DEBYE_TERMS = 10

def _debye_polynomials(terms):
    """Debye's polynomials u_k(p) of the uniform expansion of K_v(v z), k = 0, ..., terms (DLMF 10.41.10)."""
    P = np.polynomial.Polynomial
    p = P([0.0, 1.0])
    u = [P([1.0])]
    for k in range(terms):
        u.append(0.5 * p**2 * (1 - p**2) * u[k].deriv() + 0.125 * (P([1.0, 0.0, -5.0]) * u[k]).integ())
    return u

_DEBYE_POLYNOMIALS = _debye_polynomials(_T_CF_DEBYE_TERMS)
# Stirling's series: ln Gamma(v) = (v - 1/2) ln v - v + ln(2 pi)/2 + sum_k B_2k/(2k (2k - 1) v^(2k - 1))
_STIRLING = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188, -691 / 360360, 1 / 156)

def _log_t_cf_debye(v, x):
    """
    ln of the Student's t characteristic function x^v K_v(x)/(Gamma(v) 2^(v-1)) (x = sqrt(nu)|u|,
    v = nu/2), for large v. With z = x/v, r = sqrt(1 + z^2) and p = 1/r, the uniform expansion
        K_v(v z) = sqrt(pi/(2 v)) exp(-v (r + ln(z/(1 + r)))) r^(-1/2) sum_k (-1)^k u_k(p)/v^k
    and Stirling's series for ln Gamma(v) give, with the large terms cancelled analytically,
        ln cf = v (1 - r + ln((1 + r)/2)) - ln(r)/2 + ln sum_k (-1)^k u_k(p)/v^k - R(v),
    R(v) the sum in Stirling's series. With d = r - 1 = z^2/(1 + r), 1 - r + ln((1 + r)/2) = ln(1 + d/2) - d.
    """
    z = np.asarray(x, dtype=float) / v
    z2 = z * z
    r = np.sqrt(1 + z2)
    d = z2 / (1 + r)
    series = sum((-1)**k * u(1 / r) / v**k for k, u in enumerate(_DEBYE_POLYNOMIALS))
    stirling = sum(c / v**(2 * k + 1) for k, c in enumerate(_STIRLING))
    return v * (np.log1p(0.5 * d) - d) - 0.25 * np.log1p(z2) + np.log(series) - stirling

_NAKAGAMI_CF_MAX_SHAPE = 5.5    # largest Nakagami shape at which hyp1f1 is accurate (see _nakagami_cf)

# The Nakagami characteristic function for shapes above _NAKAGAMI_CF_MAX_SHAPE (_nakagami_cf_large). With
# z = -tau^2/(4m) and x = tau sqrt(1 - 1/(4m)), both Kummer functions of _nakagami_cf have the Bessel argument x in
# Tricomi's expansion (DLMF 13.11.3-4; Abramowitz and Stegun 13.3.7),
#     M(a, b, z) = Gamma(b) e^(z/2) sum_s A_s (b - 2a)^((1-b-s)/2) (z/2)^((1-b+s)/2) J_(b-1+s)(sqrt(2z(b - 2a))),
#     A_0 = 1, A_1 = 0, A_2 = b/2, (n + 1) A_(n+1) = (n + b - 1) A_(n-1) + (2a - b) A_(n-2),
# and since b = 1/2 and 3/2 its Bessel functions are spherical: with u_n(x) = j_n(x)/x^n (an entire function),
#     Re cf = e^(z/2) [cos x + sum_{s>=1} A_s z^s u_(s-1)(x)],   (a, b) = (m, 1/2),
#     Im cf = tau c e^(z/2) sum_{s>=0} A'_s z^s u_s(x),          (a, b) = (m + 1/2, 3/2),
# c = Gamma(m + 1/2)/(Gamma(m) sqrt(m)) (_log_gamma_half_ratio). The terms A_s z^s are formed by the recurrence
# (n + 1) P_(n+1) = (n + b - 1) z^2 P_(n-1) + (2a - b) z^3 P_(n-2), per tau. The series converges for every tau, but
# beyond |z| of about 20 its terms grow far larger than its sum and cancel (in checks against mpmath: errors of 1e-16 to
# 5e-13 up to there, then overflow). It is used where its largest term is at most _TRICOMI_MAX_TERM, and elsewhere the
# cf is the integral of e^(i tau w) f(w) over the Nakagami's 1e-17 and 1 - 1e-17 quantiles (outside which the
# probability, and so the change in the cf, is at most 2e-17), by composite Gauss-Legendre quadrature with panels short
# enough that tau times their width is at most _CF_QUADRATURE_PHASE, the density being analytic there and normalised on
# the nodes. Each comes with a bound on its rounding error, which lndensity_fft adds to its round-off floor: eps times
# the sum of the absolute values of the series' terms, each weighted by its index plus one (rounding errors accumulate in
# the recurrence for the terms), times 1 + x + |z| (the rounding of the arguments); and, for the quadrature, eps times
# (1 + tau h), h the half-width of the range, from rounding the phase tau (w - w_c) (w_c the centre of the range; the
# common factor exp(i tau w_c) carries only a relative error).
# Both are slow for the FFT's thousands of values of tau per parameter row (Tricomi's series needs hundreds of terms
# at large tau, and the quadrature more nodes as tau grows), so on the FFT's grid tau_k = k dtau (k = 0, ..., K - 1;
# _nakagami_cf_uniform) the cf is instead, where that is expected to be faster, the trapezoid rule on the nodes
# w_j = j delta, delta = 2 pi/(N dtau): sum_j f(w_j) delta exp(i tau_k w_j), one inverse FFT of length N of the
# sampled density (normalised on the nodes). By Poisson summation its error is the aliases
# sum_{l != 0} cf(tau_k + 2 pi l/delta), plus the probability beyond the period N delta = 2 pi/dtau (wrapped round;
# below 1e-20 when the period exceeds the 1 - 1e-20 quantile, which the FFT's grid ensures). N is a power of 2, with
# N/2 at least 2K and 2 delta at most 1/_CF_TRAPEZOID_STEPS of the Nakagami's standard deviation; the aliasing error of N
# nodes is bounded by the change from N/2 nodes (every other node: the aliases of N/2 nodes are further in, at
# 2 pi l/(2 delta), and the cf decays), to which is added eps times _CF_TRAPEZOID_ROUNDING log2(N) for the transform's
# rounding. Tricomi's series is used for the row instead where its expected cost (_CF_TRICOMI_COST) is smaller and
# it is accurate at every tau; values of tau it leaves out are taken from the trapezoid rule, or, if that would need
# more than _CF_TRAPEZOID_MAX_POINTS nodes, from the quadrature.
_TRICOMI_MAX_TERM = 64.0        # largest term of Tricomi's series for which it is used (cancellation of at most 6 bits)
_TRICOMI_MAX_Z = 40.0           # Tricomi's series is not tried beyond |z| = tau^2/(4m) = this (its terms overflow)
_TRICOMI_MAX_TERMS = 600
_CF_QUADRATURE_PANELS = 16      # least number of 16-point Gauss-Legendre panels of the quadrature
_CF_QUADRATURE_PHASE = 4.0      # largest tau times the width of a panel
_CF_QUADRATURE_TAIL = 1e-17     # probability left out at each end of the range of the quadrature
_CF_QUADRATURE_BATCH = 2**21    # tau values times nodes evaluated at once
_CF_TRAPEZOID_STEPS = 16        # nodes of the trapezoid rule per standard deviation of the Nakagami (at least)
_CF_TRAPEZOID_ROUNDING = 8      # safety factor of the transform's rounding error, eps times this times log2(N)
_CF_TRAPEZOID_MAX_POINTS = 2**24
# expected costs used to choose between them (relative, from timings): Tricomi's series per value of tau, as
# a + b |z_max|; the trapezoid rule per node
_CF_TRICOMI_COST = (14.0, 5.0)
_CF_TRAPEZOID_COST = 0.4


def _log_gamma_half_ratio(m):
    """
    ln Gamma(m + 1/2) - ln Gamma(m) - (1/2) ln m, for a scalar m > 0, to about 1e-16 absolute (the difference of
    gammaln values loses eps ln Gamma(m): 6e-13 at m = 1000). With x = m + K >= 30, Stirling's series gives
    ln Gamma(x + 1/2) - ln Gamma(x) = (1/2) ln x + sum_j (2^(1-2j) - 2) B_2j/(2j (2j - 1) x^(2j-1)) (B_2j the Bernoulli
    numbers; ten terms, error below 1e-28), and Gamma(x + 1/2)/Gamma(x) = Gamma(m + 1/2)/Gamma(m) prod_{i<K} (1 + 1/(2(m + i))).
    """
    m = float(m)
    K = max(0, int(np.ceil(30 - m)))
    x = m + K
    B = scipy.special.bernoulli(20)
    # (powers of 1/x, which underflow harmlessly, where powers of x would overflow at very large shapes)
    series = sum((2.0**(1 - 2 * j) - 2) * B[2 * j] / (2 * j * (2 * j - 1)) * (1 / x)**(2 * j - 1) for j in range(1, 11))
    return series + 0.5 * np.log1p(K / m) - sum(np.log1p(0.5 / (m + i)) for i in range(K))


def _spherical_u(n, x):
    """u_n(x) = j_n(x)/x^n for an integer n >= 0 and x >= 0: by its power series, sum_k (-x^2/2)^k/(k! (2n + 2k + 1)!!),
    where x^2 < 4(n + 1) (its terms then decrease from the first), and from scipy's spherical_jn beyond."""
    x = np.asarray(x, dtype=float)
    out = np.empty(x.shape)
    small = x * x < 4 * (n + 1)
    xs = x[small]
    term = np.full(xs.shape, np.exp(scipy.special.gammaln(n + 1) + n * np.log(2) - scipy.special.gammaln(2 * n + 2)))
    total = term.copy()
    for k in range(1, 400):
        term = term * (-0.5 * xs * xs) / (k * (2 * n + 2 * k + 1))
        total = total + term
        if np.all(np.abs(term) <= 1e-18 * np.abs(total)):
            break
    out[small] = total
    xl = x[~small]
    with np.errstate(under='ignore'):
        out[~small] = scipy.special.spherical_jn(n, xl) * np.exp(-n * np.log(xl))
    return out


def _nakagami_cf_tricomi(tau, m):
    """Tricomi's series for the Nakagami cf at tau >= 0 (see the notes above): (values, bound on the rounding error,
    where it is used), with `used` False where the largest term exceeds _TRICOMI_MAX_TERM or the series did not
    converge."""
    z = -tau * tau / (4 * m)
    x = tau * np.sqrt(1 - 1 / (4 * m))
    log_c = _log_gamma_half_ratio(m)
    # P_s = A_s z^s for (a, b) = (m, 1/2) and Q_s = A'_s z^s for (m + 1/2, 3/2), each by its recurrence
    P = [np.ones_like(z), np.zeros_like(z), 0.25 * z * z]
    Q = [np.ones_like(z), np.zeros_like(z), 0.75 * z * z]
    u_prev = _spherical_u(0, x)                     # u_(s-1) at s = 1
    re, im = np.cos(x), u_prev.copy()
    abs_re, abs_im = np.abs(re), np.abs(im)
    biggest = np.maximum(abs_re, abs_im)
    finite = np.ones(z.shape, dtype=bool)
    quiet = np.zeros(z.shape, dtype=bool)
    converged = np.zeros(z.shape, dtype=bool)
    with np.errstate(over='ignore', invalid='ignore'):
        for s in range(1, _TRICOMI_MAX_TERMS + 1):
            if s >= 3:
                n = s - 1
                P.append(((n - 0.5) * z * z * P[n - 1] + (2 * m - 0.5) * z**3 * P[n - 2]) / (n + 1))
                Q.append(((n + 0.5) * z * z * Q[n - 1] + (2 * m - 0.5) * z**3 * Q[n - 2]) / (n + 1))
            u_s = _spherical_u(s, x)
            t_re, t_im = P[s] * u_prev, Q[s] * u_s
            re, im = re + t_re, im + t_im
            abs_re, abs_im = abs_re + (s + 1) * np.abs(t_re), abs_im + (s + 1) * np.abs(t_im)
            biggest = np.maximum(biggest, np.maximum(np.abs(t_re), np.abs(t_im)))
            finite &= np.isfinite(t_re) & np.isfinite(t_im)
            small = (np.abs(t_re) <= 1e-20) & (np.abs(t_im) <= 1e-20)
            converged |= small & quiet          # two consecutive negligible terms (A_1 = 0)
            quiet = small
            if np.all(converged | ~finite | (biggest > _TRICOMI_MAX_TERM)):
                break
            u_prev = u_s
    scale = np.exp(z / 2)
    tc = tau * np.exp(log_c)
    used = finite & converged & (biggest <= _TRICOMI_MAX_TERM)
    eps = np.finfo(float).eps
    values = scale * re + 1j * tc * scale * im
    # (with the rounding of the arguments x and z, which changes the terms by relative amounts of about eps (x + |z|))
    bound = 8 * eps * scale * (1 + x - z) * (abs_re + tc * abs_im)
    return values, bound, used


def _nakagami_cf_quadrature(tau, m):
    """The Nakagami cf at tau >= 0 as the integral of e^(i tau w) f(w) by composite Gauss-Legendre quadrature (see the
    notes above): (values, bound on the rounding error)."""
    lo = float(_unit_quantile('nnak', _CF_QUADRATURE_TAIL, m))
    hi = float(_unit_upper_quantile('nnak', _CF_QUADRATURE_TAIL, m))
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    panels = np.maximum(_CF_QUADRATURE_PANELS, np.ceil(tau * (hi - lo) / _CF_QUADRATURE_PHASE))
    panels = 2**np.ceil(np.log2(panels)).astype(np.int64)        # powers of 2, so that values of tau share nodes
    values = np.empty(tau.shape, dtype=complex)
    for P in np.unique(panels):
        h = (hi - lo) / (2 * P)
        # offsets from the centre, formed directly (w - centre would carry rounding errors of eps |w| into the phase)
        offset = (2 * h * np.arange(P)[:, None] + h * (1 + _GL_NODES)[None, :]).ravel() - half
        w = centre + offset
        d = w - 1.0
        # ln f(w) up to a constant: (2m - 1) ln w - m w^2 = m (2 (ln(1 + d) - d) - d^2) - ln w - m, stably for large m
        log_f = m * (2 * (np.log1p(d) - d) - d * d) - np.log(w)
        weights = np.exp(log_f - np.max(log_f)) * np.tile(h * _GL_WEIGHTS, P)
        weights = weights / np.sum(weights)
        which = np.flatnonzero(panels == P)
        size = max(1, _CF_QUADRATURE_BATCH // w.size)
        for start in range(0, which.size, size):
            rows = which[start:start + size]
            t = tau[rows]
            values[rows] = np.exp(1j * t * centre) * (np.exp(1j * t[:, None] * offset[None, :]) @ weights)
    return values, 8 * np.finfo(float).eps * (1 + tau * half)


def _nakagami_cf_large(tau, m):
    """The Nakagami cf at tau (any real values) for a scalar shape m > _NAKAGAMI_CF_MAX_SHAPE, by Tricomi's series or
    quadrature (see the notes above): (values, bound on the rounding error)."""
    a = np.abs(tau)
    values = np.empty(a.shape, dtype=complex)
    bound = np.empty(a.shape)
    near = a * a / (4 * m) <= _TRICOMI_MAX_Z
    used = np.zeros(a.shape, dtype=bool)
    if np.any(near):
        v, b, ok = _nakagami_cf_tricomi(a[near], m)
        idx = np.flatnonzero(near)[ok]
        values[idx], bound[idx] = v[ok], b[ok]
        used[idx] = True
    if np.any(~used):
        v, b = _nakagami_cf_quadrature(a[~used], m)
        values[~used], bound[~used] = v, b
    values = np.where(tau < 0, np.conj(values), values)      # cf(-tau) = conj(cf(tau))
    return values, bound


def _nakagami_cf_trapezoid(dtau, K, m, N):
    """The Nakagami cf at tau_k = k dtau (k < K, dtau > 0) by the trapezoid rule on N nodes j delta,
    delta = 2 pi/(N dtau) (see the notes above): (values, bound on the error)."""
    delta = 2 * np.pi / (N * dtau)
    w = delta * np.arange(N)
    d = w - 1.0
    with np.errstate(divide='ignore', invalid='ignore'):
        log_f = m * (2 * (np.log1p(d) - d) - d * d) - np.log(w)     # ln f(w) up to a constant (as in the quadrature)
    log_f[0] = -np.inf                                               # f(0) = 0 (m > 1/2)
    f = np.exp(log_f - np.max(log_f))
    fine = N * np.fft.ifft(f / np.sum(f))[:K]       # sum_j f_j exp(2 pi i j k/N) = sum_j f_j exp(i tau_k w_j)
    coarse = ((N // 2) * np.fft.ifft(f[::2] / np.sum(f[::2])))[:K]
    eps = np.finfo(float).eps
    return fine, np.abs(fine - coarse) + _CF_TRAPEZOID_ROUNDING * eps * np.log2(N)


def _nakagami_cf_uniform(dtau, K, m):
    """The Nakagami cf at tau_k = k dtau (k < K; dtau of either sign) for a scalar shape m > _NAKAGAMI_CF_MAX_SHAPE,
    by Tricomi's series, the trapezoid rule or quadrature, whichever is expected to be fastest (see the notes
    above): (values, bound on the error)."""
    step = abs(dtau)
    tau = step * np.arange(K)
    z_max = tau[-1]**2 / (4 * m)
    sd = np.sqrt(-np.expm1(2 * _log_gamma_half_ratio(m)))     # sd of the unit Nakagami: sqrt(1 - c^2), E Z = c
    # (the check's N/2 nodes have aliases (N/2) dtau away: N/2 >= 2K, and its step is at most sd/_CF_TRAPEZOID_STEPS)
    N = 2 * int(2**np.ceil(np.log2(max(2 * K, 2 * np.pi * _CF_TRAPEZOID_STEPS / (step * sd)))))
    trapezoid = (N <= _CF_TRAPEZOID_MAX_POINTS
                 and 2 * np.pi / step >= _unit_upper_quantile('nnak', _FFT_TAIL, m))
    a, b = _CF_TRICOMI_COST
    values = np.empty(K, dtype=complex)
    bound = np.empty(K)
    left = np.ones(K, dtype=bool)
    if z_max <= _TRICOMI_MAX_Z and (not trapezoid or K * (a + b * z_max) < _CF_TRAPEZOID_COST * N):
        v, e, used = _nakagami_cf_tricomi(tau, m)
        values[used], bound[used] = v[used], e[used]
        left = ~used
    if np.any(left):
        if trapezoid:
            v, e = _nakagami_cf_trapezoid(step, K, m, N)
            values[left], bound[left] = v[left], e[left]
        else:
            values[left], bound[left] = _nakagami_cf_quadrature(tau[left], m)
    if dtau < 0:
        values = np.conj(values)                     # cf(-tau) = conj(cf(tau))
    return values, bound


def _nakagami_cf(tau, m, error=False):
    """
    Characteristic function at tau of the unit-scale Nakagami distribution with shape m (density
    2 m^m z^(2m-1) exp(-m z^2) / Gamma(m), z > 0):
        cf_Z(tau) = M(m; 1/2; -tau^2/(4m)) + i tau Gamma(m + 1/2)/(Gamma(m) sqrt(m)) M(m + 1/2; 3/2; -tau^2/(4m)),
    with M Kummer's confluent hypergeometric function (scipy's hyp1f1). In checks against mpmath,
    hyp1f1 was accurate (errors below about 1e-14) for every shape up to _NAKAGAMI_CF_MAX_SHAPE.
    Above it, it fails at some tau, returning NaN or values of modulus above 1, and near integer
    shapes it also returns values of modulus below 1 that are wrong (by about 1e-14/d for a shape at
    distance d from an integer, at shapes from 6: 1e-6 at d = 1e-8), which cannot be detected from the
    values; so for shapes above _NAKAGAMI_CF_MAX_SHAPE Tricomi's expansion, or quadrature, is used
    instead (_nakagami_cf_large). With error=True, also returns a bound on the rounding error of each
    value (zero where hyp1f1 is used, whose errors the FFT's round-off floor already covers).
    """
    tau = np.asarray(tau, dtype=float)
    m = np.asarray(m, dtype=float)
    if np.any(m > _NAKAGAMI_CF_MAX_SHAPE):
        tau_b, m_b = np.broadcast_arrays(tau, m)
        values = np.empty(tau_b.shape, dtype=complex)
        bound = np.zeros(tau_b.shape)
        large = m_b > _NAKAGAMI_CF_MAX_SHAPE
        for shape in np.unique(m_b[large]):
            rows = large & (m_b == shape)
            values[rows], bound[rows] = _nakagami_cf_large(tau_b[rows], float(shape))
        if np.any(~large):
            values[~large] = _nakagami_cf(tau_b[~large], m_b[~large])
        return (values, bound) if error else values
    x = -tau * tau / (4 * m)
    c = np.exp(scipy.special.gammaln(m + 0.5) - scipy.special.gammaln(m) - 0.5 * np.log(m))
    values = scipy.special.hyp1f1(m, 0.5, x) + 1j * tau * c * scipy.special.hyp1f1(m + 0.5, 1.5, x)
    ok = np.isfinite(values) & (np.abs(values) <= 1 + 1e-9)
    if not np.all(ok):
        failed = np.unique(np.broadcast_to(m, values.shape)[~ok])
        where = f"{failed[0]:.4g}" if len(failed) == 1 else f"{failed[0]:.4g} to {failed[-1]:.4g}"
        raise FloatingPointError(
            f"approximation='fft': scipy's hyp1f1 cannot evaluate the Nakagami characteristic function at shape "
            f"mu = {where}. Use approximation='quadrature' or "
            f"'gauss-legendre' (or, for normal noise, the closed-form density) instead.")
    return (values, np.zeros(values.shape)) if error else values

def unit_inefficiency_cf(model, tau, shape=None):
    """Characteristic function at tau of the unit-scale inefficiency Z of `model` (shape: mu for gamma and Nakagami, mu/sigma_u for TN)."""
    model = inefficiency_model(model)
    tau = np.asarray(tau, dtype=float)
    if model == 'nhn':
        return scipy.special.wofz(tau / _SQRT2)
    if model == 'nexp':
        return 1 / (1 - 1j * tau)
    if model == 'ng':
        return np.exp(-shape * np.log1p(-1j * tau))
    if model == 'nr':
        return 1 - tau * scipy.special.dawsn(tau / 2) + 1j * (np.sqrt(np.pi) / 2) * tau * np.exp(-tau * tau / 4)
    if model == 'nnak':
        return _nakagami_cf(tau, shape)
    if model == 'ntn':
        tau, a = np.broadcast_arrays(tau, np.asarray(shape, dtype=float))
        out = np.empty(tau.shape, dtype=complex)
        neg = a <= 0
        an, tn = a[neg], tau[neg]
        out[neg] = np.exp(-an * an / 2 - np.log(2) - scipy.special.log_ndtr(an)) * scipy.special.wofz((tn - 1j * an) / _SQRT2)
        ap, tp = a[~neg], tau[~neg]
        out[~neg] = ((2 * np.exp(-tp * tp / 2 + 1j * ap * tp) - np.exp(-ap * ap / 2) * scipy.special.wofz((1j * ap - tp) / _SQRT2))
                     / (2 * scipy.special.ndtr(ap)))
        return out
    raise ValueError("Unknown model:", model)

def _fft_shape(model, lnsigmau, lnmu, mu):
    """Unit-scale shape parameter of the inefficiency of `model`: mu for gamma and Nakagami, mu/sigma_u for TN (scalars or arrays)."""
    ineff = inefficiency_model(model)
    if ineff in ('ng', 'nnak'):
        return np.exp(lnmu)
    if ineff == 'ntn':
        return mu / np.exp(lnsigmau)
    return None

def cf(t,lnsigmav,lnsigmau,lnmu,mu,alpha,model='nhn',cost=False):
    """
    Characteristic function at t of the composed error E = V - sU of `model` (s = 1 for a
    production frontier, -1 for a cost frontier), cf_V(t) cf_Z(-s sigma_u t): see the notes above.
    lnsigmav, lnsigmau, lnmu (gamma and Nakagami) and mu (truncated normal) are scalars, or arrays
    that broadcast against t; alpha is for Student's t noise (1/alpha degrees of freedom).
    """
    s = -1 if cost else 1
    t = np.asarray(t, dtype=float)
    shape = _fft_shape(model, lnsigmau, lnmu, mu)
    return (noise_cf(t, np.exp(lnsigmav), model, alpha)
            * unit_inefficiency_cf(model, -s * np.exp(lnsigmau) * t, shape))

# Kept for reference: alternative forms of the characteristic functions, from the earlier cf
# (normal noise; nexp, nhn, ntn, ng and nnak in turn):
#cf = np.exp(-0.5*sigmav**2*t**2)/(1-sigmau*1j*s*t)
#cf = np.exp(-0.5*(sigmav**2+sigmau**2)*t**2)*(1+1j*scipy.special.erfi(-s*sigmau*t/np.sqrt(2)))
#cf = np.exp(mu**1j*s*t-(sigmav**2+sigmau**2)*t**2/2)*(1+scipy.special.erfi(1j*s*sigmau*t))/2
#cf = np.exp(-0.5*sigmav**2*t**2)*(1+sigmau*1j*s*t)**(-mu)
#cf = (sigmau**2/(2*mu))**mu*scipy.special.gamma(2*mu)*np.exp(0.5*t**2*(sigmau**2 /(4 *mu)-sigmav**2))*pcfd_array(-2*mu,-1j*sigmau*t/np.sqrt(2*mu))

def density(epsilon,lnsigmav,lnsigmau,lnmu,mu,alpha=None,model='nhn',cost=False,mpmath=False):
    if model in ('nhn','ntn','nexp','ng','nnak','nr'):
        return np.exp(lndensity(epsilon,lnsigmav,lnsigmau,lnmu,mu,alpha,model,cost))
    else:    
        raise ValueError("Invalid model:", model)
    
def efficiency(params,data,model='nhn',predictor='bc',lnsigmav_matrix=None,lnsigmau_matrix=None,
               lnmu_matrix=None,mu_matrix=None,alpha=None,cost=False,mpmath=False):
    if model in ('nhn','ntn','nexp','ng','nnak','nr','thn'):
        k1 = data.shape[1]-1
        k2 = lnsigmav_matrix.shape[1]
        k3 = lnsigmau_matrix.shape[1]
        k4 = (mu_matrix.shape[1] if model in ('ntn') else lnmu_matrix.shape[1] if model in ('ng','nnak') else 0)
        k = k1 + k2 + k3 + k4
        y = data[:,0]
        X = data[:,1:k1+1]
        b = params[0:k1]
        epsilon=(y - X @ b)
        d1 = params[k1:k1+k2]
        d2 = params[k1+k2:k1+k2+k3]
        sigmav = np.exp(lnsigmav_matrix@d1)
        sigmau = np.exp(lnsigmau_matrix@d2)
        if model in ('ntn','ng','nnak'):
            if model == 'ntn':
                k4 = mu_matrix.shape[1]
                d3 = params[k1+k2+k3:k1+k2+k3+k4]
                mu = (mu_matrix@d3)
                lnmu = None
            elif model in ('ng','nnak'):
                k4 = lnmu_matrix.shape[1]
                mu = None
                d3 = params[k1+k2+k3:k1+k2+k3+k4]
                mu = np.exp(lnmu_matrix@d3)
        else:
            mu = None
        return efficiency_from_residuals(epsilon,sigmav,sigmau,mu,model,predictor,cost,mpmath)
    else:
        raise ValueError("Unknown model:", model)

def efficiency_from_residuals(epsilon,sigmav,sigmau,mu,model='nhn',predictor='bc',cost=False,mpmath=False):
    """
    Efficiency predictions for given residuals and distributional parameters (arrays, one
    value per observation, or scalars): predictor = 'bc' (E[exp(-U) | E = e]), 'jlms'
    (exp(-E[U | E = e])) or 'mode' (exp(-mode(U | E = e))). mu is the shape parameter
    (N-G, N-NAK) or location parameter (N-TN), on its natural scale; None otherwise.
    """
    if model in ('nhn','ntn','nexp','ng','nnak','nr','thn'):
        if cost:
            s = -1
        else:
            s = 1
        if model in ('nhn','ntn'):
            sigma = np.sqrt(sigmav**2+sigmau**2)
            sigmastar = sigmau*sigmav/sigma
            if model == 'nhn':
                mustar = -s*epsilon*(sigmau/sigma)**2
            elif model == 'ntn':
                mustar = (sigmav**2*mu-s*epsilon*sigmau**2)/(sigma**2)
            if predictor == 'bc':
                return ((1-norm.cdf(sigmastar-mustar/sigmastar))/
                        (1-norm.cdf(-mustar/sigmastar))*
                        np.exp(-mustar+1/2*sigmastar**2))
            elif predictor == 'jlms':
                return (np.exp(-mustar-sigmastar*norm.pdf(-mustar/sigmastar)/
                               norm.cdf(mustar/sigmastar)))
            elif predictor == 'mode':
                    return np.exp(-np.maximum(0,mustar))
            else:
                raise ValueError("Unknown predictor:", predictor)
        elif model == 'nnak':
            sigma = np.sqrt(2*mu*sigmav**2+sigmau**2)
            z = (s*epsilon*sigmau/sigmav)
            if predictor == 'bc':
                return _replace_nonfinite(
                    (np.exp(1/4*((z+sigmav*sigmau)/sigma)**2)*
                     scipy.special.pbdv(-2*mu,(z+sigmav*sigmau)/sigma)[0])/
                    (np.exp(1/4*(z/sigma)**2)*
                     scipy.special.pbdv(-2*mu,z/sigma)[0]),
                    # (stable form: exp(b^2/4) D(b) / (exp(a^2/4) D(a)) with a = z/sigma, b = a + sigmav sigmau/sigma, and
                    # log D(x) = log_pbdv_scaled + x^2/4, so the exponent is (b - a)(b + a)/2 + the scaled logs; for
                    # large a > 0, log D(x) = log_pbdv_tail - x^2/4: see _pbdv_shift_ratio)
                    lambda: _pbdv_shift_ratio(-2*mu, z/sigma, (z+sigmav*sigmau)/sigma,
                                              sigmav*sigmau/sigma*(2*z+sigmav*sigmau)/sigma/2),
                    _pbdv_untrusted(-2*mu, z/sigma, (z+sigmav*sigmau)/sigma))
            elif predictor == 'jlms':
                return _replace_nonfinite(
                    np.exp(-2*mu*sigmav*sigmau/sigma*
                           scipy.special.pbdv(-2*mu-1,z/sigma)[0]/
                           scipy.special.pbdv(-2*mu,z/sigma)[0]),
                    lambda: np.exp(-2*mu*sigmav*sigmau/sigma*_pbdv_ratio(-2*mu,z/sigma)),
                    _pbdv_untrusted(-2*mu-1, z/sigma))
            elif predictor == 'mode':
                return np.array([np.exp(-sigmav*sigmau/(2*sigma)*np.nan_to_num(-z/sigma+np.sqrt((z/sigma)**2+4*(2*mu-1)),nan=0)),
                                 np.exp(-sigmav*sigmau/(2*sigma)*np.nan_to_num(-z/sigma-np.sqrt((z/sigma)**2+4*(2*mu-1)),nan=0))])
            else:
                raise ValueError("Unknown predictor:", predictor)
        elif model in ('nexp','ng'):
            z = (s*epsilon/sigmav + sigmav/sigmau)
            if model == 'nexp':
                if predictor == 'bc':
                    return ((1 - norm.cdf(z + sigmav))/(1-norm.cdf(z))*
                            np.exp(s*epsilon+sigmav**2/sigmau+sigmav**2/2))
                elif predictor == 'jlms':
                    return np.exp(-sigmav*(norm.pdf(z)/norm.cdf(-z)-z))
                elif predictor == 'mode':
                    return np.exp(-np.maximum(0,-sigmav*z))
                else:
                    raise ValueError("Unknown predictor:", predictor)
            if model == 'ng':
                if predictor == 'bc':
                    if mpmath == True:
                        return ()
                    else:
                        return _replace_nonfinite(
                            np.exp(1/4*(z+sigmav)**2)*scipy.special.pbdv(-mu,z+sigmav)[0]/
                            (np.exp(1/4*(z)**2)*scipy.special.pbdv(-mu,z)[0]),
                            # (stable form, as for N-NAK: (z + sigmav)^2/2 - z^2/2 = sigmav (z + sigmav/2))
                            lambda: _pbdv_shift_ratio(-mu, z, z+sigmav, sigmav*(z+sigmav/2)),
                            _pbdv_untrusted(-mu, z, z+sigmav))
                elif predictor == 'jlms':
                    if mpmath == True:
                        return ()
                    else:
                        return _replace_nonfinite(
                            np.exp(-mu*sigmav*scipy.special.pbdv(-mu-1,z)[0]/scipy.special.pbdv(-mu,z)[0]),
                            lambda: np.exp(-mu*sigmav*_pbdv_ratio(-mu,z)),
                            _pbdv_untrusted(-mu-1, z))
                elif predictor == 'mode':
                    if mpmath == True:
                        return ()
                    else:
                        return np.array([np.exp(-sigmav/2*np.nan_to_num(-z+np.sqrt(z**2+4*(mu-1)),nan=0)),
                                         np.exp(-sigmav/2*np.nan_to_num(-z-np.sqrt(z**2+4*(mu-1)),nan=0))])
                else:
                    raise ValueError("Unknown predictor:", predictor)
        elif model == 'nr':
            sigma = np.sqrt(2*sigmav**2+sigmau**2)
            z =  (s*epsilon*sigmau/sigmav)/sigma
            if predictor == 'bc':
                return (np.exp(1/2*(z+sigmav*sigmau/sigma)**2-1/2*z**2)*
                        (np.exp(-1/2*(z+sigmav*sigmau/sigma)**2)-np.sqrt(np.pi/2)*(z+sigmav*sigmau/sigma)*
                         scipy.special.erfc(1/np.sqrt(2)*(z+sigmav*sigmau/sigma)))/
                         (np.exp(-1/2*z**2)-np.sqrt(np.pi/2)*z*scipy.special.erfc(z/np.sqrt(2))))
            elif predictor == 'jlms':
                    return (np.exp(-2*sigmav*sigmau/sigma*
                            ((np.sqrt(np.pi/8)*(1+z**2)*scipy.special.erfc(z/np.sqrt(2))-z/2*np.exp(-z**2/2))/
                            (np.exp(-z**2/2)-np.sqrt(np.pi/2)*z*scipy.special.erfc(z/np.sqrt(2))))))
            elif predictor == 'mode':
                    return (np.exp(-sigmav*sigmau/(2*sigma)*(np.sqrt(z**2+4)-z)))
            else:
                    raise ValueError("Unknown predictor:", predictor)
        elif model == 'thn':
            return None
    else:
        raise ValueError("Unknown model:", model)

def lndensity(epsilon,lnsigmav,lnsigmau,lnmu,mu,alpha=None,model='nhn',cost=False,mpmath=False,approximation=None):
    # Cross-sectional log-densities, one per observation. Firm-level log-densities for models with
    # time-invariant components are obtained from these by the reduction in firm_lndensity().
    if model in ('nhn','ntn','nexp','ng','nnak','nr'):
        if mpmath:
            sigmav = mp.exp(lnsigmav)
            sigmau = mp.exp(lnsigmau)
        else:
            sigmav = np.exp(lnsigmav)
            sigmau = np.exp(lnsigmau)
        if cost:
           s = -1
        else:
           s = 1
        if model in ('nhn','ntn'):
            sigma = np.sqrt(sigmav**2+sigmau**2)
            lambda_ = sigmau/sigmav
            if model == 'nhn':
                return (np.log(2) - np.log(sigma) + norm.logpdf(epsilon/sigma) +
                        norm.logcdf(-s*epsilon*lambda_/sigma))
            elif model == 'ntn':
                return (-np.log(sigma) + norm.logpdf((s*epsilon+mu)/sigma) +
                        norm.logcdf(mu/(lambda_*sigma)-s*epsilon*lambda_/sigma) -
                        norm.logcdf(mu/sigmau))
        elif model == 'nexp':
            return (- lnsigmau + 1/2*(sigmav/sigmau)**2 + s*epsilon/sigmau +
                    norm.logcdf(-s*epsilon/sigmav-sigmav/sigmau))
        elif model in ('ng','nnak'):
            # The densities are D_v(z) exp(z^2/4) exp(-(epsilon/sigma_v)^2/2) times simpler terms. As z -> -infinity
            # (observations far below the frontier relative to sigma_v), log D_v(z) ~ z^2/4, so the three exponents
            # are each of order (epsilon/sigma_v)^2 but nearly cancel; they are combined exactly, using
            # log_pbdv_scaled(v, z) = log D_v(z) - z^2/4:
            #   N-G:   z = s epsilon/sigma_v + sigma_v/sigma_u,
            #          -(epsilon/sigma_v)^2/2 + z^2/2 = s epsilon/sigma_u + (sigma_v/sigma_u)^2/2;
            #   N-NAK: z = s epsilon sigma_u/(sigma_v sqrt(S)), S = 2 mu sigma_v^2 + sigma_u^2,
            #          -(epsilon/sigma_v)^2/2 + z^2/2 = -mu epsilon^2/S.
            # For N-G, z -> +infinity as well when sigma_v is large relative to sigma_u, and the two terms
            # above, each about z^2/2, cancel instead: there the density is written with log_pbdv_tail(v, z) =
            # log D_v(z) + z^2/4 and -(epsilon/sigma_v)^2/2, which tends to the N(0, sigma_v^2) log-density.
            if mpmath == True:
                mu = mp.exp(lnmu)
                epsilon = mp.mpf(epsilon)
                if model == 'ng':
                    z = s*epsilon/sigmav+sigmav/sigmau
                    # (mpmath works to mp.dps digits: z^2/4 must be subtracted at enough extra precision)
                    with mp.workdps(mp.mp.dps + 10 + int(mp.log10(1 + z**2/4))):
                        scaled = mp.log(mp.pcfd(-mu,z)) - z**2/4
                    return mp.mpf((mu-1)*lnsigmav - 1/2*mp.log(2) - 1/2*mp.log(mp.pi)
                                  - mu*lnsigmau + s*epsilon/sigmau + 1/2*mp.power(sigmav/sigmau,2)
                                  + scaled)
                elif model == 'nnak':
                    sigmasq = 2*mu*sigmav**2+sigmau**2
                    z = (s*epsilon*sigmau/sigmav)/mp.sqrt(sigmasq)
                    with mp.workdps(mp.mp.dps + 10 + int(mp.log10(1 + z**2/4))):
                        scaled = mp.log(mp.pcfd(-2*mu,z)) - z**2/4
                    return mp.mpf(mp.loggamma(2*mu) - mp.loggamma(mu) + 1/2*mp.log(2)
                                  - 1/2*mp.log(mp.pi) + mu*lnmu + (2*mu-1)*lnsigmav
                                  - mu*mp.log(sigmasq) - mu*epsilon**2/sigmasq
                                  + scaled)
            else:
                # For |z| <= _PBDV_SCALED_DIRECT, where the terms are moderate and the separate form is accurate,
                # it is kept, so that results there are unchanged to the last bit (the optimiser's path, and so
                # its inverse-Hessian standard errors, are sensitive to rounding); beyond, the combined form
                return _closed_form_by_z(model, epsilon, lnsigmav, lnsigmau, lnmu, s)
        elif model == 'nr':
            # As for N-G and N-NAK, -(epsilon/sigma_v)^2/2 + z^2/2 = -epsilon^2/sigma^2 is combined exactly beyond
            # |z| = _PBDV_SCALED_DIRECT. With g(z) = sqrt(2/pi) exp(-z^2/2) - z erfc(z/sqrt(2)), for z > 0
            # (observations above the frontier), g(z) = exp(-z^2/2) [sqrt(2/pi) - z erfcx(z/sqrt(2))], whose
            # bracket, sqrt(2/pi)(1/z^2 - 3/z^4 + ...), is computed from that expansion for large z
            return _closed_form_by_z(model, epsilon, lnsigmav, lnsigmau, None, s)
    else:
        raise ValueError("Unknown model:", model)

# --- The FFT approximation of the density of E ---
# f_E(x) = (1/2pi) int cf_E(t) exp(-itx) dt is approximated on a grid x_j = lo + j h (j = 0, ..., n - 1)
# by the inverse discrete Fourier transform of cf_E at t_k = 2 pi k/(n h). The discrete transform
# treats f_E as periodic with period L = n h: it gives sum_k f_E(x + kL), so the mass of f_E outside
# [lo, lo + L) wraps round onto the grid from the other end (Stead, 2024). Since f_E is skewed, with
# one long and one short tail, a grid centred on zero puts the long tail's mass on the short tail.
# The grid is therefore placed asymmetrically, from the tails of V and of U:
#   - it covers the residuals (and at least `width` times their range, centred on them) and the
#     range of E outside which the probability is below _FFT_TAIL, taken as the quantiles of V at
#     _FFT_TAIL and 1 - _FFT_TAIL plus, on the inefficiency side, the 1 - _FFT_TAIL quantile of U;
#   - for Student's t and Cauchy noise, whose tails fall like |x|^-(nu+1) (nu = 1 for Cauchy), the
#     quantiles at _FFT_TAIL can be enormous, and no feasible grid makes the wrapped mass negligible.
#     The grid then covers the residuals, the quantiles of V at 1e-3 and 1 - 1e-3 (but no more than
#     _FFT_HEAVY_CORE sigma_v either side: with less than one degree of freedom these quantiles are
#     enormous) and the long tail of U, and the heavy tails are removed from the transform by subtracting a reference
#     distribution whose density and characteristic function are known exactly (_fft_reference):
#         f_E(x) = f_R(x) + (1/2pi) int (cf_E(t) - cf_R(t)) exp(-itx) dt,
#     with R = V + W2, W = -sU and W2 the two-point distribution with the mean, variance and third
#     cumulant of W, so that f_R is a mixture of two shifted noise densities. Since W and W2 share
#     these moments, cf_E - cf_R = cf_V (cf_W - cf_W2) = O(t^4) at t = 0, where cf_V is not smooth,
#     and f_E - f_R falls like |x|^-(nu+5), so little of it wraps round. Only f_E - f_R is
#     transformed; f_R is added back exactly on the grid;
#   - the spacing h is at most sigma_v/_FFT_STEP (f_E varies on the scale of sigma_v near the
#     frontier), and n is the smallest power of 2 (at least 2^points) that covers the grid. If that
#     would be more than _FFT_MAX_POINTS (the grid is then more than _FFT_MAX_POINTS sigma_v/_FFT_STEP
#     long: sigma_u/sigma_v or the range of the residuals relative to sigma_v is very large), an
#     error is raised: a coarser grid does not resolve the noise, the characteristic function has
#     not decayed at the grid's highest frequency, and the transform smears density across the
#     frontier, an error that the round-off bound below does not measure (with h about 100 sigma_v, as
#     sigma_v -> 0, log-likelihoods 170 too high were seen).
# The density is the real part of the inverse transform (from cf_E at t >= 0 only, since f_E is
# real); log f_E is then interpolated to the residuals by Lagrange interpolation through the
# _FFT_INTERPOLATION nearest grid points. (With cubic interpolation, the interpolation error, though
# small, changes quickly as the parameters move the residuals relative to the grid, which spoils
# numerical second derivatives of the log-likelihood, as in standard errors.)
# The grid is lo + j h with lo a multiple m h of h: the transform gives f_E at j h (periodically),
# and the grid's values are these rotated by m places, exactly. (Shifting by the phase factors
# exp(-i t_k lo) instead loses accuracy: their arguments reach thousands of radians, and their
# rounding errors dominated the error far out in the tails.)
# Round-off in the transform limits the accuracy far out in the tails. Its error in f_E is the same
# everywhere on the grid, bounded by the round-off floor
#     B = _FFT_ROUNDOFF eps (|cf(0)| + 2 sum_{k > 0} |cf(t_k)|)/(n h),
# eps being the machine epsilon and cf the characteristic function transformed: the transform's sum
# has terms of these sizes, each rounded to relative accuracy eps. With heavy tails, cf_E - cf_R is
# computed by subtracting quantities of the sizes of cf_E and cf_R, and is rounded to their size, not
# its own: |cf(t_k)| is then |cf_E(t_k)| + |cf_V(t_k)| (|cf_R| <= |cf_V|).
# (In checks, with all models and sigma_u/sigma_v from 0.2 to 20, the error in the far tails was at
# most 1.7 eps (|cf(0)| + ...)/(n h).) The error of ln f_E at a grid point is then at most B/f_E there,
# and that of an interpolated value the sum of these over the interpolation's nodes, weighted by the
# absolute values of the interpolation weights (lndensity_fft with error=True). These bounds depend
# on the parameters through cf and the grid: where B is small relative to f_E, the approximation is
# accurate however far into the tails. With _FFT_TAIL = 1e-15, the probability beyond the grid,
# wrapped round, was as large as the round-off floor near the ends of the grid; with 1e-20 it is
# negligible (the quantiles of U at 1 - _FFT_TAIL are computed from _FFT_TAIL, see _unit_upper_quantile).
#   - estimate() warns if, at the estimates, the bound for any observation exceeds _FFT_LNF_TOLERANCE.
#   - Scores, central differences of ln f_E with steps h_m (score_steps), have errors of at most the
#     bound divided by h_m, so the influence V s_i has errors of at most sum_m (bound_i/h_m) |V_mk|
#     in column k. An influence is reliable where these are at most _FFT_INFLUENCE_TOLERANCE times the
#     largest reliable influence of the column (_fft_unreliable): influence_curve() reports hypothetical
#     residuals at which it is not as NaN, and influence() warns if observations (or firms) are there.
# Each distinct row of parameters (lnsigmav, lnsigmau, lnmu, mu, alpha) has its own grid and transform;
# rows whose grids have the same number of points are transformed together, as the rows of one array.

_FFT_TAIL = 1e-20
_FFT_HEAVY_CORE = 300
_FFT_STEP = 16
_FFT_MAX_POINTS = 2**20
_FFT_INTERPOLATION = 8  # grid points used to interpolate log f_E to each residual
_FFT_ROUNDOFF = 4       # safety factor of the round-off floor (errors in checks were at most 1.7 times eps (...)/(n h))
_FFT_LNF_TOLERANCE = 1e-6        # largest acceptable bound on the error of an observation's ln f_E (see the notes)
_FFT_INFLUENCE_TOLERANCE = 1e-4  # ... and of an influence, relative to the largest reliable influence of its column
_FFT_BATCH = 2**21      # grid points transformed at once (parameter rows times points per row), to limit memory


class FFTGridError(FloatingPointError):
    """
    The FFT grid would need more than _FFT_MAX_POINTS points to resolve the noise at these parameters (see _fft_grid).
    In the optimiser's objective (minuslnlikelihood) such a trial point has log-likelihood -inf, so that the line search
    steps back from it; the trial points stepped back from are counted in _FFT_STEPPED_BACK.
    """


_FFT_STEPPED_BACK = [0, None]   # trial points of the objective at which the FFT grid could not be built, and the last error

def _noise_quantile(model, p, sigmav, alpha=None):
    """Quantile of the noise V of `model` (scale sigma_v) at p."""
    noise = NOISE_DISTRIBUTIONS[model]
    if noise == 'normal':
        return sigmav * scipy.special.ndtri(p)
    if noise == 'logistic':
        return sigmav * (np.log(p) - np.log1p(-p))
    if noise == 'cauchy':
        return sigmav * np.tan(np.pi * (p - 0.5))
    return sigmav * scipy.stats.t.ppf(p, 1 / alpha)

def _heavy_core(model, sigmav, alpha=None):
    """Half-width of the core of heavy-tailed noise on the FFT grid: the smaller of V's 1 - 1e-3 quantile and
    _FFT_HEAVY_CORE sigma_v. For Student's t, the quantile is computed only where it is below the cap (where the cdf
    at the cap is above 1 - 1e-3): scipy's stdtrit is inaccurate for few degrees of freedom (it returns at most
    1e100) and for fewer than about 1e-24 (reached by optimisers' line searches in ln alpha) ends the process."""
    if NOISE_DISTRIBUTIONS[model] != 't':
        return np.minimum(_noise_quantile(model, 1 - 1e-3, sigmav, alpha), _FFT_HEAVY_CORE * sigmav)
    nu = 1 / np.asarray(alpha, dtype=float)
    below = scipy.special.stdtr(nu, _FFT_HEAVY_CORE) > 1 - 1e-3
    quantile = scipy.special.stdtrit(np.where(below, nu, 1.0), 1 - 1e-3)
    return sigmav * np.where(below, np.minimum(quantile, _FFT_HEAVY_CORE), _FFT_HEAVY_CORE)

def _fft_grid(e_lo, e_hi, sigmav, sigmau, shape, model, cost, alpha, points, width):
    """
    Grids for the FFT approximation (see the notes above), one per parameter row: e_lo and e_hi are
    the smallest and largest residuals of the row, and sigmav, sigmau, shape and alpha its
    parameters (arrays, or None for shape and alpha). Returns arrays (lo, h, n).
    """
    noise = NOISE_DISTRIBUTIONS[model]
    s = -1 if cost else 1
    centre, half = 0.5 * (e_lo + e_hi), 0.5 * (e_hi - e_lo)
    lo, hi = np.minimum(e_lo, centre - width * half), np.maximum(e_hi, centre + width * half)
    u_hi = sigmau * _unit_upper_quantile(model, _FFT_TAIL, shape)        # long tail of U
    if noise in ('normal', 'logistic'):
        v_lo = _noise_quantile(model, _FFT_TAIL, sigmav)          # (V is symmetric)
        v_hi = -v_lo
    else:
        v_hi = _heavy_core(model, sigmav, alpha)
        v_lo = -v_hi
    lo = np.minimum(lo, v_lo - (u_hi if s == 1 else 0.0))
    hi = np.maximum(hi, v_hi + (u_hi if s == -1 else 0.0))
    h = sigmav / _FFT_STEP
    length = hi - lo
    # (the exponent is checked before the power is taken: at extreme parameters, e.g. trial points of a line search with
    # sigma_v near 0 or alpha near infinity, it can exceed 62 or be NaN, and the int64 power would overflow)
    exponent = np.maximum(int(points), np.ceil(np.log2(np.maximum(length / h, 1.0))))
    capped = ~(exponent <= np.log2(_FFT_MAX_POINTS))
    if np.any(capped):
        # the grid cannot resolve the noise (see the notes above): reported, not approximated
        worst = np.argmax(np.where(capped, np.nan_to_num(length / sigmav, nan=np.inf), -np.inf))
        raise FFTGridError(
            f"approximation='fft': the grid would need more than {_FFT_MAX_POINTS} points to resolve the noise "
            f"(it spans {float(np.broadcast_to(length, capped.shape)[worst] / np.broadcast_to(sigmav, capped.shape)[worst]):.4g} "
            f"sigma_v, with sigma_u/sigma_v = {float(np.broadcast_to(sigmau / sigmav, capped.shape)[worst]):.4g}): "
            f"sigma_v is too small relative to sigma_u or to the range of the residuals. The estimates may be "
            f"approaching sigma_v = 0, the deterministic frontier (components='U'); otherwise use "
            f"approximation='quadrature' (or, for normal noise, the closed-form density).")
    n = (2**exponent).astype(np.int64)
    lo = lo - 3 * h                # a margin, so that every residual has interpolation points on both sides
    h = (length + 6 * h) / n
    lo = np.floor(lo / h) * h       # a multiple of h, so that the shift of the grid is exact (see the notes)
    return lo, h, n

def _fft_reference(model, lnsigmau, shape, cost):
    """
    Nodes and weights (arrays with a row per parameter row, and two columns) of the two-point
    distribution W2 with the mean, variance and third cumulant of W = -sU (see the notes above):
    with skewness g, the standardised nodes are (g +- sqrt(g^2 + 4))/2.
    """
    s = -1 if cost else 1
    sigmau = np.exp(np.asarray(lnsigmau, dtype=float))
    shapes = np.broadcast_to(np.nan if shape is None else np.asarray(shape, dtype=float), sigmau.shape)
    unique, which = np.unique(shapes, return_inverse=True)
    moments = np.array([unit_inefficiency_moments(model, None if np.isnan(z) else z)[:3] for z in unique])
    mean_z, var_z, third_z = moments[np.ravel(which)].T
    skew = -s * third_z / var_z**1.5
    root = np.sqrt(skew * skew + 4)
    a, b = 0.5 * (skew + root), 0.5 * (skew - root)
    nodes = (-s * sigmau * mean_z)[:, None] + (sigmau * np.sqrt(var_z))[:, None] * np.column_stack([a, b])
    return nodes, np.column_stack([-b / (a - b), a / (a - b)])

def _fft_heavy_logpdf(model, x, lnsigmav, alpha):
    """
    log f_V(x) for Student's t or Cauchy noise, as _noise_logpdf, but with the constant computed once
    per parameter row (lnsigmav and alpha are columns): for Student's t, ln f_V(x) = ln f_V(0) -
    (nu + 1)/2 ln(1 + z^2/nu), z = x/sigma_v.
    """
    if NOISE_DISTRIBUTIONS[model] == 'cauchy':
        return _noise_logpdf(model, x, lnsigmav)
    nu = 1 / alpha
    z = x / np.exp(lnsigmav)
    return _noise_logpdf(model, np.zeros_like(lnsigmav), lnsigmav, alpha) - 0.5 * (nu + 1) * np.log1p(z * z / nu)

def _fft_lndensity_grid(lo, h, n, lnsigmav, lnsigmau, shape, alpha, model, cost):
    """
    log f_E on the grids lo + j h, j = 0, ..., n - 1, of a batch of parameter rows with the same n
    (lo, h, lnsigmav, lnsigmau, shape and alpha are arrays with an element per row; shape and alpha
    may be None): an array with a row per parameter row, floored at log(1e-300) where the
    approximation is not positive, and the round-off floor of each row, the bound on the absolute
    error of f_E on the grid (see the notes above).
    """
    s = -1 if cost else 1
    column = lambda a: None if a is None else np.asarray(a, dtype=float)[:, None]
    t = 2 * np.pi * np.arange(n // 2 + 1)[None, :] / (n * column(h))
    cf_v = noise_cf(t, np.exp(column(lnsigmav)), model, column(alpha))
    cf_error = None
    if inefficiency_model(model) == 'nnak':
        # (with a bound on the rounding error of the Nakagami cf where Tricomi's series or quadrature is used)
        tau = -s * np.exp(column(lnsigmau)) * t
        shapes = np.broadcast_to(np.asarray(shape, dtype=float), tau.shape[:1])
        large = shapes > _NAKAGAMI_CF_MAX_SHAPE
        if np.any(large):
            # tau_k = k dtau on each row: Tricomi's series, the trapezoid rule or quadrature (_nakagami_cf_uniform)
            cf_z = np.empty(tau.shape, dtype=complex)
            cf_error = np.zeros(tau.shape)
            for row in np.flatnonzero(large):
                cf_z[row], cf_error[row] = _nakagami_cf_uniform(float(tau[row, 1]), tau.shape[1], float(shapes[row]))
            if np.any(~large):
                cf_z[~large], cf_error[~large] = _nakagami_cf(tau[~large], shapes[~large][:, None], error=True)
        else:
            cf_z, cf_error = _nakagami_cf(tau, column(shape), error=True)
    else:
        cf_z = unit_inefficiency_cf(model, -s * np.exp(column(lnsigmau)) * t, column(shape))
    phi = cf_v * cf_z
    density = 0.0
    magnitude = np.abs(phi)      # of the terms of the transform's sum, for the round-off floor
    if cf_error is not None and np.any(cf_error > 0):
        # an error e_k in cf(t_k) changes the density by at most (e_0 + 2 sum_{k > 0} e_k)/(n h): counted in the floor
        # as a term e_k/(_FFT_ROUNDOFF eps)
        magnitude = magnitude + np.abs(cf_v) * cf_error / (_FFT_ROUNDOFF * np.finfo(float).eps)
    if NOISE_DISTRIBUTIONS[model] in ('t', 'cauchy'):      # subtract the reference distribution (see the notes above)
        nodes, weights = _fft_reference(model, lnsigmau, shape, cost)
        x = column(lo) + column(h) * np.arange(n)[None, :]
        phi = phi - cf_v * sum(weights[:, [j]] * np.exp(1j * t * nodes[:, [j]]) for j in range(2))
        magnitude = magnitude + np.abs(cf_v)      # cf_E - cf_R is rounded to the size of cf_E and cf_R, |cf_R| <= |cf_V|
        density = sum(weights[:, [j]] * np.exp(_fft_heavy_logpdf(model, x - nodes[:, [j]], column(lnsigmav), column(alpha)))
                      for j in range(2))
    # sum over all k of cf(t_k) exp(-i t_k x_j) = 2 Re sum_{k > 0} ... + cf(0): irfft of the conjugate,
    # at x = j h (j = 0, ..., n - 1, periodically); lo = m h, so the grid lo + j h is these values
    # rotated by m places (exactly, without the phase factors exp(-i t_k lo))
    periodic = np.fft.irfft(np.conj(phi), n, axis=1) / column(h)
    m = np.rint(np.asarray(lo) / np.asarray(h)).astype(np.int64)
    density = density + np.take_along_axis(periodic, (np.arange(n)[None, :] + m[:, None]) % n, axis=1)
    # the round-off floor: _FFT_ROUNDOFF eps (|cf(0)| + 2 sum_{k > 0} |cf(t_k)|)/(n h) (see the notes above)
    magnitude = 2 * np.sum(magnitude, axis=1) - magnitude[:, 0]
    floor = _FFT_ROUNDOFF * np.finfo(float).eps * magnitude / (n * np.asarray(h, dtype=float))
    return np.log(np.maximum(density, 1e-300)), floor

def _interpolate_lagrange(values, lo, h, x, rows=None, points=None, errors=None):
    """
    Lagrange interpolation at x, through the `points` grid points nearest to it (by default
    _FFT_INTERPOLATION), of values given on the grid lo + j h; with `rows`, values has a row per grid,
    and each x (with its own lo and h) is interpolated in its row. With `errors` (bounds on the errors
    of the values, of the same shape), also returns the bound they give on the error of each
    interpolated value: the sum over the nodes of |weight| times the node's error bound.
    """
    points = _FFT_INTERPOLATION if points is None else points
    n = values.shape[-1]
    half = points // 2
    position = (np.asarray(x, dtype=float) - lo) / h
    j = np.clip(np.floor(position).astype(int), half - 1, n - half - 1)
    r = position - j
    offsets = range(1 - half, half + 1)      # the nodes j + m
    out = bound = 0.0
    node = lambda a, m: a[j + m] if rows is None else a[rows, j + m]
    for m in offsets:
        weight = 1.0
        for k in offsets:
            if k != m:
                weight = weight * (r - k) / (m - k)
        out = out + weight * node(values, m)
        if errors is not None:
            bound = bound + np.abs(weight) * node(errors, m)
    return out if errors is None else (out, bound)

def lndensity_fft(epsilon,lnsigmav,lnsigmau,lnmu,mu,epsilonbar=None,alpha=None,model='nhn',cost=False,points=13,width=2,
                  error=False):
    """
    Log-densities of the composed error at epsilon by the FFT approximation (see the notes above).
    lnsigmav, lnsigmau, lnmu, mu and alpha are per observation or scalars (lnmu, mu and alpha may be
    None). Observations with the same parameters share one transform, and the transforms of
    different parameters are computed together (vectorised), in batches of rows with the same number
    of grid points. points: each grid has at least 2^points points. width: the grid covers at least
    width times the range of the residuals. epsilonbar is not used (it is kept so that existing
    calls still work). With error=True, also returns the bound that round-off in the transform
    gives on the absolute error of each log-density (see the notes above).
    """
    epsilon = np.asarray(epsilon, dtype=float)
    n_obs = len(epsilon)
    if alpha is not None and NOISE_DISTRIBUTIONS[model] == 't' and np.any(np.asarray(alpha) == 0):
        # alpha = 0, the normal limit of Student's t noise (e.g. at the boundary point alpha = 0 of the fit sequence):
        # those observations' log-densities are the normal-noise model's, by the same FFT approximation
        zero = np.broadcast_to(np.asarray(alpha, dtype=float), (n_obs,)) == 0
        part = lambda c, rows: c if c is None or np.ndim(c) == 0 else np.broadcast_to(np.asarray(c), (n_obs,))[rows]
        out = np.empty(n_obs)
        bound = np.empty(n_obs) if error else None
        for rows, a_rows, m in ((zero, None, inefficiency_model(model)), (~zero, part(alpha, ~zero), model)):
            if np.any(rows):
                r = lndensity_fft(epsilon[rows], part(lnsigmav, rows), part(lnsigmau, rows), part(lnmu, rows),
                                  part(mu, rows), None, a_rows, m, cost, points, width, error)
                if error:
                    out[rows], bound[rows] = r
                else:
                    out[rows] = r
        return (out, bound) if error else out
    columns = [np.broadcast_to(np.asarray(c, dtype=float), (n_obs,)) for c in
               (lnsigmav, lnsigmau, np.zeros(n_obs) if lnmu is None else lnmu, np.zeros(n_obs) if mu is None else mu,
                np.zeros(n_obs) if alpha is None else alpha)]
    parameters, which = np.unique(np.column_stack(columns), axis=0, return_inverse=True)
    which = np.ravel(which)
    lnsv, lnsu, lnm, m, a = parameters.T
    shape = _fft_shape(model, lnsu, None if lnmu is None else lnm, None if mu is None else m)
    a = None if alpha is None else a
    # the grid of each parameter row covers its residuals
    e_lo, e_hi = np.full(len(parameters), np.inf), np.full(len(parameters), -np.inf)
    np.minimum.at(e_lo, which, epsilon)
    np.maximum.at(e_hi, which, epsilon)
    lo, h, n = _fft_grid(e_lo, e_hi, np.exp(lnsv), np.exp(lnsu), shape, model, cost, a, points, width)
    # one transform per parameter row, done together for rows whose grids have the same number of points
    take = lambda x, rows: None if x is None else x[rows]
    position = np.empty(len(parameters), dtype=int)
    out = np.empty(n_obs)
    bound = np.empty(n_obs) if error else None
    for n_batch in np.unique(n):
        batch_rows = np.flatnonzero(n == n_batch)
        size = max(1, _FFT_BATCH // int(n_batch))
        for start in range(0, len(batch_rows), size):
            rows = batch_rows[start:start + size]
            values, floor = _fft_lndensity_grid(lo[rows], h[rows], int(n_batch), lnsv[rows], lnsu[rows],
                                                take(shape, rows), take(a, rows), model, cost)
            position[rows] = np.arange(len(rows))
            observations = np.flatnonzero(np.isin(which, rows))
            g = which[observations]
            if error:
                # the error of ln f_E on the grid: the floor relative to f_E (to first order)
                out[observations], bound[observations] = _interpolate_lagrange(
                    values, lo[g], h[g], epsilon[observations], position[g], errors=floor[:, None] * np.exp(-values))
            else:
                out[observations] = _interpolate_lagrange(values, lo[g], h[g], epsilon[observations], position[g])
    return (out, bound) if error else out

def _fft_unreliable(values, bounds):
    """
    The rows of influences `values` (units x parameters) that are unreliable, given the bounds on
    their round-off errors (see the notes above): those with a bound above _FFT_INFLUENCE_TOLERANCE
    times the largest reliable influence of the column, a reliable influence being one whose bound is
    at most _FFT_INFLUENCE_TOLERANCE times its own size.
    """
    size = np.abs(values)
    scale = np.max(np.where(bounds <= _FFT_INFLUENCE_TOLERANCE * size, size, 0.0), axis=0)
    return np.any(bounds > _FFT_INFLUENCE_TOLERANCE * scale, axis=1)

# Kept for reference, from the earlier lndensity_fft: other choices of grid, the single-transform
# version, and a first attempt at computing the transforms of all observations in one operation
# (implemented above, with each parameter row's own grid):
#h = (epsilonmax-epsilonmin)/(n-1)
#x = np.linspace(epsilonmin, epsilonmax, n)
#p = np.log(s*np.abs(np.fft.fft(sgn*cf(t,lnsigmav,lnsigmau,lnmu,mu,model=model,cost=cost))))
#cs = scipy.interpolate.interp1d(x,p,kind='linear',fill_value="extrapolate")
#return cs(epsilon)
# p_list = []
# cf_values = np.array([
#    cf(t, lnsigmav[i], lnsigmau[i], lnmu[i], mu[i], model=model, cost=cost)
#    for i in range(len(epsilon))
#])
# Compute FFT for all cf values in one operation
# fft_values = np.fft.fft(sgn * cf_values, axis=1)
# p = np.log(s * np.abs(fft_values))
# Interpolate for all epsilon at once
# interpolators = scipy.interpolate.interp1d(x, p, kind='linear', fill_value="extrapolate", axis=1)
# return interpolators(epsilon)

def meanefficiency(params,model='nhn',lnsigmau_matrix=None,lnmu_matrix=None,mu_matrix=None,p1=0,p2=1,mpmath=False,alpha=None):
    if not isinstance(p2, (list, np.ndarray)):  # Ensure p2 is iterable
        p2 = [p2]
    results = []
    model = inefficiency_model(model)    # mean efficiency depends only on the distribution of U
    if model in ('nhn', 'ntn', 'nexp', 'ng', 'nnak', 'nr','thn'):
        if model in ('nhn', 'nexp', 'nr'):
            if (lnsigmau_matrix is None or np.all(lnsigmau_matrix == lnsigmau_matrix[0])):
                k1 = 1
                sigmau = np.exp(params[-k1])
            else:
                k1 = lnsigmau_matrix.shape[1]
                sigmau = np.exp(lnsigmau_matrix @ params[-k1:])
        elif model in ('ng', 'nnak'):
            if (lnmu_matrix is None or np.all(lnmu_matrix == lnmu_matrix[0])):
                k2 = 1
                mu = np.exp(params[-k2])
            else:
                k2 = lnmu_matrix.shape[1]
                mu = np.exp(lnmu_matrix @ params[-k2:])
            if (lnsigmau_matrix is None or np.all(lnsigmau_matrix == lnsigmau_matrix[0])):
                k1 = 1
                sigmau = np.exp(params[-k1-k2])
            else:
                k1 = lnsigmau_matrix.shape[1]
                sigmau = np.exp(lnsigmau_matrix @ params[-k1-k2:-k2])   # the ln(sigma_u) coefficients
        elif model in ('ntn'):
            if (mu_matrix is None or np.all(mu_matrix == mu_matrix[0])):
                k2 = 1
                mu = params[-k2]
            else:
                k2 = mu_matrix.shape[1]
                mu = mu_matrix @ params[-k2:]
            if (lnsigmau_matrix is None or np.all(lnsigmau_matrix == lnsigmau_matrix[0])):
                k1 = 1
                sigmau = np.exp(params[-k1-k2])
            else:
                k1 = lnsigmau_matrix.shape[1]
                sigmau = np.exp(lnsigmau_matrix @ params[-k1-k2:-k2])   # the ln(sigma_u) coefficients

        for p2_value in p2:
            if p1 == 0 and p2_value == 1:
                if model == 'nhn':
                    results.append(np.exp(sigmau**2 / 2) * scipy.special.erfc(sigmau / np.sqrt(2)))
                elif model == 'nexp':
                    results.append(1 / (1 + sigmau))
                elif model == 'nr':
                    results.append((1 - np.sqrt(np.pi) * sigmau / 2 * np.exp((sigmau / 2)**2) * scipy.special.erfc(sigmau / 2)))
                elif model == 'ntn':
                    # U ~ N+(mu, sigma_u^2): E[exp(-U)] = exp(sigma_u^2/2 - mu) Phi(mu/sigma_u - sigma_u) / Phi(mu/sigma_u),
                    # computed in logs so that large |mu| does not underflow
                    results.append(np.exp(sigmau**2 / 2 - mu + norm.logcdf(mu / sigmau - sigmau)
                                          - norm.logcdf(mu / sigmau)))
                elif model == 'nnak':
                    results.append((2**mu / np.sqrt(np.pi) * scipy.special.gamma(mu + 1/2) *
                                    np.exp(sigmau**2 / (8 * mu)) * 
                                    scipy.special.pbdv(-2 * mu, sigmau / np.sqrt(2 * mu))[0]))
                elif model == 'ng':
                    results.append(1 / (1 + sigmau)**mu)
                elif model == 'thn':
                    results.append(None)
            elif p1 == 0 and 0 < p2_value < 1:
                if model == 'nnak':
                    k = 0
                    meaneff = 0
                    precision = np.finfo(float).eps
                    while True:
                        summand = (1 / scipy.special.factorial(k) * (-sigmau / np.sqrt(mu))**k *
                                   scipy.special.poch(mu, k / 2) *
                                   scipy.special.gammainc(mu + k / 2, scipy.special.gammaincinv(mu, p2_value)) / p2_value)
                        # np.all: sigma_u (and mu) are arrays when they depend on covariates;
                        # the cap on terms guards against a series that never gets that small
                        if np.all(np.abs(summand) < precision) or k > 1000:
                            break
                        meaneff += summand
                        k += 1
                    results.append(meaneff)
                elif model == 'nr':
                    k = 0
                    meaneff = 0
                    precision = np.finfo(float).eps
                    while True:
                        summand = ((-sigmau)**k / scipy.special.factorial(k) * scipy.special.gamma(1 + k / 2) *
                                   scipy.special.gammainc(1 + k / 2, -np.log(1 - p2_value)) / p2_value)
                        # np.all: sigma_u (and mu) are arrays when they depend on covariates;
                        # the cap on terms guards against a series that never gets that small
                        if np.all(np.abs(summand) < precision) or k > 1000:
                            break
                        meaneff += summand
                        k += 1
                    results.append(meaneff)
                elif model == 'nexp':
                    results.append((1 - (1 - p2_value)**(1 + sigmau)) / (p2_value * (1 + sigmau)))
                elif model == 'ng':
                    results.append(scipy.special.gammainc(mu, scipy.special.gammaincinv(mu, p2_value) * (1 + sigmau)) / 
                                   (p2_value * (1 + sigmau)**mu))
                elif model == 'ntn':
                    # U ~ N+(mu, sigma_u^2), a = mu/sigma_u, F_U(q) = p:
                    #   E[exp(-U) | U < q] = exp(sigma_u^2/2 - mu) [Phi(z + sigma_u) - Phi(sigma_u - a)] / (p Phi(a)),
                    #   where Phi(z) = Phi(-a) + p Phi(a), i.e. 1 - Phi(z) = (1 - p) Phi(a).
                    # In erf terms:
                    #   exp(sigma_u^2/2 - mu)
                    #   * [erf(erfinv(p - (1 - p) erf(mu/(sqrt(2) sigma_u))) + sigma_u/sqrt(2))
                    #      - erf((sigma_u^2 - mu)/(sqrt(2) sigma_u))]
                    #   / [p (1 + erf(mu/(sqrt(2) sigma_u)))].
                    # (This corrects two sign errors, (1 + p) for (1 - p) and 1 - erf for 1 + erf in the
                    # denominator, in the expression in Stead (2024).) It is evaluated on the log scale,
                    # using upper-tail probabilities, so that it stays accurate when mu/sigma_u is large
                    # and negative, where the erf form loses all precision.
                    a = mu / sigmau
                    z = -scipy.special.ndtri_exp(np.log1p(-p2_value) + scipy.special.log_ndtr(a))
                    # Phi(z + sigma_u) - Phi(sigma_u - a) = Phi(a - sigma_u) - Phi(-z - sigma_u), with z > -a
                    log_upper = scipy.special.log_ndtr(a - sigmau)
                    log_lower = scipy.special.log_ndtr(-z - sigmau)
                    log_difference = log_upper + np.log(-np.expm1(log_lower - log_upper))
                    results.append(np.exp(sigmau**2 / 2 - mu + log_difference
                                          - np.log(p2_value) - scipy.special.log_ndtr(a)))
                elif model == 'nhn':
                    results.append((np.exp(sigmau**2 / 2) * 
                                    (scipy.special.erf(scipy.special.erfinv(p2_value) + sigmau / np.sqrt(2)) - 
                                     scipy.special.erf(sigmau / (np.sqrt(2)))) / p2_value))
                elif model == 'thn':
                    results.append(None)
            else:
                raise ValueError("Invalid percentiles:", p1, p2_value)

        return np.array(results) if len(results) > 1 else results[0]
    else:
        raise ValueError("Unknown model:", model)
    
def lnlikelihood(params,data,groups=None,model='nhn',cost=False,lnsigmav_matrix=None,lnsigmau_matrix=None,
                 lnmu_matrix=None,mu_matrix=None,alpha=None,mpmath=False,approximation=None,points=13,width=2,
                 uniforms=None):
    # groups: None for a model with components 'VU', or the firm structure (see firm_groups) of a
    # model with time-invariant components, whose firm-level log-likelihood is then returned.
    alpha = _alpha_values(params, alpha)    # estimated degrees of freedom: the last parameters give ln(alpha)
    k1 = data.shape[1]-1
    k2 = lnsigmav_matrix.shape[1]
    k3 = lnsigmau_matrix.shape[1]
    ineff = inefficiency_model(model)   # the shape parameters depend only on the inefficiency distribution
    k4 = (mu_matrix.shape[1] if ineff in ('ntn') else lnmu_matrix.shape[1] if ineff in ('ng','nnak') else 0)
    k = k1 + k2 + k3 + k4
    #params = np.zeros(k)
    y = data[:,0]
    X = data[:,1:k1+1] #remember 1:n is not inclusive of n, so this really gives 1:k
    b = params[0:k1] #see comment above
    epsilon=(y - X @ b)
    d1 = params[k1:k1+k2]
    lnsigmav = (lnsigmav_matrix@d1)
    d2 = params[k1+k2:k1+k2+k3]
    lnsigmau = (lnsigmau_matrix@d2)
    if ineff in ('ntn','ng','nnak'):
        if ineff == 'ntn':
            k4 = mu_matrix.shape[1]
            d3 = params[k1+k2+k3:k1+k2+k3+k4]
            mu = (mu_matrix@d3)
            lnmu = None
        elif ineff in ('ng','nnak'):
            k4 = lnmu_matrix.shape[1]
            mu = None
            d3 = params[k1+k2+k3:k1+k2+k3+k4]
            lnmu = (lnmu_matrix@d3)
    else:
        mu = None
        lnmu = None
    if approximation in NUMERICAL_APPROXIMATIONS:
        return np.sum(_numerical_contributions(epsilon,groups,lnsigmav,lnsigmau,lnmu,mu,alpha,model,cost,
                                               approximation,uniforms,lnsigmau_matrix,d2))
    if groups is not None:
        return np.sum(firm_lndensity(epsilon,groups,lnsigmav,lnsigmau,lnmu,mu,alpha,model,cost,
                                     _scale_base(lnsigmau_matrix,d2,groups)))
    if mpmath == True:
        lndensityarray = np.frompyfunc(lndensity,9,1)   # nine inputs, as passed below
        return np.sum(lndensityarray(epsilon,lnsigmav,lnsigmau,lnmu,mu,alpha,model,cost,mpmath))
    elif approximation == 'fft':
        epsilonbar = np.max(np.abs(epsilon))
        return np.sum(lndensity_fft(epsilon,lnsigmav,lnsigmau,lnmu,mu,epsilonbar,alpha,model,cost,points,width))
    else:
        return np.sum(lndensity(epsilon,lnsigmav,lnsigmau,lnmu,mu,alpha,model,cost,mpmath))

def minuslnlikelihood(params,data,groups=None,model='nhn',cost=False,lnsigmav_matrix=None,lnsigmau_matrix=None,
                      lnmu_matrix=None,mu_matrix=None,alpha=None,mpmath=False,approximation=None,points=13,width=2,
                      uniforms=None):
    try:
        minuslnlikelihood = -lnlikelihood(params,data,groups,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,
                                          mu_matrix,alpha,mpmath,approximation,points,width,uniforms)
    except FFTGridError as error:
        # A trial point at which the FFT grid cannot resolve the noise (e.g. sigma_v near 0, or alpha near infinity, in
        # a long step of a line search): its log-likelihood is taken to be -inf, so that the line search steps back
        # from it. Counted, and reported by estimate() (see _FFT_STEPPED_BACK).
        _FFT_STEPPED_BACK[0] += 1
        _FFT_STEPPED_BACK[1] = error
        return np.inf
    return minuslnlikelihood

# --- Analytic gradients of the closed-form log-likelihoods ------------------------------------------------
# The optimiser otherwise uses forward differences (step about 1.5e-8), which turn rounding errors in the
# log-likelihood into large gradient errors: scipy's pbdv, in the N-G and N-NAK densities, is accurate to about
# 1e-9, so that over thousands of observations the gradients had errors of order one, and fits stopped with a
# loss of precision, or short of the maximum. For the cross-sectional normal-noise models in closed form, the
# gradient is therefore computed analytically: each log-density depends on beta through epsilon, and on the
# coefficients of ln sigma_v, ln sigma_u (and mu for N-TN) through their values, whose derivatives are given
# below. With z the argument of the special function and r(z) = phi(z)/Phi(z):
#   N-HN:  ln f = ln 2 - ln sigma + ln phi(epsilon/sigma) + ln Phi(a), sigma^2 = sigma_v^2 + sigma_u^2,
#          a = -s epsilon sigma_u/(sigma_v sigma);
#   N-EXP: ln f = -ln sigma_u + (sigma_v/sigma_u)^2/2 + s epsilon/sigma_u + ln Phi(b), b = -s epsilon/sigma_v
#          - sigma_v/sigma_u;
#   N-TN:  ln f = -ln sigma + ln phi(w) + ln Phi(q) - ln Phi(mu/sigma_u), w = (s epsilon + mu)/sigma,
#          q = (mu sigma_v/sigma_u - s epsilon sigma_u/sigma_v)/sigma;
#   N-R:   ln f = ln sigma_v - 2 ln sigma - epsilon^2/sigma^2 + ln g(z), sigma^2 = 2 sigma_v^2 + sigma_u^2,
#          z = s epsilon sigma_u/(sigma_v sigma), with g'(z) = -erfc(z/sqrt 2);
#   N-G:   ln f = (mu - 1) ln sigma_v - mu ln sigma_u + s epsilon/sigma_u + (sigma_v/sigma_u)^2/2 + L(-mu, z)
#          + const, z = s epsilon/sigma_v + sigma_v/sigma_u;
#   N-NAK: ln f = (2 mu - 1) ln sigma_v - mu ln S - mu epsilon^2/S + L(-2 mu, z) + const(mu),
#          S = 2 mu sigma_v^2 + sigma_u^2, z = s epsilon sigma_u/(sigma_v sqrt(S));
# with L(v, z) = ln D_v(z) - z^2/4, whose derivative in z is -z + v D_(v-1)(z)/D_v(z), from the recurrence
# D_v'(z) = -z D_v(z)/2 + v D_(v-1)(z). (For N-G, the terms of order z^2 in the derivatives cancel exactly,
# and are left out: see _closed_form_derivatives.) There is no convenient closed form for the derivative of D_v(z) in v,
# so the derivative of the N-G and N-NAK log-densities in ln mu is a central difference (relative step
# _SHAPE_GRADIENT_STEP), of each observation's log-density: its rounding errors are divided by a step about
# 10^4 times the optimiser's. In checks, the gradients agreed with central differences of the log-likelihood
# to about 1e-8 (relative), apart from ln mu at integer orders of pbdv (see _PBDV_INTEGER_NUDGE).
_ANALYTIC_GRADIENT_MODELS = ('nhn', 'nexp', 'ntn', 'nr', 'ng', 'nnak')
_SHAPE_GRADIENT_STEP = 1e-4
GRADIENT_TYPES = ('analytic', 'numerical')     # estimate(gradient=...)
MPMATH_MODELS = ('ng', 'nnak')                  # models with mpmath log-densities (estimate(mpmath=True))


def _mills(x):
    """phi(x)/Phi(x), elementwise, computed in logs (accurate for large negative x)."""
    return np.exp(-x * x / 2 - 0.5 * np.log(2 * np.pi) - scipy.special.log_ndtr(x))


def _closed_form_derivatives(model, epsilon, lnsigmav, lnsigmau, lnmu, mu, s, shape=True):
    """
    The derivatives of the closed-form log-density of each observation (see lndensity) in epsilon, ln sigma_v,
    ln sigma_u and the shape (ln mu for N-G and N-NAK, mu for N-TN; None for the others): see the notes above.
    (With shape=False, the central difference in ln mu of N-G and N-NAK is not computed, and is None.)
    """
    sv, su = np.exp(lnsigmav), np.exp(lnsigmau)
    e = epsilon
    d_shape = None
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        if model == 'nhn':
            sigma2 = sv**2 + su**2
            c = -s * su / (sv * np.sqrt(sigma2))
            a = c * e
            m = _mills(a)
            pv, pu = sv**2 / sigma2, su**2 / sigma2          # d ln sigma / d ln sigma_v, d ln sigma_u
            d_e = -e / sigma2 + m * c
            d_v = -pv + e**2 / sigma2 * pv + m * a * (-1 - pv)
            d_u = -pu + e**2 / sigma2 * pu + m * a * (1 - pu)
        elif model == 'nexp':
            r = sv / su
            b = -s * e / sv - r
            m = _mills(b)
            d_e = s / su - m * s / sv
            d_v = r**2 + m * (s * e / sv - r)
            d_u = -1 - r**2 - s * e / su + m * r
        elif model == 'ntn':
            sigma2 = sv**2 + su**2
            sigma = np.sqrt(sigma2)
            pv, pu = sv**2 / sigma2, su**2 / sigma2
            w = (s * e + mu) / sigma
            A = mu * sv / su - s * e * su / sv
            q = A / sigma
            mq, m0 = _mills(q), _mills(mu / su)
            d_e = -w * s / sigma - mq * s * su / (sv * sigma)
            d_shape = -w / sigma + mq * sv / (su * sigma) - m0 / su
            d_v = -pv + w**2 * pv + mq * ((mu * sv / su + s * e * su / sv) / sigma - q * pv)
            d_u = -pu + w**2 * pu + mq * ((-mu * sv / su - s * e * su / sv) / sigma - q * pu) + m0 * mu / su
        elif model == 'nr':
            S = 2 * sv**2 + su**2
            c = s * su / (sv * np.sqrt(S))
            z = c * e
            G = -np.exp(np.log(2) + scipy.special.log_ndtr(-z) - _log_rayleigh_g(z))     # d ln g / dz
            Sv, Su = 4 * sv**2, 2 * su**2                     # dS/d ln sigma_v, dS/d ln sigma_u
            d_e = -2 * e / S + G * c
            d_v = 1 - Sv / S + e**2 * Sv / S**2 + G * z * (-1 - 0.5 * Sv / S)
            d_u = -Su / S + e**2 * Su / S**2 + G * z * (1 - 0.5 * Su / S)
        elif model in ('ng', 'nnak'):
            m_ = np.exp(lnmu)
            if model == 'ng':
                # (with dL = -z - mu R, R = D_(-mu-1)(z)/D_(-mu)(z), and z = s epsilon/sigma_v + r, the terms of
                # order z^2 cancel exactly, which matters when sigma_v is large relative to sigma_u)
                r = sv / su
                z = s * e / sv + r
                mR = m_ * _pbdv_ratio(-m_, z)
                d_e = -e / sv**2 - mR * s / sv
                d_v = (m_ - 1) + (e / sv)**2 + mR * (s * e / sv - r)
                d_u = -m_ + mR * r
            else:
                S = 2 * m_ * sv**2 + su**2
                c = s * su / (sv * np.sqrt(S))
                z = c * e
                dL = -z - 2 * m_ * _pbdv_ratio(-2 * m_, z)
                Sv, Su = 4 * m_ * sv**2, 2 * su**2
                d_e = -2 * m_ * e / S + dL * c
                d_v = (2 * m_ - 1) - m_ * Sv / S + m_ * e**2 * Sv / S**2 + dL * z * (-1 - 0.5 * Sv / S)
                d_u = -m_ * Su / S + m_ * e**2 * Su / S**2 + dL * z * (1 - 0.5 * Su / S)
            if shape:
                h = _SHAPE_GRADIENT_STEP * np.maximum(1.0, np.abs(lnmu))
                d_shape = (_closed_form_by_z(model, e, lnsigmav, lnsigmau, lnmu + h, s)
                           - _closed_form_by_z(model, e, lnsigmav, lnsigmau, lnmu - h, s)) / (2 * h)
        else:
            raise ValueError("No analytic gradient for model:", model)
    return d_e, d_v, d_u, d_shape


def minuslnlikelihood_gradient(params,data,groups=None,model='nhn',cost=False,lnsigmav_matrix=None,
                               lnsigmau_matrix=None,lnmu_matrix=None,mu_matrix=None,alpha=None,mpmath=False,
                               approximation=None,points=13,width=2,uniforms=None):
    """
    The gradient of minuslnlikelihood (same arguments) for a cross-sectional normal-noise model in closed form
    (see _analytic_gradient; the notes above give the derivatives).
    """
    X, d_e, d_v, d_u, d_shape, shape_matrix = _closed_form_parts(params, data, model, cost, lnsigmav_matrix,
                                                                lnsigmau_matrix, lnmu_matrix, mu_matrix)
    parts = [-(X.T @ d_e), lnsigmav_matrix.T @ d_v, lnsigmau_matrix.T @ d_u]
    if shape_matrix is not None:
        parts.append(shape_matrix.T @ d_shape)
    return -np.concatenate(parts)


def _closed_form_parts(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix):
    """The regressors, the derivatives of each observation's log-density (see _closed_form_derivatives) and the
    design matrix of the shape (None if the model has none), at the parameters params."""
    X, epsilon, lnsigmav, lnsigmau, lnmu, mu, shape_matrix, s = _closed_form_inputs(
        params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix)
    d_e, d_v, d_u, d_shape = _closed_form_derivatives(model, epsilon, lnsigmav, lnsigmau, lnmu, mu, s)
    return X, d_e, d_v, d_u, d_shape, shape_matrix


def _closed_form_inputs(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix):
    """The regressors, residuals, ln sigma_v, ln sigma_u, ln mu (N-G, N-NAK) or mu (N-TN), the design matrix of
    the shape (None if the model has none) and s, at the parameters params."""
    k1 = data.shape[1] - 1
    k2, k3 = lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]
    X = data[:, 1:k1+1]
    epsilon = data[:, 0] - X @ params[0:k1]
    lnsigmav = lnsigmav_matrix @ params[k1:k1+k2]
    lnsigmau = lnsigmau_matrix @ params[k1+k2:k1+k2+k3]
    lnmu = mu = None
    shape_matrix = None
    if model in ('ng', 'nnak'):
        shape_matrix = lnmu_matrix
        lnmu = lnmu_matrix @ params[k1+k2+k3:k1+k2+k3+lnmu_matrix.shape[1]]
    elif model == 'ntn':
        shape_matrix = mu_matrix
        mu = mu_matrix @ params[k1+k2+k3:k1+k2+k3+mu_matrix.shape[1]]
    s = -1 if cost else 1
    return X, epsilon, lnsigmav, lnsigmau, lnmu, mu, shape_matrix, s


def closed_form_scores(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix=None,
                       mu_matrix=None):
    """
    n x k matrix of the derivatives of each observation's log-density with respect to each parameter, analytic
    (see the notes above), for a cross-sectional normal-noise model in closed form (_ANALYTIC_GRADIENT_MODELS):
    the analytic counterpart of numerical_scores (to which its rows sum, minus minuslnlikelihood_gradient).
    """
    params = np.asarray(params, dtype=float)
    X, d_e, d_v, d_u, d_shape, shape_matrix = _closed_form_parts(params, data, model, cost, lnsigmav_matrix,
                                                                lnsigmau_matrix, lnmu_matrix, mu_matrix)
    columns = [-X * d_e[:, None], lnsigmav_matrix * d_v[:, None], lnsigmau_matrix * d_u[:, None]]
    if shape_matrix is not None:
        columns.append(shape_matrix * d_shape[:, None])
    return np.hstack(columns)


# --- Analytic Hessians of the closed-form log-likelihoods ---------------------------------------------------
# The second derivatives of each observation's log-density in (epsilon, ln sigma_v, ln sigma_u, shape), as the
# first derivatives above: each log-density is an elementary part plus terms G(z), whose second derivatives
# are G''(z) z_i z_j + G'(z) z_ij. With G = ln Phi, G'' = -r(z)(z + r(z)), r(z) = phi(z)/Phi(z); for N-R, with
# g(z) as above, (ln g)'' = 2 phi(z)/g(z) - ((ln g)')^2; for N-G and N-NAK, L(v, z) = ln D_v(z) - z^2/4 has
# L'' = -1 + v R'(z), R = D_(v-1)(z)/D_v(z), and from the recurrences of D_v (see above) R satisfies
#     R' = z R - 1 - v R^2.
# N-HN, N-R and N-NAK share a form: S = alpha sigma_v^2 + beta sigma_u^2 (sigma^2, 2 sigma_v^2 + sigma_u^2,
# 2 mu sigma_v^2 + sigma_u^2), the elementary part kappa ln sigma_v - w ln S - w epsilon^2/S, and z = c epsilon,
# c proportional to sigma_u/(sigma_v sqrt(S)); with A = d ln S/d ln sigma_v and B = d ln S/d ln sigma_u
# (A + B = 2), dA/d ln sigma_v = 2A - A^2, dA/d ln sigma_u = -AB, dB/d ln sigma_u = 2B - B^2. N-G's are
# those of its first derivatives in the form without terms of order z^2 (see _closed_form_derivatives).
# There is no convenient closed form for derivatives in mu of D_v(z), so for N-G and N-NAK the cross
# derivatives with ln mu are central differences in ln mu of the analytic first derivatives (relative step
# _SHAPE_GRADIENT_STEP), and that in ln mu twice a second difference of the log-density (relative step
# _SHAPE_HESSIAN_STEP, larger, as the rounding error of a second difference is divided by the step squared).
_SHAPE_HESSIAN_STEP = 1e-3
_HESSIAN_VARIABLES = ('e', 'v', 'u', 'shape')


def _pair(p, q):
    """The key of the second derivative in variables p and q (in the order of _HESSIAN_VARIABLES)."""
    return (p, q) if _HESSIAN_VARIABLES.index(p) <= _HESSIAN_VARIABLES.index(q) else (q, p)


def _add_composite(H, g1, g2, z1, z2):
    """Adds the second derivatives of G(z), g2 z_i z_j + g1 z_ij, to H; g1, g2 are G' and G'', z1 and z2 the
    first and second derivatives of z (dicts keyed by variable and by pair; missing ones zero)."""
    keys = [k for k in _HESSIAN_VARIABLES if k in z1]
    for i, p in enumerate(keys):
        for q in keys[i:]:
            key = _pair(p, q)
            H[key] = H.get(key, 0.0) + g2 * z1[p] * z1[q] + g1 * z2.get(key, 0.0)


def _s_form(H, e, A, B, K, w, c, g1, g2):
    """Adds the second derivatives of -w ln S - w epsilon^2 K (K = 1/S) and of G(z), z = c epsilon (the form
    shared by N-HN, N-R and N-NAK; see the notes above), to H."""
    terms = {('e', 'e'): -2 * w * K, ('e', 'v'): 2 * w * e * A * K, ('e', 'u'): 2 * w * e * B * K,
             ('v', 'v'): -w * (2 * A - A**2) - w * e**2 * (2 * A**2 - 2 * A) * K,
             ('v', 'u'): w * A * B - 2 * w * e**2 * A * B * K,
             ('u', 'u'): -w * (2 * B - B**2) - w * e**2 * (2 * B**2 - 2 * B) * K}
    for key, value in terms.items():
        H[key] = H.get(key, 0.0) + value
    ca, cb = c * (-1 - A / 2), c * (1 - B / 2)
    caa = c * ((1 + A / 2)**2 - (2 * A - A**2) / 2)
    cab = c * ((-1 - A / 2) * (1 - B / 2) + A * B / 2)
    cbb = c * ((1 - B / 2)**2 - (2 * B - B**2) / 2)
    _add_composite(H, g1, g2, {'e': c, 'v': e * ca, 'u': e * cb},
                   {('e', 'v'): ca, ('e', 'u'): cb, ('v', 'v'): e * caa, ('v', 'u'): e * cab, ('u', 'u'): e * cbb})


def _closed_form_second_derivatives(model, epsilon, lnsigmav, lnsigmau, lnmu, mu, s):
    """
    The second derivatives of the closed-form log-density of each observation in epsilon ('e'), ln sigma_v
    ('v'), ln sigma_u ('u') and the shape ('shape': ln mu for N-G and N-NAK, mu for N-TN), as a dict keyed by
    pairs of these (see _pair): see the notes above.
    """
    sv, su = np.exp(lnsigmav), np.exp(lnsigmau)
    e = epsilon
    H = {}
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        if model in ('nhn', 'nr', 'nnak'):
            m_ = np.exp(lnmu) if model == 'nnak' else None
            alpha = {'nhn': 1.0, 'nr': 2.0, 'nnak': None}[model]
            alpha = 2 * m_ if model == 'nnak' else alpha
            S = alpha * sv**2 + su**2
            A, B, K = 2 * alpha * sv**2 / S, 2 * su**2 / S, 1 / S
            c = (-s if model == 'nhn' else s) * su / (sv * np.sqrt(S))
            z = c * e
            if model == 'nhn':
                lam = _mills(z)
                g1, g2, w = lam, -lam * (z + lam), 0.5
            elif model == 'nr':
                lng = _log_rayleigh_g(z)
                g1 = -np.exp(np.log(2) + scipy.special.log_ndtr(-z) - lng)
                g2 = np.exp(np.log(2) - z * z / 2 - 0.5 * np.log(2 * np.pi) - lng) - g1**2
                w = 1.0
            else:
                R = _pbdv_ratio(-2 * m_, z)
                g1, g2, w = -z - 2 * m_ * R, -1 - 2 * m_ * (z * R - 1 + 2 * m_ * R**2), m_
            _s_form(H, e, A, B, K, w, c, g1, g2)
        elif model == 'nexp':
            r, u1 = sv / su, s * e / sv
            for key, value in {('e', 'u'): -s / su, ('v', 'v'): 2 * r**2, ('v', 'u'): -2 * r**2,
                               ('u', 'u'): 2 * r**2 + s * e / su}.items():
                H[key] = value
            b = -u1 - r
            lam = _mills(b)
            _add_composite(H, lam, -lam * (b + lam), {'e': -s / sv, 'v': u1 - r, 'u': r},
                           {('e', 'v'): s / sv, ('v', 'v'): -u1 - r, ('v', 'u'): r, ('u', 'u'): -r})
        elif model == 'ntn':
            S = sv**2 + su**2
            A, B = 2 * sv**2 / S, 2 * su**2 / S
            J = 1 / np.sqrt(S)
            Ja, Jb = -A / 2 * J, -B / 2 * J
            Jaa, Jab, Jbb = (0.75 * A**2 - A) * J, 0.75 * A * B * J, (0.75 * B**2 - B) * J
            # -ln S/2
            for key, value in {('v', 'v'): -(2 * A - A**2) / 2, ('v', 'u'): A * B / 2,
                               ('u', 'u'): -(2 * B - B**2) / 2}.items():
                H[key] = value
            # -w^2/2, w = (s epsilon + mu) J
            n = s * e + mu
            w = n * J
            w1 = {'e': s * J, 'shape': J, 'v': n * Ja, 'u': n * Jb}
            w2 = {('e', 'v'): s * Ja, ('e', 'u'): s * Jb, ('v', 'shape'): Ja, ('u', 'shape'): Jb,
                  ('v', 'v'): n * Jaa, ('v', 'u'): n * Jab, ('u', 'u'): n * Jbb}
            _add_composite(H, -w, -1.0, w1, w2)
            # ln Phi(q), q = M J, M = mu r - s epsilon / r, r = sigma_v/sigma_u
            r = sv / su
            M = mu * r - s * e / r
            M1 = {'e': -s / r, 'shape': r, 'v': mu * r + s * e / r, 'u': -mu * r - s * e / r}
            M2 = {('e', 'v'): s / r, ('e', 'u'): -s / r, ('v', 'shape'): r, ('u', 'shape'): -r,
                  ('v', 'v'): mu * r - s * e / r, ('v', 'u'): -mu * r + s * e / r, ('u', 'u'): mu * r - s * e / r}
            Jd = {'v': Ja, 'u': Jb}
            Jdd = {('v', 'v'): Jaa, ('v', 'u'): Jab, ('u', 'u'): Jbb}
            q = M * J
            q1 = {k: M1[k] * J + M * Jd.get(k, 0.0) for k in M1}
            q2 = {}
            keys = [k for k in _HESSIAN_VARIABLES if k in M1]
            for i, p in enumerate(keys):
                for t in keys[i:]:
                    key = _pair(p, t)
                    q2[key] = (M2.get(key, 0.0) * J + M1[p] * Jd.get(t, 0.0) + M1[t] * Jd.get(p, 0.0)
                               + M * Jdd.get(key, 0.0))
            lam = _mills(q)
            _add_composite(H, lam, -lam * (q + lam), q1, q2)
            # -ln Phi(mu/sigma_u)
            t = mu / su
            lam0 = _mills(t)
            _add_composite(H, -lam0, lam0 * (t + lam0), {'shape': 1 / su, 'u': -t},
                           {('u', 'shape'): -1 / su, ('u', 'u'): t})
        elif model == 'ng':
            m_ = np.exp(lnmu)
            r, u1 = sv / su, s * e / sv
            z = u1 + r
            R = _pbdv_ratio(-m_, z)
            Q, mRp = m_ * R, m_ * (z * R - 1 + m_ * R**2)
            H[('e', 'e')] = -(1 + mRp) / sv**2
            H[('e', 'v')] = 2 * e / sv**2 - (s / sv) * (mRp * (r - u1) - Q)
            H[('e', 'u')] = (s / sv) * mRp * r
            H[('v', 'v')] = -2 * u1**2 - mRp * (u1 - r)**2 - Q * z
            H[('v', 'u')] = -mRp * r * (u1 - r) + Q * r
            H[('u', 'u')] = -mRp * r**2 - Q * r
        else:
            raise ValueError("No analytic Hessian for model:", model)
        if model in ('ng', 'nnak'):
            h = _SHAPE_GRADIENT_STEP * np.maximum(1.0, np.abs(lnmu))
            up = _closed_form_derivatives(model, e, lnsigmav, lnsigmau, lnmu + h, None, s, shape=False)
            down = _closed_form_derivatives(model, e, lnsigmav, lnsigmau, lnmu - h, None, s, shape=False)
            for key, a, b in zip(('e', 'v', 'u'), up[:3], down[:3]):
                H[(key, 'shape')] = (a - b) / (2 * h)
            h2 = _SHAPE_HESSIAN_STEP * np.maximum(1.0, np.abs(lnmu))
            H[('shape', 'shape')] = (_closed_form_by_z(model, e, lnsigmav, lnsigmau, lnmu + h2, s)
                                     - 2 * _closed_form_by_z(model, e, lnsigmav, lnsigmau, lnmu, s)
                                     + _closed_form_by_z(model, e, lnsigmav, lnsigmau, lnmu - h2, s)) / h2**2
    return H


def closed_form_hessian(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix=None,
                        mu_matrix=None):
    """
    The Hessian of the log-likelihood (k x k) of a cross-sectional normal-noise model in closed form
    (_ANALYTIC_GRADIENT_MODELS), from the analytic second derivatives of each observation's log-density (see
    the notes above): sum_i J_i' H_i J_i, J_i the derivatives of (epsilon, ln sigma_v, ln sigma_u, shape) in the
    parameters.
    """
    params = np.asarray(params, dtype=float)
    X, epsilon, lnsigmav, lnsigmau, lnmu, mu, shape_matrix, s = _closed_form_inputs(
        params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix)
    H = _closed_form_second_derivatives(model, epsilon, lnsigmav, lnsigmau, lnmu, mu, s)
    blocks = {'e': -X, 'v': lnsigmav_matrix, 'u': lnsigmau_matrix}
    if shape_matrix is not None:
        blocks['shape'] = shape_matrix
    names = [k for k in _HESSIAN_VARIABLES if k in blocks]
    sizes = [blocks[k].shape[1] for k in names]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    n = epsilon.shape[0]
    out = np.zeros((starts[-1], starts[-1]))
    for i, p in enumerate(names):
        for j, q in enumerate(names):
            h = np.broadcast_to(H.get(_pair(p, q), 0.0), (n,))
            out[starts[i]:starts[i + 1], starts[j]:starts[j + 1]] = (blocks[p] * h[:, None]).T @ blocks[q]
    return out


def minuslnlikelihood_hessian(params,data,groups=None,model='nhn',cost=False,lnsigmav_matrix=None,
                              lnsigmau_matrix=None,lnmu_matrix=None,mu_matrix=None,*args):
    """The Hessian of minuslnlikelihood (same arguments; the rest are unused) for a cross-sectional normal-noise
    model in closed form: minus closed_form_hessian."""
    return -closed_form_hessian(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix)


def _analytic_gradient(model, groups, approximation, mpmath, algorithm, gradient='analytic'):
    """
    minuslnlikelihood_gradient where the log-likelihood is a cross-sectional normal-noise model in closed form
    (as lnlikelihood computes it: no groups, approximation, or mpmath), the algorithm uses gradients and
    gradient (estimate's option) is 'analytic'; else None (the optimiser's finite differences).
    """
    if (gradient == 'analytic' and model in _ANALYTIC_GRADIENT_MODELS and groups is None and not mpmath
            and approximation not in NUMERICAL_APPROXIMATIONS and approximation != 'fft'
            and str(algorithm).upper() in _GRADIENT_ALGORITHMS):
        return minuslnlikelihood_gradient
    return None

def _analytic_derivatives(model, groups, approximation, mpmath, gradient='analytic'):
    """
    (closed_form_scores, closed_form_hessian) where the log-likelihood is a cross-sectional normal-noise model
    in closed form (no groups, approximation or mpmath) and gradient (estimate's option) is 'analytic', for
    the standard errors, influence functions and the check of the fit (_newton_check); else None (numerical).
    """
    if (gradient == 'analytic' and model in _ANALYTIC_GRADIENT_MODELS and groups is None and not mpmath
            and approximation not in NUMERICAL_APPROXIMATIONS and approximation != 'fft'):
        return closed_form_scores, closed_form_hessian
    return None

def _numerical_contributions(epsilon, groups, lnsigmav, lnsigmau, lnmu, mu, alpha, model, cost, method, uniforms,
                             lnsigmau_matrix, coefficients):
    """Per-unit log-likelihood contributions by quadrature or simulation (see numerical_lndensity)."""
    n = np.shape(epsilon)
    lnsigmav, lnsigmau = np.broadcast_to(lnsigmav, n), np.broadcast_to(lnsigmau, n)
    if groups is not None:
        base = np.broadcast_to(_scale_base(lnsigmau_matrix, coefficients, groups), n)
        lnmu_g, tau_g = _firm_shape(groups, base, lnmu, mu, model)
        shape = np.exp(lnmu_g) if lnmu_g is not None else tau_g
    else:
        shape = (np.exp(np.broadcast_to(lnmu, n)) if lnmu is not None else
                 np.broadcast_to(mu, n) / np.exp(lnsigmau) if mu is not None else None)
    return numerical_lndensity(epsilon, lnsigmav, lnsigmau, shape, model, cost, method, groups, uniforms, alpha)

# --- Clustered standard errors ---------------------------------------------------------------

def loglik_contributions(params,data,groups=None,model='nhn',cost=False,lnsigmav_matrix=None,lnsigmau_matrix=None,
                         lnmu_matrix=None,mu_matrix=None,alpha=None,approximation=None,uniforms=None,points=13,width=2,
                         error=False):
    """
    Log-likelihood contribution of each independent unit: each observation for a
    model with components 'VU', each firm for a model with time-invariant components (groups
    given). Sums to lnlikelihood(). points and width are for approximation='fft' (see lndensity_fft);
    with approximation='fft' and error=True, returns instead the bound on the round-off error of each
    contribution (see lndensity_fft).
    """
    alpha = _alpha_values(params, alpha)
    k1, k2, k3 = data.shape[1] - 1, lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]
    epsilon = data[:, 0] - data[:, 1:k1+1] @ params[0:k1]
    lnsigmav = lnsigmav_matrix @ params[k1:k1+k2]
    lnsigmau = lnsigmau_matrix @ params[k1+k2:k1+k2+k3]
    lnmu = mu = None
    if inefficiency_model(model) == 'ntn':
        mu = mu_matrix @ params[k1+k2+k3:k1+k2+k3+mu_matrix.shape[1]]
    elif inefficiency_model(model) in ('ng', 'nnak'):
        lnmu = lnmu_matrix @ params[k1+k2+k3:k1+k2+k3+lnmu_matrix.shape[1]]
    if approximation in NUMERICAL_APPROXIMATIONS:
        return _numerical_contributions(epsilon, groups, lnsigmav, lnsigmau, lnmu, mu, alpha, model, cost, approximation,
                                        uniforms, lnsigmau_matrix, params[k1+k2:k1+k2+k3])
    if groups is not None:
        return firm_lndensity(epsilon, groups, lnsigmav, lnsigmau, lnmu, mu, alpha, model, cost,
                              _scale_base(lnsigmau_matrix, params[k1+k2:k1+k2+k3], groups))
    if approximation == 'fft':
        values = lndensity_fft(epsilon, lnsigmav, lnsigmau, lnmu, mu, None, alpha, model, cost, points, width, error)
        return values[1] if error else values
    return np.broadcast_to(lndensity(epsilon, lnsigmav, lnsigmau, lnmu, mu, alpha, model, cost), epsilon.shape)

def _lnl_numerical_error(params, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix, alpha,
                         approximation, uniforms, points, width):
    """
    A bound on the numerical error in comparing two log-likelihoods of these data near params (used by the fit
    sequence to compare an interior fit with a boundary point): the rounding of the two sums of n contributions,
    each at most (n - 1)(eps/2) sum_i |l_i| (Higham's bound for recursive summation, to first order), so together
    about n eps sum_i |l_i|, and, with approximation='fft',
    the bound on the FFT approximation's error in each contribution (see lndensity_fft). Errors of quadrature and
    simulation are not included (they have no computed bound).
    """
    method = approximation if approximation == 'fft' or approximation in NUMERICAL_APPROXIMATIONS else None
    try:
        with np.errstate(all='ignore'):
            l = np.asarray(loglik_contributions(params, data, None, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                                lnmu_matrix, mu_matrix, alpha, method, uniforms, points, width),
                           dtype=float)
            error = l.size * np.finfo(float).eps * np.sum(np.abs(l))
            if approximation == 'fft':
                error += np.sum(loglik_contributions(params, data, None, model, cost, lnsigmav_matrix,
                                                     lnsigmau_matrix, lnmu_matrix, mu_matrix, alpha, 'fft', None,
                                                     points, width, error=True))
    except (FloatingPointError, ValueError, ZeroDivisionError):
        return 0.0          # (no bound: the comparison is then exact, as before)
    return float(error) if np.isfinite(error) else 0.0

def score_steps(params):
    """The steps of the central differences of numerical_scores, one per parameter."""
    return np.finfo(float).eps ** (1 / 3) * np.maximum(1.0, np.abs(np.asarray(params, dtype=float)))

def numerical_scores(contributions, params):
    """
    n x k matrix of the derivatives of each unit's log-likelihood contribution with respect
    to each parameter, by central differences (step proportional to max(1, |parameter|)).
    """
    params = np.asarray(params, dtype=float)
    scores = np.empty((np.size(contributions(params)), params.size))
    for j, h in enumerate(score_steps(params)):
        up, down = params.copy(), params.copy()
        up[j] += h
        down[j] -= h
        scores[:, j] = (contributions(up) - contributions(down)) / (up[j] - down[j])
    return scores

def cluster_vcov(contributions, params, clusters, scores=None, hessian=None):
    """
    Cluster-robust ("sandwich") covariance matrix of maximum likelihood estimates,
        V = G/(G-1) * H^-1 (sum_g s_g s_g') H^-1,
    where H is the Hessian of the log-likelihood at the estimates, s_g is the sum over the units
    in cluster g of their score vectors, and G is the number of clusters (the small-sample factor
    used by Stata for maximum likelihood estimators).

    contributions: function returning the vector of per-unit log-likelihood contributions.
    clusters: one cluster code (0, ..., G-1) per unit. scores, hessian: the units' scores and the
    Hessian, if known (analytic: closed_form_scores, closed_form_hessian); by default numerical
    (numerical_scores, and approx_hess3 of the log-likelihood). Returns (V, G).
    """
    from statsmodels.tools.numdiff import approx_hess3
    clusters = np.asarray(clusters)
    G = int(clusters.max()) + 1
    if G < 2:
        raise ValueError("Clustered standard errors need at least two clusters.")
    if scores is None:
        scores = numerical_scores(contributions, params)
    cluster_scores = np.zeros((G, scores.shape[1]))
    np.add.at(cluster_scores, clusters, scores)
    if hessian is None:
        hessian = approx_hess3(np.asarray(params, dtype=float), lambda p: np.sum(contributions(p)))
    bread = np.linalg.inv(-hessian)
    V = G / (G - 1) * bread @ (cluster_scores.T @ cluster_scores) @ bread
    return (V + V.T) / 2, G

VCOV_TYPES = (None, 'hessian')

def hessian_vcov(loglikelihood, params, hessian=None):
    """
    Covariance matrix of maximum likelihood estimates from the inverse of the Hessian of the
    log-likelihood at the estimates, V = (-H)^-1: `hessian` if given (analytic:
    closed_form_hessian), else numerical, of `loglikelihood` (which returns the total
    log-likelihood). If H is not negative definite (e.g. the optimiser stopped away from a
    maximum), a warning is given and variances that are not positive are set to NaN.
    """
    import warnings
    from statsmodels.tools.numdiff import approx_hess3
    if hessian is None:
        hessian = approx_hess3(np.asarray(params, dtype=float), loglikelihood)
    V = np.linalg.inv(-(hessian + hessian.T) / 2)
    if np.any(np.linalg.eigvalsh(-(hessian + hessian.T) / 2) <= 0):
        warnings.warn("The Hessian is not negative definite at the estimates, so the standard errors "
                      "are unreliable (the optimiser may not have reached a maximum).", RuntimeWarning, stacklevel=3)
        bad = np.diag(V) <= 0
        V[bad, :] = np.nan
        V[:, bad] = np.nan
    return V

# --- Error components and models with time-invariant components ----------------------------
#
# FronPy's models are special cases of the four-component model
#     E_it = V_it - s U_it + H_i - s W_i,
# with V noise, U time-varying inefficiency, H time-invariant heterogeneity and W time-invariant
# inefficiency, chosen with the `components` option of estimate(). Implemented so far:
#   'VU' (the default): cross-sectional models, or pooled models on panel data.
#   'VW': W_it = sigma_w_it * w_i, with a single draw w_i per firm from the inefficiency
#         distribution (unit scale, time-invariant shape). Inefficiency is time-invariant (as in
#         Pitt and Lee, 1981) when sigma_w is constant within firms, and scaled over time by the
#         time-varying covariates in sigma_w otherwise (e.g. Battese and Coelli, 1992, with the
#         covariate t - T, T being the last period of the panel).
# The firm-level log-density depends on the noise distribution: normal noise uses the reduction
# in _firm_reduction_normal(); other noise distributions are added in firm_lndensity() and
# firm_efficiency().

COMPONENTS = {'V': 'noise', 'U': 'time-varying inefficiency', 'H': 'time-invariant heterogeneity',
              'W': 'time-invariant inefficiency'}
IMPLEMENTED_COMPONENTS = ('VU', 'VW', 'U')     # 'U': the deterministic frontiers (DETERMINISTIC_MODELS)

# Model codes: the first letter(s) give the noise distribution, the rest the inefficiency
# distribution. The models with normal noise:
NORMAL_MODELS = ('nhn', 'ntn', 'nexp', 'ng', 'nnak', 'nr')
# Non-normal noise distributions, by the prefix of their model codes. sigma_v is the scale parameter
# of each (for Student's t, also with 1/alpha degrees of freedom, alpha fixed or estimated).
NOISE_PREFIXES = {'t': 't', 'l': 'logistic', 'c': 'cauchy'}
NOISE_NAMES = {'normal': 'normal', 't': "Student's t", 'logistic': 'logistic', 'cauchy': 'Cauchy'}
# Each model with non-normal noise, and the model with normal noise and the same inefficiency
# distribution (the same parameters, apart from alpha for Student's t). Everything that depends only
# on the distribution of inefficiency (its parameters, starting values, mean efficiency, f_Z, ...) is
# shared with that model.
_INEFFICIENCY_SUFFIXES = {'hn': 'nhn', 'tn': 'ntn', 'exp': 'nexp', 'g': 'ng', 'nak': 'nnak', 'r': 'nr'}
NON_NORMAL_MODELS = {prefix + suffix: normal for prefix in NOISE_PREFIXES
                     for suffix, normal in _INEFFICIENCY_SUFFIXES.items()}
T_MODELS = {code: normal for code, normal in NON_NORMAL_MODELS.items() if code.startswith('t')}   # Student's t noise
# Noise distribution of each model
NOISE_DISTRIBUTIONS = {**{m: 'normal' for m in NORMAL_MODELS},
                       **{code: NOISE_PREFIXES[code[0]] for code in NON_NORMAL_MODELS}}
MODELS = NORMAL_MODELS + tuple(NON_NORMAL_MODELS)
# Deterministic frontiers (components='U': no noise), by the code of their inefficiency distribution, and
# the normal-noise model with the same inefficiency distribution (see _estimate_deterministic)
DETERMINISTIC_MODELS = {'hn': 'nhn', 'tn': 'ntn', 'exp': 'nexp', 'g': 'ng', 'nak': 'nnak', 'r': 'nr'}

def inefficiency_model(model):
    """The normal-noise model with the same inefficiency distribution as `model` (e.g. 'tg' -> 'ng', 'lhn' -> 'nhn',
    'hn' -> 'nhn')."""
    return NON_NORMAL_MODELS.get(model, DETERMINISTIC_MODELS.get(model, model))


class AlphaEquation:
    """
    For Student's t noise with estimated degrees of freedom: ln(alpha) = matrix @ delta_alpha, with
    alpha = 1/(degrees of freedom) and delta_alpha the last matrix.shape[1] elements of the parameter
    vector. Passed as the `alpha` argument of the likelihood functions in place of a fixed value.
    """
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)

    @property
    def k(self):
        return self.matrix.shape[1]


def _alpha_values(params, alpha):
    """alpha for the likelihood: the fixed value, or, with an AlphaEquation, exp(ln alpha) per observation."""
    if isinstance(alpha, AlphaEquation):
        return np.exp(alpha.matrix @ np.asarray(params, dtype=float)[-alpha.k:])
    return alpha

def normalise_components(components):
    """
    Normalise the `components` option of estimate() ('vw', 'W+V', ... -> 'VW'). Raises
    ValueError for unknown or repeated letters or a model without noise (V) other than 'U' (the
    deterministic frontiers), and NotImplementedError for combinations that are not implemented yet.
    """
    if not isinstance(components, str):
        raise ValueError(f"components must be a string such as 'VU' or 'VW'; got {components!r}")
    letters = components.upper().replace('+', '').replace(' ', '')
    if not letters or set(letters) - set(COMPONENTS):
        raise ValueError(f"components must be made up of V, U, H and W (e.g. 'VU' or 'VW'); got {components!r}")
    if len(set(letters)) != len(letters):
        raise ValueError(f"components repeats a component: {components!r}")
    if 'V' not in letters and letters != 'U':
        raise ValueError("components must include V (noise), apart from components='U', the deterministic frontier.")
    canonical = ''.join(c for c in 'VUHW' if c in letters)
    if canonical not in IMPLEMENTED_COMPONENTS:
        raise NotImplementedError(
            f"Models with error components {'+'.join(canonical)} are not available yet; available: "
            + ", ".join('+'.join(c) for c in IMPLEMENTED_COMPONENTS) + ".")
    return canonical

def check_components_available(model, components, approximation=None):
    """
    Raise NotImplementedError if `model` is not yet available with these error components: models
    with time-invariant components need normally distributed noise (for the closed-form reduction),
    unless the likelihood is evaluated by quadrature or simulation.
    """
    if (components != 'VU' and NOISE_DISTRIBUTIONS.get(model) != 'normal'
            and approximation not in NUMERICAL_APPROXIMATIONS):
        raise NotImplementedError(
            f"Model '{model}' with error components {'+'.join(components)} is only available with "
            f"approximation='quadrature' or approximation='simulation': the closed-form likelihood of models with "
            f"time-invariant components is implemented for models with normally distributed noise "
            f"({', '.join(m for m, d in NOISE_DISTRIBUTIONS.items() if d == 'normal')}).")

def _scale_base(lnsigma_matrix, coefficients, groups):
    """
    ln of the scale of each firm's draw w_i: the part of the ln sigma_w equation from columns
    that are constant within firms (groups['invariant']). The remaining (time-varying) columns
    scale W over time: W_it = sigma_w_it * w_i. Without time-varying columns this is ln sigma_w.
    """
    invariant = groups.get('invariant') if groups is not None else None
    if invariant is None or np.all(invariant):
        return lnsigma_matrix @ coefficients
    return lnsigma_matrix[:, invariant] @ coefficients[invariant]

def firm_groups(ids):
    """
    Firm structure of a panel from an array of firm identifiers, one per observation:
    a dict with codes (0, ..., G-1 per observation), n_groups (G), first (position of each
    firm's first observation) and T (number of observations per firm).
    """
    labels, codes = np.unique(np.asarray(ids), return_inverse=True)
    first = np.unique(codes, return_index=True)[1]
    return dict(codes=codes, n_groups=len(labels), first=first, T=np.bincount(codes), labels=labels)

def _firm_reduction_normal(epsilon, groups, lnsigmav, lnsigmau, cost):
    """
    For normal noise, a firm's T residuals carry the same information about its draw of the
    time-invariant inefficiency component (w_i, here written u) as a single cross-sectional
    observation. With w_t = sigma_w_it/sigma_v_it and e_t = e_it/sigma_v_it,
      a = sum w_t^2,   e~ = sum e_t w_t / a  (the 'reduced residual'),   sigma~_v = a^(-1/2),
    and the panel density is
      f(e_i) = (2 pi)^(-(T-1)/2) prod(1/sigma_v_it) a^(-1/2) exp(-RSS/2) f_CS(e~; sigma~_v, sigma_u=1, shape),
    where RSS = sum (e_t - e~ w_t)^2 (= c - b^2/a, computed this way to avoid cancellation)
    and f_CS is the cross-sectional density. Returns the per-firm quantities.
    """
    codes, G = groups['codes'], groups['n_groups']
    sigmav, sigmau = np.exp(lnsigmav), np.exp(lnsigmau)
    w, e = sigmau / sigmav, epsilon / sigmav
    a = np.bincount(codes, weights=w * w, minlength=G)
    eps_reduced = np.bincount(codes, weights=e * w, minlength=G) / a
    rss = np.bincount(codes, weights=(e - eps_reduced[codes] * w)**2, minlength=G)
    sum_lnsigmav = np.bincount(codes, weights=lnsigmav, minlength=G)
    return dict(a=a, eps=eps_reduced, lnsigmav=-0.5 * np.log(a), rss=rss, sum_lnsigmav=sum_lnsigmav, T=groups['T'])

def _firm_shape(groups, lnsigma_base, lnmu, mu, model):
    """
    Shape parameter of each firm's draw (unit scale), for the reduced cross-sectional density.
    N-G, N-NAK: mu (constant within firms). N-TN: N+(mu, sigma^2) = sigma * N+(mu/sigma, 1), so the
    shape is mu / sigma_base, where sigma_base is the scale of the firm's draw (see _scale_base): mu
    is the location of W_it where the time-varying covariates in ln sigma_w are zero.
    """
    first = groups['first']
    shape_of = np.shape(lnsigma_base)
    lnmu_g = None if lnmu is None else np.broadcast_to(lnmu, shape_of)[first]
    mu_g = None if mu is None else np.broadcast_to(mu, shape_of)[first] / np.exp(np.asarray(lnsigma_base)[first])
    return lnmu_g, mu_g

def _neutral_startvals(theta, data, lnsigmav_matrix, lnsigmau_matrix):
    """
    Corrected OLS starting values are degenerate when the moment estimate of sigma_v^2 is
    not positive (sigma_v is then set to the smallest float) or when they are not finite.
    In that case, replace the distributional parameters by a neutral guess: sigma_v = sigma_u =
    sd(OLS residuals)/sqrt(2), covariate coefficients 0, shape parameter 0 (mu = 1 for N-G and
    N-NAK, mu = 0 for N-TN). Used for models with time-invariant components, which start from a
    pooled fit.
    """
    theta = np.array(theta, dtype=float)
    k1, k2, k3 = data.shape[1] - 1, lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]
    y, X = data[:, 0], data[:, 1:]
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    if np.all(np.isfinite(theta)) and np.all(np.abs(theta[k1:]) < 50):
        return theta
    if not np.all(np.isfinite(theta[:k1])):
        theta[:k1] = b_ols
    guess = 0.5 * np.log(np.var(y - X @ b_ols) / 2)
    for start, matrix in ((k1, lnsigmav_matrix), (k1 + k2, lnsigmau_matrix)):
        block = np.zeros(matrix.shape[1])
        constant = np.flatnonzero(np.all(matrix == 1, axis=0))
        block[constant[0] if constant.size else 0] = guess
        theta[start:start + matrix.shape[1]] = block
    theta[k1 + k2 + k3:] = 0.0
    return theta

def firm_lndensity(epsilon,groups,lnsigmav,lnsigmaw,lnmu,mu,alpha=None,model='nhn',cost=False,lnsigmaw_base=None):
    """
    Log-density of each firm's residuals for a model with time-invariant inefficiency
    (components 'VW'), one value per firm. epsilon, lnsigmav, lnsigmaw, lnmu and mu are per
    observation; groups is from firm_groups(); lnsigmaw_base is the ln scale of each firm's
    draw (see _scale_base; defaults to lnsigmaw, i.e. no time-varying scaling).
    """
    check_components_available(model, 'VW')
    lnsigmaw_base = lnsigmaw if lnsigmaw_base is None else lnsigmaw_base
    if NOISE_DISTRIBUTIONS[model] == 'normal':
        lnsigmav, lnsigmaw = np.broadcast_to(lnsigmav, np.shape(epsilon)), np.broadcast_to(lnsigmaw, np.shape(epsilon))
        r = _firm_reduction_normal(epsilon, groups, lnsigmav, lnsigmaw, cost)
        lnmu_g, mu_g = _firm_shape(groups, np.broadcast_to(lnsigmaw_base, np.shape(epsilon)), lnmu, mu, model)
        cross_section = lndensity(r['eps'], r['lnsigmav'], np.zeros(groups['n_groups']), lnmu_g, mu_g, alpha, model, cost)
        return (-(r['T'] - 1) / 2 * np.log(2 * np.pi) - r['sum_lnsigmav'] - 0.5 * np.log(r['a'])
                - 0.5 * r['rss'] + cross_section)
    # Further noise distributions (e.g. Laplace) are added here.

def firm_efficiency(params,data,groups,model='nhn',predictor='bc',lnsigmav_matrix=None,lnsigmau_matrix=None,
                    lnmu_matrix=None,mu_matrix=None,alpha=None,cost=False,mpmath=False):
    """
    Efficiency predictions for a model with time-invariant inefficiency (components 'VW'), one
    per observation, each using all of the firm's residuals: e.g. E[exp(-W_it) | e_i1, ..., e_iT]
    for predictor='bc'. Arguments as for efficiency() (the matrices for the inefficiency
    component are passed as lnsigmau_matrix, lnmu_matrix, mu_matrix), plus groups from firm_groups().
    """
    check_components_available(model, 'VW')
    k1, k2, k3 = data.shape[1] - 1, lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]
    epsilon = data[:, 0] - data[:, 1:k1+1] @ params[0:k1]
    lnsigmav = lnsigmav_matrix @ params[k1:k1+k2]
    lnsigmaw = lnsigmau_matrix @ params[k1+k2:k1+k2+k3]
    lnsigmaw_base = _scale_base(lnsigmau_matrix, params[k1+k2:k1+k2+k3], groups)
    shape = None
    if model in ('ng', 'nnak'):
        shape = np.exp(lnmu_matrix @ params[k1+k2+k3:k1+k2+k3+lnmu_matrix.shape[1]])
    if NOISE_DISTRIBUTIONS[model] == 'normal':
        # The posterior of w_i given the firm's residuals is the cross-sectional posterior given the
        # reduced residual (unit scale). For W_it = k w_i (k = sigma_w_it), rescaling the reduced
        # problem by k leaves that posterior unchanged, so the cross-sectional formulae apply with
        # e' = k e~, sigma_v' = k sigma~_v, sigma_u' = k and, for N-TN, location k * (mu / sigma_base).
        r = _firm_reduction_normal(epsilon, groups, lnsigmav, lnsigmaw, cost)
        codes, k = groups['codes'], np.exp(lnsigmaw)
        if model == 'ntn':
            mu = mu_matrix @ params[k1+k2+k3:k1+k2+k3+mu_matrix.shape[1]]
            shape = k * _firm_shape(groups, lnsigmaw_base, None, mu, model)[1][codes]
        return efficiency_from_residuals(k * r['eps'][codes], k * np.exp(r['lnsigmav'])[codes], k, shape,
                                         model, predictor, cost, mpmath)
    # Further noise distributions are added here.

def _numerical_efficiency_from_params(params, data, groups, model, predictor='bc', lnsigmav_matrix=None,
                                      lnsigmau_matrix=None, lnmu_matrix=None, mu_matrix=None, alpha=None, cost=False):
    """
    Efficiency predictions by quadrature (see numerical_efficiency), cross-sectional or per firm,
    for models without closed-form predictors (non-normal noise).
    """
    alpha = _alpha_values(params, alpha)
    k1, k2, k3 = data.shape[1] - 1, lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]
    epsilon = data[:, 0] - data[:, 1:k1+1] @ params[0:k1]
    lnsigmav = lnsigmav_matrix @ params[k1:k1+k2]
    lnsigma = lnsigmau_matrix @ params[k1+k2:k1+k2+k3]
    lnmu = mu = None
    if inefficiency_model(model) == 'ntn':
        mu = mu_matrix @ params[k1+k2+k3:k1+k2+k3+mu_matrix.shape[1]]
    elif inefficiency_model(model) in ('ng', 'nnak'):
        lnmu = lnmu_matrix @ params[k1+k2+k3:k1+k2+k3+lnmu_matrix.shape[1]]
    n = np.shape(epsilon)
    if groups is not None:
        lnmu_g, tau_g = _firm_shape(groups, np.broadcast_to(_scale_base(lnsigmau_matrix, params[k1+k2:k1+k2+k3], groups), n),
                                    lnmu, mu, model)
        shape = np.exp(lnmu_g) if lnmu_g is not None else tau_g
    else:
        shape = (np.exp(lnmu) if lnmu is not None else mu / np.exp(lnsigma) if mu is not None else None)
    return numerical_efficiency(epsilon, lnsigmav, lnsigma, lnsigma, shape, model, cost, predictor, groups, alpha)

# --- Numerical likelihoods: quadrature and maximum simulated likelihood ----------------------
#
# Notation: f_V, f_U, f_W and f_E are the densities of V, U, W and the composed error E.
# Inefficiency is a scaled draw Z from a unit-scale distribution with density f_Z (depending on
# the model's shape parameter): U = sigma_U Z, so f_U(u) = f_Z(u/sigma_U)/sigma_U, or, with
# time-invariant inefficiency (components 'VW'), W_it = sigma_W,it Z_i for all T observations of
# firm i. The density of a unit - an observation, or a firm - is then
#     f_E(e_1, ..., e_T) = int_0^inf prod_t f_V(e_t + s sigma_t z) f_Z(z) dz,
# with sigma_t = sigma_U (T = 1) or sigma_W,it, which for T = 1 is int f_V(e + s u) f_U(u) du.
# approximation='quadrature' evaluates this integral by quadrature: adaptive Gauss-Kronrod
# (quadrature_method='adaptive') or composite Gauss-Legendre with fixed nodes ('gauss-legendre');
# approximation='simulation' by the average of prod_t f_V(e_t + s sigma_t z_r) over draws
# z_r = Q(p_r), where Q is the quantile function of Z and the uniform draws p_r are fixed throughout the
# estimation (common random numbers, so that the simulated likelihood is smooth in the parameters).
# Neither needs a closed form, so they apply to any noise and inefficiency distributions for which
# _noise_logpdf (f_V), _unit_logpdf (f_Z) and _unit_quantile (Q) are defined.

APPROXIMATIONS = (None, 'fft', 'quadrature', 'simulation')
QUADRATURE_METHODS = ('adaptive', 'gauss-legendre')
# the methods of numerical_lndensity: 'quadrature' (adaptive), 'gauss-legendre' and 'simulation'
NUMERICAL_APPROXIMATIONS = ('quadrature', 'gauss-legendre', 'simulation')
DRAW_TYPES = ('halton', 'pseudorandom')   # quasirandom (Halton) and pseudorandom draws for simulation


def is_prime(n):
    """True if n is a prime number (an integer >= 2)."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 2:
        return False
    return all(n % d for d in range(2, int(n**0.5) + 1))


def halton_sequence(n, base=2, burn=0, scramble=False, shift=False, seed=0):
    """
    The Halton sequence in a prime `base`: its elements burn+1, ..., burn+n, i.e. after
    discarding the first `burn` (the element with index 0, which is 0, is never used).

    Element k is the radical inverse of k in the base: writing k = d_0 + d_1*b + d_2*b^2 + ...
    in base b, it is d_0/b + d_1/b^2 + d_2/b^3 + .... The elements are in (0, 1) and fill the
    interval much more evenly than pseudorandom draws: each block of b^m consecutive elements
    has exactly one in each interval [j/b^m, (j+1)/b^m).

    Randomisation (both use numpy's default generator seeded with `seed`; the permutations are
    drawn first, then the shift):
      * scramble: random digit permutation. Digit j of every element is replaced by pi_j(d_j),
        for independent random permutations pi_j of {0, ..., b-1}, for all digits to double
        precision (including the trailing zeros, so that points are also spread within the
        finest intervals). The permutations are bijections, so each block of b^m elements still
        has exactly one in each interval of width b^-m.
      * shift: a random shift (Cranley and Patterson 1976): every element becomes (h + U) mod 1,
        for a single uniform U.
    """
    if not is_prime(base):
        raise ValueError(f"The base of a Halton sequence must be a prime number; got {base!r}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError(f"n must be a non-negative integer; got {n!r}")
    if isinstance(burn, bool) or not isinstance(burn, (int, np.integer)) or burn < 0:
        raise ValueError(f"burn must be a non-negative integer; got {burn!r}")
    index = np.arange(burn + 1, burn + n + 1, dtype=np.int64)
    sequence = np.zeros(n)
    factor = 1.0
    rng = np.random.default_rng(seed) if (scramble or shift) else None
    if scramble:
        n_digits = int(np.ceil(53 / np.log2(base)))          # digits that a double can resolve
        permutations = np.array([rng.permutation(base) for _ in range(n_digits)])
        for j in range(n_digits):
            factor /= base
            sequence += factor * permutations[j][index % base]
            index //= base
    else:
        while np.any(index > 0):
            factor /= base
            sequence += factor * (index % base)
            index //= base
    if shift:
        sequence = (sequence + rng.random()) % 1.0
    return sequence


def simulation_uniforms(n_units, draws, draw_type='halton', seed=0, antithetic=True, burn=10, halton_base=2,
                        identical_draws=False, halton_scramble=True, halton_shift=False):
    """
    The uniform draws for maximum simulated likelihood, as an (n_units, draws) array: row i
    holds the draws for unit i (an observation, or a firm), to which the quantile function
    of the (unit-scale) inefficiency distribution is applied.

    By default each unit has its own draws; with identical_draws=True, every unit has the
    same draws (those of the first unit), so that the results do not depend on the order of
    the observations, but the simulation errors are then correlated across units.

    The draws are made in this order: the sequence, after discarding its first `burn` draws;
    for Halton draws, its randomisation (scrambling, then shifting); the blocks of draws for
    each unit; then, with antithetic draws, each z is paired with 1 - z (draws/2 draws are
    taken for each unit, so draws must be even), so that the antithetic draws are those of the
    randomised draws.
      * draw_type='halton': the Halton sequence in base `halton_base` (see halton_sequence),
        by default scrambled by random digit permutation (halton_scramble), and optionally
        randomly shifted (halton_shift), using `seed`; without either, it is deterministic.
        Unit i takes the i-th block of consecutive elements, as is usual (e.g. Train 2009,
        Discrete Choice Methods with Simulation, ch. 9).
      * draw_type='pseudorandom': numpy's default generator seeded with `seed`.
    """
    n_base = draws // 2 if antithetic else draws
    n_rows = 1 if identical_draws else n_units
    if draw_type == 'halton':
        uniforms = halton_sequence(n_rows * n_base, halton_base, burn, scramble=halton_scramble, shift=halton_shift,
                                   seed=seed).reshape(n_rows, n_base)
    elif draw_type == 'pseudorandom':
        rng = np.random.default_rng(seed)
        if burn:
            rng.random(burn)
        uniforms = (rng.random((n_rows, n_base)) + 0.5 / n_base / n_rows) % 1.0   # avoids exactly 0
    else:
        raise ValueError(f"draw_type must be one of {DRAW_TYPES}; got {draw_type!r}")
    if antithetic:
        uniforms = np.concatenate([uniforms, 1.0 - uniforms], axis=1)
    if identical_draws:
        uniforms = np.repeat(uniforms, n_units, axis=0)
    return np.clip(uniforms, np.finfo(float).tiny, 1 - np.finfo(float).eps)

def _unit_logpdf(model, z, shape):
    """log f_Z(z), z > 0: log density of the unit-scale inefficiency Z of `model` (shape per unit)."""
    model = inefficiency_model(model)
    if model == 'nhn':                   # half normal
        return np.log(2) + norm.logpdf(z)
    if model == 'nexp':                  # exponential
        return -z
    if model == 'nr':                    # Rayleigh with scale 1/sqrt(2) (FronPy's parameterisation)
        return np.log(2) + np.log(z) - z * z
    if model == 'ng':                    # gamma(shape, 1)
        return scipy.special.xlogy(shape - 1, z) - z - scipy.special.gammaln(shape)
    if model == 'nnak':                  # Nakagami(shape, scale 1)
        return (np.log(2) + shape * np.log(shape) - scipy.special.gammaln(shape)
                + scipy.special.xlogy(2 * shape - 1, z) - shape * z * z)
    if model == 'ntn':                   # N+(shape, 1): normal(shape, 1) truncated below at 0
        return norm.logpdf(z - shape) - norm.logcdf(shape)
    raise ValueError("Unknown model:", model)

def _unit_quantile(model, p, shape):
    """Quantile function of the unit-scale inefficiency Z of `model` at p in (0, 1)."""
    model = inefficiency_model(model)
    if model == 'nhn':
        return scipy.special.ndtri((1 + p) / 2)
    if model == 'nexp':
        return -np.log1p(-p)
    if model == 'nr':
        return np.sqrt(-np.log1p(-p))
    if model == 'ng':
        return scipy.special.gammaincinv(shape, p)
    if model == 'nnak':
        return np.sqrt(scipy.special.gammaincinv(shape, p) / shape)
    if model == 'ntn':
        # F(z) = p  <=>  1 - Phi(z - tau) = (1 - p) Phi(tau): computed on the log scale for stability
        return shape - scipy.special.ndtri_exp(np.log1p(-p) + scipy.special.log_ndtr(shape))
    raise ValueError("Unknown model:", model)

def _unit_upper_quantile(model, q, shape):
    """Quantile function of the unit-scale inefficiency Z of `model` at 1 - q, computed from q (so that
    it is accurate for q below the spacing of floating-point numbers near 1)."""
    model = inefficiency_model(model)
    if model == 'nhn':
        return -scipy.special.ndtri(q / 2)
    if model == 'nexp':
        return -np.log(q)
    if model == 'nr':
        return np.sqrt(-np.log(q))
    if model == 'ng':
        return scipy.special.gammainccinv(shape, q)
    if model == 'nnak':
        return np.sqrt(scipy.special.gammainccinv(shape, q) / shape)
    if model == 'ntn':
        return shape - scipy.special.ndtri_exp(np.log(q) + scipy.special.log_ndtr(shape))
    raise ValueError("Unknown model:", model)

# Below this alpha (above 10^4 degrees of freedom), _t_logpdf uses its large-d.f. form rather than scipy's, whose
# log-density loses accuracy there: against mpmath, an error of 1e-8 at alpha = 1e-8, 2e-4 at 1e-12 and 3 at 1e-15
# (the difference of log-gamma functions cancels), which made the likelihood jagged as a fit approached normal noise
_T_SERIES_ALPHA = 1e-4

def _t_logpdf(z, alpha):
    """
    log density of Student's t with 1/alpha degrees of freedom at z, for alpha >= 0 (alpha = 0: the standard normal).
    With a = 1/(2 alpha), ln f(z) = c(a) - 1/2 ln 2pi - (1 + alpha)/(2 alpha) ln(1 + alpha z^2), where
    c(a) = ln G(a + 1/2) - ln G(a) - 1/2 ln a = -1/(8a) + 1/(192a^3) - 1/(640a^5) + 17/(14336a^7) + O(a^-9),
    used for alpha below _T_SERIES_ALPHA (a > 5000, where the series' error is below 1e-30); scipy's above.
    Accurate to about 1e-13 against mpmath at all alpha.
    """
    alpha = np.asarray(alpha, dtype=float)
    if np.all(alpha >= _T_SERIES_ALPHA):
        return scipy.stats.t.logpdf(z, 1 / alpha)
    alpha, z = np.broadcast_arrays(alpha, np.asarray(z, dtype=float))
    out = np.empty(z.shape)
    big = alpha >= _T_SERIES_ALPHA
    if np.any(big):
        out[big] = scipy.stats.t.logpdf(z[big], 1 / alpha[big])
    a_, z_ = alpha[~big], z[~big]
    r = 2 * a_          # 1/a
    r2 = r * r
    c = r * (-1 / 8 + r2 * (1 / 192 + r2 * (-1 / 640 + r2 * 17 / 14336)))
    positive = a_ > 0
    safe = np.where(positive, a_, 1.0)
    with np.errstate(over='ignore'):
        tail = np.where(positive, -(1 + safe) / (2 * safe) * np.log1p(safe * z_ * z_), -0.5 * z_ * z_)
    out[~big] = c - 0.5 * np.log(2 * np.pi) + tail
    return out

def _noise_logpdf(model, x, lnsigmav, alpha=None):
    """
    log density f_V of the noise V at x, with scale sigma_v: normal(0, sigma_v); sigma_v times
    Student's t with 1/alpha d.f.; logistic with scale sigma_v (s.d. sigma_v*pi/sqrt(3)); or
    Cauchy with scale sigma_v.
    """
    noise = NOISE_DISTRIBUTIONS[model]
    z = x / np.exp(lnsigmav)
    if noise == 'normal':
        return norm.logpdf(z) - lnsigmav
    if noise == 't':
        # (alpha = 0, the normal limit, is allowed here: an estimated alpha = exp(ln alpha) underflows to 0 when an
        # optimiser's line search tries a very negative ln alpha)
        if alpha is None or not np.all(np.asarray(alpha) >= 0):
            raise ValueError(f"Model '{model}' requires alpha > 0 (Student's t noise with 1/alpha degrees of freedom).")
        if np.ndim(alpha) > 0:      # one value per observation (estimated, with covariates): broadcast over draws/nodes
            alpha = np.asarray(alpha).reshape(np.shape(alpha) + (1,) * (np.ndim(z) - np.ndim(alpha)))
        return _t_logpdf(z, alpha) - lnsigmav
    if noise == 'logistic':
        return -np.abs(z) - 2 * np.log1p(np.exp(-np.abs(z))) - lnsigmav     # stable for large |z|
    if noise == 'cauchy':
        return -np.log(np.pi) - np.log1p(z * z) - lnsigmav
    raise ValueError(f"No noise density for model {model}")

def _numerical_units(epsilon, groups):
    """Units for numerical integration: each observation, or each firm (groups given)."""
    if groups is None:
        n = len(epsilon)
        return np.arange(n), n
    return groups['codes'], groups['n_groups']

def _quadrature_variable(model, y, shape):
    """
    For quadrature, the integration variable y and the unit-scale draw z = z(y), per unit. The
    gamma and Nakagami densities are infinite at 0 when the shape is below 1 (gamma) or 1/2
    (Nakagami); for those units, z = y^(1/a) with a = mu (gamma) or 2 mu (Nakagami), which
    exactly cancels the singularity:
        gamma:     f_Z(z) dz = e^(-z) / Gamma(mu + 1) dy
        Nakagami:  f_Z(z) dz = mu^mu e^(-mu z^2) / Gamma(mu + 1) dy.
    Returns (z, log of f_Z(z) dz/dy); otherwise z = y.
    """
    model = inefficiency_model(model)
    if model not in ('ng', 'nnak'):
        return y, _unit_logpdf(model, y, shape)
    a = shape if model == 'ng' else 2 * shape
    singular = a < 1
    z = np.where(singular, np.power(y, 1 / np.where(singular, a, 1.0)), y)
    if model == 'ng':
        transformed = -z - scipy.special.gammaln(shape + 1)
    else:
        transformed = shape * np.log(shape) - scipy.special.gammaln(shape + 1) - shape * z * z
    return z, np.where(singular, transformed, _unit_logpdf(model, z, shape))

def _log_unit_integrand(model, y, epsilon, lnsigmav, sigma, codes, n_units, shape, alpha, s):
    """
    log of prod_t f_V(e_t + s sigma_t z) f_Z(z) dz/dy for each unit, at y (a scalar, or one value
    per unit), with z = z(y) from _quadrature_variable. Returns (log integrand, z) per unit.
    """
    y = np.broadcast_to(y, (n_units,))
    z, log_density = _quadrature_variable(model, y, shape)
    log_noise = _noise_logpdf(model, epsilon + s * sigma * z[codes], lnsigmav, alpha)
    if len(codes) != n_units or np.any(codes != np.arange(n_units)):
        log_noise = np.bincount(codes, weights=log_noise, minlength=n_units)
    return log_noise + log_density, z

def _quadrature_scale(log_integrand, model, shape, peak_z):
    """
    Per-unit log scale (an estimate of each unit's maximum log integrand), so that every unit's
    scaled integral is of order one and none underflows: the maximum over a grid of y and the
    value at the peak of the noise part.
    """
    model = inefficiency_model(model)
    if model in ('ng', 'nnak'):
        a = np.minimum(shape if model == 'ng' else 2 * shape, 1.0)
        peak_y = np.power(peak_z, a)
    else:
        peak_y = peak_z
    grid = np.geomspace(1e-8, max(100.0, 2 * float(np.max(peak_y))), 160)
    logs = [log_integrand(g)[0] for g in grid] + [log_integrand(peak_y)[0]]
    scale = np.max(np.vstack(logs), axis=0)
    return np.where(np.isfinite(scale), scale, 0.0)

def _noise_peak(epsilon, lnsigmav, sigma, codes, n_units, s):
    """Value of z at which the noise part is largest (weighted least squares), per unit."""
    w = sigma / np.exp(lnsigmav)
    return np.maximum(np.bincount(codes, weights=-s * epsilon * w / np.exp(lnsigmav), minlength=n_units)
                      / np.bincount(codes, weights=w * w, minlength=n_units), 1e-8)

def numerical_lndensity(epsilon, lnsigmav, lnsigma, shape, model='nhn', cost=False, method='quadrature',
                        groups=None, uniforms=None, alpha=None):
    """
    Log-density of each unit (each observation, or each firm when groups is given) by
    quadrature or simulation (see the notes above). epsilon, lnsigmav and lnsigma (the ln scale
    of inefficiency, sigma_t) are per observation; shape is the unit-scale shape parameter per
    unit (mu for N-G and N-NAK, mu/sigma for N-TN, unused otherwise); uniforms is the n_units x R
    matrix of uniform draws for simulation.
    """
    s = -1 if cost else 1
    codes, n_units = _numerical_units(epsilon, groups)
    lnsigmav = np.broadcast_to(lnsigmav, np.shape(epsilon))
    sigma = np.exp(np.broadcast_to(lnsigma, np.shape(epsilon)))
    shape = None if shape is None else np.broadcast_to(shape, (n_units,))
    if method == 'simulation':
        R = uniforms.shape[1]
        z = _unit_quantile(model, uniforms, None if shape is None else shape[:, None])      # units x R
        log_noise = _noise_logpdf(model, epsilon[:, None] + s * sigma[:, None] * z[codes], lnsigmav[:, None], alpha)
        if groups is not None:
            per_unit = np.zeros((n_units, R))
            np.add.at(per_unit, codes, log_noise)
            log_noise = per_unit
        return scipy.special.logsumexp(log_noise, axis=1) - np.log(R)
    if method == 'quadrature':
        from scipy.integrate import quad_vec
        log_integrand = lambda y: _log_unit_integrand(model, y, epsilon, lnsigmav, sigma, codes, n_units, shape, alpha, s)
        scale = _quadrature_scale(log_integrand, model, shape, _noise_peak(epsilon, lnsigmav, sigma, codes, n_units, s))
        value, _ = quad_vec(lambda y: np.exp(log_integrand(y)[0] - scale), 0, np.inf, epsabs=1e-14, epsrel=1e-11,
                            norm='max', limit=20000)
        return np.log(value) + scale
    if method == 'gauss-legendre':
        _, log_terms = _gauss_legendre_nodes(model, epsilon, lnsigmav, sigma, codes, n_units, shape, alpha, s)
        return scipy.special.logsumexp(log_terms, axis=1)
    raise ValueError(f"Unknown numerical method: {method}")

def numerical_efficiency(epsilon, lnsigmav, lnsigma, lnsigma_obs, shape, model='nhn', cost=False, predictor='bc',
                         groups=None, alpha=None):
    """
    Efficiency predictions by quadrature, for models without closed-form predictors (e.g. 'thn'):
    'bc' gives E[exp(-sigma_it z) | e], 'jlms' exp(-E[sigma_it z | e]), per observation, where z is
    the unit's unit-scale draw and the expectation is over its posterior given the unit's residuals.
    lnsigma_obs is the ln scale at which each observation's prediction is made. 'mode' is not
    available (returns None).
    """
    if predictor == 'mode':
        return None
    from scipy.integrate import quad_vec
    s = -1 if cost else 1
    codes, n_units = _numerical_units(epsilon, groups)
    lnsigmav = np.broadcast_to(lnsigmav, np.shape(epsilon))
    sigma = np.exp(np.broadcast_to(lnsigma, np.shape(epsilon)))
    shape = None if shape is None else np.broadcast_to(shape, (n_units,))
    k = np.exp(np.broadcast_to(lnsigma_obs, np.shape(epsilon)))
    log_integrand = lambda y: _log_unit_integrand(model, y, epsilon, lnsigmav, sigma, codes, n_units, shape, alpha, s)
    scale = _quadrature_scale(log_integrand, model, shape, _noise_peak(epsilon, lnsigmav, sigma, codes, n_units, s))
    if predictor not in ('bc', 'jlms'):
        raise ValueError("Unknown predictor:", predictor)

    def both(y):
        log_f, z = log_integrand(y)
        weight = np.exp(log_f - scale)
        numerator = weight[codes] * (np.exp(-k * z[codes]) if predictor == 'bc' else z[codes])
        return np.concatenate([numerator, weight])
    value, _ = quad_vec(both, 0, np.inf, epsabs=1e-14, epsrel=1e-11, norm='max', limit=20000)
    num, den = value[:len(epsilon)], value[len(epsilon):][codes]
    return num / den if predictor == 'bc' else np.exp(-k * num / den)

# --- Fixed-node (composite Gauss-Legendre) quadrature: quadrature_method='gauss-legendre' -----
# A faster alternative to the adaptive quadrature above: every unit's integral is evaluated at
# the same number of nodes, all units at once, so one likelihood evaluation is a few numpy
# operations on (units x nodes) arrays.

def _unit_summer(codes, n_units):
    """Function summing an (observations x K) array over each unit's observations, giving units x K."""
    if len(codes) == n_units and np.array_equal(codes, np.arange(n_units)):
        return lambda values: values
    from scipy.sparse import csr_matrix
    S = csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_units, len(codes)))
    return lambda values: np.asarray(S @ values)

def _gauss_legendre_variable(model, y, shape):
    """
    For Gauss-Legendre quadrature, z = z(y) and log of f_Z(z) dz/dy. Fixed nodes need a smooth
    integrand, but the gamma and Nakagami densities behave like z^(a-1) near 0, with a = mu
    (gamma) or 2 mu (Nakagami), which is not smooth unless a is an integer. With z = y^(k/a),
    k = max(1, ceil(4a)), f_Z(z) dz is an integer power of y times a smooth function:
        gamma:     f_Z(z) dz = (k/a) y^(k-1) e^(-z) / Gamma(mu) dy
        Nakagami:  f_Z(z) dz = (k/a) y^(k-1) 2 mu^mu e^(-mu z^2) / Gamma(mu) dy,
    and z(y) itself is smooth to order k/a >= 4 at 0 (k as small as that allows, since larger
    powers squeeze the integrand into a narrow range of y). For a >= 8, z^(a-1) is smooth enough
    and z = y. The other densities are smooth at 0 already (z = y).
    """
    model = inefficiency_model(model)
    if model not in ('ng', 'nnak'):
        return y, _unit_logpdf(model, y, shape)
    a = shape if model == 'ng' else 2 * shape
    p = _gauss_legendre_power(a)
    z = np.power(y, p)
    log_jacobian_density = np.where(p == 1, scipy.special.xlogy(a - 1, y),
                                    np.log(p) + scipy.special.xlogy(p * a - 1, y)) - scipy.special.gammaln(shape)
    if model == 'ng':
        return z, log_jacobian_density - z
    return z, log_jacobian_density + np.log(2) + shape * np.log(shape) - shape * z * z

def _gauss_legendre_power(a):
    """Power p in z = y^p for the gamma/Nakagami substitution (see _gauss_legendre_variable)."""
    a = np.asarray(a, dtype=float)
    return np.where(a >= 8, 1.0, np.maximum(1.0, np.ceil(4 * a)) / a)

def _log_unit_integrand_grid(model, y, epsilon, lnsigmav, sigma, codes, summer, shape, alpha, s):
    """
    log of prod_t f_V(e_t + s sigma_t z) f_Z(z) dz/dy for each unit at the points y (units x K),
    with z = z(y) from _gauss_legendre_variable. Returns (log integrand, z), both units x K.
    """
    z, log_density = _gauss_legendre_variable(model, y, None if shape is None else shape[:, None])
    log_noise = _noise_logpdf(model, epsilon[:, None] + s * sigma[:, None] * z[codes], lnsigmav[:, None], alpha)
    return summer(log_noise) + log_density, z

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)   # rule used on each panel
_GL_PANELS = 8                  # panels per unit: 8 x 16 = 128 nodes
# ... except for Cauchy noise: with its very thick tails, the integrand of an outlying observation
# has two peaks (inefficiency near 0, its noise explaining the residual, and inefficiency near the
# residual), and 8 panels can leave errors of about 1e-4 in its log-density; 16 panels bring them
# below 1e-6
_GL_PANELS_BY_NOISE = {'cauchy': 16}
_GL_SEARCH = (200, 64)          # points of the two searches for each unit's region of integration
_GL_CUTOFF = 60.0               # the region is where the log integrand is within this of its maximum

def _gauss_legendre_nodes(model, epsilon, lnsigmav, sigma, codes, n_units, shape, alpha, s):
    """
    Nodes z (units x N) and log(weight x integrand) at them, for the composite Gauss-Legendre
    quadrature of each unit's integral. Each unit's region of integration is found in two steps:
    (1) a range covering both the bulk of the distribution of Z (its
    1e-14 and 1 - 1e-14 quantiles) and the peak of the noise part (where e_t + s sigma_t z is
    closest to zero, +/- 12 of its standard deviations); (2) within it, twice, a grid search for
    where the log integrand is within _GL_CUTOFF of its maximum. Outside that region the
    integrand is below exp(-60) times its maximum, so the result is accurate to near machine
    precision and, in effect, smooth in the parameters. Works on y (see _gauss_legendre_variable).
    """
    summer = _unit_summer(codes, n_units)
    log_integrand = lambda y: _log_unit_integrand_grid(model, y, epsilon, lnsigmav, sigma, codes, summer, shape,
                                                       alpha, s)
    # (1) the initial range, in z
    prior_lo, prior_hi = _unit_quantile(model, 1e-14, shape), _unit_quantile(model, 1 - 1e-14, shape)
    w = sigma / np.exp(lnsigmav)
    precision = np.bincount(codes, weights=w * w, minlength=n_units)
    peak = np.bincount(codes, weights=-s * epsilon * w / np.exp(lnsigmav), minlength=n_units) / precision
    width = 12 / np.sqrt(precision)
    lo = np.maximum(0.0, np.minimum(prior_lo, peak - width))
    hi = np.maximum(prior_hi, peak + width)
    # ... in y: y = z^(1/p) for gamma and Nakagami inefficiency, y = z otherwise
    if inefficiency_model(model) in ('ng', 'nnak'):
        p = _gauss_legendre_power(shape if inefficiency_model(model) == 'ng' else 2 * shape)
        lo, hi = np.power(lo, 1 / p), np.power(hi, 1 / p)
    lo = np.array(np.broadcast_to(lo, (n_units,)), dtype=float)
    hi = np.array(np.broadcast_to(hi, (n_units,)), dtype=float)
    n_panels = _GL_PANELS_BY_NOISE.get(NOISE_DISTRIBUTIONS.get(model), _GL_PANELS)
    y, log_weights = _gauss_legendre_panels(lambda y: log_integrand(y)[0], lo, hi, n_units, n_panels)
    L, z = log_integrand(y)
    return z, L + log_weights

def _gauss_legendre_panels(log_integrand, lo, hi, n_units, n_panels):
    """
    Steps (2) to (4) of _gauss_legendre_nodes, for any integrand: from each unit's initial range [lo, hi], the region
    where log_integrand (a function of units x K points, giving units x K values) is within _GL_CUTOFF of its maximum,
    its n_panels panel edges, and the composite Gauss-Legendre nodes y (units x N) and log weights at them.
    """
    # (2) narrow down to where the integrand is not negligible
    for m in _GL_SEARCH:
        h = (hi - lo) / m
        L = log_integrand(lo[:, None] + h[:, None] * (np.arange(m) + 0.5))
        L = np.where(np.isnan(L), -np.inf, L)
        keep = L >= np.max(L, axis=1, keepdims=True) - _GL_CUTOFF
        first = np.argmax(keep, axis=1)
        last = m - 1 - np.argmax(keep[:, ::-1], axis=1)
        lo, hi = lo + h * np.maximum(first - 1, 0), lo + h * np.minimum(last + 2, m)
    # (3) panel edges: quantiles of an equal mixture of the uniform distribution on the region and the
    # integrand's distribution over it (estimated on a grid), so that panels are narrow around sharp
    # peaks without leaving broad parts of the region to a single panel
    m = _GL_SEARCH[-1]
    h = (hi - lo) / m
    L = log_integrand(lo[:, None] + h[:, None] * (np.arange(m) + 0.5))
    L = np.where(np.isnan(L), -np.inf, L)
    mass = np.exp(L - np.max(L, axis=1, keepdims=True))
    cdf = np.concatenate([np.zeros((n_units, 1)), np.cumsum(mass, axis=1)], axis=1)
    cdf = 0.5 * cdf / cdf[:, -1:] + 0.5 * np.arange(m + 1) / m                       # at the m + 1 cell edges
    targets = np.arange(1, n_panels) / n_panels
    cell = np.clip(np.sum(cdf[:, 1:, None] < targets[None, None, :], axis=1), 0, m - 1)   # units x (panels - 1)
    below, above = np.take_along_axis(cdf, cell, axis=1), np.take_along_axis(cdf, cell + 1, axis=1)
    inner = lo[:, None] + h[:, None] * (cell + (targets[None, :] - below) / (above - below))
    edges = np.concatenate([lo[:, None], inner, hi[:, None]], axis=1)                  # units x (panels + 1)
    # (4) composite Gauss-Legendre on the panels
    half = (np.diff(edges, axis=1) / 2)[:, :, None]
    y = (edges[:, :-1, None] + half * (1 + _GL_NODES)).reshape(n_units, -1)
    log_weights = np.log(half * _GL_WEIGHTS).reshape(n_units, -1)
    return y, log_weights

def pcfd_complex(v,z):
    return np.complex128(complex(mp.re(mp.pcfd(v,z)),mp.im(mp.pcfd(v,z))))

def startvals(data,model='nhn',groups=None,lnsigmav_matrix=None,lnsigmau_matrix=None,
              lnmu_matrix=None,mu_matrix=None,alpha=None,cost=False,lnalpha_matrix=None):
    """Default starting values: corrected OLS (see cols_startvals, which also says how they were found)."""
    return cols_startvals(data, model, groups, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix,
                          alpha, cost, lnalpha_matrix)[0]


# --- Moment-based (corrected OLS) starting values ------------------------------------------------
#
# Corrected OLS, generalised to every model. With E = V - sU (s = 1 for a production frontier, -1
# for a cost frontier), U = sigma_u W with W of unit scale, and V and W independent, each cumulant
# of the composed error is that of V plus (-s sigma_u)^j times that of W. The noise is symmetric,
# so the third moment of the OLS residuals gives sigma_u, the second the variance of the noise and
# so sigma_v, and the fourth cumulant either alpha (Student's t noise with estimated degrees of
# freedom) or the shape of W (gamma, Nakagami, truncated normal). Each step needs a moment of the
# noise that exists: Student's t noise with 1/alpha degrees of freedom has moments of order j only
# for j < 1/alpha, and Cauchy noise has none. When the moment equations cannot be used, the
# starting values are found by a search over the share of the residual variance due to noise
# (see _cols_search).

# Shape of W at which its distribution has no shape parameter (the truncated normal and Nakagami
# reduce to the half normal, the gamma to the exponential), the model with that distribution, and
# the shapes searched when the shape is found from the fourth cumulant. For the truncated normal
# the shape is the location of the unit-scale W = U/sigma_u, that is, mu/sigma_u.
_BASE_SHAPES = {'ntn': 0.0, 'nnak': 0.5, 'ng': 1.0}
_BASE_MODELS = {'ntn': 'nhn', 'nnak': 'nhn', 'ng': 'nexp'}
_SHAPE_GRIDS = {'ntn': np.linspace(-10.0, 5.0, 61), 'nnak': np.geomspace(0.01, 50.0, 81),
                'ng': np.geomspace(1e-3, 50.0, 81)}
# Shapes at which the moment estimates are compared by their log-likelihood (with the base shape and,
# where it is identified, the shape found from the fourth cumulant): the fourth moment is variable, and
# a shape that matches it is not always the best start
_SHAPE_CANDIDATES = {'ntn': (-2.0, -1.0, 0.0, 1.0, 2.0), 'nnak': (0.2, 0.5, 1.0, 2.0, 5.0),
                     'ng': (0.2, 0.5, 1.0, 2.0, 5.0)}
# Starting value of alpha (estimated degrees of freedom) when the residuals are no heavier-tailed
# than normal noise and inefficiency would make them: 100 degrees of freedom
ALPHA_START_MIN = 0.01
# Shares of the OLS residual variance attributed to noise, searched when corrected OLS fails
COLS_NOISE_SHARES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# The variance, third and fourth cumulants of the unit Nakagami (shape m) as series in e = 1/m, coefficients of
# e^0, e^1, ..., e^18 (truncation error negligible for m >= _NAKAGAMI_SERIES_SHAPE): from E Z^k = exp(S(k/2)),
# S(a) = ln Gamma(m + a) - ln Gamma(m) - a ln m ~ sum_{k>=2} (-1)^k (B_k(a) - B_k)/(k (k - 1)) e^(k-1) (DLMF 5.11.8,
# B_k(a) the Bernoulli polynomials), by exact arithmetic in rationals: var = e/4 - e^2/32 - e^3/128 + ...,
# k3 = e^2/16 + e^3/128 - ..., k4 = 3 e^4/256 + 3 e^5/512 - ....
_NAKAGAMI_SERIES_SHAPE = 30.0
_NAKAGAMI_CUMULANT_SERIES = {
    'var': (0.0, 0.25, -0.03125, -0.0078125, 0.00244140625, 0.0028076171875, -0.0008087158203125,
            -0.002262115478515625, 0.0006157159805297852, 0.003281921148300171, -0.0008633099496364594,
            -0.0075560277327895164, 0.001949806755874306, 0.02538966508291196, -0.006481757789515541,
            -0.11737737544945048, 0.029779542065604403, 0.7148100732364124, -0.18066183531220648),
    'k3': (0.0, 0.0, 0.0625, 0.0078125, -0.00634765625, -0.00457763671875, 0.0023174285888671875,
           0.004149198532104492, -0.0018194466829299927, -0.006279153749346733, 0.0025746466999407858,
           0.014719780952873407, -0.005831308279766745, -0.049905288049245655, 0.019405369461575894,
           0.23187323766905077, -0.08920230715201874, -1.4164461591439355, 0.541339548719111),
    'k4': (0.0, 0.0, 0.0, 0.0, 0.01171875, 0.005859375, -0.0054931640625, -0.0069580078125, 0.004649162292480469,
           0.011505603790283203, -0.006739944219589233, -0.027978837490081787, 0.015393444802612066,
           0.0965555605944246, -0.051403904290054925, -0.45302480754617136, 0.23672105190706816,
           2.7839060289108204, -1.438204170038544)}


def unit_inefficiency_moments(model, shape=None):
    """
    Mean, variance, third cumulant and fourth cumulant of the unit-scale inefficiency W of `model`
    (U = sigma_u W in FronPy's parameterisations): the half normal, exponential, Rayleigh with scale
    1/sqrt(2), gamma(shape, 1), Nakagami(shape, 1) and N+(shape, 1), the normal(shape, 1)
    distribution truncated below at zero. The shape defaults to the base value (_BASE_SHAPES).
    These distributions have finite moments of every order.
    """
    model = inefficiency_model(model)
    if shape is None:
        shape = _BASE_SHAPES.get(model)
    distributions = {'nhn': lambda: scipy.stats.halfnorm(),
                     'nexp': lambda: scipy.stats.expon(),
                     'nr': lambda: scipy.stats.rayleigh(scale=np.sqrt(0.5)),
                     'ng': lambda: scipy.stats.gamma(shape),
                     'nnak': lambda: scipy.stats.nakagami(shape),
                     'ntn': lambda: scipy.stats.truncnorm(-shape, np.inf, loc=shape)}
    if model not in distributions:
        raise ValueError("Unknown model:", model)
    if model == 'nnak' and shape >= _NAKAGAMI_SERIES_SHAPE:
        # scipy's moments lose accuracy as the shape grows (relative errors of 1e-7 at 30 and 3e-6 at 100, by
        # cancellation) and are NaN from about 200; the series in 1/shape (see _NAKAGAMI_CUMULANT_SERIES) do not cancel
        e = 1 / float(shape)
        cumulants = []
        for k in ('var', 'k3', 'k4'):
            total = 0.0
            for c in reversed(_NAKAGAMI_CUMULANT_SERIES[k]):      # Horner's rule
                total = total * e + c
            cumulants.append(total)
        return (float(np.exp(_log_gamma_half_ratio(shape))),) + tuple(cumulants)
    mean, var, skew, kurtosis = (float(v) for v in distributions[model]().stats(moments='mvsk'))
    return mean, var, skew * var**1.5, kurtosis * var**2


def noise_moment_order(model, alpha=None):
    """
    The noise of `model` has moments of every order below this: infinity for normal and logistic
    noise, 1/alpha for Student's t noise with 1/alpha degrees of freedom (infinity if alpha is not
    given, i.e. estimated), and 1 (no moments) for Cauchy noise.
    """
    noise = NOISE_DISTRIBUTIONS[model]
    if noise == 'cauchy':
        return 1.0
    if noise == 't' and alpha is not None:
        return 1 / alpha if alpha > 0 else np.inf
    return np.inf


def noise_variance_factor(model, alpha=None):
    """Var(V)/sigma_v^2 for the noise of `model`, or NaN if the noise has no variance."""
    noise = NOISE_DISTRIBUTIONS[model]
    if noise == 'normal':
        return 1.0
    if noise == 'logistic':
        return np.pi**2 / 3
    if noise == 't':
        return 1 / (1 - 2 * alpha) if alpha < 0.5 else np.nan
    return np.nan


def noise_excess_kurtosis(model, alpha=None):
    """Excess kurtosis of the noise of `model`, or NaN if it has no fourth moment."""
    noise = NOISE_DISTRIBUTIONS[model]
    if noise == 'normal':
        return 0.0
    if noise == 'logistic':
        return 1.2
    if noise == 't':
        return 6 * alpha / (1 - 4 * alpha) if alpha < 0.25 else np.nan
    return np.nan


def noise_scale_from_sd(model, sd, alpha=None):
    """
    sigma_v of the noise of `model` with standard deviation sd; for noise with no variance (Cauchy,
    or Student's t with at most two degrees of freedom), the sigma_v with the same interquartile
    range as normal noise with standard deviation sd.
    """
    factor = noise_variance_factor(model, alpha)
    if np.isfinite(factor):
        return sd / np.sqrt(factor)
    quartile = 1.0 if NOISE_DISTRIBUTIONS[model] == 'cauchy' else scipy.stats.t.ppf(0.75, 1 / alpha)
    return sd * norm.ppf(0.75) / quartile


def moment_estimates(m2, m3, m4, model, alpha=None, alpha_estimated=False, shape=None):
    """
    Corrected OLS (method of moments) estimates of the distributional parameters of `model` from
    the moments m2, m3 and m4 of the OLS residuals, with m3 taken in the direction of inefficiency
    (multiplied by -1 for a cost frontier). alpha is the fixed alpha of Student's t noise; with
    alpha_estimated, alpha is estimated from the fourth cumulant (and is at least ALPHA_START_MIN).
    The shape of W (gamma, Nakagami, truncated normal) is `shape` if given; otherwise it is found
    from the fourth cumulant if the noise has a fourth moment and alpha is not estimated, and is the
    base shape (_BASE_SHAPES) if not.

    Returns a dict with reason: None if the estimates are usable, in which case it also has sigma_v,
    sigma_u, shape (of W), alpha and mean_u = E[U]; or 'noise moments' if the noise lacks the third
    moment, 'wrong skew' if the residuals are skewed in the wrong direction for the frontier, or
    'over-skewed' if they are more skewed than the model allows (the variance of the noise would
    not be positive).
    """
    ineff = inefficiency_model(model)
    order = np.inf if alpha_estimated else noise_moment_order(model, alpha)
    if order <= 3:
        return dict(reason='noise moments')
    if shape is None and ineff in _BASE_SHAPES:
        if not alpha_estimated and order > 4:
            shape = _moment_shape(m2, m3, m4, model, alpha)
        if shape is None:
            shape = _BASE_SHAPES[ineff]
    return _moment_estimates_at(m2, m3, m4, model, alpha, alpha_estimated, shape)


def _moment_estimates_at(m2, m3, m4, model, alpha, alpha_estimated, shape):
    """moment_estimates for a given shape of W."""
    mean_w, var_w, k3_w, k4_w = unit_inefficiency_moments(model, shape)
    with np.errstate(all='ignore'):
        sigma_u = float(np.cbrt(-m3 / k3_w)) if k3_w != 0 else np.nan
    if not (np.isfinite(sigma_u) and sigma_u > 0):
        return dict(reason='wrong skew', shape=shape)
    # Kept for reference, from the earlier model-by-model corrected OLS starting values (half normal,
    # truncated normal and Nakagami; exponential; gamma; Rayleigh):
    #sigmav_cols = np.sqrt(np.max((m2-(1-2/np.pi)*sigmau_cols**2,1.0e-20)))
    #sigmav_cols = np.sqrt(np.maximum(m2-sigmau_cols**2,1.0e-20))
    #sigmav_cols = np.maximum(np.sqrt((m2-mu_cols*sigmau_cols**2,1.0e-20)))
    #sigmav_cols = np.sqrt(np.maximum(m2 - sigmau_cols**2*(4-np.pi)/4,1.0e-20))
    var_v = m2 - sigma_u**2 * var_w
    if not var_v > 0:
        return dict(reason='over-skewed', shape=shape)
    if alpha_estimated:
        excess = (m4 - 3 * m2**2 - sigma_u**4 * k4_w) / var_v**2
        alpha = max(excess / (6 + 4 * excess) if excess > 0 else 0.0, ALPHA_START_MIN)
    return dict(reason=None, sigma_v=float(noise_scale_from_sd(model, np.sqrt(var_v), alpha)), sigma_u=sigma_u,
                shape=shape, alpha=alpha, mean_u=sigma_u * mean_w, var_v=var_v, k4_w=k4_w)


def _moment_shape(m2, m3, m4, model, alpha):
    """
    The shape of W at which the fourth cumulant of the model matches that of the residuals, given
    the second and third: a root on _SHAPE_GRIDS (the one nearest the base shape if there are
    several), or else the shape on the grid that comes closest. None if no shape gives usable
    estimates.
    """
    ineff = inefficiency_model(model)
    excess_v = noise_excess_kurtosis(model, alpha)
    target = m4 - 3 * m2**2

    def gap(shape):
        est = _moment_estimates_at(m2, m3, m4, model, alpha, False, shape)
        if est['reason'] is not None:
            return np.nan
        return excess_v * est['var_v']**2 + est['sigma_u']**4 * est['k4_w'] - target

    grid = _SHAPE_GRIDS[ineff]
    gaps = np.array([gap(shape) for shape in grid])
    if not np.any(np.isfinite(gaps)):
        return None
    roots = []
    for j in range(len(grid) - 1):
        if np.isfinite(gaps[j]) and np.isfinite(gaps[j + 1]) and gaps[j] * gaps[j + 1] <= 0:
            roots.append(grid[j] if gaps[j] == 0 else scipy.optimize.brentq(gap, grid[j], grid[j + 1], xtol=1e-12))
    if roots:
        base = _BASE_SHAPES[ineff]
        distance = (lambda x: abs(x - base)) if ineff == 'ntn' else (lambda x: abs(np.log(x / base)))
        return float(min(roots, key=distance))
    return float(grid[np.nanargmin(np.abs(gaps))])


def _cols_theta(b, X, s, sigma_v, sigma_u, shape, mean_u, model, k2, k3, lnmu_matrix, mu_matrix):
    """
    Parameter vector (without ln alpha) from the frontier coefficients b, with the intercept
    corrected by s*E[U] (the OLS intercept estimates beta_0 - s*E[U], since E = V - sU), and the
    distributional parameters, each given to the constant of its equation (the first column).
    """
    b = np.array(b, dtype=float)
    const_cols = np.flatnonzero(np.all(X == 1, axis=0))
    if const_cols.size > 0:
        b[const_cols[0]] += s * mean_u
    params = [np.log(sigma_v)] + [0] * (k2 - 1) + [np.log(sigma_u)] + [0] * (k3 - 1)
    ineff = inefficiency_model(model)
    if ineff == 'ntn':
        params += [shape * sigma_u] + [0] * (mu_matrix.shape[1] - 1)
    elif ineff in ('ng', 'nnak'):
        params += [np.log(shape)] + [0] * (lnmu_matrix.shape[1] - 1)
    return np.append(b, params)


def _lnalpha_block(alpha, lnalpha_matrix):
    """Starting values for the ln(alpha) equation: ln(alpha) for its constant, 0 for any covariates."""
    block = np.zeros(lnalpha_matrix.shape[1])
    constant = np.flatnonzero(np.all(lnalpha_matrix == 1, axis=0))
    block[constant[0] if constant.size else 0] = np.log(alpha)
    return block


def _cols_lnlikelihood(theta, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix, alpha):
    """
    Log-likelihood of the cross-sectional model at candidate starting values theta (without ln alpha;
    alpha is the fixed or starting value): in closed form for normal noise, and otherwise by
    Gauss-Legendre quadrature. NaN if it cannot be evaluated.
    """
    approximation = None if NOISE_DISTRIBUTIONS[model] == 'normal' else 'gauss-legendre'
    with np.errstate(all='ignore'):
        try:
            return float(lnlikelihood(theta, data, None, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                      mu_matrix, alpha, False, approximation))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return np.nan


def _cols_search(data, X, b, s, m2, model, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix, cost,
                 alpha=None):
    """
    Starting values when the corrected OLS moment equations cannot be used: for each share d in
    COLS_NOISE_SHARES of the residual variance m2, the noise has variance d*m2 (or, if it has no
    variance, the interquartile range of normal noise with that variance; see noise_scale_from_sd)
    and U has variance (1-d)*m2, with W at its base shape (mu = 0 for the truncated normal, 0.5 for
    the Nakagami, 1 for the gamma), and the intercept corrected by s*E[U] as in corrected OLS. The
    share with the highest log-likelihood is used: in closed form for normal noise, and otherwise by
    Gauss-Legendre quadrature, with the given (fixed or starting) alpha for Student's t noise.
    Returns (theta, share, lnL).
    """
    ineff = inefficiency_model(model)
    shape = _BASE_SHAPES.get(ineff)
    mean_w, var_w = unit_inefficiency_moments(ineff, shape)[:2]
    k2, k3 = lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1]

    def theta_for(share):
        sigma_v = noise_scale_from_sd(model, np.sqrt(share * m2), alpha)
        sigma_u = np.sqrt((1 - share) * m2 / var_w)
        return _cols_theta(b, X, s, sigma_v, sigma_u, shape, mean_w * sigma_u, model, k2, k3, lnmu_matrix, mu_matrix)

    best = None
    for share in COLS_NOISE_SHARES:
        theta = theta_for(share)
        ll = _cols_lnlikelihood(theta, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix,
                                alpha)
        if np.isfinite(ll) and (best is None or ll > best[2]):
            best = (theta, share, float(ll))
    if best is None:   # no finite log-likelihood: use a tenth of the variance for noise
        best = (theta_for(0.1), 0.1, float('nan'))
    return best


def starting_values_note(info, short=False):
    """
    A sentence explaining how the starting values were found when corrected OLS could not be
    used (info: the dict returned by cols_startvals), e.g. for printing, summaries and tables.
    `short` gives a briefer version for table notes.
    """
    reason = info['reason']
    frontier = 'cost' if info['cost'] else 'production'
    name = lambda code: (lambda n: n if n.startswith("Student") else n[0].lower() + n[1:])(MODEL_NAMES[code])
    if reason == 'over-skewed':
        why = (f"the OLS residuals are more skewed (skewness {info['skewness']:.3f}) than a "
               f"{name(info['base'])} model allows (at most {info['max_skewness']:.3f} in absolute value)")
        if info['base'] != inefficiency_model(info['model']):
            why += f", whose moments give the starting values for the {name(info['model'])} model"
    elif reason == 'wrong skew':
        why = (f"the OLS residuals are skewed in the wrong direction for a {frontier} frontier (skewness "
               f"{info['skewness']:.3f}), which suggests little or no inefficiency")
    elif reason == 'noise moments':
        order = info.get('noise_moment_order')
        if NOISE_DISTRIBUTIONS.get(info['model']) == 'cauchy':
            why = "Cauchy noise has no mean or variance, so the moment equations of corrected OLS do not apply"
        else:
            why = (f"Student's t noise with {order:.3g} degrees of freedom has moments only of order less than "
                   f"{order:.3g}, and corrected OLS needs the third")
        if info.get('lad'):
            why += ("; since the noise has no mean, the frontier coefficients are from median (least absolute "
                    "deviations) regression")
    else:
        why = "the moment equations of corrected OLS have no valid solution for the OLS residuals"
    if short:
        return (f"corrected OLS starting values were not possible ({why}), so they were chosen by a search over "
                f"the share of the residual variance due to noise ({info['share']:.0%} gave the highest "
                f"log-likelihood)")
    return (f"Corrected OLS starting values could not be used: {why}. Starting values were chosen instead by a "
            f"search over the share of the residual variance due to noise: attributing {info['share']:.0%} of it "
            f"to noise gave the highest log-likelihood.")


def cols_startvals(data,model='nhn',groups=None,lnsigmav_matrix=None,lnsigmau_matrix=None,
                   lnmu_matrix=None,mu_matrix=None,alpha=None,cost=False,lnalpha_matrix=None):
    """
    Corrected OLS (method of moments) starting values for any model, with a search over the share
    of the residual variance due to noise when the moment equations cannot be used (see
    _cols_startvals). For Student's t noise with estimated degrees of freedom, give lnalpha_matrix
    (the design matrix of the ln(alpha) equation; alpha is then not given): the starting values of
    the ln(alpha) equation are appended. Returns (theta, info).
    """
    theta, info, alpha_start = _cols_startvals(data, model, groups, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                               mu_matrix, alpha, cost, lnalpha_matrix is not None)
    if lnalpha_matrix is not None:
        theta = np.append(theta, _lnalpha_block(alpha_start, lnalpha_matrix))
    return theta, info


def _cols_startvals(data,model='nhn',groups=None,lnsigmav_matrix=None,lnsigmau_matrix=None,
                    lnmu_matrix=None,mu_matrix=None,alpha=None,cost=False,alpha_estimated=False):
    """
    Corrected OLS starting values (see moment_estimates): OLS estimates of the frontier, with
    sigma_v, sigma_u, the shape of W and (if estimated) alpha from the moments of the OLS residuals
    up to the fourth, and the intercept corrected by s*E[U]. Each moment equation is used only if
    the noise has the moment it needs. For a distribution with a shape parameter, the moment
    estimates at several shapes (_SHAPE_CANDIDATES, the base shape and the shape matching the fourth
    cumulant) are compared by their log-likelihood, and the best is used.

    When the moment equations cannot be used, because the noise lacks the moments needed (Cauchy
    noise, or Student's t noise with at most three degrees of freedom), or the residuals are skewed
    in the wrong direction for the frontier, or they are more skewed than the distribution allows,
    the starting values are chosen instead by a search over the share of the residual variance due
    to noise (see _cols_search). If the noise has no mean (Cauchy noise, or Student's t noise with at
    most one degree of freedom), the frontier coefficients are then from median regression, and the
    residual variance is measured by the interquartile range when the noise has no variance.

    Returns (theta, info, alpha): theta without the ln(alpha) equation; info is None for corrected
    OLS, or else a dict saying why it could not be used and what was done (reason, skewness,
    max_skewness, share, lnL, model, base, cost, noise_moment_order, lad, and note, a sentence for
    the user; see starting_values_note); alpha is the starting value of alpha when it is estimated
    (otherwise the given alpha).
    """
    y = data[:,0]
    k1 = data.shape[1]-1
    X = data[:,1:k1+1]
    n = X.shape[0]
    ones = np.ones((n, 1))
    lnsigmav_matrix = ones if lnsigmav_matrix is None else lnsigmav_matrix
    lnsigmau_matrix = ones if lnsigmau_matrix is None else lnsigmau_matrix
    lnmu_matrix = ones if lnmu_matrix is None else lnmu_matrix
    mu_matrix = ones if mu_matrix is None else mu_matrix
    k2 = lnsigmav_matrix.shape[1]
    k3 = lnsigmau_matrix.shape[1]
    s = -1 if cost else 1
    order = np.inf if alpha_estimated else noise_moment_order(model, alpha)
    lad = order <= 1     # the noise has no mean: OLS does not estimate the frontier
    if lad:
        b = sm.QuantReg(y, X).fit(q=0.5).params
    else:
        b = sm.OLS(y, X).fit().params
    residuals = y - X @ b
    m2 = np.mean(residuals**2)
    m3 = s * np.mean(residuals**3)
    m4 = np.mean(residuals**4)
    alpha_fixed = None if alpha_estimated else alpha
    ineff = inefficiency_model(model)

    def theta_from(est):
        return _cols_theta(b, X, s, est['sigma_v'], est['sigma_u'], est['shape'], est['mean_u'], model, k2, k3,
                           lnmu_matrix, mu_matrix)

    if ineff in _BASE_SHAPES and order > 3:
        # A shape parameter: the moment estimates at several shapes (_SHAPE_CANDIDATES, the base shape and,
        # if it is identified, the shape matching the fourth cumulant), compared by their log-likelihood
        shapes = list(_SHAPE_CANDIDATES[ineff]) + [_BASE_SHAPES[ineff]]
        if not alpha_estimated and order > 4:
            matched = _moment_shape(m2, m3, m4, model, alpha)
            if matched is not None:
                shapes.append(matched)
        best = None
        for shape in shapes:
            est = moment_estimates(m2, m3, m4, model, alpha_fixed, alpha_estimated, shape)
            if est['reason'] is None:
                theta = theta_from(est)
                ll = _cols_lnlikelihood(theta, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                        mu_matrix, est['alpha'])
                if np.isfinite(ll) and (best is None or ll > best[0]):
                    best = (ll, theta, est['alpha'])
        if best is not None:
            return best[1], None, best[2]
    est = moment_estimates(m2, m3, m4, model, alpha_fixed, alpha_estimated)
    if est['reason'] is None:
        return theta_from(est), None, est['alpha']
    # The moment equations cannot be used: search over the share of the residual variance due to noise,
    # with alpha (if estimated) from the fourth moment of the residuals as if there were no inefficiency
    if alpha_estimated:
        excess = m4 / m2**2 - 3
        alpha = max(excess / (6 + 4 * excess) if excess > 0 else 0.0, ALPHA_START_MIN)
    scale2 = m2
    if order <= 2:     # no variance: measure the spread of the residuals by their interquartile range
        q1, q3 = np.percentile(residuals, [25, 75])
        scale2 = ((q3 - q1) / (2 * norm.ppf(0.75)))**2
    theta, share, ll = _cols_search(data, X, b, s, scale2, model, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                    mu_matrix, cost, alpha)
    free_shape = ineff in _BASE_SHAPES and not alpha_estimated and order > 4
    shapes = (list(_SHAPE_GRIDS[ineff]) + [_BASE_SHAPES[ineff]]) if free_shape else [_BASE_SHAPES.get(ineff)]
    max_skewness = max(abs(m[2]) / m[1]**1.5 for m in (unit_inefficiency_moments(ineff, x) for x in shapes))
    info = dict(reason=est['reason'], skewness=float(s * m3 / m2**1.5), max_skewness=float(max_skewness),
                share=share, lnL=ll, model=model, base=ineff if free_shape else _BASE_MODELS.get(ineff, ineff),
                cost=bool(cost), noise_moment_order=None if not np.isfinite(order) else float(order), lad=bool(lad))
    info['note'] = starting_values_note(info)
    return theta, info, alpha

MODEL_NAMES = {'nhn': 'Normal-half normal', 'ntn': 'Normal-truncated normal',
               'nexp': 'Normal-exponential', 'ng': 'Normal-gamma', 'nr': 'Normal-Rayleigh',
               'nnak': 'Normal-Nakagami', 'thn': "Student's t-half normal",
               'ttn': "Student's t-truncated normal", 'texp': "Student's t-exponential",
               'tg': "Student's t-gamma", 'tnak': "Student's t-Nakagami", 'tr': "Student's t-Rayleigh"}
# ... and the models with logistic and Cauchy noise, named after the normal-noise model with the same inefficiency
MODEL_NAMES.update({prefix + suffix: f"{label}-{MODEL_NAMES[normal].split('-', 1)[1]}"
                    for prefix, label in (('l', 'Logistic'), ('c', 'Cauchy'))
                    for suffix, normal in _INEFFICIENCY_SUFFIXES.items()})
# ... and the deterministic frontiers (components='U')
MODEL_NAMES.update({'hn': 'Deterministic half normal', 'tn': 'Deterministic truncated normal',
                    'exp': 'Deterministic exponential', 'g': 'Deterministic gamma', 'nak': 'Deterministic Nakagami',
                    'r': 'Deterministic Rayleigh'})

def param_names(model, k1, frontier_names=None, lnsigmav_names=None, lnsigmau_names=None, shape_names=None,
                components='VU', alpha_estimated=False, lnalpha_names=None):
    """
    Names for the elements of theta, in estimation order: the frontier coefficients
    (formula column names, or x1, x2, ... for the regressors of an array), then the
    distributional parameters. A distributional parameter that is a constant is named
    e.g. 'ln_sigma_u'. One that is modelled with covariates gets one name per covariate,
    e.g. 'ln_sigma_u:Intercept', 'ln_sigma_u:z1'. The parameters of the inefficiency
    component are named after it: 'ln_sigma_u', 'ln_mu', 'mu' for U (components 'VU'), and
    'ln_sigma_w', 'ln_mu_w', 'mu_w' for W (components 'VW'). With estimated degrees of
    freedom (Student's t noise), the last are those of ln(alpha): 'ln_alpha', or
    'ln_alpha:Intercept', 'ln_alpha:z1', ....
    """
    names = list(frontier_names) if frontier_names is not None else [f"x{i+1}" for i in range(k1)]
    def eq(label, cols):
        return [label] if cols is None or list(cols) == ['Intercept'] else [f"{label}:{c}" for c in cols]
    w = 'W' in components
    names += eq('ln_sigma_v', lnsigmav_names) + eq('ln_sigma_w' if w else 'ln_sigma_u', lnsigmau_names)
    model = inefficiency_model(model)
    if model in ('ng', 'nnak'):
        names += eq('ln_mu_w' if w else 'ln_mu', shape_names)
    elif model == 'ntn':
        names += eq('mu_w' if w else 'mu', shape_names)
    if alpha_estimated:
        names += eq('ln_alpha', lnalpha_names)
    return names

class Frontier:
    def __init__(self,lnlikelihood,frontier,lnsigmav_matrix,lnsigmav,lnsigmau_matrix,
                 lnsigmau,lnmu_matrix,lnmu,mu_matrix,mu,alpha,k1,k2,k3,k4,theta,score,hess_inv,
                 iterations,func_evals,score_evals,status,success,message,yhat,
                 residual,mean_eff,supra_pc_mean_eff,eff_bc,eff_jlms,eff_mode,model,
                 param_names=None,cost=None,obs_index=None,panel_info=None,vcov=None,vcov_type=None,
                 components='VU',approximation=None,starting_values_info=None,lnalpha_matrix=None,lnalpha=None):
        # How the likelihood was evaluated: None (closed form), or a dict with method ('quadrature',
        # 'simulation' or 'fft') and, for quadrature, quadrature_method ('adaptive' or 'gauss-legendre'),
        # for the FFT, points and width, or, for simulation, draws, draw_type, antithetic, burn, identical_draws, per,
        # halton_base, halton_scramble and halton_shift (Halton draws), and seed (pseudorandom or
        # randomised Halton draws).
        self.approximation = approximation
        # How the default starting values were found when corrected OLS could not be used (see
        # cols_startvals): None, or a dict with the details; starting_values_note explains it.
        self.starting_values_info = starting_values_info
        self.starting_values_note = starting_values_info['note'] if starting_values_info else None
        # Covariance matrix of the estimates: by default the optimiser's inverse-Hessian
        # approximation (hess_inv); otherwise, e.g., a cluster-robust matrix (vcov_type says which).
        # All standard errors below are computed from it.
        self.hess_inv = hess_inv
        self.vcov = hess_inv if vcov is None else vcov
        self.vcov_type = vcov_type
        hess_inv = self.vcov
        self.model = model
        self.cost = cost
        # For Student's t noise: 1/alpha degrees of freedom; unused otherwise. alpha is either fixed (given),
        # or estimated (lnalpha_matrix given: ln(alpha) = lnalpha_matrix @ delta_alpha, the last parameters).
        # When estimated as a constant, alpha and nu = 1/alpha are the estimates, with standard errors
        # alpha_se and nu_se (delta method); with covariates, alpha is None and alpha_values gives alpha
        # for each observation.
        self.alpha_estimated = lnalpha_matrix is not None
        self.lnalpha_matrix = lnalpha_matrix
        self.lnalpha_eq = lnalpha
        self.alpha = alpha
        if self.alpha_estimated:
            k5 = lnalpha_matrix.shape[1]
            delta, delta_se = theta[-k5:], np.sqrt(np.diag(hess_inv))[-k5:]
            self.alpha_values = np.exp(lnalpha_matrix @ delta)
            if np.all(lnalpha_matrix == lnalpha_matrix[0]):
                self.alpha = float(np.exp(delta[0]))
                self.alpha_se = self.alpha * delta_se[0]
                # (alpha = 0 at a boundary estimate of the fit sequence: normal noise, nu infinite; alpha NaN at the
                # deterministic frontier, sigma_v = 0, where it is not identified, and so is nu)
                self.nu, self.nu_se = ((1 / self.alpha, delta_se[0] / self.alpha) if self.alpha > 0
                                       else (np.nan, np.nan) if np.isnan(self.alpha) else (np.inf, np.nan))
            else:
                self.alpha = None
                self.deltaalpha, self.deltaalpha_se = delta, delta_se
        # Error components ('VU' or 'VW'; see estimate). For a model with time-invariant components,
        # panel is a dict with id_var, time_var, n_groups, T_min, T_max, T_mean and scaling (the
        # covariates in sigma_w that vary over time within firms); None otherwise.
        self.components = components
        self.panel = panel_info
        self.nobs = len(residual)
        self.param_names = (list(param_names) if param_names is not None and len(param_names) == len(theta)
                            else [f"theta{i}" for i in range(len(theta))])
        self.obs_index = obs_index
        self.lnlikelihood = lnlikelihood
        self.frontier_eq = frontier
        self.lnsigmav_matrix = lnsigmav_matrix
        self.lnsigmav_eq = lnsigmav
        self.lnsigmau_matrix = lnsigmau_matrix
        self.lnsigmau_eq = lnsigmau
        self.lnmu_matrix = lnmu_matrix
        self.lnmu_eq = lnmu
        self.mu_matrix = mu_matrix
        self.mu_eq = mu
        self.theta = theta
        self.theta_se = np.sqrt(np.diag(hess_inv))
        self.theta_pval =  2*norm.cdf(-abs(theta/np.sqrt(np.diag(hess_inv))))
        self.theta_star = calculate_stars(2*norm.cdf(-abs(theta/
                                                          np.sqrt(np.diag(hess_inv)))))
        self.beta = theta[0:k1]
        self.beta_se = np.sqrt(np.diag(hess_inv))[0:k1]
        self.beta_pval =  2*norm.cdf(-abs(theta[0:k1]/np.sqrt(np.diag(hess_inv))[0:k1]))
        self.beta_star = calculate_stars(2*norm.cdf(-abs(theta[0:k1]/
                                                         np.sqrt(np.diag(hess_inv))[0:k1])))
        if (self.lnsigmav_matrix is None or np.all(self.lnsigmav_matrix == self.lnsigmav_matrix[0])):
            self.sigmav = np.exp(theta[k1])
            self.sigmav_se = np.sqrt(np.exp(theta[k1])**2*np.diag(hess_inv)[k1])
        else:
            self.deltav = theta[k1:k1+k2]
            self.deltav_se = np.sqrt(np.diag(hess_inv))[k1:k1+k2]
            self.deltav_pval =  2*norm.cdf(-abs(theta[k1:k1+k2]/np.sqrt(np.diag(hess_inv))[k1:k1+k2]))
            self.deltav_star = calculate_stars(2*norm.cdf(-abs(theta[k1:k1+k2]/
                                                         np.sqrt(np.diag(hess_inv))[k1:k1+k2])))
        if (self.lnsigmau_matrix is None or np.all(self.lnsigmau_matrix == self.lnsigmau_matrix[0])):
            self.sigmau = np.exp(theta[k1+k2])
            self.sigmau_se = np.sqrt(np.exp(theta[k1+k2])**2*np.diag(hess_inv)[k1+k2])
        else:
            self.deltau = theta[k1+k2:k1+k2+k3]
            self.deltau_se = np.sqrt(np.diag(hess_inv))[k1+k2:k1+k2+k3]
            self.deltau_pval =  2*norm.cdf(-abs(theta[k1+k2:k1+k2+k3]/
                                                np.sqrt(np.diag(hess_inv))[k1+k2:k1+k2+k3]))
            self.deltau_star = calculate_stars(2*norm.cdf(-abs(theta[k1+k2:k1+k2+k3]/
                                                         np.sqrt(np.diag(hess_inv))[k1+k2:k1+k2+k3])))
        if inefficiency_model(model) == 'ntn':
            if (self.mu_matrix is None or np.all(self.mu_matrix == self.mu_matrix[0])):
                self.mu = theta[k1+k2+k3]
                self.mu_se = np.sqrt(np.diag(hess_inv))[k1+k2+k3]
            else:
                self.deltamu = theta[k1+k2+k3:k1+k2+k3+k4]
                self.deltamu_se = np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4]
                self.deltamu_pval =  2*norm.cdf(-abs(theta[k1+k2+k3:k1+k2+k3+k4]/
                                                     np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4]))
                self.deltamu_star = calculate_stars(2*norm.cdf(-abs(theta[k1+k2+k3:k1+k2+k3+k4]/
                                                                    np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4])))
        if inefficiency_model(model) in ('ng','nnak'):
            if (self.lnmu_matrix is None or np.all(self.lnmu_matrix == self.lnmu_matrix[0])):
                self.mu = np.exp(theta[k1+k2+k3])
                self.mu_se = np.sqrt(np.exp(theta[k1+k2+k3])**2*np.diag(hess_inv)[k1+k2+k3])
            else:
                self.deltamu = theta[k1+k2+k3:k1+k2+k3+k4]
                self.deltamu_se = np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4]
                self.deltamu_pval =  2*norm.cdf(-abs(theta[k1+k2+k3:k1+k2+k3+k4]/
                                                     np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4]))
                self.deltamu_star = calculate_stars(2*norm.cdf(-abs(theta[k1+k2+k3:k1+k2+k3+k4]/
                                                                    np.sqrt(np.diag(hess_inv))[k1+k2+k3:k1+k2+k3+k4])))
        self.mean_eff = mean_eff
        self.supra_pc_mean_eff = supra_pc_mean_eff
        self.score = score
        self.iterations = iterations
        self.func_evals = func_evals
        self.score_evals = score_evals
        self.status = status
        self.success = success
        self.message = message
        self.yhat = yhat
        self.residual = residual
        self.eff_bc = eff_bc
        self.eff_jlms = eff_jlms
        self.eff_mode = eff_mode
        if 'W' in components:
            # The inefficiency component is W: also give its parameters W's names
            for u_name, w_name in (('sigmau', 'sigmaw'), ('sigmau_se', 'sigmaw_se'), ('mu', 'muw'), ('mu_se', 'muw_se'),
                                   ('deltau', 'deltaw'), ('deltau_se', 'deltaw_se'), ('lnsigmau_eq', 'lnsigmaw_eq'),
                                   ('lnmu_eq', 'lnmuw_eq'), ('mu_eq', 'muw_eq')):
                if hasattr(self, u_name):
                    setattr(self, w_name, getattr(self, u_name))

    def _inefficiency(self):
        """The inefficiency component: 'U' (components 'VU') or 'W' (components 'VW')."""
        return 'W' if 'W' in getattr(self, 'components', 'VU') else 'U'

    def __repr__(self):
        top_fields = ["model", "lnlikelihood", "status", "message", "iterations" , "func_evals",
                       "score_evals", "theta", "theta_se", "theta_pval", "theta_star","frontier_eq",
                       "beta", "beta_se", "beta_pval", "beta_star"]
        if (self.lnsigmav_matrix is None or np.all(self.lnsigmav_matrix == self.lnsigmav_matrix[0])):
            sigmav_fields = ["sigmav", "sigmav_se"]
        else:
            sigmav_fields = ["lnsigmav_eq", "deltav", "deltav_se", "deltav_pval", "deltav_star"]
        if (self.lnsigmau_matrix is None or np.all(self.lnsigmau_matrix == self.lnsigmau_matrix[0])):
            sigmau_fields = ["sigmau", "sigmau_se"]
            mean_fields = ["mean_eff", "supra_pc_mean_eff"]
        else:
            sigmau_fields = ["lnsigmau_eq", "deltau", "deltau_se", "deltau_pval", "deltau_star"]
            mean_fields = []
        mu_fields = [] # Default empty mu_fields models
        if inefficiency_model(self.model) in ('ntn'):
            if self.mu_matrix is None or np.all(self.mu_matrix == self.mu_matrix[0]):
                mu_fields = ["mu", "mu_se"]
            else:
                mu_fields = ["mu_eq", "deltamu", "deltamu_se", "deltamu_pval", "deltamu_star"]
                mean_fields = []
        elif inefficiency_model(self.model) in ('ng', 'nnak'):
            if self.lnmu_matrix is None or np.all(self.lnmu_matrix == self.lnmu_matrix[0]):
                mu_fields = ["mu", "mu_se"]
            else:
                mu_fields = ["lnmu_eq", "deltamu", "deltamu_se", "deltamu_pval", "deltamu_star"]
                mean_fields = []
        mid_fields_by_model = {
            "nhn": [],
            "nexp": [],
            "nr": [],
            "ntn": mu_fields,
            "ng": mu_fields,
            "nnak": mu_fields}
        bottom_fields = ["eff_bc", "eff_jlms", "eff_mode", "residual",
                         "yhat", "score", "hess_inv"]
        all_fields = (top_fields + sigmav_fields + sigmau_fields + mid_fields_by_model.get(self.model, [])
                      + mean_fields + bottom_fields)
        repr_string = "\n".join(
            f"{field}: {getattr(self, field.split(' ')[0].strip('()'), None)}" for field in all_fields)
        return repr_string

    def converged(self):
        """True if the optimiser reported success and the log-likelihood is finite."""
        return bool(self.success) and bool(np.isfinite(self.lnlikelihood))

    def coef_table(self):
        """
        Parameter estimates as a pandas DataFrame, one row per element of theta (named
        as in `param_names`), with columns coef, se, z, p and sig (significance stars:
        *** p<0.01, ** p<0.05, * p<0.1). Distributional parameters are on the scale on
        which they are estimated, e.g. ln(sigma_u) rather than sigma_u.
        """
        se = np.sqrt(np.diag(self.vcov))
        z = self.theta / se
        p = 2*norm.cdf(-np.abs(z))
        return pd.DataFrame({'coef': self.theta, 'se': se, 'z': z, 'p': p,
                             'sig': [calculate_star(v) if np.isfinite(v) else '' for v in p]},
                            index=pd.Index(self.param_names, name='parameter'))

    # --- Influence functions --------------------------------------------------------------------
    # The influence of a unit (observation or firm) on the estimates: V s_i, where s_i is the unit's
    # score (the derivative of its log-likelihood contribution at the estimates: analytic for the cross-
    # sectional normal-noise models in closed form, unless estimated with gradient='numerical', see
    # closed_form_scores; else by central differences, see numerical_scores) and V the
    # inverse of minus the numerical Hessian of the log-likelihood, approximately the change in the
    # estimates when the unit is added to the sample (as in rfrontier); with normalise=True,
    # Hampel's influence function, n V s_i, with n the number of units of the likelihood (observations;
    # firms with time-invariant components).

    _NATURAL_SCALE = {'ln_sigma_v': 'sigma_v', 'ln_sigma_u': 'sigma_u', 'ln_sigma_w': 'sigma_w',
                      'ln_mu': 'mu', 'ln_mu_w': 'mu_w', 'ln_alpha': 'alpha'}

    def _estimation_inputs(self):
        inputs = getattr(self, '_estimation', None)
        if inputs is None:
            raise ValueError("This model does not have the estimation data that influence functions need.")
        if inputs['mpmath']:
            raise NotImplementedError("Influence functions are not available for models estimated with the mpmath option.")
        if (getattr(self, 'fit_sequence', None) or {}).get('boundary_estimate'):
            raise ValueError("The estimates are on the boundary of the parameter space (sigma_u = 0, sigma_v = 0 or alpha = 0; see "
                             "fit_sequence), where the score and Hessian of the model's likelihood are not those of an "
                             "interior maximum, so influence functions are not available. Estimate the restricted model "
                             "(e.g. OLS, or the model with normal noise) to obtain its influence functions.")
        return inputs

    def _contributions(self, rows=None, groups=None, uniforms=None, data=None, matrices=None, alpha=None):
        """Function of the parameters giving the per-unit log-likelihood contributions, on the estimation
        sample, or on the given rows (with their own groups and draws), or on other data."""
        inputs = self._estimation_inputs()
        if matrices is None:
            matrices = [self.lnsigmav_matrix, self.lnsigmau_matrix, self.lnmu_matrix, self.mu_matrix]
            alpha = inputs['alpha']
            if rows is not None:
                matrices = [m[rows] for m in matrices]
                if isinstance(alpha, AlphaEquation):
                    alpha = AlphaEquation(alpha.matrix[rows])
        data = (inputs['data'] if rows is None else inputs['data'][rows]) if data is None else data
        groups = inputs['groups'] if rows is None and groups is None else groups
        uniforms = inputs['uniforms'] if rows is None and uniforms is None else uniforms
        return lambda p: loglik_contributions(p, data, groups, self.model, self.cost, *matrices, alpha,
                                              inputs['approximation'], uniforms, inputs.get('points', 13),
                                              inputs.get('width', 2))

    def _scores(self, contributions, data=None, matrices=None):
        """The units' scores at the estimates (one row per unit): analytic (closed_form_scores) for a cross-
        sectional normal-noise model in closed form estimated with gradient='analytic', on the estimation
        sample or on other data (data, matrices as for _contributions, without groups); else numerical_scores
        of contributions (the function from _contributions for the same units)."""
        inputs = self._estimation_inputs()
        if self._analytic_derivatives() is not None:
            data = inputs['data'] if data is None else data
            matrices = ([self.lnsigmav_matrix, self.lnsigmau_matrix, self.lnmu_matrix, self.mu_matrix]
                        if matrices is None else matrices)
            return closed_form_scores(self.theta, data, self.model, self.cost, *matrices)
        return numerical_scores(contributions, self.theta)

    def _analytic_derivatives(self):
        """(closed_form_scores, closed_form_hessian) if this model has them (see _analytic_derivatives), else None."""
        inputs = self._estimation_inputs()
        return _analytic_derivatives(self.model, inputs['groups'], inputs['approximation'], inputs['mpmath'],
                                     inputs.get('gradient', 'analytic'))

    def _influence_vcov(self):
        """V = inverse of minus the Hessian (that of the estimation if vcov='hessian'; else computed once:
        analytic where there is one, see _analytic_derivatives, else numerical)."""
        if getattr(self, 'vcov_type', None) and self.vcov_type.get('type') == 'hessian':
            return self.vcov
        if getattr(self, '_hessian_V', None) is None:
            contributions = self._contributions()
            derivatives = self._analytic_derivatives()
            hessian = None if derivatives is None else derivatives[1](
                self.theta, self._estimation_inputs()['data'], self.model, self.cost, self.lnsigmav_matrix,
                self.lnsigmau_matrix, self.lnmu_matrix, self.mu_matrix)
            self._hessian_V = hessian_vcov(lambda p: np.sum(contributions(p)), self.theta, hessian)
        return self._hessian_V

    def _fft_influence_bounds(self, data, matrices, alpha, codes=None):
        """For a model estimated with approximation='fft': bounds on the round-off errors of the influences
        V s_i (one row per observation, or per cluster given codes), from those of the log-densities
        (see the notes on the FFT approximation)."""
        inputs = self._estimation_inputs()
        bound = loglik_contributions(self.theta, data, None, self.model, self.cost, *matrices, alpha, 'fft', None,
                                     inputs.get('points', 13), inputs.get('width', 2), error=True)
        if codes is not None:
            bound = np.bincount(codes, weights=bound)
        return (bound[:, None] / score_steps(self.theta)[None, :]) @ np.abs(self._influence_vcov())

    def _natural_columns(self, frame):
        """Influence on sigma_v, sigma_u (sigma_w), mu (gamma, Nakagami) and alpha on their natural scale,
        by the delta method, for those that are constants; other columns are unchanged."""
        frame = frame.copy()
        for j, name in enumerate(self.param_names):
            if name in self._NATURAL_SCALE:
                frame[name] = frame[name] * np.exp(self.theta[j])
                frame = frame.rename(columns={name: self._NATURAL_SCALE[name]})
        return frame

    def influence(self, level=None, by=None, normalise=False, scale='estimation'):
        """
        Influence of each unit on the parameter estimates, as a DataFrame (one row per unit, one
        column per parameter): V s_i (the default, as in rfrontier: approximately the change in the
        estimates when the unit is added), or with normalise=True Hampel's influence function
        n V s_i, where s_i is the unit's score, V the inverse of minus the numerical Hessian and n
        the number of units of the likelihood (observations; firms with time-invariant components).

        level: 'observation' or 'firm'. The default is the unit of the likelihood: observations,
            or firms for models with time-invariant components (components='VW').
          * Firm level for a pooled (cross-sectional) model: the influence of each cluster, from
            the sum of its observations' scores; the clusters are those of the estimation's
            cluster option, or `by` (one label per observation).
          * Observation level for a model with time-invariant components: V (s_firm - s_firm
            without the observation), the one-step approximation to the effect of adding the
            observation to its firm (for a firm with one observation, the firm's influence).
        scale: 'estimation' (the parameters as estimated, e.g. ln sigma_u) or 'natural' (sigma_v,
            sigma_u, mu and alpha, where they are constants, by the delta method).
        For a model estimated with approximation='fft', a warning is given (and kept as
        influence_note) if the bound on the round-off error of any unit's influence is above
        _FFT_INFLUENCE_TOLERANCE = 1e-4 times the largest reliable influence on that parameter (see
        influence_curve).
        """
        inputs = self._estimation_inputs()
        self.influence_note = None
        groups = inputs['groups']
        panel = groups is not None
        level = level or ('firm' if panel else 'observation')
        if level not in ('observation', 'firm'):
            raise ValueError("level must be 'observation' or 'firm'")
        if scale not in ('estimation', 'natural'):
            raise ValueError("scale must be 'estimation' or 'natural'")
        V = self._influence_vcov()
        scores = self._scores(self._contributions())                        # one row per unit
        n_units = scores.shape[0]
        obs_index = self.obs_index if self.obs_index is not None else pd.RangeIndex(self.nobs)
        if level == 'firm' and panel:
            values, index = scores @ V, pd.Index(groups['labels'], name='firm')
        elif level == 'firm':
            if by is not None:
                labels = np.asarray(by).ravel()
                if labels.size != self.nobs:
                    raise ValueError(f"by has {labels.size} labels, but the model has {self.nobs} observations.")
                names, codes = np.unique(labels, return_inverse=True)
            elif inputs['cluster_codes'] is not None:
                codes = inputs['cluster_codes']
                names = inputs['cluster_labels']
            else:
                raise ValueError("Firm-level influence for a pooled model needs the firms: give by= (one label per "
                                 "observation), or estimate with cluster=<firm column>.")
            firm_scores = np.zeros((int(codes.max()) + 1, scores.shape[1]))
            np.add.at(firm_scores, codes, scores)
            values, index = firm_scores @ V, pd.Index(names, name=inputs.get('cluster_name') or 'firm')
        elif not panel:
            values, index = scores @ V, obs_index
        else:
            # each observation's contribution to its firm's score: s_firm minus the score of the firm
            # without the observation
            values = np.empty((self.nobs, scores.shape[1]))
            codes = groups['codes']
            uniforms = inputs['uniforms']
            for g in range(groups['n_groups']):
                rows = np.flatnonzero(codes == g)
                for t in rows:
                    keep = rows[rows != t]
                    if keep.size == 0:
                        values[t] = V @ scores[g]
                        continue
                    sub = firm_groups(np.zeros(keep.size))
                    sub['invariant'] = groups.get('invariant')
                    without = numerical_scores(self._contributions(rows=keep, groups=sub,
                                                                   uniforms=None if uniforms is None else uniforms[g:g+1]),
                                               self.theta)[0]
                    values[t] = V @ (scores[g] - without)
            index = obs_index
        if inputs['approximation'] == 'fft':
            # units whose influences the round-off in the FFT approximation may have spoiled
            firms = level == 'firm'
            bounds = self._fft_influence_bounds(inputs['data'], [self.lnsigmav_matrix, self.lnsigmau_matrix,
                                                                 self.lnmu_matrix, self.mu_matrix],
                                                inputs['alpha'], codes if firms else None)
            far = np.flatnonzero(_fft_unreliable(values, bounds))
            if far.size:
                unit = 'firm' if firms else 'observation'
                self.influence_note = (
                    f"The influence of {far.size} {unit}(s) ({', '.join(map(str, index[far][:10]))}"
                    f"{', ...' if far.size > 10 else ''}) may be inaccurate: they are so far out in the tails of the "
                    f"composed error that round-off in the FFT approximation could change it by more than "
                    f"{_FFT_INFLUENCE_TOLERANCE:g} times the largest influence on the same parameter. Check them with "
                    f"a model estimated by quadrature (or the closed form).")
                warnings.warn(self.influence_note)
        if normalise:
            values = values * n_units
        frame = pd.DataFrame(values, index=index, columns=self.param_names)
        return self._natural_columns(frame) if scale == 'natural' else frame

    def influence_curve(self, epsilon, x=None, covariates=None, normalise=False, scale='estimation'):
        """
        Influence function at a hypothetical observation with residual epsilon (an array of values)
        and regressors x (by default the means of the regressors in the estimation sample), as a
        DataFrame indexed by epsilon, one column per parameter: V s(epsilon), or n V s(epsilon) with
        normalise=True (see influence). It shows how much a single observation with that residual
        can move the estimates: bounded for thick-tailed noise (e.g. Student's t), unbounded for
        normal noise. covariates: a dict with the values of the covariates of any of the equations
        'lnsigmav', 'lnsigmau', 'lnmu', 'mu', 'lnalpha' (each a row of that design matrix; by default
        the sample means). For models with time-invariant components, the hypothetical observation
        is a firm observed once. For simulation, the curve uses the same draws at every epsilon. For a
        model estimated with approximation='fft', the curve is NaN (with a warning) at residuals so far
        out in the tails that round-off in the FFT approximation could change it by more than
        _FFT_INFLUENCE_TOLERANCE = 1e-4 times its largest value on the same parameter: the bound on that
        error is computed from the characteristic function and the grid, and so depends on the
        parameters (see the notes on the FFT approximation).
        """
        inputs = self._estimation_inputs()
        epsilon = np.atleast_1d(np.asarray(epsilon, dtype=float))
        m = epsilon.size
        data = inputs['data']
        k1 = data.shape[1] - 1
        x = data[:, 1:].mean(axis=0) if x is None else np.asarray(x, dtype=float).ravel()
        if x.size != k1:
            raise ValueError(f"x must have {k1} values (one per regressor, including any constant).")
        covariates = covariates or {}
        unknown = set(covariates) - {'lnsigmav', 'lnsigmau', 'lnmu', 'mu', 'lnalpha'}
        if unknown:
            raise ValueError(f"Unknown equations in covariates: {', '.join(sorted(unknown))}")
        def row(name, matrix):
            value = covariates.get(name)
            value = matrix.mean(axis=0) if value is None else np.asarray(value, dtype=float).ravel()
            if value.size != matrix.shape[1]:
                raise ValueError(f"covariates['{name}'] must have {matrix.shape[1]} values.")
            return np.tile(value, (m, 1))
        matrices = [row('lnsigmav', self.lnsigmav_matrix), row('lnsigmau', self.lnsigmau_matrix),
                    row('lnmu', self.lnmu_matrix), row('mu', self.mu_matrix)]
        alpha = inputs['alpha']
        if isinstance(alpha, AlphaEquation):
            alpha = AlphaEquation(row('lnalpha', alpha.matrix))
        y = x @ self.beta + epsilon
        curve_data = np.column_stack([y, np.tile(x, (m, 1))])
        groups = None
        if inputs['groups'] is not None:
            groups = firm_groups(np.arange(m))
            groups['invariant'] = inputs['groups'].get('invariant')
        uniforms = None
        if inputs['approximation'] == 'simulation':
            a = self.approximation
            uniforms = simulation_uniforms(m, a['draws'], a['draw_type'], a.get('seed', 0), a['antithetic'], a['burn'],
                                           a.get('halton_base', 2), True, a.get('halton_scramble', False),
                                           a.get('halton_shift', False))
        contributions = self._contributions(groups=groups, uniforms=uniforms, data=curve_data, matrices=matrices,
                                            alpha=alpha)
        values = self._scores(contributions, data=curve_data, matrices=matrices) @ self._influence_vcov()
        note = None
        if inputs['approximation'] == 'fft':
            # hypothetical residuals so far out in the tails that round-off in the FFT approximation may
            # have spoiled the curve
            unreliable = _fft_unreliable(values, self._fft_influence_bounds(curve_data, matrices, alpha))
            if np.any(unreliable):
                values = np.array(values, dtype=float)
                values[unreliable] = np.nan
                outside = epsilon[unreliable]
                note = (f"The influence curve is not computed (NaN) for {int(unreliable.sum())} of the {m} residuals "
                        f"({outside.min():.4g} to {outside.max():.4g}): they are so far out in the tails of the composed "
                        f"error that round-off in the FFT approximation could change the curve there by more than "
                        f"{_FFT_INFLUENCE_TOLERANCE:g} times its largest value. Use a model estimated by quadrature (or "
                        f"the closed form) for these residuals.")
                warnings.warn(note)
        if normalise:
            values = values * (inputs['groups']['n_groups'] if inputs['groups'] is not None else self.nobs)
        frame = pd.DataFrame(values, index=pd.Index(epsilon, name='epsilon'), columns=self.param_names)
        frame = self._natural_columns(frame) if scale == 'natural' else frame
        if note:
            frame.attrs['note'] = note
        return frame

    def _efficiency_at(self, params, predictor):
        """Efficiency predictions (one per observation) at the parameters `params`, as at estimation."""
        inputs = self._estimation_inputs()
        data, groups = inputs['data'], inputs['groups']
        matrices = dict(lnsigmav_matrix=self.lnsigmav_matrix, lnsigmau_matrix=self.lnsigmau_matrix,
                        lnmu_matrix=self.lnmu_matrix, mu_matrix=self.mu_matrix, alpha=inputs['alpha'], cost=self.cost)
        if NOISE_DISTRIBUTIONS.get(self.model) != 'normal':
            return _numerical_efficiency_from_params(params, data, groups, self.model, predictor, **matrices)
        if groups is not None:
            return firm_efficiency(params, data, groups, self.model, predictor, **matrices)
        return efficiency(params, data, self.model, predictor=predictor, **matrices)

    def efficiency_influence(self, predictor='bc', level=None, by=None, normalise=False, self_only=False):
        """
        Influence of each unit on the efficiency predictions, through the parameter estimates (as in
        rfrontier): G IF', where G (observations x parameters) is the derivative of each observation's
        efficiency prediction with respect to the parameters (numerically) and IF the units' influence
        on the parameters (see influence; level, by and normalise as there). Returns a DataFrame with
        one row per efficiency prediction and one column per unit: entry (j, i) is the influence of
        unit i on observation j's prediction. With self_only=True, a Series: each observation's
        influence on its own prediction (that of its firm, at firm level).
        predictor: 'bc' (E[exp(-U)|E=e]) or 'jlms' (exp(-E[U|E=e])).
        """
        if predictor not in ('bc', 'jlms'):
            raise ValueError("predictor must be 'bc' or 'jlms'")
        IF = self.influence(level=level, by=by, normalise=normalise)
        theta = np.asarray(self.theta, dtype=float)
        G = np.empty((self.nobs, theta.size))
        for j in range(theta.size):
            h = np.finfo(float).eps ** (1 / 3) * max(1.0, abs(theta[j]))
            up, down = theta.copy(), theta.copy()
            up[j] += h
            down[j] -= h
            G[:, j] = (np.asarray(self._efficiency_at(up, predictor)) - np.asarray(self._efficiency_at(down, predictor))) / (2 * h)
        obs_index = self.obs_index if self.obs_index is not None else pd.RangeIndex(self.nobs)
        effect = pd.DataFrame(G @ IF.values.T, index=obs_index, columns=IF.index)
        if not self_only:
            return effect
        if len(IF) == self.nobs and IF.index.equals(obs_index):     # observation level: the diagonal
            own = np.diag(effect.values)
        else:                                                       # firm level: the observation's own firm
            inputs = self._estimation_inputs()
            if inputs['groups'] is not None:
                codes = inputs['groups']['codes']
            elif by is not None:
                codes = np.unique(np.asarray(by).ravel(), return_inverse=True)[1]
            else:
                codes = inputs['cluster_codes']
            own = effect.values[np.arange(self.nobs), codes]
        return pd.Series(own, index=obs_index, name=f"influence on own {predictor} prediction")

    def predictions(self):
        """
        Observation-level results as a pandas DataFrame: yhat, residual, and the
        efficiency predictions eff_bc (Battese-Coelli), eff_jlms (JLMS) and eff_mode
        (conditional mode). For the N-G and N-NAK models FronPy computes two values of
        the mode predictor, given as eff_mode_1 and eff_mode_2. When the model was
        estimated from a DataFrame with formulae, the index is that of the estimation
        sample, so rows dropped for missing values can be matched back to the data.
        """
        out = {'yhat': self.yhat, 'residual': self.residual,
               'eff_bc': self.eff_bc, 'eff_jlms': self.eff_jlms}
        mode = np.asarray(self.eff_mode) if self.eff_mode is not None else None
        if mode is not None and mode.ndim == 2:
            out['eff_mode_1'], out['eff_mode_2'] = mode[0], mode[1]
        else:
            out['eff_mode'] = mode
        return pd.DataFrame({k: v for k, v in out.items() if v is not None}, index=self.obs_index)

    def noise_description(self):
        """Distribution of the noise V when it is not normal, e.g. "Student's t, 5 d.f. (alpha = 0.2, fixed)"; '' otherwise."""
        noise = NOISE_DISTRIBUTIONS.get(self.model)
        if noise == 't' and getattr(self, 'alpha_estimated', False):
            if self.alpha is not None and np.isnan(self.alpha):
                return ("Student's t, degrees of freedom estimated, but not identified at these estimates (sigma_v = 0: "
                        "no noise)")
            if self.alpha is not None:
                return (f"Student's t, degrees of freedom estimated: nu = 1/alpha = {self.nu:.4g} "
                        f"(alpha = {self.alpha:.4g}, s.e. {self.alpha_se:.4g})")
            return "Student's t, degrees of freedom estimated, ln(alpha) a function of covariates (nu = 1/alpha)"
        if noise == 't' and self.alpha:
            return f"Student's t, {1 / self.alpha:.4g} degrees of freedom (alpha = {self.alpha:.4g}, fixed)"
        if noise == 'logistic':
            return "logistic, with scale sigma_v (standard deviation sigma_v*pi/sqrt(3))"
        if noise == 'cauchy':
            return "Cauchy, with scale sigma_v"
        return ''

    def approximation_description(self):
        """How the likelihood was evaluated, e.g. 'simulated (1000 pseudorandom draws per observation, seed 0)'; '' if in closed form."""
        a = self.approximation
        if not a:
            return ''
        if a['method'] == 'simulation':
            if a['draw_type'] == 'halton':
                randomised = [w for w, on in (('scrambled', a.get('halton_scramble')), ('shifted', a.get('halton_shift'))) if on]
                draw_type = f"Halton (base {a.get('halton_base', 2)}{', ' + ' and '.join(randomised) if randomised else ''})"
            else:
                draw_type = a['draw_type']
            kind = f"{a['draws']} {draw_type} draws per {a['per']}"
            if a.get('identical_draws'):
                kind += f", the same for every {a['per']}"
            if a.get('antithetic'):
                kind += ", half of them antithetic"
            if a.get('burn'):
                kind += f", first {a['burn']} discarded"
            if 'seed' in a:
                kind += f", seed {a['seed']}"
            return f"simulated ({kind})"
        if a['method'] == 'fft':
            return f"FFT approximation (grid of at least 2^{a['points']} points, width {a['width']:g})"
        return {'adaptive': 'adaptive quadrature', 'gauss-legendre': 'Gauss-Legendre quadrature'}[a['quadrature_method']]

    def se_description(self):
        """How the standard errors were computed, as a sentence fragment."""
        v = getattr(self, 'vcov_type', None)
        if (getattr(self, 'fit_sequence', None) or {}).get('boundary_estimate'):
            # (see _boundary_result: the restricted model's standard errors)
            if self.fit_sequence['best_boundary'][2].get('kind') == 'deterministic':
                if np.any(np.isfinite(np.diag(self.vcov))):
                    return ("Standard errors are those of the deterministic frontier at the boundary point "
                            "(sigma_v = 0), from its analytic Hessian")
                return ("Standard errors are not reported: the estimates are a deterministic frontier (sigma_v = 0), "
                        "where the usual asymptotic theory does not apply")
            if v and v.get('type') == 'cluster':
                return (f"Standard errors are those of the restricted model at the boundary point, clustered by "
                        f"{v['variable']} ({v['n_clusters']} clusters), using a numerical Hessian")
            return "Standard errors are those of the restricted model at the boundary point, from its numerical Hessian"
        if v and v.get('type') == 'cluster':
            return (f"Standard errors are clustered by {v['variable']} ({v['n_clusters']} clusters), "
                    f"using a numerical Hessian")
        if v and v.get('type') == 'hessian':
            return "Standard errors are from the inverse of the numerical Hessian"
        return "Standard errors are from the optimiser's inverse-Hessian approximation"

    def natural_scale_parameters(self):
        """
        [(name, estimate, standard error)] for sigma_v, sigma_u and mu on their natural
        scale, for those that are constants (not modelled with covariates). For a model whose
        inefficiency component is W, the names are sigma_w and mu_w. With estimated degrees of
        freedom (a constant), also alpha and nu = 1/alpha.
        """
        w = self._inefficiency() == 'W'
        estimated = (('alpha', 'alpha'), ('nu', 'nu')) if getattr(self, 'alpha_estimated', False) else ()
        out = [(label, getattr(self, attr, None), getattr(self, attr + '_se', None))
               for label, attr in (('sigma_v', 'sigmav'), ('sigma_w' if w else 'sigma_u', 'sigmau'),
                                   ('mu_w' if w else 'mu', 'mu')) + estimated]
        return [(l, v, s) for l, v, s in out if v is not None and np.ndim(v) == 0]

    def _homogeneous_u(self):
        # The distribution of U is the same for all observations (no covariates in sigma_u or mu)
        return hasattr(self, 'sigmau') and (inefficiency_model(self.model) not in ('ntn', 'ng', 'nnak') or hasattr(self, 'mu'))

    def mean_efficiency(self):
        """
        Unconditional mean efficiency E[exp(-U)], or None where it is not defined here
        (when sigma_u or mu is modelled with covariates) or could not be computed.
        """
        if (self._homogeneous_u() and self.mean_eff is not None and np.ndim(self.mean_eff) == 0
                and np.isfinite(self.mean_eff)):
            return float(self.mean_eff)
        return None

    def to_latex(self, **kwargs):
        """This model's results as a LaTeX table (see fronpy.results_table for the options)."""
        return results_table([self], fmt='latex', **kwargs)

    def to_html(self, **kwargs):
        """This model's results as an HTML table (see fronpy.results_table for the options)."""
        return results_table([self], fmt='html', **kwargs)

    def summary(self):
        """A readable text summary of the estimation results."""
        table = self.coef_table()
        title = f"{MODEL_NAMES.get(self.model, self.model)} stochastic frontier model ('{self.model}')"
        if self.cost is not None:
            title += f", {'cost' if self.cost else 'production'} frontier"
        lines = [title, f"Frontier: {self.frontier_eq}"]
        components = getattr(self, 'components', 'VU')
        lines.append("Error components: " + ", ".join(f"{c} ({COMPONENTS[c]})" for c in components))
        if self.noise_description():
            lines.append("Noise: " + self.noise_description())
        if getattr(self, 'panel', None):
            p = self.panel
            T = f"T = {p['T_min']}" if p['T_min'] == p['T_max'] else f"T = {p['T_min']} to {p['T_max']} (mean {p['T_mean']:.2f})"
            lines.append(f"Firms: {p['n_groups']} ('{p['id_var']}'), {T}")
            if p['scaling']:
                lines.append(f"W_it = sigma_w_it * w_i: scaled over time by {', '.join(p['scaling'])} (time-varying "
                             f"covariates in ln sigma_w)")
            else:
                lines.append("W_it = w_i: constant over time for each firm")
        w = self._inefficiency() == 'W'
        for label, eq in (('ln sigma_v', self.lnsigmav_eq), ('ln sigma_w' if w else 'ln sigma_u', self.lnsigmau_eq),
                          ('ln mu_w' if w else 'ln mu', self.lnmu_eq), ('mu_w' if w else 'mu', self.mu_eq),
                          ('ln alpha', getattr(self, 'lnalpha_eq', None))):
            if eq:
                lines.append(f"{label}: {eq}")
        lines.append(f"Observations: {self.nobs}    Parameters: {len(self.theta)}    "
                     f"Log-likelihood: {self.lnlikelihood:.4f}")
        if self.approximation_description():
            lines.append("Likelihood: " + self.approximation_description())
        lines.append(f"Converged: {'yes' if self.converged() else 'NO'} ({self.message})    "
                     f"Iterations: {self.iterations}")
        if not self.converged():
            lines.append("WARNING: the optimiser did not converge, so the estimates, standard errors and")
            lines.append("significance stars below are not reliable. Try other starting values.")
        if getattr(self, 'starting_values_note', None):
            lines += textwrap.wrap("Starting values: " + self.starting_values_note, width=100)
        if (getattr(self, 'pbdv_integral', None) or {}).get('note'):
            lines += textwrap.wrap(self.pbdv_integral['note'], width=100)
        sequence = getattr(self, 'fit_sequence', None)
        if sequence:
            lines.append("Fit sequence (boundary checks and starting values):")
            texts = sequence['steps'] + [r['text'] for r in sequence['runs']] + [sequence['conclusion']]
            if sequence.get('student_t'):
                texts.append(sequence['student_t'])
            for text in texts:
                lines += textwrap.wrap(text, width=100, initial_indent="  ", subsequent_indent="    ")
        width = max(12, max(len(name) for name in table.index))
        rule = "-" * (width + 46)
        lines += [rule, f"{'':{width}} {'coef':>11} {'s.e.':>11} {'z':>8} {'P>|z|':>7}", rule]
        for name, row in table.iterrows():
            lines.append(f"{name:{width}} {row.coef:11.4f} {row.se:11.4f} {row.z:8.2f} {row.p:7.3f} {row.sig}")
        lines.append(rule)
        natural = self.natural_scale_parameters()
        for label, value, se in natural:
            lines.append(f"{label:{width}} {value:11.4f} {se:11.4f}")
        homogeneous_u = self._homogeneous_u()
        if self.mean_efficiency() is not None:
            lines.append(f"{'E[exp(-' + self._inefficiency() + ')]':{width}} {self.mean_eff:11.4f}")
        if natural or homogeneous_u:
            lines.append(rule)
        lines.append("*** p<0.01, ** p<0.05, * p<0.1. " + self.se_description() + ";")
        extra = ", alpha and nu" if getattr(self, 'alpha_estimated', False) else ""
        lines.append(f"those for sigma_v, sigma_u and mu{extra} by the delta method.")
        return "\n".join(lines)

_DISTRIBUTIONAL = ('ln_sigma_v', 'ln_sigma_u', 'ln_mu', 'mu', 'ln_sigma_w', 'ln_mu_w', 'mu_w', 'ln_alpha')
MODEL_ABBREVIATIONS = {'nhn': 'N-HN', 'ntn': 'N-TN', 'nexp': 'N-EXP', 'ng': 'N-G', 'nr': 'N-R',
                       'nnak': 'N-NAK', 'thn': 'T-HN', 'ttn': 'T-TN', 'texp': 'T-EXP', 'tg': 'T-G',
                       'tnak': 'T-NAK', 'tr': 'T-R'}
MODEL_ABBREVIATIONS.update({prefix + suffix: prefix.upper() + MODEL_ABBREVIATIONS[normal][1:]
                            for prefix in ('l', 'c') for suffix, normal in _INEFFICIENCY_SUFFIXES.items()})   # L-HN, C-HN, ...
MODEL_ABBREVIATIONS.update({'hn': 'HN', 'tn': 'TN', 'exp': 'EXP', 'g': 'G', 'nak': 'NAK',
                            'r': 'R'})      # the deterministic frontiers (no noise)
_ROW_LABELS = {
    'latex': {'ln_sigma_v': r'$\ln\sigma_V$', 'ln_sigma_u': r'$\ln\sigma_U$', 'ln_mu': r'$\ln\mu$', 'mu': r'$\mu$',
              'sigma_v': r'$\sigma_V$', 'sigma_u': r'$\sigma_U$', 'mu_natural': r'$\mu$',
              'mean_eff': r'$\mathbb{E}[\exp(-U)]$',
              'ln_sigma_w': r'$\ln\sigma_W$', 'ln_mu_w': r'$\ln\mu_W$', 'mu_w': r'$\mu_W$',
              'sigma_w': r'$\sigma_W$', 'mu_w_natural': r'$\mu_W$', 'mean_eff_w': r'$\mathbb{E}[\exp(-W)]$',
              'ln_alpha': r'$\ln\alpha$', 'alpha': r'$\alpha$', 'nu': r'$\nu=1/\alpha$'},
    'html': {'ln_sigma_v': 'ln &sigma;<sub>V</sub>', 'ln_sigma_u': 'ln &sigma;<sub>U</sub>', 'ln_mu': 'ln &mu;',
             'mu': '&mu;', 'sigma_v': '&sigma;<sub>V</sub>', 'sigma_u': '&sigma;<sub>U</sub>', 'mu_natural': '&mu;',
             'mean_eff': 'E[exp(&minus;U)]',
             'ln_sigma_w': 'ln &sigma;<sub>W</sub>', 'ln_mu_w': 'ln &mu;<sub>W</sub>', 'mu_w': '&mu;<sub>W</sub>',
             'sigma_w': '&sigma;<sub>W</sub>', 'mu_w_natural': '&mu;<sub>W</sub>', 'mean_eff_w': 'E[exp(&minus;W)]',
             'ln_alpha': 'ln &alpha;', 'alpha': '&alpha;', 'nu': '&nu; = 1/&alpha;'},
    'text': {'ln_sigma_v': 'ln sigma_V', 'ln_sigma_u': 'ln sigma_U', 'ln_mu': 'ln mu', 'mu': 'mu',
             'sigma_v': 'sigma_V', 'sigma_u': 'sigma_U', 'mu_natural': 'mu', 'mean_eff': 'E[exp(-U)]',
             'ln_sigma_w': 'ln sigma_W', 'ln_mu_w': 'ln mu_W', 'mu_w': 'mu_W',
             'sigma_w': 'sigma_W', 'mu_w_natural': 'mu_W', 'mean_eff_w': 'E[exp(-W)]',
             'ln_alpha': 'ln alpha', 'alpha': 'alpha', 'nu': 'nu = 1/alpha'}}
# Restricted models shown with fixed values when the model they are a special case of is in
# the same table: (restricted model, general model, row of the general model's parameter,
# value of that parameter's intercept under the restriction, value of mu on its natural
# scale, or None if mu is not a natural-scale shape parameter).
_FIXED_VALUES = [('nexp', 'ng', 'ln_mu', 0.0, 1.0),
                 ('nhn', 'nnak', 'ln_mu', float(np.log(0.5)), 0.5),
                 ('nr', 'nnak', 'ln_mu', 0.0, 1.0),
                 ('nhn', 'ntn', 'mu', 0.0, None)]
# ... and the same special cases among the models with each non-normal noise distribution
_FIXED_VALUES += [tuple({v: k for k, v in NON_NORMAL_MODELS.items() if k.startswith(prefix)}[c] for c in r[:2]) + r[2:]
                  for prefix in NOISE_PREFIXES for r in _FIXED_VALUES[:4]]
# ... and among the deterministic frontiers
_FIXED_VALUES += [tuple({v: k for k, v in DETERMINISTIC_MODELS.items()}[c] for c in r[:2]) + r[2:]
                  for r in _FIXED_VALUES[:4]]

def latex_escape(text):
    """Escape LaTeX special characters in plain text (e.g. variable or model names)."""
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
                    '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(c, c) for c in str(text))

def _canonical_param(name):
    """'ln_sigma_u' (a constant) and 'ln_sigma_u:Intercept' (intercept of an equation) share a row."""
    return name + ':Intercept' if name in _DISTRIBUTIONAL else name

def results_table(models, fmt='latex', names=None, digits=4, caption=None, label=None, full_document=False,
                  model_types='full', natural_scale=True, mean_efficiency=True, fixed_values=True):
    """
    Estimation results as a table comparing one or more models, one column per model, in
    the style of a journal table: coefficients with significance stars and standard errors
    in parentheses beneath them; sigma_v, sigma_u and mu on their natural scale and
    E[exp(-U)] where defined; and the log-likelihood and number of observations, followed
    by notes.

    Rows are matched across models: a frontier covariate appears on one row for every
    model that includes it, and so does each distributional parameter (a constant
    distributional parameter shares a row with the intercept of that parameter's equation
    in models where it depends on covariates). For restricted models, the fixed values
    that define them are shown, without standard errors, when the more general model is
    in the same table: mu = 1 for N-EXP alongside N-G, mu = 0.5 for N-HN alongside N-NAK,
    and mu = 0 for N-HN alongside N-TN.

    Parameters:
        models: a fitted model (Frontier), a list of them, or a dict {name: model}.
        fmt (str): 'latex' (booktabs), 'html' (inline styles, so the table keeps its
                   formatting when copied into a word processor) or 'text' (plain text).
        names (list of str, optional): column headings; defaults to the dict keys, or
                   'Model 1', 'Model 2', ... ('Estimate' for a single model).
        digits (int): decimal places. Default 4.
        caption, label (str, optional): caption (all formats) and LaTeX label.
        full_document (bool): HTML only. If True, return a complete HTML page, which can
                   be opened in a browser or in Word and copied from there.
        model_types: second heading row giving each model's type: 'full' (e.g.
                   'Normal-gamma'), 'short' (e.g. 'N-G') or None (no such row).
        natural_scale (bool): include sigma_v, sigma_u and mu on their natural scale.
        mean_efficiency (bool): include E[exp(-U)] where it is defined.
        fixed_values (bool): show the fixed values of restricted models, as above.

    Returns:
        str: the table.

    Models that did not converge are marked with a dagger and a note.
    """
    if fmt not in ('latex', 'html', 'text'):
        raise ValueError("fmt must be 'latex', 'html' or 'text'")
    if model_types not in ('full', 'short', None):
        raise ValueError("model_types must be 'full', 'short' or None")
    if isinstance(models, Frontier):
        models = [models]
    if isinstance(models, dict):
        names = list(models) if names is None else names
        models = list(models.values())
    models = list(models)
    if not models:
        raise ValueError("No models given.")
    if names is None:
        names = ['Estimate'] if len(models) == 1 else [f"Model {i+1}" for i in range(len(models))]
    if len(names) != len(models):
        raise ValueError("names must have one entry per model.")
    latex, text_fmt = fmt == 'latex', fmt == 'text'
    import html as _html
    import textwrap as _textwrap
    esc = latex_escape if latex else (str if text_fmt else _html.escape)
    labels = _ROW_LABELS[fmt]

    # ---- the table's content, independent of format ----
    # cells: ('num', value, stars) | ('se', value) | ('fixed', value) | ('fixedse',) | ('int', n) | ('blank',)
    present = {m.model for m in models}
    comp = lambda m: getattr(m, 'components', 'VU')
    sfx = lambda m: '_w' if 'W' in comp(m) else ''        # parameters of W are named ln_sigma_w, ln_mu_w, mu_w
    present_pairs = {(m.model, comp(m)) for m in models}
    # fixed values for a restricted model, when the general model with the same components is in the table
    fixed_for = [[r for r in _FIXED_VALUES if fixed_values and m.model == r[0] and (r[1], comp(m)) in present_pairs]
                 for m in models]
    used_rules = []
    for m, rules in zip(models, fixed_for):
        used_rules += [(r, sfx(m)) for r in rules if (r, sfx(m)) not in used_rules]
    params = [{_canonical_param(n): (row.coef, row.se, row.sig) for n, row in m.coef_table().iterrows()} for m in models]
    frontier_keys, dist_keys = [], {b: [] for b in _DISTRIBUTIONAL}
    for p in params:
        for key in p:
            base = key.partition(':')[0]
            target = dist_keys[base] if base in _DISTRIBUTIONAL else frontier_keys
            if key not in target:
                target.append(key)
    for base in _DISTRIBUTIONAL:   # intercept (or constant) first, then covariates
        dist_keys[base].sort(key=lambda k: not k.endswith(':Intercept'))
    blocks = [[], [], []]          # parameters; natural-scale parameters and E[exp(-U)]; statistics
    natural_shown = []             # natural-scale parameters in the table (standard errors by the delta method)
    for key in frontier_keys + [k for b in _DISTRIBUTIONAL for k in dist_keys[b]]:
        base, _, covariate = key.partition(':')
        values, ses = [], []
        for p, rules, m in zip(params, fixed_for, models):
            rule = next((r for r in rules if r[2] + sfx(m) == base), None)
            if key in p:
                values.append(('num', p[key][0], p[key][2]))
                ses.append(('se', p[key][1]))
            elif rule is not None:
                values.append(('fixed', rule[3] if covariate == 'Intercept' else 0.0))
                ses.append(('fixedse',))
            else:
                values.append(('blank',))
                ses.append(('blank',))
        if base in _DISTRIBUTIONAL:
            has_covariates = any(not k.endswith(':Intercept') for k in dist_keys[base])
            row = labels[base] + (f": {esc(covariate)}" if has_covariates else '')
        else:
            row = esc(key)
        blocks[0] += [(row, values), ('', ses)]
    if natural_scale:
        natural = [{l: (v, s) for l, v, s in m.natural_scale_parameters() if not (l in ('mu', 'mu_w') and inefficiency_model(m.model) == 'ntn')}
                   for m in models]   # (the truncated normal's mu is a location parameter, shown above)
        for key in ('sigma_v', 'sigma_u', 'sigma_w', 'mu', 'mu_w', 'alpha', 'nu'):
            if not any(key in d for d in natural):
                continue
            values, ses = [], []
            for d, rules, m in zip(natural, fixed_for, models):
                rule = next((r for r in rules if r[4] is not None), None)
                if key in d:
                    values.append(('num', d[key][0], ''))
                    se = d[key][1]
                    # (none for a deterministic frontier, or a parameter on the boundary)
                    ses.append(('se', se) if se is not None and np.isfinite(se) else ('blank',))
                elif key == 'mu' + sfx(m) and rule is not None:
                    values.append(('fixed', rule[4]))
                    ses.append(('fixedse',))
                else:
                    values.append(('blank',))
                    ses.append(('blank',))
            blocks[1] += [(labels[key + '_natural' if key in ('mu', 'mu_w') else key], values), ('', ses)]
            if any(c[0] == 'se' for c in ses):
                natural_shown.append(labels[key + '_natural' if key in ('mu', 'mu_w') else key])
    if mean_efficiency:
        effs = [m.mean_efficiency() for m in models]
        for row_key, has in (('mean_eff', lambda m: sfx(m) == ''), ('mean_eff_w', lambda m: sfx(m) == '_w')):
            cells = [('num', v, '') if v is not None and has(m) else ('blank',) for v, m in zip(effs, models)]
            if any(c[0] == 'num' for c in cells):
                blocks[1].append((labels[row_key], cells))
    blocks[2].append(('Log-likelihood', [('num', m.lnlikelihood, '') for m in models]))
    blocks[2].append(('Observations', [('int', m.nobs) for m in models]))
    panels = [getattr(m, 'panel', None) for m in models]
    if any(panels):
        blocks[2].append(('Firms', [('int', p['n_groups']) if p else ('blank',) for p in panels]))
    if any(comp(m) != 'VU' for m in models):
        blocks[2].append(('Components', [('text', '+'.join(comp(m))) for m in models]))
    def noise_cell(m):
        if 'V' not in comp(m):
            return "none"           # a deterministic frontier
        noise = NOISE_DISTRIBUTIONS.get(m.model, 'normal')
        if noise == 't' and getattr(m, 'alpha_estimated', False):
            return "t (d.f. estimated)"
        if noise == 't' and getattr(m, 'alpha', None):
            return f"t ({1 / m.alpha:.4g} d.f.)"
        return {'logistic': 'logistic', 'cauchy': 'Cauchy'}.get(noise, 'normal')
    if any(NOISE_DISTRIBUTIONS.get(m.model) != 'normal' for m in models):
        blocks[2].append(('Noise', [('text', noise_cell(m)) for m in models]))
    approximations = [getattr(m, 'approximation', None) for m in models]
    if any(approximations):
        blocks[2].append(('Likelihood', [('text', 'closed form' if not a else
                                          f"simulated ({a['draws']} "
                                          f"{('scrambled ' if a.get('halton_scramble') else '') + 'Halton' if a['draw_type'] == 'halton' else 'pseudorandom'} "
                                          f"draws{', antithetic' if a.get('antithetic') else ''}"
                                          f"{', identical' if a.get('identical_draws') else ''})"
                                          if a['method'] == 'simulation' else
                                          (f"FFT ($2^{{{a['points']}}}$)" if latex else f"FFT (2^{a['points']})")
                                          if a['method'] == 'fft' else
                                          {'adaptive': 'adaptive quadrature', 'gauss-legendre': 'Gauss-Legendre'}
                                          [a['quadrature_method']]) for a in approximations]))

    # ---- notes ----
    def math(latex_text, html_text, plain_text):
        return latex_text if latex else (plain_text if text_fmt else html_text)
    dagger = math(r'$^\dagger$', '&dagger;', '+')
    abbrev = lambda code: MODEL_ABBREVIATIONS.get(code, code)
    notes = []
    frontier_types = {getattr(m, 'cost', None) for m in models}
    if len(frontier_types) == 1 and None not in frontier_types:
        notes.append(("Cost" if frontier_types.pop() else "Production") + " frontier" + ("s." if len(models) > 1 else "."))
    notes.append("Standard errors in parentheses.")
    notes.append(math(r"$^{***}$ $p<0.01$, $^{**}$ $p<0.05$, $^{*}$ $p<0.1$.",
                      "*** p&lt;0.01, ** p&lt;0.05, * p&lt;0.1.", "*** p<0.01, ** p<0.05, * p<0.1."))
    descriptions = [m.se_description() if hasattr(m, 'se_description') else
                    "Standard errors are from the optimiser's inverse-Hessian approximation" for m in models]
    if len(set(descriptions)) == 1:
        se_note = descriptions[0]
    else:   # different kinds of standard errors: say which model has which
        se_note = "; ".join(f"{n}: " + d.replace("Standard errors are ", "") for n, d in zip(names, descriptions))
        se_note = "Standard errors: " + se_note
    if natural_shown:
        listed = ", ".join(natural_shown[:-1]) + " and " + natural_shown[-1] if len(natural_shown) > 1 else natural_shown[0]
        notes.append(esc(se_note) + f", those for {listed} by the delta method.")
    else:
        notes.append(esc(se_note) + ".")
    mu_symbol = math(r"$\mu$", "&mu;", "mu")
    if used_rules:
        dash = math("--", "&ndash;", "--")
        restrictions = []
        for r, suffix in used_rules:
            value = r[4] if r[4] is not None else 0
            sub = "_W" if suffix else ""
            equation = math(f"$\\mu{sub} = {value:g}$", f"&mu;{'<sub>W</sub>' if suffix else ''} = {value:g}",
                            f"mu{sub} = {value:g}")
            restrictions.append(f"{equation} in {abbrev(r[0])} (the special case of {abbrev(r[1])})")
        notes.append(f"Values without a standard error ({dash}) are fixed by the restriction that defines the "
                     f"model: " + "; ".join(restrictions) + ".")
    truncated = [c for c in MODELS + tuple(DETERMINISTIC_MODELS) if c in present and inefficiency_model(c) == 'ntn']
    shaped = [c for c in MODELS + tuple(DETERMINISTIC_MODELS) if c in present and inefficiency_model(c) in ('ng', 'nnak')]
    if truncated and shaped:
        notes.append(mu_symbol + " is the location parameter of the truncated normal distribution in "
                     + " and ".join(abbrev(c) for c in truncated)
                     + ", and a shape parameter in " + " and ".join(abbrev(c) for c in shaped) + ".")
    if any(comp(m) != 'VU' for m in models):
        used = sorted({c for m in models for c in comp(m)}, key='VUHW'.index)
        key_text = "; ".join(f"{c} {COMPONENTS[c]}" for c in used)
        notes.append(f"Error components: {key_text}.")
        if 'W' in used:
            notes.append("Each firm has a single draw of W, which is constant over time unless "
                         + math(r"$\ln\sigma_W$", "ln &sigma;<sub>W</sub>", "ln sigma_W")
                         + " depends on time-varying covariates, by which it is then scaled.")
    if not all(m.converged() for m in models):
        notes.append(f"{dagger} The optimiser did not converge; these estimates are not reliable.")
    deterministic = [(n, m) for n, m in zip(names, models) if isinstance(m, DeterministicFrontier)]
    for n, m in deterministic:
        which = f"{n} is a" if len(models) > 1 else "A"
        on = (f"{m.on_frontier.size} observation(s) lie on the frontier" if m.on_frontier.size else
              "no observation lies on the frontier")
        notes.append(esc(f"{which} deterministic frontier (no noise), estimated by {m.description()}; {on}."))
    if len(models) == 1 and deterministic:
        notes.append(esc(deterministic[0][1].se_explanation()))
    elif deterministic:
        listed = lambda items: ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]
        without = [n for n, m in deterministic if not m.standard_errors_reported()]
        if without:
            notes.append(esc(f"No standard errors are reported for {listed(without)}: in a deterministic frontier the "
                             f"range of the dependent variable depends on the parameters, so the usual asymptotic "
                             f"theory of maximum likelihood does not apply (Smith, 1985)."))
        for n, m in deterministic:
            reason = m._se_reason()
            if m.standard_errors_reported():
                notes.append(esc(f"For {n}, standard errors are from the inverse of the analytic Hessian: {reason}."))
            elif reason:
                notes.append(esc(f"For {n}, {reason}."))
    for n, m in zip(names, models):
        sequence = getattr(m, 'fit_sequence', None) or {}
        if sequence.get('boundary_estimate'):
            which = f"For {n}, the" if len(models) > 1 else "The"
            note = esc(f"{which} estimates are {sequence['best_boundary'][0]}, on the boundary of the parameter "
                       f"space, whose log-likelihood is at least that of any interior fit; parameters on the "
                       f"boundary or not identified there have no standard error.")
            note = note.replace(esc("sigma_u = 0"), math(r"$\sigma_U = 0$", "&sigma;<sub>U</sub> = 0", "sigma_U = 0"))
            note = note.replace(esc("sigma_v = 0"), math(r"$\sigma_V = 0$", "&sigma;<sub>V</sub> = 0", "sigma_V = 0"))
            if sequence.get('normal_limit'):
                # the normal limit of the inefficiency: the parameter of the limit model that is not the model's
                limit = sequence['normal_limit']
                note += " " + esc(f"There the inefficiency distribution is normal, with standard deviation "
                                  f"{limit['tau']:.4f} ({limit['tau_se']:.4f}) and infinite mean, absorbed by the "
                                  f"intercept, and no efficiency predictions are reported.")
            if sequence.get('interpretation'):
                # how to read a deterministic frontier reported for a model with noise
                prefix = f"For {n}: " if len(models) > 1 else ""
                note += " " + esc(prefix + sequence['interpretation'])
            notes.append(note.replace(esc("alpha = 0"), math(r"$\alpha = 0$", "&alpha; = 0", "alpha = 0")))
    searched = [(n, m.starting_values_info) for n, m in zip(names, models) if getattr(m, 'starting_values_info', None)]
    for n, info in searched:
        which = f"For {n}, " if len(models) > 1 else ""
        text = starting_values_note(info, short=True).replace("sigma_v", "sigma_V")
        notes.append(esc(which + (text[0].upper() + text[1:] if not which else text) + "."))

    # ---- rendering ----
    def render(c):
        kind = c[0]
        if kind == 'num' and c[1] is not None and np.isneginf(c[1]):
            return math(r'$-\infty$', '&minus;&infin;', '-inf')       # ln sigma_u or ln alpha at a boundary point
        if kind == 'num' and c[1] is not None and np.isposinf(c[1]):
            return math(r'$\infty$', '&infin;', 'inf')       # the intercept, ln sigma_u or ln mu at the normal limit
        if kind == 'blank' or (kind in ('num', 'se', 'fixed') and (c[1] is None or not np.isfinite(c[1]))):
            return ''
        if kind in ('int', 'text'):
            return str(c[1])
        if kind == 'fixedse':
            return math('--', '&ndash;', '--')
        text = f"{c[1]:.{digits}f}"
        if text.startswith('-'):
            text = math('$-$', '&minus;', '-') + text[1:]
        if kind == 'se':
            return f"({text})"
        stars = c[2] if kind == 'num' else ''
        return text + (math(f"$^{{{stars}}}$", f"<sup>{stars}</sup>", stars) if stars else '')

    headings = [esc(n) + ('' if m.converged() else dagger) for n, m in zip(names, models)]
    header_rows = [headings]
    if model_types is not None:
        header_rows.append([esc(MODEL_NAMES.get(m.model, m.model) if model_types == 'full' else abbrev(m.model))
                            for m in models])
    blocks = [[(row, [render(c) for c in cells]) for row, cells in block] for block in blocks]
    ncol = len(models) + 1

    if text_fmt:
        rows = [('', h) for h in header_rows] + [r for block in blocks for r in block]
        label_width = max(len(r[0]) for r in rows)
        widths = [max(len(r[1][j]) for r in rows) for j in range(len(models))]
        line = lambda lab, cells: "  ".join([f"{lab:<{label_width}}"] + [f"{c:>{w}}" for c, w in zip(cells, widths)])
        rule = "-" * (label_width + sum(widths) + 2 * len(models))
        out = [caption] if caption else []
        out += [rule] + [line('', h) for h in header_rows]
        for block in blocks:
            if block:
                out.append(rule)
                out += [line(lab, cells) for lab, cells in block]
        out.append(rule)
        out += _textwrap.wrap(" ".join(notes), width=max(60, len(rule)), break_on_hyphens=False)
        return "\n".join(out)

    if latex:
        out = ["% Requires \\usepackage{booktabs} and \\usepackage{amssymb} in the preamble.",
               "\\begin{table}[htbp]", "\\centering"]
        if caption:
            out.append(f"\\caption{{{caption}}}")
        if label:
            out.append(f"\\label{{{label}}}")
        out += [f"\\begin{{tabular}}{{l*{{{len(models)}}}{{c}}}}", "\\toprule"]
        out += [" & " + " & ".join(h) + " \\\\" for h in header_rows]
        for block in blocks:
            if block:
                out.append("\\midrule")
                out += [f"{lab} & " + " & ".join(cells) + " \\\\" for lab, cells in block]
        out += ["\\bottomrule", "\\end{tabular}"]
        # Notes as a paragraph below the table, so long notes wrap rather than widen the table
        out += ["\\par\\smallskip", "{\\footnotesize " + " ".join(notes) + "\\par}", "\\end{table}"]
        return "\n".join(out)

    cell = "padding:2px 10px; text-align:center;"
    first = "padding:2px 10px; text-align:left;"
    rule = {'top': "border-top:1.5pt solid #000;", 'mid': "border-top:0.75pt solid #000;",
            'bottom': "border-bottom:1.5pt solid #000;"}
    def tr(label_html, cells, style='', tag='td'):
        return (f"<tr><{tag} style=\"{first}{style}\">{label_html}</{tag}>" +
                "".join(f"<{tag} style=\"{cell}{style}\">{c}</{tag}>" for c in cells) + "</tr>")
    out = ["<table style=\"border-collapse:collapse; font-family:'Times New Roman', Times, serif; font-size:11pt;\">"]
    if caption:
        out.append(f"<caption style=\"caption-side:top; text-align:left; padding-bottom:4px;\">{_html.escape(caption)}</caption>")
    out.append(tr('', header_rows[0], rule['top'], 'th'))
    out += [tr('', h) for h in header_rows[1:]]
    started = False
    for block in blocks:
        for i, (lab, cells) in enumerate(block):
            out.append(tr(lab, cells, rule['mid'] if i == 0 else ''))
            started = True
    out[-1] = out[-1].replace(f"<td style=\"{first}", f"<td style=\"{first}{rule['bottom']}").replace(
        f"<td style=\"{cell}", f"<td style=\"{cell}{rule['bottom']}") if started else out[-1]
    out += [f"<tr><td colspan=\"{ncol}\" style=\"padding:2px 10px; font-size:9pt; text-align:left;\">{note}</td></tr>"
            for note in notes]
    out.append("</table>")
    table = "\n".join(out)
    if full_document:
        title = _html.escape(caption or "FronPy estimation results")
        return ("<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n"
                f"<title>{title}</title>\n</head>\n<body>\n{table}\n</body>\n</html>\n")
    return table

# --- Sequence of fits -------------------------------------------------------------------------------
#
# With fit_sequence=True, estimate() checks the boundary points of the model and fits it from several
# starting values. The boundary points are the OLS point (sigma_u = 0, and alpha = 0 for Student's t
# noise), the normal-noise frontier estimate (alpha = 0), the noise regression estimate (sigma_u = 0,
# e.g. Student's t regression), the deterministic frontier (sigma_v = 0; see below) and, for Student's t
# noise with gamma or Nakagami inefficiency, the normal limit of the inefficiency distribution (mu ->
# infinity; see _normal_limit_check). Since sigma_u,
# sigma_v and alpha are estimated on the log scale,
# the optimiser can approach these points but never reach them; but closed-form conditions say
# whether each is a local maximum of the likelihood:
#   * the OLS point, of the normal-noise likelihood, iff the residuals are skewed in the wrong
#     direction (Waldman, 1982, for any inefficiency distribution with positive skewness), and of the
#     Student's t regression likelihood iff they are lighter-tailed than normal (sum e^4 < 3 n s^4); of
#     the Student's t frontier likelihood iff both;
#   * the normal-noise estimate, of the Student's t frontier likelihood, iff the score for alpha there,
#     (sum E[V^4 | E = e_i] - 3 n sigma_v^4) / (4 sigma_v^4), is negative;
#   * the noise regression estimate, of the frontier likelihood, iff sum f_V''(e_i)/f_V(e_i) < 0 (for
#     normal noise this is zero, which is why the OLS point needs the third-order condition).
# Boundary points that are not local maxima give starting values next to them from which the
# likelihood increases. If a boundary point that is a local maximum has a log-likelihood at least that
# of the best interior fit (which can then only approach it), it is the maximum likelihood estimate and
# its estimates are reported (see _boundary_result): sigma_u = 0 (ln sigma_u = -inf, any shape parameter
# NaN, since it is not identified) or alpha = 0 (ln alpha = -inf), with the standard errors of the
# restricted model (the regression, or the normal-noise frontier) and none for the parameters on the
# boundary; otherwise the best interior fit that converged is reported (see FIT_SEQUENCE_POLISH_STEPS).
# These results are local: other interior maxima are possible, which is why several starting values
# are used.

# The third boundary, sigma_v = 0, is the deterministic frontier with the same inefficiency distribution
# (see _deterministic_check). With normal noise, near sigma_v = 0 the density of an observation with
# u_i > 0 is f_U(u_i)[1 + sigma_v^2 f_U''(u_i)/(2 f_U(u_i))] + o(sigma_v^2). Writing a for the index of
# f_U near zero (f_U(u) proportional to u^(a-1)):
# - a = 1 (half normal, exponential, truncated normal): some observations lie on the deterministic
#   frontier, and there the density halves as soon as sigma_v > 0; the deterministic frontier is always a
#   (strict) local maximum, though not a stationary point;
# - a > 1 (Rayleigh, gamma with mu > 1, Nakagami with mu > 1/2): every u_i > 0, the point is stationary,
#   and it is a local maximum if sum_i f_U''(u_i)/f_U(u_i) < 0 (always for the Rayleigh, the gamma with
#   mu <= 2 and the Nakagami with mu <= 1), and otherwise the likelihood increases with sigma_v there;
# - at the lower bound of the gamma or Nakagami shape (the deterministic estimate is then the exponential
#   or half-normal frontier) the likelihood of the model with noise is unbounded nearby (as sigma_v -> 0
#   with mu below the bound and the frontier through an observation), so the point is not a local
#   maximum, and it only gives a starting value.
# The a = 1 result also holds with logistic, Cauchy and Student's t noise (an observation on the frontier
# still has half the noise above it), for every alpha, which is not identified at sigma_v = 0, where there
# is no noise. For a > 1 the conditions above use the variance
# of the noise and have not been established for other noise (Cauchy noise has no variance), so there the
# deterministic frontier gives a starting value only, and the fit sequence says if its log-likelihood is at
# least that of the estimates reported.

FIT_SEQUENCE_ALPHA = 0.05      # alpha of the start next to alpha = 0 (20 degrees of freedom)
FIT_SEQUENCE_SIGMA_U = 0.1     # sigma_u of the start next to sigma_u = 0, as a fraction of sigma_v
FIT_SEQUENCE_SIGMA_V = 0.1     # sigma_v of the start next to sigma_v = 0, as a fraction of sigma_u
# A fit is only chosen if the optimiser converged. A fit that stopped without converging - e.g. one
# heading for sigma_v -> 0 with a gamma or Nakagami shape below its bound, where the likelihood
# increases without bound, so that no point is a maximum - is reported but not chosen. Before that, a
# fit that stopped without converging is restarted from where it stopped with central-difference
# gradients (relative steps FIT_SEQUENCE_POLISH_STEPS in turn, until one converges), and counts as
# converged if that converges: the
# optimiser's default forward differences (step 1.5e-8) turn rounding errors in the log-likelihood into
# gradient errors of order one (scipy's pbdv, in the closed-form N-G and N-NAK densities, is accurate to
# about 1e-9, so that over 500 observations the log-likelihood has noise of about 3e-9), and the line
# search then fails at a genuine maximum. Near the singularity, by contrast, the log-likelihood varies
# wildly (by about 100 in checks), and the restart fails too, at every step tried. (Only for gradient-
# based algorithms. At a very flat maximum, the smaller step is not always enough.)
FIT_SEQUENCE_POLISH_STEPS = (1e-4, 1e-3)
_GRADIENT_ALGORITHMS = ('BFGS', 'L-BFGS-B', 'CG')
# algorithms whose approximation to the inverse Hessian can give the default standard errors (L-BFGS-B's
# limited-memory approximation cannot: it can stay at, or near, its initial identity matrix)
_INVERSE_HESSIAN_ALGORITHMS = ('BFGS',)
# scipy's pbdv(v, z), in the closed-form N-G and N-NAK densities (order v = -mu and -2 mu), is not continuous
# in v at the negative integers: in checks against mpmath (30 digits), its error in log D_v(z) was about
# 1e-13 at an integer order and just below it, but about 1e-8 just above it (v = -1 + 1e-9, at z = 6), though
# D_v(z) itself is analytic in v. Over 2000 observations the log-likelihood then jumps by about 1e-6 as the
# shape crosses an integer order, and the optimiser's forward differences (step 1.5e-8) turn the jump into
# gradient errors of about 100: a fit started at an integer order - the base shape (mu = 1 for the gamma,
# 1/2 for the Nakagami), or the shapes compared for corrected OLS - could stop there, short of a higher
# maximum. Starting shapes at an integer order are therefore moved off it (ln mu up by
# _PBDV_INTEGER_NUDGE, to the accurate side), and a closed-form fit that converges to within
# _PBDV_INTEGER_TOL of an integer order (in relative terms) is restarted from ln mu -/+ _PBDV_INTEGER_NUDGE,
# the best of the fits being kept.
_PBDV_INTEGER_NUDGE = 1e-3
_PBDV_INTEGER_TOL = 1e-6


def _pbdv_order_index(model, lnmu_matrix, k1, k2, k3, approximation, mpmath):
    """
    The index in theta of ln mu, and the factor giving the order of pbdv from mu (1 for N-G, 2 for
    N-NAK), for a closed-form N-G or N-NAK model with a constant shape; else None.
    """
    if model not in ('ng', 'nnak') or approximation is not None or mpmath or lnmu_matrix is None:
        return None
    if lnmu_matrix.shape[1] != 1 or not np.all(lnmu_matrix == 1):
        return None
    return k1 + k2 + k3, (1.0 if model == 'ng' else 2.0)


def _at_integer_order(theta, where):
    """Whether the shape in theta puts the pbdv order at (or within _PBDV_INTEGER_TOL of) an integer."""
    if where is None:
        return False
    index, factor = where
    order = factor * np.exp(theta[index])
    return bool(np.isfinite(order) and abs(order - np.round(order)) <= _PBDV_INTEGER_TOL * max(1.0, order))


# The optimiser declares convergence when the largest element of the gradient is below tol*n, but where the
# log-likelihood is very flat in some direction (e.g. in ln mu, traded off against sigma_u) a fit can stop
# with a gradient below that, but well short of the maximum: N-G fits can stop near their starting shape,
# with shapes far from the shape at the maximum.
# BFGS's own inverse Hessian does not detect this: after one or two iterations it is still close to the
# identity, and in checks its g'H^-1 g both missed fits short of the maximum and flagged fits at one. The
# fit reported is therefore checked with the Hessian H of minus the log-likelihood (analytic where there is
# one, see minuslnlikelihood_hessian, else numerical; as Stata's
# nrtolerance): if H is positive definite and g'H^-1 g > _NEWTON_TOL (twice the gain in the log-likelihood
# predicted by a Newton step), the Newton step is taken, with step-halving; if H is not positive definite,
# the point is not a maximum, and a step is taken along the eigenvector of the most negative eigenvalue,
# either way. The optimiser is then restarted from there (with central-difference gradients, see
# FIT_SEQUENCE_POLISH_STEPS), up to _NEWTON_ROUNDS times, a restart being kept only if it converges to a
# higher log-likelihood.
_NEWTON_TOL = 1e-5
_NEWTON_ROUNDS = 3


def _newton_check(fun, result, args, tol, algorithm, jac=None, hess=None):
    """
    Check the converged optimiser result `result` of minimising fun(x, *args) with its Hessian,
    continuing the fit from a better point if it is not at a maximum (see _NEWTON_TOL). tol is the
    tolerance passed to the optimiser; jac and hess, the gradient and Hessian of fun (same arguments), if
    there are analytic ones (see _analytic_gradient and minuslnlikelihood_hessian; else numerical).
    Returns (result, info): info has 'decrement' (g'H^-1 g at the point checked, inf if H was not
    positive definite, NaN if it could not be computed), 'rounds' (the restarts kept) and 'gain' (the
    increase in the log-likelihood).
    """
    from statsmodels.tools.numdiff import approx_hess3, approx_fprime
    f = lambda x: fun(x, *args)
    start_fun = result.fun
    info = dict(decrement=np.nan, rounds=0, gain=0.0)
    for i in range(_NEWTON_ROUNDS):
        x = np.asarray(result.x, dtype=float)
        try:
            H = hess(x, *args) if hess is not None else approx_hess3(x, f)
            g = jac(x, *args) if jac is not None else approx_fprime(x, f, centered=True)
        except (FloatingPointError, ValueError, ZeroDivisionError):
            break
        if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
            break
        eigenvalues, eigenvectors = np.linalg.eigh((H + H.T) / 2)
        if eigenvalues.min() > 0:
            decrement = float(g @ np.linalg.solve(H, g))
            directions = [-np.linalg.solve(H, g)]
        else:
            decrement = np.inf
            directions = [eigenvectors[:, 0], -eigenvectors[:, 0]]
        if i == 0:
            info['decrement'] = decrement
        if decrement <= _NEWTON_TOL:
            break
        x1, f1 = None, result.fun
        for direction in directions:
            step = 1.0
            for _ in range(20):
                try:
                    ft = f(x + step * direction)
                except (FloatingPointError, ValueError, ZeroDivisionError):
                    ft = np.nan
                if np.isfinite(ft) and ft < f1:
                    x1, f1 = x + step * direction, ft
                    break
                step /= 2
        if x1 is None:
            break
        # (restarted with the analytic gradient where there is one, and otherwise with central-difference gradients,
        # as in the fit sequence's restarts, for a gradient-based algorithm: in checks, the default forward
        # differences often stopped with a loss of precision from the better point, where central differences
        # converged)
        options = ([dict(jac=jac)] if jac is not None else
                   [dict(jac='3-point', options=dict(finite_diff_rel_step=step)) for step in FIT_SEQUENCE_POLISH_STEPS]
                   if str(algorithm).upper() in _GRADIENT_ALGORITHMS else [{}])
        restart = None
        for option in options:
            try:
                attempt = minimize(fun, x1, args=args, tol=tol, method=algorithm, **option)
            except FloatingPointError:
                continue
            if (attempt.success and np.all(np.isfinite(attempt.x)) and np.isfinite(attempt.fun)
                    and attempt.fun < result.fun):
                restart = attempt
                break
        if restart is None:
            break
        result = restart
        info['rounds'] += 1
    info['gain'] = float(start_fun - result.fun)
    return result, info


def _quietly(function, *args, **kwargs):
    """Call function with its printed output suppressed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _noise_f2_ratio(model, v, sigma_v, alpha=None):
    """f_V''(v)/f_V(v) for the noise of `model` with scale sigma_v (and 1/alpha degrees of freedom for Student's t)."""
    noise = NOISE_DISTRIBUTIONS[model]
    z = np.asarray(v, dtype=float) / sigma_v
    if noise == 'normal':
        return (z * z - 1) / sigma_v**2
    if noise in ('t', 'cauchy'):
        a = 1.0 if noise == 'cauchy' else alpha
        return (1 + a) * ((1 + 2 * a) * z * z - 1) / ((1 + a * z * z)**2 * sigma_v**2)
    if noise == 'logistic':
        return (np.tanh(z / 2)**2 - 0.5 / np.cosh(z / 2)**2) / sigma_v**2
    raise ValueError(f"No noise density for model {model}")


def _ineff_f2_ratio(model, u, sigma_u, shape=None):
    """f_U''(u)/f_U(u), u > 0, for the gamma, Nakagami or Rayleigh inefficiency of `model` (U = sigma_u W, with
    FronPy's unit distributions), as (ln f_U)'' + ((ln f_U)')^2."""
    ineff = inefficiency_model(model)
    u = np.asarray(u, dtype=float)
    if ineff == 'ng':
        c = shape - 1.0
        d1, d2 = c / u - 1.0 / sigma_u, -c / u**2
    elif ineff in ('nnak', 'nr'):
        m = 1.0 if ineff == 'nr' else shape
        d1 = (2 * m - 1) / u - 2 * m * u / sigma_u**2
        d2 = -(2 * m - 1) / u**2 - 2 * m / sigma_u**2
    elif ineff == 'ntn':
        # N+(shape, sigma_u^2), shape the location: ln f_U = -(u - shape)^2/(2 sigma_u^2) + const
        d1, d2 = -(u - shape) / sigma_u**2, -1.0 / sigma_u**2
    else:
        raise ValueError(f"f_U''/f_U is only needed for the gamma, Nakagami, Rayleigh and truncated normal; got {model}")
    return d2 + d1 * d1


# The moment region of a model with normal noise and inefficiency with a shape parameter: if U accounts for a
# share w of the variance of E = V - sU, E has skewness gamma_W w^(3/2) and excess kurtosis kappa_W w^2 (normal
# noise adds neither), gamma_W and kappa_W being those of the unit inefficiency W. For skewness of absolute value
# g, w = (g/gamma_W)^(2/3) <= 1 needs gamma_W >= g, and the smallest excess kurtosis E can then have is the
# minimum over such shapes of kappa_W (g/gamma_W)^(4/3), reached with w = 1 (sigma_v = 0) for the gamma, for which
# it is (3/2) g^2 (kappa_W/gamma_W^2 = 3/2 for every shape). Residuals with excess kurtosis below that bound
# ("wrong kurtosis": lighter tails than any split between noise and inefficiency can give) are fitted best near
# sigma_v = 0 with nearly normal inefficiency (see _deterministic_interpretation). The bound is computed on a grid
# of shapes, the unit moments being cached.
_MOMENT_EDGE_SHAPES = {'ng': np.geomspace(0.01, 1e6, 600), 'nnak': np.geomspace(0.05, 100.0, 400),
                       'ntn': np.linspace(-20.0, 12.0, 641)}
_MOMENT_EDGE = {}


def _moment_edge(ineff):
    """(skewness, excess kurtosis) of the unit inefficiency of `ineff` on the grid of shapes (cached)."""
    if ineff not in _MOMENT_EDGE:
        rows = []
        for shape in _MOMENT_EDGE_SHAPES[ineff]:
            mean, var, k3, k4 = unit_inefficiency_moments(ineff, shape)
            if np.isfinite(k3) and np.isfinite(k4) and var > 0:
                rows.append((k3 / var**1.5, k4 / var**2))
        _MOMENT_EDGE[ineff] = np.array(rows)
    return _MOMENT_EDGE[ineff]


def _kurtosis_bound(ineff, skewness):
    """The smallest excess kurtosis the composed error can have, with normal noise and inefficiency of `ineff` (any
    shape and split of the variance), when its skewness has absolute value |skewness| (see the notes above); NaN if
    no shape is skewed enough."""
    edge = _moment_edge(ineff)
    g = abs(float(skewness))
    ok = edge[:, 0] >= g
    if not np.any(ok):
        return np.nan
    return float(np.min(edge[ok, 1] * (g / edge[ok, 0])**(4 / 3)))


def _deterministic_interpretation(data, model, cost, spec, lnl):
    """
    A note on how to read a deterministic frontier (sigma_v = 0) reported for `model` (normal noise): the moments
    of the OLS residuals and of the fitted inefficiency, and, where the data cannot separate noise from
    inefficiency (wrong skewness, wrong kurtosis, or a truncated normal far from its truncation point), a warning.
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape
    s = -1 if cost else 1
    ineff = inefficiency_model(model)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    m2 = np.mean(e**2)
    g3, g4 = np.mean(e**3) / m2**1.5, np.mean(e**4) / m2**2 - 3
    ll_ols = -n / 2 * (np.log(2 * np.pi * m2) + 1)
    theta = np.asarray(spec['theta'], dtype=float)
    sigma_u = np.exp(theta[k1 + 1])
    shape = (np.exp(theta[k1 + 2]) if ineff in ('ng', 'nnak') else theta[k1 + 2] / sigma_u if ineff == 'ntn'
             else None)
    with np.errstate(all='ignore'):
        _, var_w, k3_w, k4_w = unit_inefficiency_moments(ineff, shape)
        skew_u, kurt_u = k3_w / var_w**1.5, k4_w / var_w**2
    if np.isfinite(skew_u) and np.isfinite(kurt_u):
        fitted = f"the fitted inefficiency distribution has skewness {skew_u:.3f} and excess kurtosis {kurt_u:.3f}"
    else:
        # (scipy cannot compute the moments at very large shapes, where the distribution is nearly normal)
        fitted = f"the fitted inefficiency distribution is nearly normal (shape mu = {shape:.4g})"
    text = (f"Interpretation: the estimates are a deterministic frontier (sigma_v = 0), which attributes all of each "
            f"observation's deviation from the frontier to inefficiency. The OLS residuals have skewness {g3:.3f} "
            f"(standard error about {np.sqrt(6 / n):.3f}) and excess kurtosis {g4:.3f} (about {np.sqrt(24 / n):.3f}); "
            f"{fitted}.")
    wrong_skew = s * np.sum(e**3) > 0
    bound = _kurtosis_bound(ineff, g3) if ineff in _MOMENT_EDGE_SHAPES else np.nan
    if np.isfinite(bound) and not wrong_skew:
        text += (f" With noise, this model can only produce an excess kurtosis of at least {bound:.3f} for skewness of "
                 f"{abs(g3):.3f}.")
    reasons = []
    if wrong_skew:
        reasons.append("the residuals are skewed in the wrong direction for inefficiency")
    elif np.isfinite(bound) and g4 < bound:
        reasons.append("their skewness is weak and their kurtosis is below what any split between noise and "
                       "inefficiency can produce (wrong kurtosis), so the likelihood is highest with no noise and nearly "
                       "normal inefficiency")
    if ineff == 'ntn' and np.isfinite(kurt_u) and kurt_u < 0:
        reasons.append("the fitted truncated normal is far from its truncation point, so it is nearly symmetric and "
                       "lighter-tailed than the normal: in effect a normal distribution shifted away from the frontier")
    if reasons:
        text += (" Here " + "; and ".join(reasons) + ". So these data cannot separate noise from inefficiency: the "
                 "frontier is in effect the OLS line shifted up, the u_i absorb the noise, and the efficiency predictions "
                 "exp(-u_i) should not be read as measures of inefficiency. Compare the OLS fit, with no "
                 f"inefficiency (log-likelihood {ll_ols:.4f}, against {lnl:.4f} here).")
    else:
        text += ((" These moments are within what the model with noise can produce, but the likelihood is highest "
                  "with no noise.") if np.isfinite(bound) else " The likelihood is highest with no noise.")
        text += " As in any deterministic frontier, measurement error and outliers are attributed to inefficiency."
    return text


def _deterministic_check(data, model, cost, alpha, alpha_estimated):
    """
    The sigma_v = 0 boundary of the fit sequence (see the notes above): the deterministic frontier with the
    inefficiency distribution of `model`. Returns (steps, boundary entry (label, lnL, spec) if it is a local
    maximum of the model's likelihood, else None, starts, info), info being None if the deterministic
    frontier could not be estimated, else dict(label, lnL, candidate, reason).
    """
    k1 = data.shape[1] - 1
    ineff = inefficiency_model(model)
    noise = NOISE_DISTRIBUTIONS[model]
    code = {v: k for k, v in DETERMINISTIC_MODELS.items()}[ineff]
    dist = DETERMINISTIC_NAMES[code]
    label = f"the deterministic {dist} frontier (sigma_v = 0)"
    det = _quietly(estimate, data, model=code, components='U', cost=cost)
    if not (det.converged() and np.all(np.isfinite(det.theta)) and np.isfinite(det.lnlikelihood)):
        return ([f"Deterministic {dist} frontier (sigma_v = 0): {det.message} It is not used."], None, [], None)
    steps = [f"Deterministic {dist} frontier (sigma_v = 0): log-likelihood {det.lnlikelihood:.4f}."]
    # its parameters in those of the model: ln sigma_v = -inf (and, with estimated degrees of freedom, ln alpha
    # not identified); as a starting value, sigma_v next to zero (the same standard deviation for other noise)
    a_start = FIT_SEQUENCE_ALPHA if alpha_estimated else alpha
    start = np.insert(np.array(det.theta, dtype=float), k1,
                      np.log(noise_scale_from_sd(model, FIT_SEQUENCE_SIGMA_V * det.sigmau, a_start)))
    if alpha_estimated:
        start = np.append(start, np.log(FIT_SEQUENCE_ALPHA))
    start_label = f"{label[:-len(' (sigma_v = 0)')]} estimates, with sigma_v = {FIT_SEQUENCE_SIGMA_V} sigma_u"
    candidate, reason = False, None
    if ineff in ('nhn', 'nexp') or (ineff == 'ntn' and det.on_frontier.size > 0):
        # f_U(0) is finite and positive: each observation on the frontier loses ln 2 as soon as sigma_v > 0 (half the
        # noise is above it), and the point is a local maximum with normal, logistic, Cauchy and Student's t noise
        # (see the notes above). With Student's t noise alpha is not identified there.
        candidate = True
        steps.append(f"It is a local maximum of the likelihood at sigma_v = 0: with {dist} inefficiency, some "
                     f"observations lie on the frontier, and moving away from sigma_v = 0 lowers the likelihood"
                     + (" (whatever the degrees of freedom, which are not identified there)." if noise in ('t',)
                        and alpha_estimated else "."))
    elif noise != 'normal':
        reason = (f"whether it is a local maximum of the likelihood with {NOISE_NAMES[noise]} noise has not been "
                  f"established")
    elif getattr(det, 'at_bound', False):
        bound = '1' if ineff == 'ng' else '1/2'
        reason = (f"its shape is at the lower bound, mu = {bound}; below the bound the likelihood of this model is "
                  f"unbounded as sigma_v -> 0 near it, so it is not a local maximum")
    else:
        u = -np.asarray(det.residual) * (-1 if cost else 1)
        shape = getattr(det, 'mu', None)
        curvature = float(np.sum(_ineff_f2_ratio(ineff, u, det.sigmau, shape)))
        if curvature < 0:
            candidate = True
            steps.append(f"At it, sum f_U''/f_U = {curvature:.4g} < 0, so it is a local maximum of the likelihood at "
                         f"sigma_v = 0.")
        else:
            reason = f"at it sum f_U''/f_U = {curvature:.4g} > 0, so the likelihood increases with sigma_v there"
    starts = []
    entry = None
    if candidate:
        theta_b = np.insert(np.array(det.theta, dtype=float), k1, -np.inf)
        if alpha_estimated:
            theta_b = np.append(theta_b, np.nan)
        free = np.isfinite(theta_b)
        entry = (label, float(det.lnlikelihood),
                 dict(kind='deterministic', theta=theta_b, free=free, model=code, alpha=None,
                      vcov=np.array(det.vcov, dtype=float), se_explanation=det.se_explanation()))
        if noise != 'normal':
            # (with non-normal noise it is also a starting value, as it was before it was a boundary point here: a fit
            # from next to it may find an interior maximum with sigma_v small, which the other starts miss)
            steps.append("It is also used as a starting value.")
            starts.append((start_label, start))
    else:
        steps.append(f"It is used as a starting value only: {reason}.")
        starts.append((start_label, start))
    return steps, entry, starts, dict(label=label, lnL=float(det.lnlikelihood), candidate=candidate, reason=reason)


def _split_theta(theta, k1, model):
    """(b, sigma_v, sigma_u, shape of the unit-scale W) from the parameters of a model with constant distributional parameters."""
    theta = np.asarray(theta, dtype=float)
    sigma_v, sigma_u = np.exp(theta[k1]), np.exp(theta[k1 + 1])
    ineff = inefficiency_model(model)
    shape = theta[k1 + 2] / sigma_u if ineff == 'ntn' else np.exp(theta[k1 + 2]) if ineff in ('ng', 'nnak') else None
    return theta[:k1], sigma_v, sigma_u, shape


def _conditional_noise_moment(theta, data, model, cost, power=4):
    """
    E[V^power | E = e_i] for each observation under the normal-noise frontier model `model` at theta
    (constant distributional parameters), by Gauss-Legendre quadrature over the inefficiency.
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape
    b, sigma_v, sigma_u, shape = _split_theta(theta, k1, model)
    s = -1 if cost else 1
    epsilon = y - X @ b
    z, log_terms = _gauss_legendre_nodes(model, epsilon, np.full(n, np.log(sigma_v)), np.full(n, sigma_u), np.arange(n),
                                         n, None if shape is None else np.full(n, shape), None, s)
    weights = np.exp(log_terms - np.max(log_terms, axis=1, keepdims=True))
    v = epsilon[:, None] + s * sigma_u * z
    return np.sum(weights * v**power, axis=1) / np.sum(weights, axis=1)


def _alpha_score(theta, data, model, cost):
    """
    The derivative of the Student's t frontier log-likelihood with respect to alpha at alpha = 0 (one-sided),
    at the estimates theta of the normal-noise frontier model `model` with sigma_u > 0:
    (sum E[V^4 | E = e_i] - 3 n sigma_v^4) / (4 sigma_v^4), with constant distributional parameters.
    """
    n, k1 = data.shape[0], data.shape[1] - 1
    sigma_v = np.exp(theta[k1])
    moments = _conditional_noise_moment(theta, data, model, cost, 4)
    return float((np.sum(moments) - 3 * n * sigma_v**4) / (4 * sigma_v**4))


def _student_t_comment(theta, data, model, cost):
    """
    For a normal-noise model, a sentence on whether Student's t noise might fit better: the sign of the
    score for alpha (the score test of normal against Student's t noise) at the estimates theta.
    """
    k1 = data.shape[1] - 1
    if np.exp(theta[k1 + 1]) < 1e-6 * np.exp(theta[k1]):
        return ("Student's t noise: the estimates are at sigma_u = 0, where the excess kurtosis of the residuals "
                "decides (positive: the Student's t likelihood increases with alpha).")
    score = _alpha_score(theta, data, model, cost)
    t_model = 't' + next(suffix for suffix, normal in _INEFFICIENCY_SUFFIXES.items() if normal == model)
    if score > 0:
        return (f"Student's t noise: at these estimates the score for alpha is {score:.4g} > 0, i.e. the noise's "
                f"fourth moments given the residuals exceed the normal value, so the likelihood of the model with "
                f"Student's t noise and estimated degrees of freedom ('{t_model}', lnalpha='') increases with alpha: "
                f"that model may fit better (compare them with a likelihood ratio test, which is on the boundary "
                f"alpha = 0).")
    return (f"Student's t noise: at these estimates the score for alpha is {score:.4g} < 0, so they are also a local "
            f"maximum of the likelihood of the model with Student's t noise and estimated degrees of freedom "
            f"('{t_model}'), at alpha = 0: the data give no local evidence for heavier-tailed noise.")


def _noise_regression(data, model, alpha, alpha_estimated, tol, algorithm):
    """
    Maximum likelihood estimates of the regression with the noise of `model` and no inefficiency
    (sigma_u = 0): b, ln sigma_v and, if estimated, ln alpha, from the moment estimates (median
    regression for noise without a mean). Returns a dict with theta, lnL, b, sigma_v, alpha, success.
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape
    order = np.inf if alpha_estimated else noise_moment_order(model, alpha)
    b0 = sm.QuantReg(y, X).fit(q=0.5).params if order <= 1 else np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b0
    m2, m4 = np.mean(e**2), np.mean(e**4)
    if alpha_estimated:
        excess = m4 / m2**2 - 3
        alpha0 = max(excess / (6 + 4 * excess) if excess > 0 else 0.0, ALPHA_START_MIN)
    else:
        alpha0 = alpha
    sd = np.sqrt(m2)
    if order <= 2:
        q1, q3 = np.percentile(e, [25, 75])
        sd = (q3 - q1) / (2 * norm.ppf(0.75))
    p0 = np.append(b0, np.log(noise_scale_from_sd(model, sd, alpha0)))
    if alpha_estimated:
        p0 = np.append(p0, np.log(alpha0))

    def minus_lnl(p):
        a = np.exp(p[k1 + 1]) if alpha_estimated else alpha
        return -np.sum(_noise_logpdf(model, y - X @ p[:k1], p[k1], a))

    r = minimize(minus_lnl, p0, method=algorithm, tol=tol * n)
    if r.success and np.all(np.isfinite(r.x)) and np.isfinite(r.fun):
        # (a candidate boundary point: checked, and continued if it is not at a maximum; see _NEWTON_TOL)
        r, _ = _newton_check(minus_lnl, r, (), tol * n, algorithm)
    return dict(theta=r.x, lnL=-float(r.fun), b=r.x[:k1], sigma_v=float(np.exp(r.x[k1])),
                alpha=float(np.exp(r.x[k1 + 1])) if alpha_estimated else alpha,
                success=bool(r.success) and np.isfinite(r.fun))


# --- The normal limit of the inefficiency distribution (Student's t noise with gamma or Nakagami inefficiency) ---
# As the gamma or Nakagami shape mu -> infinity, the standardised inefficiency Z_mu = (W - E[W])/sd(W) tends to the
# standard normal. With the standard deviation of U, tau = sigma_u sd(W), held fixed and the intercept absorbing
# E[U] = sigma_u E[W], the model tends to the regression y = x'b + V - s tau Z, Z ~ N(0, 1) (s = 1 for a production
# frontier, -1 for a cost frontier): the "Student's t plus normal regression", whose error density
# g(e) = E[f_V(e + s tau Z)] is symmetric. This limit is a boundary point at infinity (ln mu = +inf, the intercept
# +/-inf, and ln sigma_u -> -inf for the gamma, whose variance is mu, and +inf for the Nakagami, whose variance is about
# 1/(8 mu)), which an optimiser can approach but not reach. To first order in the skewness gamma_W(mu) of W (2/sqrt(mu)
# for the gamma, about 1/(2 sqrt(mu)) for the Nakagami),
#     lnL(mu) = lnL_limit + gamma_W(mu)/6 * D + o(gamma_W(mu)),   D = sum_i E[He3(Z) | e_i],   He3(z) = z^3 - 3z,
# the conditional expectations being under the limit model. So the limit, at a strict local maximum of the limit
# model's likelihood, is a local maximum of the frontier likelihood if D < 0, and not if D > 0 (the likelihood then
# increases as the shape comes down from infinity). With normal noise the limit model is OLS, with sigma_v and tau not
# separately identified, and D < 0 is Waldman's wrong skewness, which the OLS check covers. For the truncated normal the
# limit (mu/sigma_u -> infinity) is never a local maximum: the truncation removes a tail of U below zero that no
# observation uses, and renormalising raises every observation's density by 1/Phi(mu/sigma_u). (See the note "Four
# boundary points of the Student's t stochastic frontier likelihood".)
# The limit model's likelihood is computed with the same approximation as the frontier model's, so that approximation
# error cannot decide between them: composite Gauss-Legendre over z on the whole line (with the region found from the
# bulk of Z and the peak of the noise part, as for the frontier); adaptive quadrature (each observation's noise peak a
# breakpoint); simulation (z = Phi^-1(u), from the same uniform draws); or the FFT, of cf_V(t) exp(-tau^2 t^2/2), with the
# heavy tails removed by the reference distribution V + tau B, B = +/-1 with probability 1/2 each, which has the mean,
# variance and third cumulant of tau Z (as in lndensity_fft). D is computed by Gauss-Legendre quadrature in every case.
_NORMAL_LIMIT_INEFFICIENCY = ('ng', 'nnak')
_NORMAL_LIMIT_START_SHAPE = {'ng': 100.0, 'nnak': 25.0}    # shape of the start next to the limit (skewness 0.2 and 0.1)
_NORMAL_LIMIT_MIN_TAU = 1e-3    # tau below this times sigma_v: the limit is the Student's t regression (checked already)
_NORMAL_LIMIT_MIN_ALPHA = 1e-4  # alpha below this: the limit is OLS, with sigma_v and tau not identified (checked already)


def _normal_limit_gl(epsilon, lnsigmav, lntau, alpha, model, s, hermite=False):
    """ln g(e_i) of the Student's t plus normal regression by composite Gauss-Legendre quadrature over z (see the notes
    above); with hermite=True, also E[He3(Z) | e_i] under that model."""
    n = len(epsilon)
    sigmav, tau = np.exp(lnsigmav), np.exp(lntau)

    def log_integrand(z):       # observations x K
        return _noise_logpdf(model, epsilon[:, None] + s * tau * z, lnsigmav, alpha) + norm.logpdf(z)
    bulk = -scipy.special.ndtri(1e-14)
    peak, spread = -s * epsilon / tau, 12 * sigmav / tau
    lo, hi = np.minimum(-bulk, peak - spread), np.maximum(bulk, peak + spread)
    n_panels = _GL_PANELS_BY_NOISE.get(NOISE_DISTRIBUTIONS.get(model), _GL_PANELS)
    z, log_weights = _gauss_legendre_panels(log_integrand, lo, hi, n, n_panels)
    log_terms = log_integrand(z) + log_weights
    lng = scipy.special.logsumexp(log_terms, axis=1)
    if not hermite:
        return lng
    weights = np.exp(log_terms - lng[:, None])
    return lng, np.sum(weights * (z**3 - 3 * z), axis=1)


def _normal_limit_adaptive(epsilon, lnsigmav, lntau, alpha, model, s):
    """ln g(e_i) of the Student's t plus normal regression by adaptive quadrature over z, with each observation's noise
    peak as a breakpoint."""
    from scipy.integrate import quad_vec
    tau = np.exp(lntau)
    log_integrand = lambda z: _noise_logpdf(model, epsilon + s * tau * z, lnsigmav, alpha) + norm.logpdf(z)
    peak = -s * epsilon / tau
    scale = np.maximum(log_integrand(0.0), log_integrand(peak))
    scaled = lambda z: np.exp(log_integrand(z) - scale)
    bulk = -scipy.special.ndtri(1e-14)
    lo, hi = min(-bulk, float(np.min(peak))), max(bulk, float(np.max(peak)))
    breaks = np.unique(peak[(peak > lo) & (peak < hi)])
    options = dict(epsabs=1e-14, epsrel=1e-11, norm='max', limit=20000)
    value = (quad_vec(scaled, -np.inf, lo, **options)[0] + quad_vec(scaled, lo, hi, points=breaks, **options)[0]
             + quad_vec(scaled, hi, np.inf, **options)[0])
    return np.log(value) + scale


def _normal_limit_fft(epsilon, lnsigmav, lntau, alpha, model, points, width):
    """ln g(e_i) of the Student's t plus normal regression by the FFT approximation (see the notes above and those on
    lndensity_fft): one grid, since the parameters are the same for every observation."""
    sigmav, tau = float(np.exp(lnsigmav)), float(np.exp(lntau))
    heavy = alpha is not None and alpha > 0
    e_lo, e_hi = float(np.min(epsilon)), float(np.max(epsilon))
    centre, half = 0.5 * (e_lo + e_hi), 0.5 * (e_hi - e_lo)
    lo, hi = min(e_lo, centre - width * half), max(e_hi, centre + width * half)
    v_hi = (float(_heavy_core(model, sigmav, alpha)) if heavy
            else -sigmav * scipy.special.ndtri(_FFT_TAIL))
    reach = v_hi - tau * scipy.special.ndtri(_FFT_TAIL)
    lo, hi = min(lo, -reach), max(hi, reach)
    h = sigmav / _FFT_STEP
    length = hi - lo
    n = int(2**max(int(points), int(np.ceil(np.log2(max(length / h, 1.0))))))
    if n > _FFT_MAX_POINTS:
        raise FloatingPointError(
            f"approximation='fft': the grid for the Student's t plus normal regression would need more than "
            f"{_FFT_MAX_POINTS} points (it spans {length / sigmav:.4g} sigma_v, with tau/sigma_v = {tau / sigmav:.4g}).")
    lo = lo - 3 * h
    h = (length + 6 * h) / n
    lo = np.floor(lo / h) * h
    t = 2 * np.pi * np.arange(n // 2 + 1) / (n * h)
    cf_v = noise_cf(t, sigmav, model, alpha) if heavy else np.exp(-0.5 * (sigmav * t)**2)
    phi = cf_v * np.exp(-0.5 * (tau * t)**2)
    density = 0.0
    if heavy:       # subtract the reference distribution V + tau B (see the notes above)
        phi = phi - cf_v * np.cos(tau * t)
        x = lo + h * np.arange(n)
        density = 0.5 * (np.exp(_noise_logpdf(model, x - tau, lnsigmav, alpha))
                         + np.exp(_noise_logpdf(model, x + tau, lnsigmav, alpha)))
    periodic = np.fft.irfft(np.conj(phi), n) / h
    m = int(np.rint(lo / h))
    density = density + periodic[(np.arange(n) + m) % n]
    return _interpolate_lagrange(np.log(np.maximum(density, 1e-300)), lo, h, epsilon)


def _normal_limit_lndensity(epsilon, lnsigmav, lntau, alpha, model, cost, approximation, points=13, width=2,
                            uniforms=None):
    """ln g(e_i), the log-densities of the Student's t plus normal regression (the normal limit of the inefficiency
    distribution; see the notes above), with the approximation of the frontier model's likelihood: 'fft', 'quadrature'
    (adaptive), 'simulation' (uniforms: observations x draws) or 'gauss-legendre' (also used otherwise)."""
    epsilon = np.asarray(epsilon, dtype=float)
    s = -1 if cost else 1
    if approximation == 'fft':
        return _normal_limit_fft(epsilon, lnsigmav, lntau, alpha, model, points, width)
    if approximation == 'quadrature':
        return _normal_limit_adaptive(epsilon, lnsigmav, lntau, alpha, model, s)
    if approximation == 'simulation':
        z = scipy.special.ndtri(uniforms)
        log_noise = _noise_logpdf(model, epsilon[:, None] + s * np.exp(lntau) * z, lnsigmav, alpha)
        return scipy.special.logsumexp(log_noise, axis=1) - np.log(uniforms.shape[1])
    return _normal_limit_gl(epsilon, lnsigmav, lntau, alpha, model, s)


def _normal_limit_regression(data, model, cost, alpha, alpha_estimated, tol, algorithm, approximation, points, width,
                             uniforms, reg):
    """
    Maximum likelihood estimates of the Student's t plus normal regression (see the notes above): parameters b, ln
    sigma_v, ln tau and, if estimated, ln alpha, from two starts (the noise regression `reg`, with tau = sigma_v/2, and
    OLS with the residual variance split equally and alpha = 0.1). Returns a dict with theta, lnL, b, sigma_v, tau,
    alpha and success, for the better fit that converged (else the better fit).
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape

    def minus_lnl(p):
        a = np.exp(p[k1 + 2]) if alpha_estimated else alpha
        return -float(np.sum(_normal_limit_lndensity(y - X @ p[:k1], p[k1], p[k1 + 1], a, model, cost, approximation,
                                                     points, width, uniforms)))
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    sd = np.sqrt(np.mean((y - X @ b_ols)**2))
    a_reg = reg['alpha'] if alpha_estimated else alpha
    starts = [np.concatenate([reg['b'], [np.log(reg['sigma_v']), np.log(0.5 * reg['sigma_v'])],
                              [np.log(max(a_reg, ALPHA_START_MIN))] if alpha_estimated else []]),
              np.concatenate([b_ols, [np.log(noise_scale_from_sd(model, sd / np.sqrt(2), 0.1 if alpha_estimated else alpha)),
                                      np.log(sd / np.sqrt(2))], [np.log(0.1)] if alpha_estimated else []])]
    fits = []
    for p0 in starts:
        if not np.all(np.isfinite(p0)):
            continue
        try:
            r = minimize(minus_lnl, p0, method=algorithm, tol=tol * n)
        except (FloatingPointError, ValueError):
            continue
        if not (np.all(np.isfinite(r.x)) and np.isfinite(r.fun)):
            continue
        if r.success:
            # (a candidate boundary point: checked, and continued if it is not at a maximum; see _NEWTON_TOL)
            try:
                r, _ = _newton_check(minus_lnl, r, (), tol * n, algorithm)
            except (FloatingPointError, ValueError):
                pass
        fits.append(r)
    if not fits:
        raise FloatingPointError("the Student's t plus normal regression could not be fitted from either start")
    best = min(fits, key=lambda r: (not r.success, r.fun))
    p = best.x
    return dict(theta=p, lnL=-float(best.fun), b=p[:k1], sigma_v=float(np.exp(p[k1])), tau=float(np.exp(p[k1 + 1])),
                alpha=float(np.exp(p[k1 + 2])) if alpha_estimated else alpha, success=bool(best.success))


def _normal_limit_check(data, model, cost, alpha, alpha_estimated, tol, algorithm, approximation, points, width,
                        uniforms, reg):
    """
    The normal limit of the gamma or Nakagami inefficiency (mu -> infinity) in the fit sequence of a model with
    Student's t noise (see the notes above). Returns (steps, boundary entry (label, lnL, spec) if it is a local maximum
    of the likelihood, else None, starts).
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape
    s = -1 if cost else 1
    ineff = inefficiency_model(model)
    dist = {'ng': 'gamma', 'nnak': 'Nakagami'}[ineff]
    name = f"Regression with Student's t plus normal errors (the normal limit of the {dist} inefficiency, mu -> infinity)"
    constant = [j for j in range(k1) if np.ptp(X[:, j]) == 0 and X[0, j] != 0]
    if not constant:
        return ([f"{name}: not checked, since the frontier has no constant term to absorb the mean of the inefficiency "
                 f"(without one, the likelihood falls without bound in that direction)."], None, [])
    j0 = constant[0]
    try:
        fit = _normal_limit_regression(data, model, cost, alpha, alpha_estimated, tol, algorithm, approximation, points,
                                       width, uniforms, reg)
    except FloatingPointError as error:
        return [f"{name}: could not be estimated ({error}); not checked."], None, []
    steps = [f"{name}: log-likelihood {fit['lnL']:.4f}, with standard deviation of the normal component tau = "
             f"{fit['tau']:.4g}" + ("." if fit['success'] else " (not converged).")]
    if not fit['success']:
        steps.append("It is not used, since its fit did not converge.")
        return steps, None, []
    if fit['tau'] < _NORMAL_LIMIT_MIN_TAU * fit['sigma_v']:
        steps.append("Its normal component is negligible, so it is the regression with Student's t noise (sigma_u = 0), "
                     "checked above.")
        return steps, None, []
    if fit['alpha'] < _NORMAL_LIMIT_MIN_ALPHA:
        steps.append("Its noise is normal (alpha = 0), so it is the OLS point, with sigma_v and tau not separately "
                     "identified, checked above.")
        return steps, None, []
    _, hermite = _normal_limit_gl(y - X @ fit['b'], np.log(fit['sigma_v']), np.log(fit['tau']), fit['alpha'], model, s,
                                  hermite=True)
    D = float(np.sum(hermite))
    if D < 0:
        b = np.array(fit['b'], dtype=float)
        b[j0] = s * np.sign(X[0, j0]) * np.inf         # the frontier intercept absorbs E[U] -> infinity
        theta_b = np.concatenate([b, [np.log(fit['sigma_v']), np.inf if ineff == 'nnak' else -np.inf, np.inf],
                                  [np.log(fit['alpha'])] if alpha_estimated else []])
        free = np.zeros(theta_b.size, dtype=bool)
        free[:k1] = True
        free[j0] = False
        free[k1] = True
        if alpha_estimated:
            free[-1] = True
        label = f"the normal limit of the {dist} inefficiency (mu -> infinity)"
        spec = dict(kind='normal limit', theta=theta_b, free=free, model=model, alpha='free' if alpha_estimated else alpha,
                    restricted=np.array(fit['theta'], dtype=float), constant=j0, approximation=approximation, D=D,
                    tau=fit['tau'], location=float(fit['b'][j0]))
        steps.append(f"At its estimate, sum E[He3(Z) | e] = {D:.4g} < 0, so the normal limit is a local maximum of the "
                     f"likelihood: the likelihood falls as the inefficiency becomes skewed.")
        return steps, (label, fit['lnL'], spec), []
    shape = _NORMAL_LIMIT_START_SHAPE[ineff]
    mean_w, var_w = unit_inefficiency_moments(ineff, shape)[:2]
    sigma_u = fit['tau'] / np.sqrt(var_w)
    b = np.array(fit['b'], dtype=float)
    b[j0] += s * mean_w * sigma_u / X[0, j0]
    start = np.concatenate([b, [np.log(fit['sigma_v']), np.log(sigma_u), np.log(shape)],
                            [np.log(fit['alpha'])] if alpha_estimated else []])
    steps.append(f"At its estimate, sum E[He3(Z) | e] = {D:.4g} > 0, so the likelihood increases as the shape comes down "
                 f"from infinity there.")
    return steps, None, [(f"the Student's t plus normal regression estimates, with shape mu = {shape:g}", start)]


def _boundary_result(spec, boundary, data, model, cost, cluster_codes, lnsigmav_matrix, lnsigmau_matrix,
                     lnmu_matrix, mu_matrix, points=13, width=2, uniforms=None):
    """
    The estimates at a boundary point of the fit sequence (see _fit_sequence), in the form of the
    optimiser's result: x, the parameters (ln sigma_u = -inf or ln alpha = -inf, NaN for a shape
    that is not identified); fun, minus the log-likelihood; hess_inv, the covariance matrix of the
    restricted model's estimates (the regression with sigma_u = 0, or the normal-noise frontier with
    alpha = 0), from its numerical Hessian, or clustered by cluster_codes, with NaN in the rows and
    columns of the parameters on the boundary or not identified; n_clusters (with cluster_codes).
    """
    from scipy.optimize import OptimizeResult
    label, lnl = boundary[0], boundary[1]
    theta, free = np.asarray(spec['theta'], dtype=float), spec['free']
    y, X = data[:, 0], data[:, 1:]
    k1 = X.shape[1]
    if spec['kind'] == 'deterministic':
        # sigma_v = 0: the deterministic frontier's own standard errors, where it has them (see
        # DeterministicFrontier.se_explanation; none if clustered standard errors were asked for)
        V = np.full((theta.size, theta.size), np.nan)
        if cluster_codes is None:
            V[np.ix_(free, free)] = spec['vcov']
        return OptimizeResult(x=theta, fun=-float(lnl), jac=np.full(theta.size, np.nan), hess_inv=V, nit=0, nfev=0,
                              njev=0, status=0, success=True, n_clusters=None,
                              message=f"Estimates at {label}, on the boundary of the parameter space.")
    if spec['kind'] == 'normal limit':
        # the normal limit of the inefficiency (see _normal_limit_check): the Student's t plus normal regression's
        # covariance matrix, in its parameters (b, ln sigma_v, ln tau, ln alpha), of which the slopes, ln sigma_v and
        # ln alpha are parameters of the model; the intercept, ln sigma_u and ln mu are infinite. Its location and tau
        # are returned separately (normal_limit).
        j0, alpha_free = spec['constant'], spec['alpha'] == 'free'

        def contributions(p):
            a = np.exp(p[k1 + 2]) if alpha_free else spec['alpha']
            return _normal_limit_lndensity(y - X @ p[:k1], p[k1], p[k1 + 1], a, spec['model'], cost,
                                           spec['approximation'], points, width, uniforms)
        restricted = spec['restricted']
        n_clusters = None
        if cluster_codes is not None:
            V_r, n_clusters = cluster_vcov(contributions, restricted, cluster_codes)
        else:
            V_r = hessian_vcov(lambda p: float(np.sum(contributions(p))), restricted)
        which = [j for j in range(k1) if j != j0] + [k1] + ([k1 + 2] if alpha_free else [])
        V = np.full((theta.size, theta.size), np.nan)
        V[np.ix_(free, free)] = V_r[np.ix_(which, which)]
        with np.errstate(invalid='ignore'):
            extra = dict(tau=spec['tau'], tau_se=spec['tau'] * float(np.sqrt(V_r[k1 + 1, k1 + 1])),
                         location=spec['location'], location_se=float(np.sqrt(V_r[j0, j0])), D=spec['D'])
        return OptimizeResult(x=theta, fun=-float(lnl), jac=np.full(theta.size, np.nan), hess_inv=V, nit=0, nfev=0,
                              njev=0, status=0, success=True, n_clusters=n_clusters, normal_limit=extra,
                              message=f"Estimates at {label}, on the boundary of the parameter space.")
    if spec['kind'] == 'regression':
        def contributions(p):
            a = np.exp(p[k1 + 1]) if spec['alpha'] == 'free' else spec['alpha']
            return _noise_logpdf(spec['model'], y - X @ p[:k1], p[k1], a)
    else:
        def contributions(p):
            return loglik_contributions(p, data, None, spec['model'], cost, lnsigmav_matrix, lnsigmau_matrix,
                                        lnmu_matrix, mu_matrix, None, None, None)
    restricted = theta[free]
    n_clusters = None
    if cluster_codes is not None:
        V_free, n_clusters = cluster_vcov(contributions, restricted, cluster_codes)
    else:
        V_free = hessian_vcov(lambda p: float(np.sum(contributions(p))), restricted)
    V = np.full((theta.size, theta.size), np.nan)
    V[np.ix_(free, free)] = V_free
    return OptimizeResult(x=theta, fun=-float(lnl), jac=np.full(theta.size, np.nan), hess_inv=V, nit=0, nfev=0,
                          njev=0, status=0, success=True, n_clusters=n_clusters,
                          message=f"Estimates at {label}, on the boundary of the parameter space.")


def _fit_sequence(data, model, cost, alpha, alpha_estimated, tol, algorithm, user_start=None, gradient='analytic',
                  approximation=None, points=13, width=2, uniforms=None):
    """
    Boundary checks and starting values for estimate(..., fit_sequence=True), for a cross-sectional
    model with constant distributional parameters (see the notes above). alpha is the fixed alpha of
    Student's t noise (None if estimated); gradient is estimate's option, for the fits made here;
    approximation, points, width and uniforms are those of the model's likelihood, with which the
    normal limit of the inefficiency is fitted (see _normal_limit_check). Returns
    (starts, info): starts is a list of (label, theta);
    info has 'steps' (sentences describing the fits and checks), 'boundary' (a list of (label, lnL,
    spec) for the boundary points that are local maxima) and 'start_info' (from cols_startvals).
    spec describes the boundary point's estimates (see _boundary_spec): 'theta', the parameters of the
    model with ln sigma_u = -inf (sigma_u = 0) or ln alpha = -inf (alpha = 0) and NaN for a shape that
    is not identified there; 'free', which of them are estimated by the restricted model; and what
    gives the restricted model's log-likelihood contributions ('kind', 'model', 'alpha').
    """
    y, X = data[:, 0], data[:, 1:]
    n, k1 = X.shape
    s = -1 if cost else 1
    noise, ineff = NOISE_DISTRIBUTIONS[model], inefficiency_model(model)
    name = lambda code: MODEL_NAMES.get(code, code)
    lower = lambda code: (lambda text: text if text.startswith("Student") else text[0].lower() + text[1:])(name(code))
    ones = np.ones((n, 1))
    steps, boundary, starts = [], [], []
    has_shape = ineff in ('ng', 'nnak', 'ntn')
    # the fits of other models made here use the Hessian for their standard errors with algorithms whose
    # approximation to the inverse Hessian is not usable (estimate() then needs vcov='hessian' or cluster itself)
    inner_vcov = None if str(algorithm).upper() in _INVERSE_HESSIAN_ALGORITHMS else 'hessian'

    def regression_spec(b, lnsigma_v, noise_model, lnalpha=None, alpha_free=False, alpha_value=None):
        # sigma_u = 0: the regression of y on X with noise_model's noise; the shape is not identified.
        # With estimated alpha, ln alpha is free (the noise regression) or -inf (the OLS point, alpha = 0).
        theta = np.concatenate([b, [lnsigma_v, -np.inf], [np.nan] if has_shape else [],
                                [lnalpha] if alpha_estimated else []])
        free = np.zeros(theta.size, dtype=bool)
        free[:k1 + 1] = True
        if alpha_free:
            free[-1] = True
        return dict(kind='regression', theta=theta, free=free, model=noise_model,
                    alpha='free' if alpha_free else alpha_value)
    if user_start is not None:
        starts.append(("the given starting values", np.asarray(user_start, dtype=float)))

    # 1. OLS, and the conditions at the OLS point
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b_ols
    sigma2 = np.mean(e**2)
    ll_ols = -n / 2 * (np.log(2 * np.pi * sigma2) + 1)
    wrong_skew = unit_inefficiency_moments(ineff)[2] * s * np.sum(e**3) > 0
    light_tails = np.sum(e**4) < 3 * n * sigma2**2
    skewness = np.mean(e**3) / sigma2**1.5
    excess_kurtosis = np.mean(e**4) / sigma2**2 - 3
    steps.append(f"OLS: log-likelihood {ll_ols:.4f}. The residuals have skewness {skewness:.3f} ("
                 f"{'the wrong direction' if wrong_skew else 'the direction of inefficiency'} for a "
                 f"{'cost' if cost else 'production'} frontier) and excess kurtosis {excess_kurtosis:.3f} "
                 f"({'negative: lighter tails than the normal' if light_tails else 'positive: heavier tails than the normal'}).")

    # 2. Corrected OLS (method of moments)
    theta_cols, start_info = cols_startvals(data, model, None, alpha=alpha, cost=cost,
                                            lnalpha_matrix=ones if alpha_estimated else None)
    starts.append(("corrected OLS" if start_info is None else "the search over noise shares", theta_cols))
    if start_info is not None:
        steps.append("Corrected OLS: " + start_info['note'])

    if noise == 'normal':
        # 3. The OLS point (Waldman), and the model with the base shape
        if wrong_skew:
            boundary.append(("the OLS point (sigma_u = 0)", ll_ols,
                             regression_spec(b_ols, 0.5 * np.log(sigma2), model)))
            steps.append("The OLS point is a local maximum of the likelihood, since the residuals are skewed in the "
                         "wrong direction (Waldman, 1982).")
        else:
            steps.append("The OLS point is not a local maximum, since the residuals are skewed in the direction of "
                         "inefficiency.")
        if ineff in _BASE_MODELS:
            base = _quietly(estimate, data, model=_BASE_MODELS[ineff], cost=cost, tol=tol, algorithm=algorithm,
                            gradient=gradient, vcov=inner_vcov,
                            fit_sequence=False)
            if np.all(np.isfinite(base.theta)) and np.isfinite(base.lnlikelihood):
                b, sigma_v, sigma_u, _ = _split_theta(base.theta, k1, _BASE_MODELS[ineff])
                shape = _BASE_SHAPES[ineff]
                param = shape * sigma_u if ineff == 'ntn' else np.log(shape)
                starts.append((f"the {lower(_BASE_MODELS[ineff])} estimates", np.append(base.theta, param)))
                steps.append(f"{name(_BASE_MODELS[ineff])} model (the base shape): log-likelihood "
                             f"{base.lnlikelihood:.4f}.")
        # 4. The deterministic frontier (sigma_v = 0)
        d_steps, d_entry, d_starts, deterministic = _deterministic_check(data, model, cost, alpha, alpha_estimated)
        steps += d_steps
        starts += d_starts
        if d_entry is not None:
            boundary.append(d_entry)
        return starts, dict(steps=steps, boundary=boundary, start_info=start_info, deterministic=deterministic)

    # 3. The normal-noise frontier (alpha = 0 for Student's t noise)
    nu = _quietly(estimate, data, model=ineff, cost=cost, tol=tol, algorithm=algorithm, fit_sequence=True,
                  gradient=gradient, vcov=inner_vcov)
    nu_boundary = bool((nu.fit_sequence or {}).get('boundary_estimate'))
    # (the normal-noise estimate may be on the boundary sigma_u = 0, or sigma_v = 0, the deterministic frontier)
    nu_deterministic = nu_boundary and (nu.fit_sequence['best_boundary'][2].get('kind') == 'deterministic')
    nu_ok = bool((nu_boundary or np.all(np.isfinite(nu.theta))) and np.isfinite(nu.lnlikelihood))
    steps.append(f"{name(ineff)} model (normal noise): log-likelihood {nu.lnlikelihood:.4f}"
                 + (" (at sigma_v = 0)." if nu_deterministic else " (at sigma_u = 0)." if nu_boundary
                    else "." if nu.converged() else " (not converged)."))
    if nu_ok:
        theta_nu = np.array(nu.theta, dtype=float)
        if nu_deterministic:
            # The normal-noise estimate is the deterministic frontier: as a starting value, sigma_v next to zero
            # (the boundary point itself is checked below)
            theta_nu[k1] = np.log(FIT_SEQUENCE_SIGMA_V * np.exp(theta_nu[k1 + 1]))
        elif nu_boundary:
            # The normal-noise estimate is at sigma_u = 0: as a starting value, sigma_u next to zero and the
            # base shape (the boundary point itself is the OLS point, checked below)
            theta_nu[k1 + 1] = np.log(FIT_SEQUENCE_SIGMA_U * np.exp(theta_nu[k1]))
            if has_shape:
                theta_nu[k1 + 2] = 0.0 if ineff == 'ntn' else np.log(_BASE_SHAPES[ineff])
        a_start = FIT_SEQUENCE_ALPHA if alpha_estimated else alpha
        theta_nu[k1] = np.log(noise_scale_from_sd(model, np.exp(theta_nu[k1]), a_start))   # same s.d. (or IQR)
        if not alpha_estimated:
            starts.append(("the normal-noise estimates", theta_nu))
        elif (nu.fit_sequence or {}).get('on_boundary'):
            steps.append(f"The normal-noise likelihood is highest at {nu.fit_sequence['best_boundary'][0]}, so the "
                         f"normal-noise estimate is not checked as a boundary point (alpha = 0).")
        else:
            score = _alpha_score(nu.theta, data, ineff, cost)
            if score < 0 and nu.converged():
                theta_b = np.append(np.array(nu.theta, dtype=float), -np.inf)
                free = np.ones(theta_b.size, dtype=bool)
                free[-1] = False
                boundary.append(("the normal-noise estimate (alpha = 0)", float(nu.lnlikelihood),
                                 dict(kind='normal', theta=theta_b, free=free, model=ineff, alpha=None)))
                steps.append(f"The score for alpha at the normal-noise estimate is negative ({score:.4g}): the "
                             f"conditional fourth moments of the noise are below the normal value, so the estimate is "
                             f"a local maximum of the likelihood at alpha = 0.")
            else:
                steps.append(f"The score for alpha at the normal-noise estimate is {score:.4g}, so the likelihood "
                             f"increases with alpha there.")
                starts.append((f"the normal-noise estimates with alpha = {FIT_SEQUENCE_ALPHA}",
                               np.append(theta_nu, np.log(FIT_SEQUENCE_ALPHA))))
    if noise == 't' and alpha_estimated:
        if wrong_skew and light_tails:
            boundary.append(("the OLS point (sigma_u = 0, alpha = 0)", ll_ols,
                             regression_spec(b_ols, 0.5 * np.log(sigma2), ineff, lnalpha=-np.inf)))
            steps.append("The OLS point is a local maximum of the likelihood: the residuals are skewed in the wrong "
                         "direction and have negative excess kurtosis.")
        elif light_tails:
            steps.append("The OLS point is a local maximum of the Student's t regression likelihood, since the "
                         "residuals have negative excess kurtosis.")
        else:
            steps.append("The OLS point is not a local maximum of the Student's t regression likelihood, since the "
                         "residuals have positive excess kurtosis: that likelihood increases with alpha there.")

    # 4. The noise regression (sigma_u = 0)
    reg = _noise_regression(data, model, alpha, alpha_estimated, tol, algorithm)
    steps.append(f"Regression with {NOISE_NAMES[noise]} noise (sigma_u = 0): log-likelihood {reg['lnL']:.4f}"
                 + ("." if reg['success'] else " (not converged)."))
    if reg['success'] and not (alpha_estimated and reg['alpha'] < 1e-4):
        epsilon = y - X @ reg['b']
        curvature = float(np.sum(_noise_f2_ratio(model, epsilon, reg['sigma_v'], reg['alpha'])))
        if curvature < 0:
            lnalpha_reg = np.log(reg['alpha']) if alpha_estimated else None
            boundary.append((f"the estimate of the regression with {NOISE_NAMES[noise]} noise (sigma_u = 0)", reg['lnL'],
                             regression_spec(reg['b'], np.log(reg['sigma_v']), model, lnalpha=lnalpha_reg,
                                             alpha_free=alpha_estimated, alpha_value=alpha)))
            steps.append(f"At the estimate of the regression with {NOISE_NAMES[noise]} noise, sum f''/f = {curvature:.4g} < 0, so it is a "
                         f"local maximum of the likelihood at sigma_u = 0.")
        else:
            steps.append(f"At the estimate of the regression with {NOISE_NAMES[noise]} noise, sum f''/f = {curvature:.4g} > 0, so the "
                         f"likelihood increases with sigma_u there.")
            shape = _BASE_SHAPES.get(ineff)
            sigma_u = FIT_SEQUENCE_SIGMA_U * reg['sigma_v']
            mean_w = unit_inefficiency_moments(ineff, shape)[0]
            theta = _cols_theta(reg['b'], X, s, reg['sigma_v'], sigma_u, shape, mean_w * sigma_u, model, 1, 1, ones, ones)
            if alpha_estimated:
                theta = np.append(theta, np.log(reg['alpha']))
            starts.append((f"the estimates of the regression with {NOISE_NAMES[noise]} noise, with sigma_u = {FIT_SEQUENCE_SIGMA_U} sigma_v",
                           theta))

    # 5. The normal limit of the inefficiency distribution (mu -> infinity), for Student's t noise with gamma or
    # Nakagami inefficiency (see _normal_limit_check; for the truncated normal it is never a local maximum)
    if noise == 't' and ineff in _NORMAL_LIMIT_INEFFICIENCY:
        l_steps, l_entry, l_starts = _normal_limit_check(data, model, cost, alpha, alpha_estimated, tol, algorithm,
                                                         approximation, points, width, uniforms, reg)
        steps += l_steps
        starts += l_starts
        if l_entry is not None:
            boundary.append(l_entry)

    # 6. The deterministic frontier (sigma_v = 0): a boundary point for half-normal, exponential and truncated normal
    # inefficiency, otherwise a starting value only with non-normal noise (see the notes above)
    d_steps, d_entry, d_starts, deterministic = _deterministic_check(data, model, cost, alpha, alpha_estimated)
    steps += d_steps
    starts += d_starts
    if d_entry is not None:
        boundary.append(d_entry)
    return starts, dict(steps=steps, boundary=boundary, start_info=start_info, deterministic=deterministic)


# --- Deterministic frontiers (components='U') ---------------------------------------------------------
# With no noise, y_i = x_i'beta - s u_i with u_i >= 0, and writing U = sigma_u W (W with FronPy's unit
# distribution) the log-likelihood is sum_i [ln f_W(u_i/sigma_u) - ln sigma_u], u_i = s (x_i'beta - y_i).
# In Olsen's (1978) parameters a = beta/sigma_u and tau = 1/sigma_u it is sum_i [ln tau + ln f_W(z_i)],
# with z_i = s (x_i'a - tau y_i) linear in (a, tau), so it is concave in them whenever ln f_W is concave.
# That holds for every distribution here with its shape fixed at or above the base shape (the gamma with
# mu >= 1, the Nakagami with mu >= 1/2, the truncated normal with mu/sigma_u fixed), and for each such
# shape the maximum is unique. See the note "Estimating deterministic frontiers" for the derivations.
# - Half normal ('hn') and exponential ('exp'): the estimates are those of Aigner and Chu (1968), as
#   Schmidt (1976) showed: the quadratic programme minimise sum_i u_i^2 subject to u_i >= 0, then
#   sigma_u^2 = mean(u_i^2); the linear programme minimise sum_i u_i subject to u_i >= 0, then sigma_u =
#   mean(u_i). Both are solved exactly, without starting values. The quadratic programme is solved by
#   least distance programming (Lawson and Hanson, 1974, chapter 23): with X = QR, z = R beta - Q'y, it is
#   minimise |z| subject to E z >= f, whose solution comes from the non-negative least squares problem
#   min |[E'; f'] w - e_{k+1}| over w >= 0.
# - Gamma ('g', shape mu): for fixed mu and sigma_u, beta minimises sum_i u_i - t sum_i ln u_i with
#   t = (mu - 1) sigma_u, the linear programme with a logarithmic barrier, whose solutions as t varies
#   form its central path; at the maximum sigma_u = mean(u_i)/mu. For mu < 1 the likelihood is unbounded
#   (a frontier through an observation makes it infinite), so the shape is restricted to mu >= 1, and mu =
#   1 is the exponential.
# - Nakagami ('nak', shape mu) and Rayleigh ('r', the Nakagami with mu = 1): beta minimises
#   sum_i u_i^2 - t sum_i ln u_i with t = (2 mu - 1) sigma_u^2/mu, the central path of the quadratic
#   programme, and sigma_u^2 = mean(u_i^2). The likelihood is unbounded for mu < 1/2, so mu >= 1/2, and
#   mu = 1/2 is the half normal.
#   For these three, (beta, sigma_u) is found for each shape by Newton's method in Olsen's parameters,
#   from a frontier strictly above every observation (all u_i > 0), and the shape by a one-dimensional
#   search over ln(mu - base shape): a grid, then Brent's method, compared with the base model at the bound.
# - Truncated normal ('tn', N+(mu, sigma_u^2), mu its location): for fixed mu, beta solves the quadratic
#   programme minimise sum_i (u_i - mu)^2 subject to u_i >= 0, whatever sigma_u, since the normalising
#   constant Phi(mu/sigma_u) does not depend on beta. sigma_u is then found by a one-dimensional search,
#   and mu by an outer one (a grid in asinh(mu/c), c the scale of the half normal's u_i, then Brent's
#   method). mu = 0 is the half normal; as mu -> -infinity the distribution tends to the exponential, and
#   once mu is at least every s e_i, the e_i being the OLS residuals, the slopes are those of OLS.
# The support of y_i depends on beta. Near zero f_U(u) is proportional to u^(a-1), with a = 1 for the half
# normal, exponential and truncated normal, a = 2 for the Rayleigh, a = mu for the gamma and a = 2 mu for
# the Nakagami, and maximum likelihood is regular (asymptotically normal at the usual rate) only for a > 2
# (Smith, 1985; Greene, 1980, for the gamma). Standard errors, from the analytic Hessian, are reported for
# the gamma and Nakagami frontiers when the estimated shape gives a > 2, and not otherwise.

DETERMINISTIC_METHODS = {'hn': 'quadratic programming', 'exp': 'linear programming',
                         'g': 'the central path of the linear programme', 'nak': 'the central path of the quadratic programme',
                         'r': 'the central path of the quadratic programme',
                         'tn': 'quadratic programming with a shifted target'}
DETERMINISTIC_NAMES = {'hn': 'half-normal', 'exp': 'exponential', 'g': 'gamma', 'nak': 'Nakagami', 'r': 'Rayleigh',
                       'tn': 'truncated normal'}
# The models with a shape parameter: the model at the lower bound of the shape, and that bound
_DETERMINISTIC_BASE = {'g': ('exp', 1.0), 'nak': ('hn', 0.5)}
# Shapes searched (mu - bound, as multiples of the bound), the largest shape searched, and the locations
# of the truncated normal searched (asinh(mu/c))
_DETERMINISTIC_SHAPE_GRID = np.geomspace(1e-3, 1e3, 25)
_DETERMINISTIC_SHAPE_MAX = 1e6
_DETERMINISTIC_TN_GRID = np.linspace(-7.0, 5.0, 49)


def _deterministic_qp(X, y, s, target=0.0):
    """beta minimising sum_i (u_i - target)^2 subject to u_i = s (x_i'beta - y_i) >= 0, by least distance
    programming (target 0: the half-normal frontier)."""
    G, h = s * X, s * y                     # constraints G beta >= h
    yt = y + s * target                     # sum_i (u_i - target)^2 = |X beta - yt|^2
    Q, R = np.linalg.qr(X)
    Rinv = np.linalg.inv(R)
    E = G @ Rinv                            # in terms of z = R beta - Q'yt: E z >= f
    f = h - E @ (Q.T @ yt)
    k = X.shape[1]
    A = np.vstack([E.T, f[None, :]])        # (k + 1) x n
    goal = np.zeros(k + 1)
    goal[-1] = 1.0
    w, _ = scipy.optimize.nnls(A, goal, maxiter=50 * A.shape[1])
    r = A @ w - goal
    if not np.isfinite(r[-1]) or abs(r[-1]) < 1e-14:
        raise RuntimeError("the quadratic programme for the deterministic frontier has no solution")
    z = -r[:k] / r[-1]
    return Rinv @ (z + Q.T @ yt)


def _deterministic_lp(X, y, s):
    """beta minimising sum_i u_i subject to u_i = s (x_i'beta - y_i) >= 0, by linear programming (HiGHS)."""
    k = X.shape[1]
    # sum_i u_i = s (1'X beta - 1'y): minimise s 1'X beta subject to -s X beta <= -s y
    result = scipy.optimize.linprog(s * X.sum(axis=0), A_ub=-s * X, b_ub=-s * y, bounds=[(None, None)] * k,
                                    method='highs')
    if result.status != 0:
        raise RuntimeError(f"the linear programme for the deterministic exponential frontier failed: {result.message}")
    return result.x


def _deterministic_lnl(model, u, sigma, shape=None):
    """Log-likelihood of a deterministic frontier at inefficiencies u >= 0, scale sigma_u and shape (mu: the
    gamma or Nakagami shape, or the truncated normal's location)."""
    normal = inefficiency_model(model)
    unit_shape = shape / sigma if normal == 'ntn' else shape
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.sum(_unit_logpdf(normal, np.asarray(u) / sigma, unit_shape)) - len(u) * np.log(sigma))


def _interior_beta(X, y, s, beta):
    """A frontier strictly above (for a cost frontier, below) every observation, all u_i > 0: beta itself if it
    is, otherwise halfway between beta and the frontier maximising the smallest u_i (a linear programme)."""
    u = s * (X @ beta - y)
    if np.min(u) > 0:
        return beta
    n, k = X.shape
    cap = max(np.mean(u), 1e-8 * max(np.max(np.abs(y)), 1.0))
    # maximise t subject to s (X b - y) >= t, t <= cap
    result = scipy.optimize.linprog(np.r_[np.zeros(k), -1.0], A_ub=np.column_stack([-s * X, np.ones(n)]), b_ub=-s * y,
                                    bounds=[(None, None)] * k + [(None, cap)], method='highs')
    if result.status != 0 or result.x[-1] <= 0:
        raise RuntimeError("no frontier lies strictly above every observation (some observations are on every "
                           "frontier), so the likelihood of this deterministic frontier is zero for all parameters")
    return 0.5 * (beta + result.x[:k])


def _barrier_fit(X, y, s, model, shape, beta0):
    """
    The deterministic gamma ('g') or Nakagami ('nak', 'r') frontier with the shape fixed above its bound:
    (beta, sigma_u, converged) maximising the likelihood, by Newton's method in Olsen's parameters
    w = (a, tau) = (beta/sigma_u, 1/sigma_u), in which the log-likelihood is strictly concave, from beta0
    (with every u_i > 0). With z = D w, D = s [X, -y], the log-likelihood is, up to a constant,
    n ln tau + sum_i [c ln z_i - z_i] (gamma, c = mu - 1) or n ln tau + sum_i [c ln z_i - mu z_i^2]
    (Nakagami, c = 2 mu - 1).
    """
    n = len(y)
    gamma = inefficiency_model(model) == 'ng'
    c = shape - 1.0 if gamma else 2.0 * shape - 1.0
    D = s * np.column_stack([X, -y])

    def objective(w):
        z = D @ w
        if w[-1] <= 0 or np.any(z <= 0):
            return -np.inf
        return n * np.log(w[-1]) + np.sum(c * np.log(z) - (z if gamma else shape * z * z))

    u0 = s * (X @ beta0 - y)
    tau = shape / np.mean(u0) if gamma else 1.0 / np.sqrt(np.mean(u0**2))     # the best sigma_u given beta0
    w = np.append(tau * beta0, tau)
    value = objective(w)
    converged = False
    for _ in range(500):
        z = D @ w
        if gamma:
            g, h = c / z - 1.0, c / z**2
        else:
            g, h = c / z - 2.0 * shape * z, c / z**2 + 2.0 * shape
        grad = D.T @ g
        grad[-1] += n / w[-1]
        H = (D.T * h) @ D                    # minus the Hessian (positive definite)
        H[-1, -1] += n / w[-1]**2
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        decrement = float(grad @ step)       # twice the predicted increase of the log-likelihood
        if decrement < 1e-11 * n:
            converged = True
            break
        t = 1.0
        while t > 1e-20:
            candidate = objective(w + t * step)
            if candidate >= value + 0.25 * t * decrement:
                break
            t *= 0.5
        else:
            converged = decrement < 1e-7 * n   # no further progress possible in floating point
            break
        w, value = w + t * step, candidate
    return w[:-1] / w[-1], 1.0 / w[-1], converged


def _deterministic_shape_fit(X, y, s, model):
    """
    The deterministic gamma or Nakagami frontier with the shape estimated (mu at least its bound, below which
    the likelihood is unbounded): (beta, sigma_u, mu, lnL, success, message, at_bound).
    """
    n = len(y)
    base_model, bound = _DETERMINISTIC_BASE[model]
    name = DETERMINISTIC_NAMES[model]
    beta_base = (_deterministic_lp if base_model == 'exp' else _deterministic_qp)(X, y, s)
    u_base = np.maximum(s * (X @ beta_base - y), 0.0)
    sigma_base = np.mean(u_base) if base_model == 'exp' else np.sqrt(np.mean(u_base**2))
    lnl_base = _deterministic_lnl(model, u_base, sigma_base, bound)
    all_converged = [True]

    def fit(mu, start):
        beta, sigma, ok = _barrier_fit(X, y, s, model, mu, start)
        all_converged[0] &= ok
        return _deterministic_lnl(model, s * (X @ beta - y), sigma, mu), beta, sigma, mu

    start = _interior_beta(X, y, s, beta_base)
    fits = []
    for mu in bound + bound * _DETERMINISTIC_SHAPE_GRID:
        fits.append(fit(mu, start))
        start = fits[-1][1]
    while int(np.argmax([f[0] for f in fits])) == len(fits) - 1 and fits[-1][3] < _DETERMINISTIC_SHAPE_MAX:
        fits.append(fit(bound + 4.0 * (fits[-1][3] - bound), fits[-1][1]))
    i = int(np.argmax([f[0] for f in fits]))
    lower = f"mu = {bound:g}" if bound == 1 else "mu = 1/2"
    if lnl_base >= fits[i][0]:
        message = (f"The likelihood is largest at the lower bound of the shape, {lower}, where the {name} frontier is "
                   f"the deterministic {DETERMINISTIC_NAMES[base_model]} frontier ({DETERMINISTIC_METHODS[base_model]}); "
                   f"below it the likelihood is unbounded.")
        return beta_base, sigma_base, bound, lnl_base, True, message, True
    if i == len(fits) - 1:
        lnl, beta, sigma, mu = fits[i]
        return (beta, sigma, mu, lnl, False,
                f"The profile log-likelihood is still increasing at the largest shape searched, mu = {mu:.4g}.", False)
    r = np.log(np.array([f[3] for f in fits]) - bound)
    lo, hi = (r[i - 1] if i > 0 else r[0] - 6.0), r[i + 1]
    best = [fits[i]]

    def negative(ri):
        out = fit(bound + np.exp(ri), best[0][1])
        if out[0] > best[0][0]:
            best[0] = out
        return -out[0]

    scipy.optimize.minimize_scalar(negative, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-9))
    lnl, beta, sigma, mu = best[0]
    success = all_converged[0]
    message = (f"Maximum likelihood: shape mu = {mu:.6g} by a one-dimensional search, with the frontier on "
               f"{DETERMINISTIC_METHODS[model]} found by Newton's method."
               if success else "Newton's method did not converge for some of the shapes searched.")
    return beta, sigma, mu, lnl, success, message, False


def _tn_sigma(S, mu):
    """For the deterministic truncated normal frontier: sigma_u maximising the mean log-likelihood
    -S/(2 sigma_u^2) - ln sigma_u - ln Phi(mu/sigma_u) - ln(2 pi)/2, S = mean((u_i - mu)^2) > 0, and that mean."""
    negative = lambda ls: S / (2.0 * np.exp(2.0 * ls)) + ls + scipy.special.log_ndtr(mu / np.exp(ls))
    grid = 0.5 * np.log(S) + np.linspace(-15.0, 5.0, 401)
    j = int(np.argmin(negative(grid)))
    result = scipy.optimize.minimize_scalar(negative, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]),
                                            method='bounded', options=dict(xatol=1e-12))
    return float(np.exp(result.x)), float(-result.fun - 0.5 * np.log(2 * np.pi))


def _deterministic_tn_fit(X, y, s):
    """The deterministic truncated normal frontier: (beta, sigma_u, mu, lnL, success, message), mu the location."""
    n = len(y)
    scale = max(np.max(np.abs(y)), 1.0)
    u_hn = np.maximum(s * (X @ _deterministic_qp(X, y, s) - y), 0.0)
    c = np.sqrt(np.mean(u_hn**2))

    def profile(t):
        mu = c * np.sinh(t)
        beta = _deterministic_qp(X, y, s, mu)
        u = s * (X @ beta - y)
        u = np.where(np.abs(u) < 1e-9 * scale, 0.0, np.maximum(u, 0.0))
        sigma, mean_lnl = _tn_sigma(np.mean((u - mu)**2), mu)
        return n * mean_lnl, beta, sigma, mu

    fits = [profile(t) for t in _DETERMINISTIC_TN_GRID]
    i = int(np.argmax([f[0] for f in fits]))
    if i in (0, len(fits) - 1):
        lnl, beta, sigma, mu = fits[i]
        if i == 0:
            message = (f"The profile log-likelihood is still increasing at the smallest location searched, mu = "
                       f"{mu:.4g}: as mu -> -infinity the truncated normal tends to the exponential distribution, so "
                       f"the deterministic exponential frontier (model='exp') may fit at least as well.")
        else:
            message = (f"The profile log-likelihood is still increasing at the largest location searched, mu = "
                       f"{mu:.4g}: as mu -> infinity the distribution of U tends to the normal.")
        return beta, sigma, mu, lnl, False, message
    best = [fits[i]]

    def negative(t):
        out = profile(t)
        if out[0] > best[0][0]:
            best[0] = out
        return -out[0]

    scipy.optimize.minimize_scalar(negative, bounds=(_DETERMINISTIC_TN_GRID[i - 1], _DETERMINISTIC_TN_GRID[i + 1]),
                                   method='bounded', options=dict(xatol=1e-10))
    lnl, beta, sigma, mu = best[0]
    return (beta, sigma, mu, lnl, True,
            f"Maximum likelihood: location mu = {mu:.6g} by a one-dimensional search, with the frontier for each mu "
            f"by {DETERMINISTIC_METHODS['tn']}.")


def _deterministic_hessian(model, X, s, u, sigma, mu):
    """Hessian of the log-likelihood of the deterministic gamma ('g') or Nakagami ('nak') frontier in
    (beta, ln sigma_u, ln mu), at inefficiencies u > 0 (u_i = s (x_i'beta - y_i))."""
    k = X.shape[1]
    sx = s * X
    H = np.zeros((k + 2, k + 2))
    if model == 'g':
        H[:k, :k] = -(X.T * ((mu - 1) / u**2)) @ X
        H[:k, k] = sx.sum(axis=0) / sigma
        H[:k, k + 1] = (sx.T @ (mu / u))
        H[k, k] = -np.sum(u) / sigma
        H[k, k + 1] = -len(u) * mu
        H[k + 1, k + 1] = (mu * np.sum(np.log(u) - np.log(sigma) - scipy.special.digamma(mu))
                           - len(u) * mu**2 * scipy.special.polygamma(1, mu))
    else:
        H[:k, :k] = -(X.T * ((2 * mu - 1) / u**2 + 2 * mu / sigma**2)) @ X
        H[:k, k] = sx.T @ (4 * mu * u / sigma**2)
        H[:k, k + 1] = sx.T @ (mu * (2 / u - 2 * u / sigma**2))
        H[k, k] = -4 * mu * np.sum(u**2) / sigma**2
        H[k, k + 1] = mu * np.sum(-2 + 2 * u**2 / sigma**2)
        H[k + 1, k + 1] = (mu * np.sum(np.log(mu) + 1 - scipy.special.digamma(mu) + 2 * np.log(u) - 2 * np.log(sigma)
                                       - u**2 / sigma**2)
                           + len(u) * mu**2 * (1 / mu - scipy.special.polygamma(1, mu)))
    return np.triu(H) + np.triu(H, 1).T


class DeterministicFrontier(Frontier):
    """
    Results of a deterministic frontier (components='U'; see _estimate_deterministic): the parameters
    are the frontier coefficients, ln sigma_u and, for the gamma and Nakagami, ln mu (the shape) or, for
    the truncated normal, mu (the location), without noise. It has the attributes of Frontier that apply
    (theta, beta, sigmau, mu, lnlikelihood, residual, yhat, eff_bc, mean_eff, ...); the standard errors are
    NaN where they are not reported (see se_explanation), and on_frontier gives the positions of the
    observations on the frontier (u_i = 0).
    """
    def __init__(self, model, cost, frontier_eq, theta, param_names, lnlikelihood, u, yhat, obs_index, k1,
                 on_frontier, mean_eff, supra_pc_mean_eff, success, message, vcov=None, shape=None, at_bound=False):
        p = len(theta)
        self.approximation = None
        self.starting_values_info = self.starting_values_note = None
        self.vcov = np.full((p, p), np.nan) if vcov is None else np.asarray(vcov, dtype=float)
        self.hess_inv = self.vcov
        self.vcov_type = None if vcov is None else 'hessian'
        self.model, self.cost = model, cost
        self.alpha, self.alpha_estimated, self.lnalpha_matrix, self.lnalpha_eq = None, False, None, None
        self.components, self.panel = 'U', None
        self.nobs = len(u)
        self.param_names = list(param_names)
        self.obs_index = obs_index
        self.lnlikelihood = lnlikelihood
        self.frontier_eq = frontier_eq
        self.lnsigmav_matrix = self.lnsigmav_eq = None
        self.lnsigmau_matrix, self.lnsigmau_eq = np.ones((len(u), 1)), None
        self.lnmu_matrix = self.lnmu_eq = self.mu_matrix = self.mu_eq = None
        self.theta = np.asarray(theta, dtype=float)
        self.theta_se = np.sqrt(np.diag(self.vcov))
        self.theta_pval = 2 * norm.cdf(-np.abs(self.theta / self.theta_se))
        self.theta_star = [calculate_star(v) if np.isfinite(v) else '' for v in self.theta_pval]
        self.beta, self.beta_se = self.theta[:k1], self.theta_se[:k1]
        self.beta_pval, self.beta_star = self.theta_pval[:k1], self.theta_star[:k1]
        self.sigmau = float(np.exp(self.theta[k1]))
        self.sigmau_se = float(self.sigmau * self.theta_se[k1])
        if shape is not None:
            self.at_bound = bool(at_bound)
            if inefficiency_model(model) == 'ntn':
                self.mu, self.mu_se = float(shape), float(self.theta_se[k1 + 1])
            else:
                self.mu, self.mu_se = float(shape), float(shape * self.theta_se[k1 + 1])
        else:
            self.at_bound = False
        self.mean_eff, self.supra_pc_mean_eff = mean_eff, supra_pc_mean_eff
        self.score = None
        self.iterations = self.func_evals = self.score_evals = 0
        self.status, self.success, self.message = (0 if success else 1), success, message
        self.yhat = yhat
        self.residual = -(-1 if cost else 1) * np.asarray(u)       # y - x'beta = -s u
        # With no noise, inefficiency is known once the frontier is: every predictor is exp(-u_i)
        self.eff_bc = self.eff_jlms = self.eff_mode = np.exp(-np.asarray(u))
        self.on_frontier = np.asarray(on_frontier)
        self.method = DETERMINISTIC_METHODS[model]
        self.fit_sequence = None

    def __repr__(self):
        fields = ["model", "lnlikelihood", "message", "theta", "theta_se", "frontier_eq", "beta", "sigmau", "mu",
                  "mean_eff", "supra_pc_mean_eff", "on_frontier", "eff_bc", "residual", "yhat"]
        return "\n".join(f"{field}: {getattr(self, field, None)}" for field in fields
                         if field != 'mu' or hasattr(self, 'mu'))

    def _index(self):
        """a, where the density of U near zero is proportional to u^(a - 1)."""
        if self.model == 'g':
            return self.mu
        if self.model == 'nak':
            return 2 * self.mu
        return 2.0 if self.model == 'r' else 1.0

    def standard_errors_reported(self):
        return bool(np.all(np.isfinite(self.theta_se)))

    def description(self):
        """How the model was estimated, as a phrase following "estimated by"."""
        name = DETERMINISTIC_NAMES[self.model]
        if self.model in ('hn', 'exp'):
            return (f"{self.method} (Aigner and Chu, 1968), the maximum likelihood estimator for {name} inefficiency "
                    f"(Schmidt, 1976)")
        if self.model in ('g', 'nak') and self.at_bound:
            base, bound = _DETERMINISTIC_BASE[self.model]
            return (f"maximum likelihood, with the shape at its lower bound, mu = {'1' if bound == 1 else '1/2'} "
                    f"(below which the likelihood is unbounded), where the {name} frontier is the "
                    f"{DETERMINISTIC_NAMES[base]} frontier of Aigner and Chu (1968), {DETERMINISTIC_METHODS[base]}")
        if self.model == 'g':
            return ("maximum likelihood: for each shape mu, the frontier is a point on the central path of Aigner and "
                    "Chu's (1968) linear programme, with logarithmic barrier weight (mu - 1) sigma_u, and mu >= 1 is "
                    "found by a one-dimensional search")
        if self.model == 'nak':
            return ("maximum likelihood: for each shape mu, the frontier is a point on the central path of Aigner and "
                    "Chu's (1968) quadratic programme, with logarithmic barrier weight (2 mu - 1) sigma_u^2/mu, and "
                    "mu >= 1/2 is found by a one-dimensional search")
        if self.model == 'r':
            return ("maximum likelihood: the frontier is the point on the central path of Aigner and Chu's (1968) "
                    "quadratic programme with logarithmic barrier weight sigma_u^2")
        return ("maximum likelihood: for each location mu, the frontier solves Aigner and Chu's (1968) quadratic "
                "programme with target mu (minimise the sum of (u_i - mu)^2 subject to u_i >= 0), and sigma_u and mu "
                "are found by one-dimensional searches")

    def _se_reason(self):
        """The part of se_explanation that is specific to this model ('' if none)."""
        a = self._index()
        shape_term = 'mu' if self.model == 'g' else '2 mu'
        if self.standard_errors_reported():
            return (f"near zero the density of U is proportional to u^(a - 1) with a = {shape_term} = {a:.4g} > 2, "
                    f"where maximum likelihood is regular (Smith, 1985; Greene, 1980); this assumes that the true "
                    f"shape also gives a > 2")
        if self.model == 'r':
            return "the estimates are asymptotically normal, but converge at the non-standard rate sqrt(n ln n)"
        if self.model in ('g', 'nak') and not self.at_bound and np.isfinite(a):
            return (f"near zero the density of U is proportional to u^(a - 1), with a = {shape_term} = {a:.4g}, and "
                    f"that theory applies only for a > 2 ({'mu > 2' if self.model == 'g' else 'mu > 1'})")
        return ''

    def se_explanation(self):
        """Why the standard errors are, or are not, reported."""
        reason = self._se_reason()
        if self.standard_errors_reported():
            return (f"Standard errors are from the inverse of the analytic Hessian: in a deterministic frontier the "
                    f"range of the dependent variable depends on the parameters, but {reason}.")
        text = (f"No standard errors are reported: in a deterministic frontier the range of the dependent variable "
                f"depends on the parameters (every observation lies on or {'above' if self.cost else 'below'} the "
                f"frontier), so the usual asymptotic theory of maximum likelihood does not apply (Smith, 1985)")
        if self.model == 'r':
            return text + f". With Rayleigh inefficiency {reason}."
        return text + (f": {reason}." if reason else ".")

    def se_description(self):
        if self.standard_errors_reported():
            return "Standard errors are from the inverse of the analytic Hessian"
        return "Standard errors are not reported (deterministic frontier)"

    def natural_scale_parameters(self):
        """[(name, estimate, standard error)]: sigma_u and, where the model has one, mu."""
        out = [('sigma_u', self.sigmau, self.sigmau_se)]
        if hasattr(self, 'mu'):
            out.append(('mu', self.mu, self.mu_se))
        return out

    def _estimation_inputs(self):
        raise NotImplementedError("Influence functions are not available for deterministic frontiers (components='U'): "
                                  "the support of the dependent variable depends on the parameters, and for most of "
                                  "these models the likelihood is not differentiable at the estimates, where some "
                                  "observations lie on the frontier.")

    def summary(self):
        """A readable text summary of the estimation results."""
        title = f"{MODEL_NAMES.get(self.model, self.model)} frontier model ('{self.model}', components='U')"
        title += f", {'cost' if self.cost else 'production'} frontier"
        lines = [title, f"Frontier: {self.frontier_eq}", "Error components: U (time-varying inefficiency); no noise"]
        lines.append(f"Observations: {self.nobs}    Parameters: {len(self.theta)}    "
                     f"Log-likelihood: {self.lnlikelihood:.4f}")
        description = self.description()
        lines += textwrap.wrap(f"Estimated by {description}.", width=100)
        on = self.on_frontier
        if on.size:
            lines.append(f"Observations on the frontier: {on.size} (positions {', '.join(map(str, on[:10]))}"
                         f"{', ...' if on.size > 10 else ''}).")
        else:
            lines.append("Observations on the frontier: none (every u_i > 0).")
        if not self.converged():
            lines += textwrap.wrap(f"WARNING: {self.message}", width=100)
        width = max(12, max(len(name) for name in self.param_names))
        reported = self.standard_errors_reported()
        rule = "-" * (width + (36 if reported else 12))
        header = f"{'':{width}} {'coef':>11}" + (f" {'std err':>11} {'p':>8}" if reported else "")
        lines += [rule, header, rule]
        for name, value, se, p, star in zip(self.param_names, self.theta, self.theta_se, self.theta_pval,
                                            self.theta_star):
            lines.append(f"{name:{width}} {value:11.4f}" + (f" {se:11.4f} {p:8.4f} {star}" if reported else ""))
        lines.append(rule)
        for name, value, se in self.natural_scale_parameters():
            lines.append(f"{name:{width}} {value:11.4f}" + (f" {se:11.4f}" if reported else ""))
        if self.mean_efficiency() is not None:
            lines.append(f"{'E[exp(-U)]':{width}} {self.mean_eff:11.4f}")
        lines.append(rule)
        lines += textwrap.wrap(self.se_explanation(), width=100)
        return "\n".join(lines)


def _estimate_deterministic(data, frontier, model, cost, components, unsupported):
    """
    estimate() for the deterministic frontiers (components='U'): models 'hn', 'exp', 'g', 'nak', 'r' and 'tn'
    (see the notes above). unsupported: {option: value} for the options of estimate() that do not apply,
    which must be at their defaults.
    """
    if model not in DETERMINISTIC_MODELS:
        raise ValueError(f"components='U' (no noise) is the deterministic frontier, available for the models "
                         f"{', '.join(repr(m) for m in DETERMINISTIC_MODELS)}; got model={model!r}.")
    if components != 'U':
        raise ValueError(f"Model '{model}' is the deterministic {DETERMINISTIC_NAMES[model]} frontier, which has no "
                         f"noise: use components='U' (or model='{DETERMINISTIC_MODELS[model]}' for the model with normal "
                         f"noise).")
    given = [name for name, value in unsupported.items()
             if value is not None and value is not False and not (isinstance(value, str) and value.strip() in ('', '1'))]
    if given:
        raise NotImplementedError(f"These options are not available for the deterministic frontier (components='U'): "
                                  f"{', '.join(given)}. It is estimated by {DETERMINISTIC_METHODS[model]}, with "
                                  f"constant distributional parameters and no starting values.")
    frontier_names, obs_index = None, None
    if frontier is not None:
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame when using formulae.")
        y, X = Formula(frontier).get_model_matrix(data)
        frontier_names, obs_index = list(X.columns), X.index
        y, X = np.asarray(y, dtype=float).ravel(), np.asarray(X, dtype=float)
    else:
        frontier = 'No formula supplied.'
        array = np.asarray(data, dtype=float)
        y, X = array[:, 0], array[:, 1:]
    n, k1 = X.shape
    if np.linalg.matrix_rank(X) < k1:
        raise ValueError("The regressors are collinear (X does not have full column rank).")
    s = -1 if cost else 1
    shape, sigma_u, at_bound = None, None, False
    try:
        if model in ('hn', 'exp'):
            beta = (_deterministic_qp if model == 'hn' else _deterministic_lp)(X, y, s)
            success, message = True, f"Solved by {DETERMINISTIC_METHODS[model]}."
        elif model == 'r':
            start = _interior_beta(X, y, s, _deterministic_qp(X, y, s))
            beta, sigma_u, success = _barrier_fit(X, y, s, model, 1.0, start)
            message = ("Maximum likelihood: the frontier on the central path of the quadratic programme, found by "
                       "Newton's method." if success else "Newton's method did not converge.")
        elif model in ('g', 'nak'):
            beta, sigma_u, shape, _, success, message, at_bound = _deterministic_shape_fit(X, y, s, model)
        else:
            beta, sigma_u, shape, _, success, message = _deterministic_tn_fit(X, y, s)
    except RuntimeError as error:
        beta, success, message = np.full(k1, np.nan), False, str(error)
        sigma_u = np.nan
        shape = None if model in ('hn', 'exp', 'r') else np.nan
    u = s * (X @ beta - y)
    if model in ('hn', 'exp', 'tn') or at_bound:
        # observations on the frontier: u_i = 0 exactly (the other models have every u_i > 0)
        scale = max(np.max(np.abs(y)), 1.0)
        u = np.where(np.abs(u) < 1e-9 * scale, 0.0, u)
    on_frontier = np.flatnonzero(u == 0.0)
    if model == 'hn':
        sigma_u = np.sqrt(np.mean(u**2))
    elif model == 'exp':
        sigma_u = np.mean(u)
    lnl = _deterministic_lnl(model, u, sigma_u, shape) if np.all(np.isfinite(beta)) else np.nan
    theta = np.append(beta, np.log(sigma_u))
    names = (list(frontier_names) if frontier_names is not None else [f"x{i+1}" for i in range(k1)]) + ['ln_sigma_u']
    if model in ('g', 'nak'):
        theta, names = np.append(theta, np.log(shape)), names + ['ln_mu']
    elif model == 'tn':
        theta, names = np.append(theta, shape), names + ['mu']
    vcov = None
    if (model in ('g', 'nak') and success and not at_bound
            and (shape if model == 'g' else 2 * shape) > 2):
        H = _deterministic_hessian(model, X, s, u, sigma_u, shape)
        try:
            vcov = np.linalg.inv(-H)
            if not np.all(np.diag(vcov) > 0):
                vcov = None
        except np.linalg.LinAlgError:
            vcov = None
    supra_p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0])
    normal = DETERMINISTIC_MODELS[model]   # (mean efficiency depends only on the distribution of U)
    mean_eff = meanefficiency(theta, normal, None, None, None, 0, 1, False)
    supra = np.column_stack((supra_p, meanefficiency(theta, normal, None, None, None, 0, supra_p, False)))
    result = DeterministicFrontier(model, bool(cost), frontier, theta, names, float(lnl), u, X @ beta, obs_index, k1,
                                   on_frontier, mean_eff, supra, success, message, vcov=vcov, shape=shape,
                                   at_bound=at_bound)
    print(f"{MODEL_NAMES[model]} frontier: {message} Log-likelihood {lnl:.4f}; {on_frontier.size} observation(s) on "
          f"the frontier. {result.se_explanation()}", flush=True)
    return result


def estimate(data,frontier=None,model='nhn',cost=False,lnsigmav=None,lnsigmau=None,lnmu=None,mu=None,
             startingvalues=None,algorithm='BFGS',tol=1e-4,mpmath=False,approximation=None,points=13,width=2,
             alpha=None,components='VU',id_var=None,time_var=None,lnsigmaw=None,lnmuw=None,muw=None,
             cluster=None,vcov=None,quadrature_method='adaptive',draws=1000,seed=0,draw_type='halton',
             antithetic=True,burn=10,halton_base=2,identical_draws=False,halton_scramble=True,halton_shift=False,
             lnalpha=None,fit_sequence=None,gradient='analytic'):
    """
    Estimate a Stochastic Frontier Model

    This function estimates a stochastic frontier model using maximum likelihood estimation. 
    The user can specify the model type and customise several options for optimisation.

    Supported models include:
    - Normal-Half Normal (N-HN).
    - Normal-Exponential (N-EXP).
    - Normal-Truncated Normal (N-TN).
    - Normal-Gamma (N-G).
    - Normal-Rayleigh (N-R).
    - Normal-Nakagami (N-NAK).
    and the same six with thick-tailed noise in place of normal noise: Student's t noise (T-HN, T-EXP,
    T-TN, T-G, T-R, T-NAK), with 1/alpha degrees of freedom (alpha fixed, or estimated with
    lnalpha); logistic noise (L-HN,
    L-EXP, L-TN, L-G, L-R, L-NAK); and Cauchy noise (C-HN, C-EXP, C-TN, C-G, C-R, C-NAK). These have
    no closed-form likelihood, so they are estimated with approximation='quadrature',
    approximation='simulation' or approximation='fft'.

    Supported approximation methods:
    - Quadrature (adaptive Gauss-Kronrod, or Gauss-Legendre) and simulation (maximum simulated
      likelihood), for all models.
    - Inverse fast Fourier transformation (FFT) of the characteristic function.

    Parameters:
        data (ndarray or DataFrame): A 2D array or pandas DataFrame containing the data.
        frontier (str, optional): A formula specifying the frontier to be estimated using Wilkinson
                        notation, e.g. 'y ~ x1 + x2 + x3'. The dependent variable is placed on the
                        left-hand side, separated from the covariates by '~'. Covariates are added
                        using '+'. Interactions can be specified with '*', and transformations can
                        be applied directly (e.g., 'np.log(x1)'). A constant term is included by
                        default, but may be removed by including '-1' in the formula.
                        Note: If specified, the `data` argument must be a pandas DataFrame. If left
                        blank, it is assumed that the first column of `data` is the dependent
                        variable, and all remaining columns are independent variables (in this
                        case, the user must include a column of ones if an intercept is wanted.)
        model (str, optional): Specifies the distributional assumptions to use. Default is 'nhn'.
                        Valid options: 'nhn', 'ntn', 'nexp', 'ng', 'nr', 'nnak' (normal noise);
                        'thn', 'ttn', 'texp', 'tg', 'tr', 'tnak' (Student's t noise; give alpha and an
                        approximation); 'lhn', 'ltn', 'lexp', 'lg', 'lr', 'lnak' (logistic noise) and
                        'chn', 'ctn', 'cexp', 'cg', 'cr', 'cnak' (Cauchy noise), with an approximation.
                        'hn', 'tn', 'exp', 'g', 'r' and 'nak': the deterministic frontiers, with
                        half-normal, truncated normal, exponential, gamma, Rayleigh and Nakagami
                        inefficiency and no noise (with components='U'; see components).
                        In each case sigma_v is the scale of the noise: for logistic noise, its
                        standard deviation is sigma_v*pi/sqrt(3); Cauchy noise is Student's t with one
                        degree of freedom. The inefficiency distributions, their parameters and the
                        options lnmu (gamma, Nakagami) and mu (truncated normal) are the same for all.
        alpha (float, optional): For models with Student's t noise, 1/(degrees of freedom), e.g.
                        alpha=0.2 for 5 degrees of freedom, fixed at this value; as alpha -> 0 the
                        noise becomes normal. To estimate it instead, use lnalpha.
        lnalpha (str, optional): For models with Student's t noise, estimate the degrees of freedom:
                        ln(alpha) = z'delta_alpha, with alpha = 1/(degrees of freedom) > 0. Give ''
                        (or '1') for a constant alpha, or a formula in the covariates of the data, e.g.
                        lnalpha='z1 + z2'. The ln(alpha) parameters come last in theta ('ln_alpha', or
                        'ln_alpha:Intercept', 'ln_alpha:z1', ...); a constant alpha and nu = 1/alpha are
                        reported on their natural scale. Requires approximation='quadrature',
                        approximation='simulation' or approximation='fft'. Give either alpha or
                        lnalpha, not both.
        cost (bool, optional): If True, estimates a cost frontier; otherwise, a production frontier.
                        Default is False.
        components (str, optional): The error components of the model, as special cases of the
                        four-component model E_it = V_it - s*U_it + H_i - s*W_i, where V is noise, U
                        time-varying inefficiency, H time-invariant heterogeneity and W time-invariant
                        inefficiency (s = 1 for a production frontier, -1 for a cost frontier).
                        - 'VU' (the default): V and U, i.e. the cross-sectional model, which can also be
                          estimated on panel data (pooled), e.g. with cluster=id_var.
                        - 'VW': V and W. Each firm has a single draw of inefficiency, w_i, and
                          W_it = sigma_w_it * w_i: inefficiency is time-invariant (as in Pitt and Lee,
                          1981) if the covariates in lnsigmaw are constant within firms, and is scaled
                          over time by any time-varying covariates in lnsigmaw (e.g. Battese and Coelli,
                          1992, with the covariate t - T, T being the last period of the panel; there
                          eta is minus the coefficient on t - T). Requires
                          a DataFrame, a frontier formula and id_var. The distributional parameters of
                          W are given by lnsigmaw, lnmuw and muw. The covariates in lnmuw (N-G, N-NAK)
                          and muw (N-TN) must be constant within firms, since the shape of the
                          inefficiency distribution cannot change over time. For N-TN, muw is the
                          location of W_it where the time-varying covariates in lnsigmaw are zero (in
                          Battese and Coelli's model, in period T). Efficiency
                          predictions are for each observation, using all of the firm's residuals.
                          The closed-form likelihood is available for the models with normally
                          distributed noise; the others need approximation='quadrature' or
                          approximation='simulation'.
                        - 'U': inefficiency only, with no noise: the deterministic frontier
                          y = x'beta - s*U, with u_i = s*(x_i'beta - y_i) >= 0, for model='hn',
                          'tn', 'exp', 'g', 'r' or 'nak' (U half normal, truncated normal,
                          exponential, gamma, Rayleigh or Nakagami, with the parameters of the models
                          with noise). The maximum likelihood estimates are found without starting
                          values or fit sequence:
                          'hn' and 'exp': those of Aigner and Chu (1968), as Schmidt (1976) showed:
                          quadratic programming (minimise the sum of u_i^2) and linear programming
                          (minimise the sum of u_i), solved exactly; then sigma_u^2 = mean(u_i^2) or
                          sigma_u = mean(u_i).
                          'g', 'nak' and 'r': for each shape mu, the frontier is a point on the
                          central path of the linear ('g') or quadratic ('nak', 'r') programme, the
                          programme with a logarithmic barrier, found by Newton's method; every u_i
                          is positive. The shape is found by a one-dimensional search, restricted to
                          mu >= 1 (gamma) or mu >= 1/2 (Nakagami), since below that the likelihood is
                          unbounded; at the bound the model is 'exp' or 'hn'. The Rayleigh is the
                          Nakagami with mu = 1.
                          'tn': for each location mu, the frontier minimises the sum of (u_i - mu)^2
                          (quadratic programming), and sigma_u and mu are found by one-dimensional
                          searches.
                          The range of y depends on beta, so the usual asymptotic theory does not
                          apply in general (Smith, 1985): near zero the density of U is proportional
                          to u^(a-1), and it applies only for a > 2. Standard errors (from the
                          analytic Hessian) are therefore reported only for 'g' with mu > 2 and 'nak'
                          with mu > 1 (a = mu and 2 mu; Greene, 1980), and otherwise not (a = 1 for
                          'hn', 'exp' and 'tn', 2 for 'r'). The frontier passes through some
                          observations (on_frontier) for 'hn', 'exp' and 'tn'. Efficiency is known
                          exactly, exp(-u_i), for every predictor. A frontier formula and cost are the
                          only options that apply.
                        Other combinations (with H, or with both U and W) are not available yet.
        lnsigmaw, lnmuw, muw (str, optional): With components='VW', formulae for the distributional
                        parameters of W, as lnsigmau, lnmu and mu are for U.
        cluster (str or array-like, optional): Cluster-robust standard errors, clustered by this
                        column of the data (with a frontier formula) or by these labels (one per row
                        of the data). For example, for a cross-sectional model estimated on a panel
                        of firms, cluster='firm' allows for dependence between a firm's observations
                        over time. The covariance matrix is the sandwich G/(G-1) H^-1 B H^-1, with H a
                        numerical Hessian and B the outer product of the cluster sums of the scores;
                        G is the number of clusters. With time-invariant components (components='VW')
                        each firm must lie in a single cluster. Default None: standard errors from the
                        optimiser's inverse Hessian.
        vcov (str, optional): How to compute the covariance matrix of the estimates (and so the
                        standard errors) when cluster is not given: None (the default) uses the
                        optimiser's inverse-Hessian approximation (from BFGS, which depends on the
                        optimiser's path); 'hessian' uses the inverse of a numerical Hessian of the
                        log-likelihood at the estimates. With cluster, the clustered covariance
                        matrix (which uses a numerical Hessian) is used.
        id_var (str, optional): With time-invariant components (components='VW'), the column
                        identifying each firm.
        time_var (str, optional): With time-invariant components, the column identifying each
                        period; if given, it is checked that no firm has two observations for the
                        same period.
        lnsigmav, lnsigmau, lnmu, mu (str, optional): Optional formulae for distributional
                        parameters. These allow the user to model the distributional parameters as
                        functions of covariates. For example, specifying `lnsigmav="z1"` means
                        that ln(σ_V) = δ_0 + δ_1*z1.
                        - `lnsigmav`: the natural logarithm of σ_V.
                        - `lnsigmau`: the natural logarithm of σ_U.
                        - `lnmu`: the natural logarithm of μ. Only available for the gamma and
                        Nakagami models ('ng', 'nnak', 'tg', 'tnak', etc.).
                        - `mu`: μ. Only available for the truncated normal models ('ntn', 'ttn',
                        'ltn', 'ctn').
        startingvalues (array-like, optional): Initial values for the optimisation.
                        Given starting values are used on their own (unless fit_sequence=True).
                        The default is the sequence of fits described under fit_sequence where the
                        model allows it, with corrected OLS among its starting values, and
                        otherwise corrected OLS starting values alone (FronPy's `startvals`
                        function): method of moments estimates from the moments of the OLS
                        residuals up to the fourth, which also give the shape parameter (gamma,
                        Nakagami, truncated normal) and, with lnalpha, the degrees of freedom of
                        Student's t noise. Each moment equation needs the corresponding moment of
                        the noise: Student's t noise with nu degrees of freedom has moments only of
                        order less than nu, and Cauchy noise has none. If the noise lacks the
                        moments needed, or the OLS residuals are skewed in the wrong direction, or
                        more skewed than the model's distribution allows, corrected OLS cannot be
                        used; the starting values are then chosen by a search over the share
                        of the residual variance due to noise, a note saying so is printed, and it
                        is kept with the results (starting_values_note) and shown in summary()
                        and in the notes of results_table (see `cols_startvals`).
        fit_sequence (bool, optional): Whether to check the boundary points of the model and fit it
                        from several starting values, keeping the best fit. By default (None) this
                        is done when no starting values are given and the model allows it (see
                        below), and otherwise not: given starting values are used on their own
                        unless fit_sequence=True, in which case they are one of the starting
                        values tried. fit_sequence=False fits from corrected OLS (or the given
                        starting values) only. The boundary points
                        are the OLS point (sigma_u = 0, and alpha = 0 for Student's t noise with
                        estimated degrees of freedom), the normal-noise frontier estimate (alpha =
                        0), the estimate of the regression with the model's noise and no
                        inefficiency (sigma_u = 0), and the deterministic frontier with the
                        model's inefficiency distribution (sigma_v = 0; components='U'). Closed-
                        form conditions say whether each is a local maximum of the likelihood
                        (for example, Waldman's: the OLS point is one when the residuals are
                        skewed in the wrong direction; the deterministic half-normal or
                        exponential frontier always is one, with normal noise). Those that are
                        not give starting values next to them, from which the likelihood
                        increases. (With noise other than normal, the deterministic frontier only
                        gives a starting value.) The optimiser works with ln sigma_u, ln sigma_v
                        and ln alpha, so it cannot reach the boundary points: if one that is a
                        local maximum has a log-likelihood at least that of the best interior
                        fit that converged, its estimates are reported instead, with sigma_u = 0
                        (ln sigma_u = -inf; a shape parameter, not identified there, is NaN;
                        every efficiency prediction is 1), sigma_v = 0 (ln sigma_v = -inf; every
                        efficiency prediction is exp(-u_i); with a note on how to read it, which
                        warns when the residuals' skewness and kurtosis show that the data cannot
                        separate noise from inefficiency), alpha = 0 (ln alpha = -inf) or, for
                        Student's t noise with gamma or Nakagami inefficiency, the normal limit of
                        the inefficiency distribution (the shape -> infinity with the standard
                        deviation of U fixed: the intercept, ln sigma_u and ln mu are infinite,
                        no efficiency predictions are reported, and the standard deviation of the
                        normal component is given in fit_sequence['normal_limit']), and the
                        standard errors of the restricted model (OLS or the regression with the
                        model's noise, the normal-noise frontier, the Student's t plus normal
                        regression, or the deterministic frontier;
                        clustered if cluster is given, except for the deterministic frontier),
                        with none for the parameters on the boundary. Influence functions are
                        then not available (they would be those of the restricted model). A fit
                        that stops without converging is restarted from where it stopped with
                        central-difference gradients; fits that still do not converge (e.g.
                        heading for sigma_v -> 0 with a gamma or Nakagami shape below its bound,
                        where the likelihood is unbounded) are reported but not chosen. The
                        starting values used are also corrected OLS, the given starting values
                        (if any), the normal-noise estimates and, for models with a shape
                        parameter and normal noise, the estimates with the shape at its base
                        value. The steps are printed and kept in fit_sequence, and shown by
                        summary(). Available for cross-sectional models (components='VU') with
                        constant distributional parameters (no lnsigmav, lnsigmau, lnmu or mu
                        formulae, and a constant alpha), with the closed-form likelihood or any of
                        the approximations; fit_sequence=True for any other model raises
                        NotImplementedError. With approximation='fft', the optimiser steps back
                        from trial points at which the FFT cannot be used; a fit that fails
                        nonetheless (e.g. one whose starting values cannot be evaluated) is
                        reported as failed, and the other fits are used (if all fail, a boundary
                        point that is a local maximum is reported, or else the error is raised).
        algorithm (str, optional): Optimisation algorithm to use (a method of
                        scipy.optimize.minimize). Default is 'BFGS'. The default standard errors
                        use the optimiser's approximation to the inverse Hessian, which only 'BFGS'
                        gives usably; with other algorithms, use vcov='hessian' or cluster.
        tol (float): Tolerance for convergence. Default is 1e-4.
        gradient (str, optional): How the optimiser gets the gradient of the log-likelihood.
                        'analytic' (the default) uses the analytic gradient where there is one: the
                        cross-sectional normal-noise models ('nhn', 'nexp', 'ntn', 'nr', 'ng',
                        'nnak') with the closed-form likelihood and a gradient-based algorithm (for
                        'ng' and 'nnak', the derivative in ln mu is a central difference), and
                        forward differences otherwise. 'numerical' always uses the optimiser's
                        forward differences, as FronPy 1.0.2 did, e.g. to reproduce earlier results
                        (the replication of Stead (2024) uses it). The estimates usually agree to
                        about four significant figures, but the default standard errors, from the
                        optimiser's approximation to the inverse Hessian, depend on its path and can
                        differ by more (see vcov). The same choice applies to the scores in the
                        model's influence functions (influence, influence_curve and
                        efficiency_influence): analytic for those models, unless 'numerical'.
        approximation (str, optional): Specifies a method of approximating the density and
                        log-likelihood functions. The default is to compute the exact
                        expressions. Options:
                        - 'quadrature': numerical integration of the density of the composed
                          error over inefficiency, f_E(e) = int f_V(e + s u) f_U(u) du (or, for
                          a firm with time-invariant inefficiency, int prod_t f_V(e_it + s w_it)
                          f_W(w) dw), by the method given by `quadrature_method`.
                        - 'simulation': maximum simulated likelihood, averaging
                          prod_t f_V(e_it + s u_it) over `draws` draws of inefficiency (U, or W
                          for each firm) per observation (or firm), held fixed throughout the
                          estimation.
                        - 'fft': the inverse fast Fourier transformation of the characteristic
                          function of the composed error, the product of those of the noise and
                          inefficiency, on a grid placed to cover both tails (see `points` and
                          `width`). Available for all 24 cross-sectional models (with alpha fixed
                          or estimated for Student's t noise; for Nakagami inefficiency with shapes
                          above 5.5, its characteristic function is computed from Tricomi's
                          expansion, or by the trapezoid rule as one FFT of the sampled density,
                          whichever is expected to be faster, with bounds on their errors added
                          to the round-off bound). If the grid would
                          need more than 2^20 points to resolve the noise (sigma_v very small
                          relative to sigma_u or to the range of the residuals), an error is
                          raised. Not available
                          with time-invariant components. Round-off in the transform limits its
                          accuracy far out in the tails: a bound on the error of each observation's
                          log-density is computed from the characteristic function and the grid
                          (so it depends on the parameters), and a warning is printed if it is
                          above 1e-6 for any observation at the estimates. Observations with the
                          same distributional parameters share one transform, so it is fastest when these are constant; with continuous
                          covariates in them, quadrature is usually much faster.
                        'quadrature' and 'simulation' are available for all models, including
                        'thn' and models with time-invariant components (e.g. components='VW'
                        with 'thn'), and can be used to check the closed-form likelihoods.
        quadrature_method (str, optional): For approximation='quadrature':
                        - 'adaptive' (the default): adaptive Gauss-Kronrod quadrature, accurate
                          to near machine precision.
                        - 'gauss-legendre': composite Gauss-Legendre quadrature with a fixed
                          number of nodes (128) per observation (or firm), placed where the
                          integrand is not negligible. Usually almost as accurate (errors in
                          log-densities below about 1e-8), and much faster.
        draws (int, optional): For approximation='simulation', the number of draws per
                        observation (or per firm for components with W), in total (including the
                        antithetic draws, if any). Default 1000.
        seed (int, optional): For approximation='simulation', the seed of the random number
                        generator, for pseudorandom draws and for the randomisation of Halton
                        draws (scrambling, shifting), so that results are reproducible. Default 0.
                        (Halton draws without randomisation are deterministic and do not use it.)
        draw_type (str, optional): For approximation='simulation', the type of draws (see
                        simulation_uniforms):
                        - 'halton' (the default): quasirandom draws from the Halton sequence in
                          base halton_base, with each observation (or firm) taking the next
                          block of draws. They cover (0, 1) much more evenly than pseudorandom
                          draws, so far fewer are usually needed for the same accuracy.
                        - 'pseudorandom': pseudorandom draws from numpy's default generator.
        halton_base (int, optional): For Halton draws, the prime base of the sequence. Default 2.
        halton_scramble (bool, optional): For Halton draws, whether to scramble the sequence by
                        random digit permutation (each digit position has its own random
                        permutation of the digits), which keeps its even coverage of (0, 1) but
                        removes the regular structure of consecutive blocks, and makes the draws
                        random (with `seed`), so that the simulation error can be assessed by
                        changing the seed. Default True.
        halton_shift (bool, optional): For Halton draws, whether to shift the sequence randomly:
                        every draw z becomes (z + U) mod 1 for a single uniform U (after any
                        scrambling). Default False.
                        Antithetic draws, if any, are taken after scrambling and shifting.
        identical_draws (bool, optional): For approximation='simulation', whether every
                        observation (or firm) uses the same draws. By default (False) each has its
                        own draws, so that the simulation errors of different observations are
                        roughly independent and partly cancel, but the results then depend
                        (slightly, through the draws) on the order of the observations. With True
                        the results do not depend on the order, but the simulation errors are
                        correlated across observations.
        antithetic (bool, optional): For approximation='simulation', whether to use antithetic
                        draws: each uniform draw z (to which the quantile function of the
                        inefficiency distribution is applied) is paired with 1 - z, so that half of
                        the draws are the antithetic draws of the other half (e.g. with draws=100,
                        50 uniform draws and their 50 antithetic draws). This usually reduces the
                        simulation error. draws must then be even. Default True.
        burn (int, optional): For approximation='simulation', the number of initial draws of
                        the sequence to discard before the draws are used. There is little
                        reason to discard pseudorandom draws; the first elements of a Halton
                        sequence are often discarded. Default 10.
        points (int, optional): For approximation='fft': the grid on which the density is
                        approximated has at least 2^points points. More are used when needed for a
                        spacing of at most sigma_v/16 over the grid's range (up to 2^20). The
                        default is 13, giving at least 2^13=8192 grid points.
        width (float, optional): For approximation='fft': the grid covers at least width times
                        the range of the residuals, centred on them. It also covers both tails of
                        the composed error: the range outside which the probability is below
                        1e-20 (for Student's t and Cauchy noise, the quantiles of the noise at
                        0.001 and 0.999, but at most 300 sigma_v, with the far tails handled by
                        subtracting a reference distribution with a known density). The default
                        is 2.

    Returns:
        Frontier: An object of class `Frontier` containing results of the estimation:
            - `model`: The specified model type.
            - `frontier_eq`: The frontier formula.
            - `lnlikelihood`: Log-likelihood value of the fitted model.
            - `k`: Number of frontier parameters in the model.
            - `beta`: Frontier parameter estimates.
            - `beta_se`: Standard errors for the frontier parameter estimates.
            - `beta_pval`: P-values for the frontier parameter estimates.
            - `beta_star`: Significance stars for the frontier parameter estimates.
                        Note: * 0.05 < p =< 0.1, ** 0.01 < p =< 0.05, *** p <= 0.01.
            - `sigmav`: The estimated value of σ_V, the scale parameter of the
                        distribution of V.
            - `sigmav_se`: The standard error for the estimate of σ_V.
            - `lnsigmav_eq': The formula for lnσ_V.
            - `sigmau`: The estimated value of σ_U, the scale parameter of the
                        distribution of U.
            - `sigmau_se`: The standard error for the estimate of σ_U.
            - `lnsigmau_eq': The formula for lnσ_U.
            - `mu`: The estimated value of the shape parameter of the distribution of U.
                        Note: only applies to the gamma, Nakagami and truncated normal models.
            - `mu_se`: The standard error for the estimate of μ.
                        Note: only applies to the gamma, Nakagami and truncated normal models.
            - `lnmu_eq': The formula for lnμ.
                        Note: only applies to the gamma and Nakagami models.
            - `mu_eq': The formula for μ.
                        Note: only applies to the truncated normal models.
            - `alpha`: For Student's t noise, alpha = 1/(degrees of freedom), fixed or
                        estimated (None if it depends on covariates). With a constant estimated
                        alpha, also `alpha_se`, `nu` = 1/alpha and `nu_se`.
            - `approximation`: How the likelihood was evaluated: None for the closed form, or a
                        dict with the method ('quadrature', 'simulation' or 'fft') and its
                        settings.
            - `fit_sequence`: The boundary checks and fits of the sequence of fits (see
                        fit_sequence above), or None.
            - `starting_values_note`: A note on the starting values, if corrected OLS could not
                        be used, or None.
            - `theta`: The complete vector of parameter estimates, including both
                        frontier parameters and distributional parameters.
                        Note: distributional parameters are included in the form that
                        they are estimated, e.g. instead of σ_V, ln(σ_V) is
                        included to estimated to ensure that σ_V>0.
            - `theta_pval`: P-values for the complete vector of parameter estimates.
            - `theta_star`: Significance stars for the complete vector of parameter
                        estimates.
                        Note: * 0.05 < p =< 0.1, ** 0.01 < p =< 0.05, *** p <= 0.01. 
            - `mean_eff`: Unconditional mean efficiency, 𝔼[exp(-U)].
            - `supra_pc_mean_eff`: Supra-percentile unconditional mean efficiencies,
                        𝔼[exp(-U)|U<F_U^-1(p)], for various values of p.
            - `score`: Score vector at the solution.
            - `hess_inv`: Inverse of the Hessian matrix.
            - `iterations`: Number of iterations performed.
            - `func_evals`: Number of function evaluations.
            - `score_evals`: Number of score evaluations.
            - `status`: Termination status of the optimiser.
            - `success`: Boolean indicating if optimisation was successful.
            - `message`: Message describing the termination status.
            - `yhat`: Predicted values based on the estimated frontier.
            - `residual`: Estimated residuals.
            - `eff_bc`: Efficiency predictions using the Battese-Coelli (1988)
                        predictor, 𝔼[exp(-U)|E=e].
            - `eff_jlms`: Efficiency predictions using the Jondrow, Lovell, Materov,
                        and Schmidt (1982) predictor, exp(-𝔼[U|E=e]).
            - `eff_mode`: Efficiency predictions using the conditional mode
                        predictor, exp(-Mode(U|E=e)).
        (Note: some elements may not be displayed for certain model specifications,
        but are still accessible.)

    Raises:
        ValueError: If an unsupported model is specified.

    Example:
    --------
    >>> electricity = fronpy.dataset('electricity.csv')
    >>> nhnmodel_electricity = fronpy.estimate(electricity,model='nhn',cost=True)
    OLS: log-likelihood 66.4735. The residuals have skewness 0.054 (the direction of inefficiency ...
    The OLS point is not a local maximum, since the residuals are skewed in the direction of inefficiency.
    Deterministic half-normal frontier (sigma_v = 0): log-likelihood 41.3631.
    It is a local maximum of the likelihood at sigma_v = 0: with half-normal inefficiency, some ...
    Fit from corrected OLS: converged to log-likelihood 66.8649.
    The estimates reported are from the fit from corrected OLS (log-likelihood 66.8649).
    Student's t noise: at these estimates the score for alpha is 16.37 > 0, ...
    >>> print(nhnmodel_electricity.beta)
    [3.73488381 0.9658628  0.03029114 0.26058855 0.05531331]
    """
    original_data = data
    if model in DETERMINISTIC_MODELS or (isinstance(components, str)
                                         and components.upper().replace('+', '').replace(' ', '') == 'U'):
        # the deterministic frontiers (components='U'), estimated by linear or quadratic programming and
        # their central paths
        return _estimate_deterministic(
            data, frontier, model, cost, normalise_components(components),
            dict(lnsigmav=lnsigmav, lnsigmau=lnsigmau, lnmu=lnmu, mu=mu, startingvalues=startingvalues,
                 mpmath=mpmath, approximation=approximation, alpha=alpha, id_var=id_var, time_var=time_var,
                 lnsigmaw=lnsigmaw, lnmuw=lnmuw, muw=muw, cluster=cluster, vcov=vcov, lnalpha=lnalpha,
                 fit_sequence=fit_sequence))
    vcov_option = vcov.lower() if isinstance(vcov, str) else vcov
    if vcov_option not in VCOV_TYPES:
        raise ValueError(f"vcov must be None or 'hessian'; got {vcov!r}")
    if vcov_option is None and cluster is None and str(algorithm).upper() not in _INVERSE_HESSIAN_ALGORITHMS:
        raise ValueError(f"The default standard errors use the optimiser's approximation to the inverse Hessian, "
                         f"which only algorithm='BFGS' gives in a form usable as a covariance matrix: use "
                         f"vcov='hessian' (or cluster) with algorithm={algorithm!r}.")
    gradient = gradient.lower() if isinstance(gradient, str) else gradient
    if gradient not in GRADIENT_TYPES:
        raise ValueError(f"gradient must be one of {GRADIENT_TYPES}; got {gradient!r}")
    gradient_option = gradient          # (the name gradient is used below for the gradient function itself)
    approximation = approximation.lower() if isinstance(approximation, str) else approximation
    if approximation not in APPROXIMATIONS:
        raise ValueError(f"approximation must be None, 'quadrature', 'simulation' or 'fft'; got {approximation!r}")
    approximation_info = None
    if approximation == 'quadrature':
        quadrature_method = quadrature_method.lower() if isinstance(quadrature_method, str) else quadrature_method
        if quadrature_method not in QUADRATURE_METHODS:
            raise ValueError(f"quadrature_method must be one of {QUADRATURE_METHODS}; got {quadrature_method!r}")
        approximation_info = dict(method='quadrature', quadrature_method=quadrature_method)
        if quadrature_method == 'gauss-legendre':
            approximation = 'gauss-legendre'      # the name of this method in the likelihood functions
    elif approximation == 'simulation':
        approximation_info = dict(method='simulation')
    elif approximation == 'fft':
        approximation_info = dict(method='fft', points=points, width=width)
    numerical = approximation in NUMERICAL_APPROXIMATIONS
    noise = NOISE_DISTRIBUTIONS.get(model)
    if noise not in (None, 'normal') and approximation is None:
        raise ValueError(f"Model '{model}' ({NOISE_NAMES[noise]} noise) has no closed-form likelihood: use "
                         f"approximation='quadrature', approximation='simulation' or approximation='fft'.")
    alpha_estimated = lnalpha is not None
    if alpha_estimated:
        if noise != 't':
            raise ValueError(f"lnalpha (estimated degrees of freedom) applies to models with Student's t noise only; "
                             f"model '{model}' has {NOISE_NAMES.get(noise, 'normal')} noise.")
        if not isinstance(lnalpha, str):
            raise ValueError(f"lnalpha must be a formula string ('' or '1' for a constant alpha); got {lnalpha!r}")
        if alpha is not None:
            raise ValueError("Give either alpha (fixed degrees of freedom) or lnalpha (estimated), not both.")
        if not (approximation in NUMERICAL_APPROXIMATIONS or approximation == 'fft') or mpmath:
            raise NotImplementedError("Estimated degrees of freedom (lnalpha) require approximation='quadrature', "
                                      "approximation='simulation' or approximation='fft' (and not the mpmath option).")
    alpha_constant = alpha_estimated and lnalpha.strip() in ('', '1')
    if noise == 't':
        if not alpha_estimated and (alpha is None or not alpha > 0):
            raise ValueError(f"Model '{model}' requires alpha > 0: the noise is Student's t with 1/alpha degrees "
                             f"of freedom (e.g. alpha=0.2 for 5 degrees of freedom), or lnalpha to estimate it.")
    if approximation == 'simulation':
        if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
            raise ValueError(f"draws must be a positive integer; got {draws!r}")
        if draw_type not in DRAW_TYPES:
            if isinstance(draw_type, str) and draw_type.lower() in ('quasirandom', 'sobol'):
                raise NotImplementedError(f"draw_type='{draw_type}' is not available; use draw_type='halton' "
                                          f"(quasirandom) or draw_type='pseudorandom'.")
            raise ValueError(f"draw_type must be one of {DRAW_TYPES}; got {draw_type!r}")
        if draw_type == 'halton' and not is_prime(halton_base):
            raise ValueError(f"halton_base must be a prime number (e.g. 2, 3, 5, 7); got {halton_base!r}")
        if not isinstance(antithetic, (bool, np.bool_)):
            raise ValueError(f"antithetic must be True or False; got {antithetic!r}")
        if not isinstance(identical_draws, (bool, np.bool_)):
            raise ValueError(f"identical_draws must be True or False; got {identical_draws!r}")
        for option, value in (('halton_scramble', halton_scramble), ('halton_shift', halton_shift)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{option} must be True or False; got {value!r}")
        if antithetic and draws % 2:
            raise ValueError(f"With antithetic draws (antithetic=True), each draw z is paired with 1 - z, so draws "
                             f"must be even; got draws={draws}. Use an even number, or antithetic=False.")
        if isinstance(burn, bool) or not isinstance(burn, (int, np.integer)) or burn < 0:
            raise ValueError(f"burn must be a non-negative integer (the number of initial draws to discard); "
                             f"got {burn!r}")
    lnsigmav_matrix = lnsigmau_matrix = lnmu_matrix = mu_matrix = lnalpha_matrix = None   # default: constants (set below)
    k2 = k3 = k4 = 1
    # Column names from the formulae, used to label the parameters (see param_names)
    frontier_names = lnsigmav_names = lnsigmau_names = shape_names = lnalpha_names = obs_index = None
    # --- Error components (see normalise_components) ---
    components = normalise_components(components)
    firm_level = components != 'VU'      # the model has a time-invariant component (W; later also H)
    if mpmath and (model not in MPMATH_MODELS or approximation is not None or components != 'VU'):
        # (lndensity has mpmath versions only of the N-G and N-NAK log-densities, which use the parabolic cylinder
        # function; otherwise the option would fail with a TypeError, or be ignored by the approximations and
        # the panel likelihoods)
        raise NotImplementedError(f"The mpmath option is available only for the closed-form likelihoods of the "
                                  f"cross-sectional models {MPMATH_MODELS} (components='VU', no approximation), "
                                  f"whose parabolic cylinder function it evaluates in arbitrary precision; got "
                                  f"model={model!r}, components={components!r}, approximation={approximation!r}.")
    if components == 'VW':
        given = [n for n, f in (('lnsigmau', lnsigmau), ('lnmu', lnmu), ('mu', mu)) if f is not None]
        if given:
            raise ValueError(f"With components='VW' there is no U component: give the equations for W as lnsigmaw, "
                             f"lnmuw and muw (not {', '.join(given)}).")
        # W's equations use the same machinery as U's (there is one inefficiency component)
        lnsigmau, lnmu, mu = lnsigmaw, lnmuw, muw
    else:
        given = [n for n, f in (('lnsigmaw', lnsigmaw), ('lnmuw', lnmuw), ('muw', muw)) if f is not None]
        if given:
            raise ValueError(f"{', '.join(given)} can only be used with components that include W (e.g. components='VW').")
        if id_var is not None or time_var is not None:
            raise ValueError("id_var and time_var are only used with time-invariant components (e.g. components='VW'). "
                             "For a pooled model with standard errors clustered by firm, use cluster=<firm column>.")
    # The sequence of fits (see _fit_sequence): by default, used when no starting values are given and the
    # model allows it
    constant = lambda f: f is None or (isinstance(f, str) and f.strip() in ('', '1'))
    sequence_problem = (
        "fit_sequence is available for cross-sectional models (components='VU') only." if components != 'VU' else
        "fit_sequence is not available with the mpmath option." if mpmath
        else "fit_sequence needs constant distributional parameters: no lnsigmav, lnsigmau, lnmu or mu formulae, and "
             "lnalpha='' (a constant alpha) if alpha is estimated."
        if not all(constant(f) for f in (lnsigmav, lnsigmau, lnmu, mu)) or (alpha_estimated and not alpha_constant)
        else None)
    if fit_sequence is None:
        fit_sequence = startingvalues is None and sequence_problem is None
    elif fit_sequence and sequence_problem is not None:
        raise NotImplementedError(sequence_problem)
    shape_option = ('lnmuw', 'muw') if 'W' in components else ('lnmu', 'mu')
    if firm_level:
        what = f"A model with time-invariant components (components='{components}')"
        if not isinstance(data, pd.DataFrame):
            raise ValueError(f"{what} requires data to be a pandas DataFrame.")
        if frontier is None:
            raise ValueError(f"{what} requires the frontier to be given as a formula, e.g. frontier='y ~ x1 + x2'.")
        if id_var is None:
            raise ValueError(f"{what} requires id_var, the column identifying each firm.")
        for var in (id_var, time_var):
            if var is not None and var not in data.columns:
                raise ValueError(f"Column '{var}' not found in the data.")
        if not data.index.is_unique:
            raise ValueError(f"{what} requires the DataFrame to have a unique index; use data.reset_index(drop=True).")
        if mpmath or approximation == 'fft':
            raise NotImplementedError(f"{what} is not yet available with the mpmath option or approximation='fft'.")
        check_components_available(model, components, approximation)
        panel_data = data
    if any(arg is not None for arg in [frontier, lnsigmav, lnsigmau, lnmu, mu]) or (alpha_estimated and not alpha_constant):
        if not isinstance(data, pd.DataFrame):
            raise ValueError(f"Data must be a pandas DataFrame when using formulae.")
        matrices = {}
        if alpha_estimated and not alpha_constant:
            matrices['lnalpha'] = Formula(lnalpha).get_model_matrix(data)
        if lnsigmav is not None:
            matrices['lnsigmav'] = Formula(lnsigmav).get_model_matrix(data)
        if lnsigmau is not None:
            matrices['lnsigmau'] = Formula(lnsigmau).get_model_matrix(data)
        if lnmu is not None:
            if inefficiency_model(model) not in ('ng', 'nnak'):
                raise ValueError(f"{shape_option[0]} option not available for model {model}")
            matrices['lnmu'] = Formula(lnmu).get_model_matrix(data)
        if mu is not None:
            if inefficiency_model(model) not in ('ntn'):
                raise ValueError(f"{shape_option[1]} option not available for model {model}")
            matrices['mu'] = Formula(mu).get_model_matrix(data)
        y, X = Formula(frontier).get_model_matrix(data)
        # Each formula drops its own rows with missing values; use the rows complete in all of them
        common = X.index
        for matrix in matrices.values():
            common = common.intersection(matrix.index, sort=False)
        if len(common) != len(X.index) or any(len(m.index) != len(common) for m in matrices.values()):
            y, X = y.loc[common], X.loc[common]
            matrices = {key: m.loc[common] for key, m in matrices.items()}
        if 'lnsigmav' in matrices:
            lnsigmav_names, lnsigmav_matrix = list(matrices['lnsigmav'].columns), matrices['lnsigmav'].to_numpy()
            k2 = lnsigmav_matrix.shape[1]
        if 'lnsigmau' in matrices:
            lnsigmau_names, lnsigmau_matrix = list(matrices['lnsigmau'].columns), matrices['lnsigmau'].to_numpy()
            k3 = lnsigmau_matrix.shape[1]
        if 'lnmu' in matrices:
            shape_names, lnmu_matrix = list(matrices['lnmu'].columns), matrices['lnmu'].to_numpy()
            k4 = lnmu_matrix.shape[1]
        if 'mu' in matrices:
            shape_names, mu_matrix = list(matrices['mu'].columns), matrices['mu'].to_numpy()
            k4 = mu_matrix.shape[1]
        if 'lnalpha' in matrices:
            lnalpha_names, lnalpha_matrix = list(matrices['lnalpha'].columns), matrices['lnalpha'].to_numpy(dtype=float)
        frontier_names, obs_index = list(X.columns), X.index
        data = np.hstack([y, X])
    else:
        if frontier is None:
            frontier = 'No formula supplied.'
        if isinstance(data, pd.DataFrame):
            data = np.asarray(data)
        else:
            pass
    # Distributional parameters without a formula are constants
    ones = np.ones((data.shape[0], 1))
    lnsigmav_matrix = ones if lnsigmav_matrix is None else lnsigmav_matrix
    lnsigmau_matrix = ones if lnsigmau_matrix is None else lnsigmau_matrix
    lnmu_matrix = ones if lnmu_matrix is None else lnmu_matrix
    mu_matrix = ones if mu_matrix is None else mu_matrix
    if alpha_estimated:
        # ln(alpha) = lnalpha_matrix @ delta_alpha, the last parameters: passed to the likelihood functions
        # in place of a fixed alpha (see AlphaEquation)
        lnalpha_matrix = ones if lnalpha_matrix is None else lnalpha_matrix
        alpha = AlphaEquation(lnalpha_matrix)
    groups, panel_info = None, None
    if firm_level:
        rows = panel_data.loc[obs_index]
        if rows[id_var].isna().any():
            raise ValueError(f"Column '{id_var}' has missing values in the estimation sample.")
        groups = firm_groups(rows[id_var].to_numpy())
        if time_var is not None and pd.DataFrame({'i': groups['codes'], 't': rows[time_var].to_numpy()}).duplicated().any():
            raise ValueError(f"Some firms have more than one observation for the same value of '{time_var}'.")
        def varies(matrix):
            # which columns of a design matrix are not constant within firms
            return (matrix != matrix[groups['first'][groups['codes']]]).any(axis=0)
        def varying(matrix, names):
            return [names[j] if names else f"column {j+1}" for j in np.flatnonzero(varies(matrix))]
        ineff = inefficiency_model(model)
        shape_matrix = lnmu_matrix if ineff in ('ng', 'nnak') else mu_matrix if ineff == 'ntn' else None
        if shape_matrix is not None and varying(shape_matrix, shape_names):
            option = shape_option[0] if ineff in ('ng', 'nnak') else shape_option[1]
            raise ValueError(
                "The time-invariant inefficiency component W has a single draw per firm, so the shape of its "
                f"distribution must be the same in every period: the covariates in {option} must not vary over time "
                f"within firms. Varying within firms: {', '.join(varying(shape_matrix, shape_names))}.")
        # Time-varying covariates in ln sigma_w scale W over time (W_it = sigma_w_it * w_i); the constant
        # columns give the scale of each firm's draw (see _scale_base)
        groups['invariant'] = ~varies(lnsigmau_matrix)
        panel_info = dict(components=components, id_var=id_var, time_var=time_var, n_groups=groups['n_groups'],
                          T_min=int(groups['T'].min()), T_max=int(groups['T'].max()), T_mean=float(groups['T'].mean()),
                          scaling=varying(lnsigmau_matrix, lnsigmau_names))
    # --- Clusters for cluster-robust standard errors (one code per unit: observation, or firm) ---
    cluster_codes = cluster_name = cluster_labels = None
    if cluster is not None:
        if mpmath:
            raise NotImplementedError("Clustered standard errors are not yet available with the mpmath option.")
        if isinstance(cluster, str):
            if not isinstance(original_data, pd.DataFrame) or cluster not in original_data.columns:
                raise ValueError(f"cluster: column '{cluster}' not found in the data.")
            if obs_index is None:
                raise ValueError("To cluster by a column of the data, give the frontier as a formula "
                                 "(or pass the cluster labels as an array).")
            labels, cluster_name = original_data.loc[obs_index, cluster], cluster
        else:
            labels = pd.Series(np.asarray(cluster).ravel())
            if len(labels) != original_data.shape[0]:
                raise ValueError(f"cluster has {len(labels)} entries but the data has {original_data.shape[0]} rows.")
            if obs_index is not None:
                labels.index = original_data.index
                labels = labels.loc[obs_index]
            cluster_name = "the given groups"
        if labels.isna().any():
            raise ValueError("The cluster variable has missing values in the estimation sample.")
        cluster_labels, cluster_codes = np.unique(labels.to_numpy(), return_inverse=True)
        if groups is not None:
            # time-invariant components: the independent units are firms, so each firm must lie in one cluster
            firm_cluster = cluster_codes[groups['first']]
            if np.any(cluster_codes != firm_cluster[groups['codes']]):
                raise ValueError("With time-invariant components (e.g. components='VW') each firm must belong to a "
                                 "single cluster.")
            cluster_codes = np.unique(firm_cluster, return_inverse=True)[1]
    if model in MODELS:
        n = data.shape[0]
        k1 = data.shape[1] - 1
        # Uniform draws for simulation: one row per unit (observation, or firm), fixed throughout
        # (see simulation_uniforms)
        uniforms = None
        if approximation == 'simulation':
            n_units = n if groups is None else groups['n_groups']
            uniforms = simulation_uniforms(n_units, draws, draw_type, seed, antithetic, burn, halton_base,
                                           identical_draws, halton_scramble, halton_shift)
            approximation_info.update(draws=draws, draw_type=draw_type, antithetic=bool(antithetic), burn=int(burn),
                                      identical_draws=bool(identical_draws),
                                      per='firm' if groups is not None else 'observation')
            if draw_type == 'halton':
                approximation_info.update(halton_base=int(halton_base), halton_scramble=bool(halton_scramble),
                                          halton_shift=bool(halton_shift))
            if draw_type != 'halton' or halton_scramble or halton_shift:
                approximation_info['seed'] = seed
        start_info = None   # how the default starting values were found, if not by corrected OLS
        sequence_info = None
        on_boundary = False  # whether the estimates are a boundary point of the fit sequence (see _boundary_result)
        if fit_sequence:
            starts, sequence_info = _fit_sequence(data, model, cost, None if alpha_estimated else alpha, alpha_estimated,
                                                  tol, algorithm, startingvalues, gradient_option, approximation, points,
                                                  width, uniforms)
            if startingvalues is None:
                start_info = sequence_info['start_info']
            for line in sequence_info['steps']:
                print(line, flush=True)
            _PBDV_INTEGRAL_COUNT[0] = 0     # (uses of the integral representation in the fits: see below)
            runs = []
            # (closed-form N-G and N-NAK: where ln mu is in theta, to keep the fits off integer orders of pbdv; see
            # _PBDV_INTEGER_NUDGE)
            order_at = _pbdv_order_index(model, lnmu_matrix, k1, lnsigmav_matrix.shape[1], lnsigmau_matrix.shape[1],
                                         approximation, mpmath)
            # (the analytic gradient, for a model in closed form; see _ANALYTIC_GRADIENT_MODELS)
            gradient = _analytic_gradient(model, None, approximation, mpmath, algorithm, gradient_option)
            jac_option = {} if gradient is None else dict(jac=gradient)
            for label, start in starts:
                if _at_integer_order(start, order_at):
                    start = np.array(start, dtype=float)
                    start[order_at[0]] += _PBDV_INTEGER_NUDGE
                _FFT_STEPPED_BACK[:] = [0, None]
                try:
                    run = minimize(minuslnlikelihood,start,tol=tol*n,method=algorithm,
                                   args=(data,None,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,mu_matrix,
                                         alpha,mpmath,approximation,points,width,uniforms), **jac_option)
                    if _FFT_STEPPED_BACK[0] and not np.isfinite(run.fun):
                        # the FFT grid could not be built even where the fit started: reported as a failed fit
                        raise _FFT_STEPPED_BACK[1]
                except FloatingPointError as error:
                    # e.g. approximation='fft' with Nakagami inefficiency, when this fit reaches a shape at
                    # which the characteristic function cannot be evaluated: reported, and the other fits used
                    text = f"Fit from {label}: failed ({error})"
                    runs.append(dict(start=label, lnL=np.nan, success=False, text=text, result=None, error=error))
                    print(text, flush=True)
                    continue
                finite = bool(np.all(np.isfinite(run.x)) and np.isfinite(run.fun))
                polished = False
                if not run.success and finite and str(algorithm).upper() in _GRADIENT_ALGORITHMS:
                    # A fit that stopped without converging is restarted once from where it stopped, with central-
                    # difference gradients and a larger step (see the notes above): at a maximum where the
                    # default forward differences were too noisy to confirm convergence, this converges; a fit
                    # heading for a point that is not a maximum (e.g. sigma_v -> 0 with the shape below its bound)
                    # still does not. (With an analytic gradient, it is restarted once with that gradient, the
                    # optimiser's approximation to the Hessian starting afresh.)
                    polish_options = ([dict(jac=gradient)] if gradient is not None else
                                      [dict(jac='3-point', options=dict(finite_diff_rel_step=step))
                                       for step in FIT_SEQUENCE_POLISH_STEPS])
                    for polish_option in polish_options:
                        try:
                            polish = minimize(minuslnlikelihood, run.x, tol=tol*n, method=algorithm,
                                              args=(data,None,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,
                                                    mu_matrix,alpha,mpmath,approximation,points,width,uniforms),
                                              **polish_option)
                        except FloatingPointError:
                            continue
                        if (polish.success and np.all(np.isfinite(polish.x)) and np.isfinite(polish.fun)
                                and polish.fun <= run.fun + 1e-9 * max(1.0, abs(run.fun))):
                            run, polished = polish, True
                            break
                moved = False
                if finite and _at_integer_order(run.x, order_at):
                    # The fit stopped at an integer order of pbdv, where its log-likelihood jumps (see
                    # _PBDV_INTEGER_NUDGE): restarted from just either side, keeping the best fit that converged
                    for sign in (-1.0, 1.0):
                        x0 = np.array(run.x, dtype=float)
                        x0[order_at[0]] += sign * _PBDV_INTEGER_NUDGE
                        try:
                            retry = minimize(minuslnlikelihood, x0, tol=tol*n, method=algorithm,
                                             args=(data,None,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,
                                                   mu_matrix,alpha,mpmath,approximation,points,width,uniforms),
                                             **jac_option)
                        except FloatingPointError:
                            continue
                        if not (np.all(np.isfinite(retry.x)) and np.isfinite(retry.fun)):
                            continue
                        better = retry.fun < run.fun
                        # a converged fit is preferred to one that did not converge, then the higher log-likelihood
                        if (retry.success and (better or not run.success)) or (not run.success and better):
                            run, moved = retry, True
                # (the log-likelihood the optimiser reached from this start, not its value at the start)
                text = (f"Fit from {label}: "
                        + (("converged (after a restart) to" if gradient is not None else
                            "converged (after a restart with central-difference gradients) to") if polished else
                           "converged to" if run.success else "stopped (not converged) at")
                        + f" log-likelihood {(-run.fun if finite else float('nan')):.4f}"
                        + (" (after restarting off an integer order of the parabolic cylinder function, where "
                           "scipy's implementation is discontinuous)." if moved else "."))
                if _FFT_STEPPED_BACK[0]:
                    # trial points at which the FFT grid could not be built, stepped back from (see minuslnlikelihood)
                    text += (f" The line search stepped back from {_FFT_STEPPED_BACK[0]} trial point(s) at which the FFT "
                             f"grid could not resolve the noise"
                             + ("." if run.success else f"; the last: {_FFT_STEPPED_BACK[1]}"))
                runs.append(dict(start=label, lnL=-float(run.fun) if finite else np.nan, success=bool(run.success),
                                 text=text, result=run))
                print(text, flush=True)
            completed = [r for r in runs if r['result'] is not None]
            best_boundary = max(sequence_info['boundary'], key=lambda c: c[1], default=None)
            if not completed and best_boundary is None:
                raise runs[0]['error']
            # The best fit that converged, checking the fits in order of their log-likelihoods; those above it
            # that did not converge are reported, not chosen (see the notes above)
            converged_best, passed_over = None, []
            for r in sorted(completed, key=lambda r: r['lnL'] if np.isfinite(r['lnL']) else -np.inf, reverse=True):
                if not np.isfinite(r['lnL']):
                    break
                if r['success']:
                    converged_best = r
                    break
                passed_over.append(r)
            newton_check = None
            if converged_best is not None and converged_best['result'] is not None:
                # The best fit that converged is checked with the Hessian (analytic where there is one), and
                # continued if it is not at a maximum (see _NEWTON_TOL); only it, since a fit below it is not
                # reported
                newton_hessian = (minuslnlikelihood_hessian if _analytic_derivatives(
                    model, None, approximation, mpmath, gradient_option) else None)
                checked, newton_check = _newton_check(
                    minuslnlikelihood, converged_best['result'],
                    (data,None,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,mu_matrix,alpha,mpmath,
                     approximation,points,width,uniforms), tol*n, algorithm, jac=gradient, hess=newton_hessian)
                newton_check['start'] = converged_best['start']
                if newton_check['rounds']:
                    shortfall = ("the Hessian is not negative definite there" if np.isinf(newton_check['decrement'])
                                 else f"g'H^-1 g = {newton_check['decrement']:.3g} there")
                    text = (f"Check of the fit from {converged_best['start']}: it had not reached a maximum ({shortfall}, "
                            f"with a numerical Hessian H), and continuing it raised the log-likelihood by "
                            f"{newton_check['gain']:.4g}, to {-checked.fun:.4f}.")
                    converged_best.update(result=checked, lnL=-float(checked.fun))
                    converged_best['text'] += " " + text
                    print(text, flush=True)
                elif np.isinf(newton_check['decrement']):
                    text = (f"Check of the fit from {converged_best['start']}: the numerical Hessian of the "
                            f"log-likelihood is not negative definite there, so it may not be a maximum, but no "
                            f"higher point was found nearby.")
                    converged_best['text'] += " " + text
                    print(text, flush=True)
            if (alpha_estimated and converged_best is not None and converged_best['result'] is not None
                    and np.isfinite(converged_best['lnL'])
                    and any(c[2]['kind'] == 'normal' for c in sequence_info['boundary'])):
                # A fit with ln alpha so far towards -infinity that its log-likelihood with alpha = 0 (normal noise) is
                # the same to within the numerical error is a point of the boundary alpha = 0. Its estimates are then
                # taken as those of the boundary point alpha = 0 if they have a higher log-likelihood there than the
                # normal-noise fit's own (which can stop short of its maximum by the optimiser's tolerance).
                x0 = np.array(converged_best['result'].x, dtype=float)
                x0[-1] = -np.inf
                try:
                    l0 = -float(minuslnlikelihood(x0, data, None, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                                  lnmu_matrix, mu_matrix, alpha, mpmath, approximation, points, width,
                                                  uniforms))
                except (FloatingPointError, ValueError, ZeroDivisionError):
                    l0 = -np.inf
                if np.isfinite(l0) and l0 >= converged_best['lnL'] - _lnl_numerical_error(
                        converged_best['result'].x, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                        mu_matrix, alpha, approximation, uniforms, points, width):
                    for j, c in enumerate(sequence_info['boundary']):
                        if c[2]['kind'] == 'normal' and l0 > c[1]:
                            sequence_info['boundary'][j] = (c[0], l0, dict(c[2], theta=x0))
                            text = (f"The fit from {converged_best['start']} reached ln alpha = "
                                    f"{converged_best['result'].x[-1]:.4g}, where its log-likelihood is that of normal "
                                    f"noise to within the numerical error: it is at {c[0]}, whose estimates are taken "
                                    f"from it (log-likelihood {l0:.4f}, against {c[1]:.4f} from the normal-noise fit, "
                                    f"which stopped short of the maximum).")
                            converged_best['text'] += " " + text
                            print(text, flush=True)
                    best_boundary = max(sequence_info['boundary'], key=lambda c: c[1], default=None)
            if converged_best is not None:
                best = converged_best
            elif completed:
                # no fit stopped at a stationary point: the best is reported (as not converged) unless a boundary
                # point that is a local maximum is available
                best = max(completed, key=lambda r: r['lnL'] if np.isfinite(r['lnL']) else -np.inf)
            else:
                best = None
            result = best['result'] if best is not None else None
            on_boundary = False
            # A best interior fit above the best boundary point by less than the numerical error of the two
            # log-likelihoods (_lnl_numerical_error) is not evidence against that boundary point, a local maximum:
            # such a fit is approaching it (e.g. ln alpha drifting towards -inf, where Student's t noise becomes
            # normal to double precision, and the likelihood is flat in ln alpha)
            tie = 0.0
            if (best_boundary is not None and converged_best is not None and np.isfinite(converged_best['lnL'])
                    and converged_best['lnL'] > best_boundary[1]):
                tie = _lnl_numerical_error(converged_best['result'].x, data, model, cost, lnsigmav_matrix,
                                           lnsigmau_matrix, lnmu_matrix, mu_matrix, alpha, approximation, uniforms,
                                           points, width)
            if best_boundary is not None and (converged_best is None or not np.isfinite(converged_best['lnL'])
                                              or best_boundary[1] >= converged_best['lnL'] - tie):
                # A boundary point that is a local maximum has the highest log-likelihood of the local maxima
                # found (the interior fits can only approach it, since the optimiser works with ln sigma_u,
                # ln sigma_v and ln alpha): it is the maximum likelihood estimate, and its estimates are reported
                # (see _boundary_result)
                on_boundary = True
                boundary_spec = best_boundary[2]
                conclusion = (f"The estimates reported are {best_boundary[0]}, a local maximum on the boundary of the "
                              f"parameter space, whose log-likelihood ({best_boundary[1]:.4f}) ")
                if converged_best is not None and best_boundary[1] < converged_best['lnL']:
                    conclusion += (f"is below that of the best interior fit, from {converged_best['start']}, by "
                                   f"{converged_best['lnL'] - best_boundary[1]:.2g}, less than the numerical error of "
                                   f"the two log-likelihoods ({tie:.2g}): that fit is approaching this boundary point.")
                elif converged_best is not None:
                    conclusion += (f"is at least that of the best interior fit, from {converged_best['start']} "
                                   f"({converged_best['lnL']:.4f}).")
                elif completed:
                    conclusion += "is reported since no interior fit converged."
                else:
                    conclusion += "is reported since no interior fit could be completed."
                if boundary_spec['kind'] == 'deterministic':
                    conclusion += (" With sigma_v = 0 there is no noise: the frontier is deterministic, and every "
                                   "efficiency prediction is exp(-u_i), with u_i the distance from the frontier. "
                                   + boundary_spec['se_explanation'])
                    if cluster_codes is not None:
                        conclusion += " Clustered standard errors are not available for a deterministic frontier."
                    # how to read it (see _deterministic_interpretation)
                    interpretation = _deterministic_interpretation(data, model, cost, boundary_spec, best_boundary[1])
                    sequence_info['interpretation'] = interpretation
                    conclusion += " " + interpretation
                elif boundary_spec['kind'] == 'normal limit':
                    conclusion += (f" There the inefficiency distribution has become normal, with standard deviation "
                                   f"tau = {boundary_spec['tau']:.4g}, and its mean, absorbed by the intercept, infinite: "
                                   f"the data are fitted best by a symmetric error, the sum of the noise and a normal "
                                   f"component, and no part of it is identified as inefficiency. The intercept, "
                                   f"sigma_u and the shape are at infinity (sigma_u at zero for the gamma) and have no "
                                   f"standard errors, and no efficiency predictions are reported (NaN: as the mean of "
                                   f"the inefficiency tends to infinity, they all tend to zero). The slopes, sigma_v "
                                   f"and alpha, with their standard errors, are those of the Student's t plus normal "
                                   f"regression, whose intercept is {boundary_spec['location']:.4g}.")
                else:
                    if np.isinf(boundary_spec['theta'][k1 + 1]):
                        conclusion += " With sigma_u = 0 there is no inefficiency: every efficiency prediction is 1"
                        conclusion += (", and the shape parameter is not identified (NaN)."
                                       if inefficiency_model(model) in ('ng', 'nnak', 'ntn') else ".")
                    conclusion += (" The standard errors are those of the restricted model (NaN for the parameters on "
                                   "the boundary, where the usual asymptotic theory does not apply).")
            elif converged_best is None:
                conclusion = (f"No fit converged: the estimates reported, from "
                              f"the fit from {best['start']} (log-likelihood {best['lnL']:.4f}), are where the "
                              f"optimiser stopped, not a maximum, and should not be relied on.")
            else:
                conclusion = (f"The estimates reported are from the fit from {best['start']} "
                              f"(log-likelihood {best['lnL']:.4f}).")
                if best_boundary is not None and best_boundary[1] - best['lnL'] > -1e-4 * max(1.0, abs(best['lnL'])):
                    conclusion += (f" Its log-likelihood is only slightly above that of {best_boundary[0]}, a local "
                                   f"maximum ({best_boundary[1]:.4f}): the estimates may be close to that boundary "
                                   f"point, with sigma_u, sigma_v or alpha near zero"
                                   + (", or the shape very large." if best_boundary[2]['kind'] == 'normal limit'
                                      else "."))
            reported_lnl = best_boundary[1] if on_boundary else best['lnL']
            for r in passed_over if (on_boundary or converged_best is not None) else []:
                if r['lnL'] > reported_lnl:
                    # a fit that reached a higher log-likelihood without converging: reported, not chosen
                    conclusion += (f" The fit from {r['start']} stopped at a higher log-likelihood ({r['lnL']:.4f}), "
                                   f"but without converging, so it is not reported.")
                    x = r['result'].x
                    bound = {'ng': 1.0, 'nnak': 0.5}.get(inefficiency_model(model))
                    if bound is not None and np.exp(x[k1 + 2]) < bound:
                        conclusion += (f" Its shape (mu = {np.exp(x[k1 + 2]):.4g}) is below {'1' if bound == 1 else '1/2'} "
                                       f"and sigma_v/sigma_u = {np.exp(x[k1] - x[k1 + 1]):.3g}: with the shape below "
                                       f"the bound, the likelihood increases without bound as sigma_v -> 0 with the "
                                       f"frontier through observations, so there is no maximum in that direction.")
            deterministic = sequence_info.get('deterministic')
            if (deterministic is not None and not deterministic['candidate'] and np.isfinite(reported_lnl)
                    and deterministic['lnL'] >= reported_lnl):
                # the deterministic frontier fits at least as well, but is not a local maximum of this likelihood
                # (or is not known to be one): reported, not chosen
                conclusion += (f" Note: {deterministic['label']} has a log-likelihood ({deterministic['lnL']:.4f}) at "
                               f"least that of these estimates, but it is not reported as the estimate, since "
                               f"{deterministic['reason']}. The data may be close to having no noise; compare the "
                               f"deterministic frontier (components='U') directly.")
            print(conclusion, flush=True)
            student_t = None
            if on_boundary:
                result = _boundary_result(boundary_spec, best_boundary, data, model, cost, cluster_codes,
                                          lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix, mu_matrix, points, width,
                                          uniforms)
                if boundary_spec['kind'] == 'normal limit':
                    # the parameters of the Student's t plus normal regression that are not the model's
                    limit = result.normal_limit
                    sequence_info['normal_limit'] = limit
                    text = (f"Student's t plus normal regression: standard deviation of the normal component tau = "
                            f"{limit['tau']:.4g} (standard error {limit['tau_se']:.4g}); intercept "
                            f"{limit['location']:.4g} (standard error {limit['location_se']:.4g}).")
                    conclusion += " " + text
                    print(text, flush=True)
            if on_boundary and boundary_spec['kind'] == 'deterministic':
                student_t = None    # (with no noise, the noise distribution does not matter)
            elif NOISE_DISTRIBUTIONS[model] == 'normal' and (on_boundary or np.all(np.isfinite(result.x))):
                try:
                    student_t = _student_t_comment(result.x, data, model, cost)
                    print(student_t, flush=True)
                except (ValueError, FloatingPointError, ZeroDivisionError):
                    student_t = None
            sequence_info.update(runs=[{k: (str(v) if k == 'error' else v) for k, v in r.items() if k != 'result'}
                                       for r in runs],
                                 best_start=best_boundary[0] if on_boundary else best['start'],
                                 on_boundary=bool(on_boundary), boundary_estimate=bool(on_boundary),
                                 best_boundary=best_boundary, conclusion=conclusion, student_t=student_t,
                                 newton_check=newton_check)
        if not fit_sequence and startingvalues is None:
            # (with estimated degrees of freedom, the starting values of the ln(alpha) equation come last)
            startingvalues, start_info = cols_startvals(data,model,None,lnsigmav_matrix=lnsigmav_matrix,
                                                        lnsigmau_matrix=lnsigmau_matrix,
                                                        lnmu_matrix=lnmu_matrix,mu_matrix=mu_matrix,
                                                        alpha=None if alpha_estimated else alpha, cost=cost,
                                                        lnalpha_matrix=lnalpha_matrix if alpha_estimated else None)
            if start_info is not None:
                print("Note: " + start_info['note'], flush=True)
            if groups is not None:
                k_alpha = alpha.k if alpha_estimated else 0
                head, tail = startingvalues[:len(startingvalues) - k_alpha], startingvalues[len(startingvalues) - k_alpha:]
                startingvalues = np.append(_neutral_startvals(head, data, lnsigmav_matrix, lnsigmau_matrix), tail)
            if groups is not None:
                # Start from the pooled (components 'VU') estimates of the same specification, using the
                # closed-form likelihood where there is one, and otherwise the chosen quadrature (adaptive
                # quadrature after simulation, whose draws are per firm)
                pooled_approximation = (None if NOISE_DISTRIBUTIONS.get(model) == 'normal' and numerical
                                        else 'quadrature' if approximation == 'simulation' else approximation)
                pooled_gradient = _analytic_gradient(model, None, pooled_approximation, mpmath, algorithm,
                                                     gradient_option)
                pooled = minimize(minuslnlikelihood,startingvalues,tol=tol*n,method=algorithm,
                                  args=(data,None,model,cost,lnsigmav_matrix,lnsigmau_matrix,lnmu_matrix,
                                        mu_matrix,alpha,mpmath,pooled_approximation,points,width,None),
                                  **({} if pooled_gradient is None else dict(jac=pooled_gradient)))
                if np.all(np.isfinite(pooled.x)) and np.isfinite(pooled.fun):
                    startingvalues = pooled.x
        if not fit_sequence:
            _PBDV_INTEGRAL_COUNT[0] = 0     # (uses of the integral representation in the fit: see below)
            gradient = _analytic_gradient(model, groups, approximation, mpmath, algorithm, gradient_option)
            _FFT_STEPPED_BACK[:] = [0, None]
            result = minimize(minuslnlikelihood,startingvalues,tol=tol*n,
                              method=algorithm,args=(data,groups,model,cost,lnsigmav_matrix,
                                                     lnsigmau_matrix,lnmu_matrix,mu_matrix,alpha,
                                                     mpmath,approximation,points,width,uniforms),
                              options={'disp': 2}, **({} if gradient is None else dict(jac=gradient)))
            if _FFT_STEPPED_BACK[0]:
                if not np.isfinite(result.fun):
                    raise _FFT_STEPPED_BACK[1]      # (the FFT grid could not be built even at the starting values)
                print(f"Note: the line search stepped back from {_FFT_STEPPED_BACK[0]} trial point(s) at which the FFT "
                      f"grid could not resolve the noise"
                      + ("." if result.success else f"; the last: {_FFT_STEPPED_BACK[1]}"), flush=True)
        if on_boundary:
            pass        # (estimates on the boundary, sigma_u = 0 or alpha = 0: see _boundary_result)
        elif not (np.all(np.isfinite(result.x)) and np.isfinite(result.fun)):
            print("Warning: the optimiser ended with estimates or a log-likelihood that are not finite (NaN or "
                  "infinite), so the model has not been estimated. Try other starting values, e.g. the estimates "
                  "of a simpler model.", flush=True)
        elif approximation == 'fft':
            # observations so far out in the tails that the FFT approximation is unreliable there
            bound = loglik_contributions(result.x, data, None, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                         lnmu_matrix, mu_matrix, alpha, 'fft', None, points, width, error=True)
            unreliable = np.flatnonzero(bound > _FFT_LNF_TOLERANCE)
            if unreliable.size:
                print(f"Warning: at the estimates, {unreliable.size} observation(s) (rows {', '.join(map(str, unreliable[:10]))}"
                      f"{', ...' if unreliable.size > 10 else ''}) are so far out in the tails of the composed error that "
                      f"round-off in the FFT approximation could change their log-densities by more than "
                      f"{_FFT_LNF_TOLERANCE:g} (by up to {bound.max():.2g}). Check the estimates with "
                      f"approximation='quadrature' (or the closed form).", flush=True)

        vcov = vcov_type = None
        deterministic_boundary = on_boundary and boundary_spec['kind'] == 'deterministic'   # sigma_v = 0
        if deterministic_boundary:
            vcov = result.hess_inv      # the deterministic frontier's own (where it has them; see _boundary_result)
        elif on_boundary:
            # the restricted model's covariance matrix (clustered if cluster is given), from _boundary_result
            if cluster_codes is not None:
                vcov = result.hess_inv
                vcov_type = dict(type='cluster', variable=cluster_name, n_clusters=result.n_clusters)
            elif vcov_option == 'hessian':
                vcov = result.hess_inv
                vcov_type = dict(type='hessian')
        elif cluster_codes is not None:
            contributions = lambda p: loglik_contributions(p, data, groups, model, cost, lnsigmav_matrix,
                                                           lnsigmau_matrix, lnmu_matrix, mu_matrix, alpha,
                                                           approximation if numerical or approximation == 'fft' else None,
                                                           uniforms, points, width)
            # (analytic scores and Hessian where there are: see _analytic_derivatives)
            derivatives = _analytic_derivatives(model, groups, approximation, mpmath, gradient_option)
            analytic = {} if derivatives is None else dict(
                scores=derivatives[0](result.x, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                      mu_matrix),
                hessian=derivatives[1](result.x, data, model, cost, lnsigmav_matrix, lnsigmau_matrix, lnmu_matrix,
                                       mu_matrix))
            vcov, n_clusters = cluster_vcov(contributions, result.x, cluster_codes, **analytic)
            vcov_type = dict(type='cluster', variable=cluster_name, n_clusters=n_clusters)
        elif vcov_option == 'hessian':
            derivatives = _analytic_derivatives(model, groups, approximation, mpmath, gradient_option)
            vcov = hessian_vcov(lambda p: lnlikelihood(p, data, groups, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                                       lnmu_matrix, mu_matrix, alpha, mpmath, approximation,
                                                       points, width, uniforms), result.x,
                                None if derivatives is None else
                                derivatives[1](result.x, data, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                               lnmu_matrix, mu_matrix))
            vcov_type = dict(type='hessian')

        # the normal limit of the inefficiency distribution (see _normal_limit_check): E[U] infinite, so no predictions
        normal_limit = on_boundary and boundary_spec['kind'] == 'normal limit'
        no_inefficiency = on_boundary and not normal_limit and np.isinf(result.x[k1 + 1])    # sigma_u = 0
        def _efficiency(params, data, model, predictor, **matrices):
            # per-observation efficiency predictions: cross-sectional, or using all of a firm's residuals;
            # by quadrature for models without closed-form predictors (Student's t noise)
            if normal_limit:
                return np.full(data.shape[0], np.nan)
            if no_inefficiency:
                return np.ones(data.shape[0])
            if deterministic_boundary:
                # sigma_v = 0: inefficiency is known once the frontier is
                u = (-1 if cost else 1) * (data[:, 1:] @ params[:k1] - data[:, 0])
                return np.exp(-np.maximum(u, 0.0))
            if on_boundary:
                # alpha = 0: the predictions of the normal-noise model
                params, model = params[:-1], inefficiency_model(model)
                matrices = {k: v for k, v in matrices.items() if k != 'alpha'}
                return efficiency(params, data, model, predictor=predictor, **matrices)
            if NOISE_DISTRIBUTIONS.get(model) != 'normal':
                return _numerical_efficiency_from_params(params, data, groups, model, predictor, **matrices)
            if groups is not None:
                return firm_efficiency(params, data, groups, model, predictor, **matrices)
            return efficiency(params, data, model, predictor=predictor, **matrices)
        theta_ineff = result.x[:-alpha.k] if alpha_estimated else result.x
        supra_p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0])
        if no_inefficiency:
            mean_eff, supra_pc_mean_eff = 1.0, np.column_stack((supra_p, np.ones(supra_p.size)))
        elif normal_limit:
            mean_eff, supra_pc_mean_eff = np.nan, np.column_stack((supra_p, np.full(supra_p.size, np.nan)))
        else:
            mean_eff = meanefficiency(theta_ineff,model,None,None,None,0,1,False)
            supra_pc_mean_eff = np.column_stack((supra_p,
                                                 meanefficiency(params=theta_ineff, model=model,
                                                                lnsigmau_matrix=lnsigmau_matrix,
                                                                lnmu_matrix=lnmu_matrix, mu_matrix=mu_matrix,
                                                                alpha=None, p1=0, p2=supra_p, mpmath=False)))
        frontier = Frontier(lnlikelihood = -result.fun,
                            frontier = frontier,
                            lnsigmav_matrix = lnsigmav_matrix,
                            lnsigmav = lnsigmav,
                            lnsigmau_matrix = lnsigmau_matrix,
                            lnsigmau = lnsigmau,
                            lnmu_matrix = lnmu_matrix,
                            lnmu = lnmu,
                            mu_matrix = mu_matrix,
                            mu = mu,
                            alpha = None if alpha_estimated else alpha,
                            k1 = k1,
                            k2 = k2,
                            k3 = k3,
                            k4 = k4,
                            theta = result.x,
                            # (mean efficiency reads the inefficiency parameters from the end of the
                            # parameter vector, so without the ln(alpha) parameters)
                            mean_eff = mean_eff,
                            supra_pc_mean_eff = supra_pc_mean_eff,
                            # (derivative-free algorithms give no jac, and only BFGS and L-BFGS-B give hess_inv,
                            # L-BFGS-B's as a linear operator)
                            score = -result.jac if 'jac' in result else np.full(result.x.size, np.nan),
                            hess_inv = (None if 'hess_inv' not in result else result.hess_inv.todense()
                                        if hasattr(result.hess_inv, 'todense') else result.hess_inv),
                            iterations = result.nit,
                            func_evals = result.nfev,
                            score_evals = result.get('njev', 0),
                            status = result.status,
                            success = result.success,
                            message = result.message,
                            yhat = yhat(result.x,data),
                            residual = residual(result.x,data),
                            eff_bc = _efficiency(result.x,data,model,predictor='bc',
                                                lnsigmav_matrix=lnsigmav_matrix,
                                                lnsigmau_matrix=lnsigmau_matrix,
                                                lnmu_matrix=lnmu_matrix,mu_matrix=mu_matrix,
                                                alpha=alpha,cost=cost),
                            eff_jlms = _efficiency(result.x,data,model,predictor='jlms',
                                                  lnsigmav_matrix=lnsigmav_matrix,
                                                  lnsigmau_matrix=lnsigmau_matrix,
                                                  lnmu_matrix=lnmu_matrix,mu_matrix=mu_matrix,
                                                  alpha=alpha,cost=cost),
                            eff_mode = _efficiency(result.x,data,model,predictor='mode',
                                                  lnsigmav_matrix=lnsigmav_matrix,
                                                  lnsigmau_matrix=lnsigmau_matrix,
                                                  lnmu_matrix=lnmu_matrix,mu_matrix=mu_matrix,
                                                  alpha=alpha,cost=cost),
                            model = model,
                            param_names = param_names(model, k1, frontier_names, lnsigmav_names,
                                                      lnsigmau_names, shape_names, components,
                                                      alpha_estimated, lnalpha_names),
                            cost = cost,
                            obs_index = obs_index,
                            panel_info = panel_info,
                            components = components,
                            vcov = vcov,
                            vcov_type = vcov_type,
                            approximation = approximation_info,
                            starting_values_info = start_info,
                            lnalpha_matrix = lnalpha_matrix if alpha_estimated else None,
                            lnalpha = lnalpha)
        # What influence functions need to recompute the per-unit log-likelihood contributions
        frontier._estimation = dict(data=data, groups=groups, alpha=alpha, approximation=approximation, mpmath=mpmath,
                                    uniforms=uniforms, cluster_codes=cluster_codes, cluster_name=cluster_name,
                                    cluster_labels=cluster_labels, points=points, width=width,
                                    gradient=gradient_option)
        # The boundary checks and fits of fit_sequence=True (see _fit_sequence), or None
        frontier.fit_sequence = sequence_info
        # Whether log D_v(z) had to be computed from its integral representation (see _log_pbdv_scaled_integral),
        # during the fits and at the estimates: reported, with the approach taken
        frontier.pbdv_integral = None
        during = _PBDV_INTEGRAL_COUNT[0]
        at_estimates = 0
        if (inefficiency_model(model) in ('ng', 'nnak') and NOISE_DISTRIBUTIONS[model] == 'normal'
                and approximation is None and not mpmath and np.all(np.isfinite(result.x))):
            _PBDV_INTEGRAL_COUNT[0] = 0
            try:
                loglik_contributions(result.x, data, groups, model, cost, lnsigmav_matrix, lnsigmau_matrix,
                                     lnmu_matrix, mu_matrix, alpha)
            except (ValueError, FloatingPointError):
                pass
            at_estimates = _PBDV_INTEGRAL_COUNT[0]
        if during or at_estimates:
            shape_text = (f" (shape mu = {float(frontier.mu):.4g})" if np.ndim(getattr(frontier, 'mu', None)) == 0
                          and getattr(frontier, 'mu', None) is not None else "")
            where = (f"{at_estimates} observation(s) at the estimates (and {during} evaluation(s) during the fits)"
                     if at_estimates else f"{during} evaluation(s) during the fits (none at the estimates)")
            note = ("Note: the closed-form density needs the parabolic cylinder function D_v(z), and for "
                    + where + ", scipy's function was not accurate enough: its order is large (|v| > "
                    f"{_PBDV_LARGE_ORDER:g}, i.e. a large shape{shape_text}), or it overflowed or underflowed (an "
                    f"observation far from the frontier relative to sigma_v) where its large-|z| expansion is not "
                    f"accurate. There, log D_v(z) was computed from its "
                    f"integral representation, D_(-nu)(z) = exp(-z^2/4)/Gamma(nu) int_0^inf t^(nu-1) exp(-t^2/2 - z t) dt "
                    f"(the convolution integral itself), by Gauss-Legendre quadrature on panels around the integrand's "
                    f"peak, which was accurate to about 1e-11 in checks against mpmath. Very large shapes imply very "
                    f"low efficiency and nearly normal inefficiency, and often arise when the residuals have little or "
                    f"wrong skewness.")
            frontier.pbdv_integral = dict(during_fits=int(during), at_estimates=int(at_estimates), note=note)
            print(note, flush=True)
        return(frontier)
    else:
        raise ValueError("Unknown model:", model)