import ast
import contextlib
import io
import os
import queue
import re
import sys
import threading
import tkinter as tk
from importlib.resources import files as _package_files
from tkinter import ttk, filedialog, messagebox
import pandas as pd
from formulaic import Formula
from scipy.stats import chi2
import fronpy.funcs
from fronpy.funcs import estimate, MODEL_NAMES, param_names, latex_escape, results_table
from fronpy.session import (SessionLog, Interpreter, format_call, is_inspection, load_settings, save_settings,
                            script_path)
import numpy as np
import textwrap
from fronpy import __version__

datasets = {}  # Dictionary to store loaded datasets
models = {}    # Dictionary to store estimated models
_model_listboxes = []  # Open "View Models" listboxes, refreshed after each estimation
# One estimation at a time: the optimiser's printed output is captured by redirecting
# sys.stdout, which is process-wide, so concurrent fits would mix their logs.
_estimation_lock = threading.Lock()
# NumPy floating-point error settings as configured by fronpy.funcs on import (in the
# main thread), reapplied in estimation worker threads by run_estimation().
_NUMPY_ERRSTATE = np.geterr()
# The session as Python code (Script tab), and the interpreter for scripts and the Console tab.
# Their namespace shares `datasets` and `models` with the GUI, so what a script creates
# appears in the GUI, and what the GUI creates can be used in the console.
session_log = SessionLog(__version__)
_namespace = {"__name__": "__fronpy_session__", "np": np, "pd": pd, "os": os, "fronpy": fronpy,
              "datasets": datasets, "models": models}
interpreter = Interpreter(_namespace)
_console_writer = None     # set by the Console tab: writes text to its output
_main_notebook = None      # the main window's tabs, set by build_main_window


# --- Non-GUI helpers (kept free of Tk so they can be tested without a display) ---

def unique_name(name, existing):
    """Return `name`, or `name (2)`, `name (3)`, ... if it is already a key in `existing`."""
    if name not in existing:
        return name
    i = 2
    while f"{name} ({i})" in existing:
        i += 1
    return f"{name} ({i})"


def parse_starting_values(text):
    """
    Parse a comma-separated list of starting values.

    Returns None for blank input. Raises ValueError if any entry is not a number,
    rather than silently dropping or misreading it as np.fromstring does.
    """
    text = text.strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if any(p == "" for p in parts):
        raise ValueError("empty entry in the list (check for doubled or trailing commas)")
    return np.array([float(p) for p in parts])


# order in the model dropdown: normal noise, then Student's t, logistic and Cauchy noise, then the
# deterministic frontiers (no noise: components 'U')
MODEL_ORDER = ['ng', 'nnak', 'ntn', 'nhn', 'nexp', 'nr', 'tg', 'tnak', 'ttn', 'thn', 'texp', 'tr',
               'lg', 'lnak', 'ltn', 'lhn', 'lexp', 'lr', 'cg', 'cnak', 'ctn', 'chn', 'cexp', 'cr',
               'g', 'nak', 'tn', 'hn', 'exp', 'r']
inefficiency_model = fronpy.funcs.inefficiency_model
# How the likelihood is evaluated (see estimate's approximation option): label -> keyword arguments
CLOSED_FORM = "Closed form (exact)"
APPROXIMATION_CHOICES = {CLOSED_FORM: {},
                         "Quadrature: Gauss-Legendre (fast)": dict(approximation='quadrature',
                                                                   quadrature_method='gauss-legendre'),
                         "Quadrature: adaptive (slow)": dict(approximation='quadrature', quadrature_method='adaptive'),
                         "Simulation (maximum simulated likelihood)": dict(approximation='simulation'),
                         "FFT (inverse fast Fourier transform)": dict(approximation='fft')}
DEFAULT_NUMERICAL = "Quadrature: Gauss-Legendre (fast)"   # chosen when a model has no closed form
# Defaults of the FFT grid (see estimate's points and width options): at least 2^points points,
# covering at least width times the range of the residuals
DEFAULT_FFT_POINTS = "13"
DEFAULT_FFT_WIDTH = "2"
# Types of simulation draws (see estimate's draw_type option)
DRAW_TYPE_CHOICES = {"Halton (quasirandom)": "halton", "Pseudorandom": "pseudorandom"}
DEFAULT_DRAW_TYPE = "Halton (quasirandom)"
DEFAULT_T_DF = "5"                                        # default degrees of freedom of Student's t noise
NO_START_MODEL = "(none: use entered or default starting values)"
NO_TIME_VAR = "(none)"
# Standard-error choices in the estimation form, and what each means for estimate()
SE_CHOICES = {"Optimiser's inverse Hessian (default)": None, "Numerical Hessian": "hessian", "Clustered": "cluster"}
# Error-component choices in the estimation form (see estimate's components option)
COMPONENT_CHOICES = {"V + U (cross-section or pooled)": "VU", "V + W (time-invariant inefficiency)": "VW",
                     "U only (deterministic frontier, no noise)": "U"}


def estimation_options(components_choice, firm, period, se_choice, cluster_column):
    """
    Keyword arguments for estimate() from the estimation form's error-component and
    standard-error settings: components_choice (a key of COMPONENT_CHOICES), firm and period
    (column names; period may be NO_TIME_VAR), se_choice (a key of SE_CHOICES) and
    cluster_column. Raises ValueError if a needed column has not been chosen.
    """
    options = {}
    components = COMPONENT_CHOICES.get(components_choice, "VU")
    if components == "U":
        # the deterministic frontiers, whose standard errors (where they are reported) are their own
        options['components'] = "U"
        if SE_CHOICES.get(se_choice) is not None:
            raise ValueError("A deterministic frontier (U only) has its own standard errors, where they are reported "
                             "at all: choose the default standard errors setting.")
        return options
    if components != "VU":
        if not firm:
            raise ValueError("For a model with time-invariant components, choose the column identifying each firm.")
        options.update(components=components, id_var=firm)
        if period and period != NO_TIME_VAR:
            options['time_var'] = period
    kind = SE_CHOICES.get(se_choice)
    if kind == "hessian":
        options['vcov'] = 'hessian'
    elif kind == "cluster":
        if not cluster_column:
            raise ValueError("For clustered standard errors, choose the column to cluster by.")
        options['cluster'] = cluster_column
    return options


# Optimiser choices in the estimation form (estimate's algorithm, tol and gradient options): methods of
# scipy.optimize.minimize, and how the optimiser gets the gradient (the derivative-free methods use none)
ALGORITHM_CHOICES = {"BFGS (default)": "BFGS", "L-BFGS-B": "L-BFGS-B", "CG": "CG", "Nelder-Mead": "Nelder-Mead",
                     "Powell": "Powell"}
DERIVATIVE_FREE_ALGORITHMS = ("Nelder-Mead", "Powell")
DEFAULT_TOL = "1e-4"
GRADIENT_CHOICES = {"Analytic (default)": "analytic", "Numerical": "numerical"}   # (analytic where available)


def optimiser_options(algorithm_choice, tol_text, gradient_choice, components_choice, se_choice):
    """
    Keyword arguments for estimate() from the estimation form's optimiser settings: algorithm_choice
    (a key of ALGORITHM_CHOICES), tol_text (the convergence tolerance) and gradient_choice (a key of
    GRADIENT_CHOICES); settings left at estimate's defaults are left out. components_choice and
    se_choice (keys of COMPONENT_CHOICES and SE_CHOICES) are checked against them. Raises ValueError
    for an invalid tolerance or an impossible combination.
    """
    options = {}
    algorithm = ALGORITHM_CHOICES.get(algorithm_choice, "BFGS")
    if algorithm != "BFGS":
        options['algorithm'] = algorithm
    text = str(tol_text or "").strip() or DEFAULT_TOL
    try:
        tol = float(text)
    except ValueError:
        raise ValueError(f"The tolerance must be a positive number (e.g. {DEFAULT_TOL}); got {text!r}.")
    if not (tol > 0 and np.isfinite(tol)):
        raise ValueError(f"The tolerance must be a positive number (e.g. {DEFAULT_TOL}); got {text!r}.")
    if tol != float(DEFAULT_TOL):
        options['tol'] = tol
    gradient = GRADIENT_CHOICES.get(gradient_choice, "analytic")
    if gradient != "analytic" and algorithm not in DERIVATIVE_FREE_ALGORITHMS:
        options['gradient'] = gradient
    if options and COMPONENT_CHOICES.get(components_choice) == "U":
        raise ValueError("A deterministic frontier (U only) is estimated by linear or quadratic programming: leave the "
                         "optimiser settings at their defaults.")
    if algorithm != "BFGS" and SE_CHOICES.get(se_choice) is None and COMPONENT_CHOICES.get(components_choice) != "U":
        raise ValueError(f"The default standard errors use the BFGS algorithm's approximation to the inverse Hessian, "
                         f"which {algorithm} does not give: choose numerical Hessian or clustered standard errors.")
    return options


def has_closed_form(model):
    """True if the model's likelihood has a closed form (normal noise, or a deterministic frontier), so it needs no
    approximation."""
    return (fronpy.funcs.NOISE_DISTRIBUTIONS.get(model) == 'normal'
            or model in getattr(fronpy.funcs, 'DETERMINISTIC_MODELS', {}))


def likelihood_options(model, approximation_choice, draws_text="1000", seed_text="0", df_text=DEFAULT_T_DF,
                       antithetic=True, burn_text="10", draw_type_choice=None, base_text="2", identical_draws=False,
                       scramble=True, shift=False, estimate_df=False, lnalpha_text="",
                       fft_points_text=DEFAULT_FFT_POINTS, fft_width_text=DEFAULT_FFT_WIDTH):
    """
    Keyword arguments for estimate() from the estimation form's likelihood settings:
    approximation_choice (a key of APPROXIMATION_CHOICES); for simulation, the number of draws,
    the type of draws (draw_type_choice, a key of DRAW_TYPE_CHOICES; Halton by default) with the
    prime base (Halton) or the seed (pseudorandom), whether to use antithetic draws (then the
    number of draws must be even) and the number of initial draws to discard (burn); for the FFT
    approximation, the grid (at least 2^points points, covering at least width times the range of
    the residuals); and, for models with Student's t noise, its degrees of freedom nu (alpha =
    1/nu), or, with estimate_df, the equation for ln(alpha) (lnalpha_text: '' for a constant).
    Raises ValueError if the settings are incomplete or invalid.
    """
    if approximation_choice not in APPROXIMATION_CHOICES:
        raise ValueError(f"Unknown likelihood method: {approximation_choice}")
    options = dict(APPROXIMATION_CHOICES[approximation_choice])
    if not has_closed_form(model) and not options:
        raise ValueError(f"The {MODEL_NAMES.get(model, model)} model has no closed-form likelihood: choose "
                         f"quadrature, simulation or FFT for the likelihood.")
    if options.get('approximation') == 'simulation':
        try:
            draws = int(str(draws_text).strip())
        except ValueError:
            raise ValueError(f"The number of draws must be a whole number; got '{draws_text}'.")
        if draws < 1:
            raise ValueError("The number of draws must be at least 1.")
        draw_type = DRAW_TYPE_CHOICES.get(draw_type_choice or DEFAULT_DRAW_TYPE)
        if draw_type is None:
            raise ValueError(f"Unknown type of draws: {draw_type_choice}")
        if draw_type == 'halton':
            try:
                base = int(str(base_text).strip())
            except ValueError:
                raise ValueError(f"The base of the Halton sequence must be a prime number; got '{base_text}'.")
            if not fronpy.funcs.is_prime(base):
                raise ValueError(f"The base of the Halton sequence must be a prime number (e.g. 2, 3, 5, 7); got {base}.")
            options.update(draw_type='halton', halton_base=base, halton_scramble=bool(scramble),
                           halton_shift=bool(shift))
        else:
            options['draw_type'] = 'pseudorandom'
        if draw_type == 'pseudorandom' or scramble or shift:     # the seed: pseudorandom or randomised Halton
            try:
                seed = int(str(seed_text).strip())
            except ValueError:
                raise ValueError(f"The seed must be a whole number; got '{seed_text}'.")
            if seed < 0:
                raise ValueError("The seed must not be negative.")
            options['seed'] = seed
        if antithetic and draws % 2:
            raise ValueError(f"With antithetic draws, each draw is paired with its antithetic draw, so the number "
                             f"of draws must be even; got {draws}.")
        try:
            burn = int(str(burn_text).strip() or "0")
        except ValueError:
            raise ValueError(f"The number of draws to discard (burn) must be a whole number; got '{burn_text}'.")
        if burn < 0:
            raise ValueError("The number of draws to discard (burn) must not be negative.")
        options.update(draws=draws, antithetic=bool(antithetic), burn=burn)
        if identical_draws:
            options['identical_draws'] = True
    if options.get('approximation') == 'fft':
        try:
            points = int(str(fft_points_text).strip())
        except ValueError:
            raise ValueError(f"The FFT grid size (a power of 2) must be a whole number; got '{fft_points_text}'.")
        if not 1 <= points <= 20:
            raise ValueError(f"The FFT grid size must be between 1 and 20 (2^20 points at most); got {points}.")
        try:
            width = float(str(fft_width_text).strip())
        except ValueError:
            raise ValueError(f"The FFT grid width must be a number; got '{fft_width_text}'.")
        if not (width > 0 and np.isfinite(width)):
            raise ValueError("The FFT grid width must be positive.")
        options.update(points=points, width=width)
    if fronpy.funcs.NOISE_DISTRIBUTIONS.get(model) == 't' and estimate_df:
        if not options:
            raise ValueError("Estimating the degrees of freedom needs quadrature, simulation or FFT for the likelihood.")
        options['lnalpha'] = str(lnalpha_text or "").strip()
    elif fronpy.funcs.NOISE_DISTRIBUTIONS.get(model) == 't':
        try:
            nu = float(str(df_text).strip())
        except ValueError:
            raise ValueError(f"The degrees of freedom of the t noise must be a number; got '{df_text}'.")
        if not (nu > 0 and np.isfinite(nu)):
            raise ValueError("The degrees of freedom of the t noise must be positive.")
        options['alpha'] = 1 / nu
    return options


def describe_options(options):
    """One line for the estimation log describing the likelihood, panel and standard-error options."""
    parts = []
    if options.get('alpha'):
        parts.append(f"Student's t noise with {1 / options['alpha']:.4g} degrees of freedom (alpha = {options['alpha']:.4g})")
    elif 'lnalpha' in options:
        parts.append("Student's t noise with estimated degrees of freedom"
                     + (f" (ln alpha: {options['lnalpha']})" if options['lnalpha'] not in ('', '1') else ""))
    if options.get('approximation') == 'quadrature':
        parts.append(f"likelihood by {options.get('quadrature_method', 'adaptive')} quadrature".replace(
            "gauss-legendre", "Gauss-Legendre"))
    elif options.get('approximation') == 'simulation':
        halton = options.get('draw_type', 'halton') == 'halton'
        randomised = [w for w, on in (('scrambled', options.get('halton_scramble', True)),
                                      ('shifted', options.get('halton_shift', False))) if on]
        draws = (f"{options.get('draws', 1000)} Halton draws (base {options.get('halton_base', 2)}"
                 f"{', ' + ' and '.join(randomised) if randomised else ''})" if halton
                 else f"{options.get('draws', 1000)} pseudorandom draws")
        if options.get('identical_draws'):
            draws += ", the same for every observation (or firm)"
        if options.get('antithetic', True):
            draws += ", half of them antithetic"
        if options.get('burn'):
            draws += f", first {options['burn']} discarded"
        if not halton or randomised:
            draws += f", seed {options.get('seed', 0)}"
        parts.append(f"simulated likelihood ({draws})")
    elif options.get('approximation') == 'fft':
        parts.append(f"likelihood by FFT (grid of at least 2^{options.get('points', 13)} points, covering at least "
                     f"{options.get('width', 2):g} times the range of the residuals)")
    if options.get('components') == 'U':
        parts.append("deterministic frontier (error components U only, no noise)")
    elif options.get('components', 'VU') != 'VU':
        parts.append(f"Error components {'+'.join(options['components'])} (firms: '{options['id_var']}'"
                     + (f", periods: '{options['time_var']}')" if 'time_var' in options else ")"))
    if 'cluster' in options:
        parts.append(f"standard errors clustered by '{options['cluster']}'")
    elif options.get('vcov') == 'hessian':
        parts.append("standard errors from the numerical Hessian")
    if any(k in options for k in ('algorithm', 'tol', 'gradient')):
        parts.append(f"optimiser {options.get('algorithm', 'BFGS')}, tolerance {options.get('tol', float(DEFAULT_TOL)):g}"
                     + (", numerical gradient" if options.get('gradient') == 'numerical' else ""))
    return ("; ".join(parts)[0:1].upper() + "; ".join(parts)[1:] + ".\n") if parts else ""


def model_label(code):
    """Dropdown label for a model code, e.g. 'Normal-gamma (ng)'."""
    return f"{MODEL_NAMES.get(code, code)} ({code})"


def model_code(label):
    """Model code from a dropdown label ('Normal-gamma (ng)' -> 'ng'); a bare code is returned as is."""
    match = re.search(r"\(([^()]+)\)\s*$", label.strip())
    return match.group(1) if match else label.strip()


def target_param_names(data, frontier, model, lnsigmav="", lnsigmau="", lnmu=None, mu=None, components="VU",
                       lnalpha=None):
    """
    Names of the parameters `estimate` will use for these inputs, built the same way
    (see fronpy.funcs.param_names): frontier regressors, then the lnsigmav and lnsigmau
    equations, then the lnmu equation (ng, nnak) or the mu equation (ntn), then, with estimated
    degrees of freedom (lnalpha given), the ln(alpha) equation. An empty formula string gives
    an intercept-only equation (one parameter), as in `estimate`.
    """
    def cols(f):
        return None if f is None else list(Formula(f).get_model_matrix(data).columns)
    _, X = Formula(frontier).get_model_matrix(data)
    ineff = inefficiency_model(model)
    shape = cols(lnmu) if ineff in ('ng', 'nnak') else cols(mu) if ineff == 'ntn' else None
    alpha_cols = None if lnalpha is None or lnalpha.strip() in ('', '1') else cols(lnalpha)
    return param_names(model, X.shape[1], list(X.columns), cols(lnsigmav), cols(lnsigmau), shape, components,
                       lnalpha is not None, alpha_cols)


def expected_param_count(data, frontier, model, lnsigmav="", lnsigmau="", lnmu=None, mu=None, components="VU",
                         lnalpha=None):
    """Number of parameters `estimate` will use for these inputs (see target_param_names)."""
    return len(target_param_names(data, frontier, model, lnsigmav, lnsigmau, lnmu, mu, components, lnalpha))


# Starting value of the shape parameter at which a model reduces to a simpler one it
# nests: (target model, source model) -> (parameter, value).
NESTED_START = {('ng', 'nexp'): ('ln_mu', 0.0),             # gamma with mu = 1 is exponential
                ('nnak', 'nhn'): ('ln_mu', float(np.log(0.5))),  # Nakagami with mu = 0.5 is half normal
                ('nnak', 'nr'): ('ln_mu', 0.0),             # Nakagami with mu = 1 is Rayleigh
                ('ntn', 'nhn'): ('mu', 0.0)}                # truncated normal at 0 is half normal


_W_TO_U = {'ln_sigma_w': 'ln_sigma_u', 'ln_mu_w': 'ln_mu', 'mu_w': 'mu'}


def _canonical(name):
    """
    Name used to match parameters between models: a constant distributional parameter, e.g.
    'ln_sigma_u', is treated as 'ln_sigma_u:Intercept'; and the parameters of the inefficiency
    component W are matched with those of U (e.g. 'ln_sigma_w' with 'ln_sigma_u'), so that a
    model with components V+W can start from a pooled V+U model, and vice versa.
    """
    base, sep, covariate = name.partition(":")
    base = _W_TO_U.get(base, base)
    if not sep and base in ('ln_sigma_v', 'ln_sigma_u', 'ln_mu', 'mu', 'ln_alpha'):
        return base + ":Intercept"
    return base + sep + covariate


def starting_values_from(source, target_names, target_model):
    """
    Starting values for a model with parameters `target_names`, taken from the fitted
    model `source` by matching parameter names:
      * frontier coefficients and the sigma_v / sigma_u parameters are copied, so all
        frontier variables of the new model must appear in the source model;
      * coefficients on covariates the source model does not have start at 0;
      * the shape parameter (ln_mu or mu) is copied from a source with the same inefficiency
        distribution (e.g. N-G for T-G: normal or Student's t noise), or else set to the value
        at which the new model's inefficiency distribution reduces to the source model's
        (e.g. ln_mu = 0 when starting N-G from N-EXP, as in the Stead (2024) replication).
    Raises ValueError if the source model cannot provide starting values for the target.
    """
    target_ineff, source_ineff = inefficiency_model(target_model), inefficiency_model(source.model)
    same_type = source_ineff == target_ineff
    available = {_canonical(n): v for n, v in zip(source.param_names, source.theta)
                 if same_type or _canonical(n).split(":")[0] not in ('ln_mu', 'mu')}
    values, missing = [], []
    for name in target_names:
        key = _canonical(name)
        base = key.split(":")[0]
        if key in available:
            values.append(available[key])
        elif base in ('ln_sigma_v', 'ln_sigma_u') or (base in ('ln_mu', 'mu', 'ln_alpha') and not key.endswith(":Intercept")):
            values.append(0.0)        # coefficient on a covariate the source model does not have
        elif base == 'ln_alpha':
            # estimated degrees of freedom, from a model with alpha fixed: start there; from a model with
            # other noise, at 5 degrees of freedom
            fixed = getattr(source, 'alpha', None)
            values.append(float(np.log(fixed)) if fronpy.funcs.NOISE_DISTRIBUTIONS.get(source.model) == 't'
                          and fixed else float(np.log(0.2)))
        elif base in ('ln_mu', 'mu'):
            nested = NESTED_START.get((target_ineff, source_ineff))
            if nested is None or nested[0] != base:
                with_noise = lambda code: [m for m in fronpy.funcs.MODELS if inefficiency_model(m) == code]
                same = " or ".join(MODEL_NAMES[m] for m in with_noise(target_ineff))
                options = [MODEL_NAMES[m] for (t, s) in NESTED_START if t == target_ineff for m in with_noise(s)]
                raise ValueError(f"Starting values for a {MODEL_NAMES.get(target_model, target_model)} model can be "
                                 f"taken from a model with the same inefficiency distribution ({same})" +
                                 (f" or from a {' or '.join(options)} model" if options else "") +
                                 f", but not from a {MODEL_NAMES.get(source.model, source.model)} model.")
            values.append(nested[1])
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"The frontier of the source model does not include: {', '.join(missing)}. "
                         f"Starting values can only be taken from a model whose frontier has all of the "
                         f"new model's frontier variables.")
    return np.array(values, dtype=float)


# --- Example datasets bundled with FronPy ---

EXAMPLE_DATA_DIR = os.path.join(os.path.dirname(fronpy.funcs.__file__), "data")
REPLICATION_DATASETS = {'electricity.csv': 'Application 1', 'philippines_ricetl.csv': 'Application 2',
                        'electricitygb_recentred.csv': 'Application 3'}


def list_example_datasets():
    """File names of the datasets bundled with FronPy."""
    return sorted(f for f in os.listdir(EXAMPLE_DATA_DIR) if f.lower().endswith(".csv"))


def read_example_dataset(filename):
    """
    Read a bundled dataset as a DataFrame. Files without a header row (FronPy's array
    layout: column 1 the dependent variable, then the regressors) get columns x1, x2, ...
    Returns (DataFrame, has_header).
    """
    path = os.path.join(EXAMPLE_DATA_DIR, filename)
    with open(path, "r") as f:
        first_line = f.readline()
    try:
        [float(v) for v in first_line.strip().split(",")]
        has_header = False
    except ValueError:
        has_header = True
    if has_header:
        return pd.read_csv(path), True
    df = pd.read_csv(path, header=None)
    df.columns = [f"x{i+1}" for i in range(df.shape[1])]
    return df, False


def describe_example_dataset(filename):
    """Short description of a bundled dataset, with a suggested formula for headerless files."""
    df, has_header = read_example_dataset(filename)
    constant = [c for c in df.columns if (df[c] == 1).all()]
    lines = [f"{filename}: {len(df)} rows, {df.shape[1]} columns."]
    if has_header:
        shown = list(df.columns[:15])
        lines.append("Columns: " + ", ".join(shown) + (", ..." if df.shape[1] > 15 else ""))
    else:
        lines.append("No column names, so the columns are named x1, x2, ... In FronPy's array layout, "
                     "x1 is the dependent variable and the other columns are the regressors.")
    if constant:
        lines.append(f"Constant column(s): {', '.join(constant)}. Leave these out of the formula, since "
                     f"an intercept is included automatically.")
    if not has_header:
        regressors = [c for c in df.columns[1:] if c not in constant]
        lines.append(f"Suggested formula: {df.columns[0]} ~ {' + '.join(regressors)}")
    if filename in REPLICATION_DATASETS:
        lines.append(f"Used in {REPLICATION_DATASETS[filename]} of Stead (2024); see "
                     f"help(fronpy.replication.stead2024_jpa).")
    return "\n".join(lines)


def fit_converged(result):
    """True if the optimiser reports success and the log-likelihood is finite."""
    return bool(result.success) and bool(np.isfinite(result.lnlikelihood))


def model_warnings(result):
    """
    Warnings about a fitted model whose estimates may not be reliable, as a list of
    messages (empty if there is nothing to report):
      * the optimiser did not converge;
      * the default starting values could not come from corrected OLS (see
        fronpy.funcs.cols_startvals), which suggests the data fit the model poorly;
      * standard errors that could not be computed.
    """
    warnings = []
    if not fit_converged(result):
        warnings.append(f"The optimiser did not converge ({getattr(result, 'message', '')}), so the estimates "
                        f"should not be relied on. Try other starting values, e.g. the estimates of a simpler model.")
    note = getattr(result, 'starting_values_note', None)
    info = getattr(result, 'starting_values_info', None) or {}
    if note and info.get('reason') == 'noise moments':
        # corrected OLS needs moments the noise distribution does not have: not a sign of a poor fit
        warnings.append(note + " Check the estimates, e.g. against other starting values or models.")
    elif note:
        warnings.append(note.replace("sigma_v^2", "σ_V²") + " The data may fit this model's inefficiency "
                        "distribution poorly; check the estimates, e.g. against other starting values or models.")
    sequence = getattr(result, 'fit_sequence', None) or {}
    se = np.asarray(getattr(result, 'theta_se', []), dtype=float)
    if getattr(result, 'components', 'VU') == 'U':
        pass    # a deterministic frontier: standard errors are reported only where they apply (see its se_explanation)
    elif sequence.get('boundary_estimate'):
        # the maximum is a boundary point of the fit sequence (see fronpy.funcs._boundary_result)
        warnings.append(f"The estimates are {sequence['best_boundary'][0]}, on the boundary of the parameter space, "
                        f"whose log-likelihood is at least that of any interior fit. Parameters on the boundary (or "
                        f"not identified there) have no standard error, and influence functions are not available.")
        if sequence.get('interpretation'):
            # (a deterministic frontier reported for a model with noise: how to read it)
            warnings.append(sequence['interpretation'])
    elif se.size and not np.all(np.isfinite(se) & (se > 0)):
        warnings.append("Some standard errors could not be computed (the estimated covariance matrix is not "
                        "positive definite), which suggests that the likelihood is flat in some direction or that "
                        "the estimates are at a boundary.")
    return warnings


def model_list_label(name, result):
    """Label of a model in the Models list, flagging models that did not converge or have warnings."""
    try:
        if not fit_converged(result):
            return f"{name}  [not converged]"
        n = len(model_warnings(result))
    except Exception:
        return f"{name}  [not a fitted model]"
    return f"{name}  [{n} warning{'s' if n > 1 else ''}]" if n else name


# --- Recording the session as Python code (see fronpy.session) ---

def dataset_code(name):
    return f"datasets[{name!r}]"


def model_code_ref(name):
    return f"models[{name!r}]"


def load_csv_code(name, path, header):
    """Code that loads a CSV file as the GUI's File > Load Dataset does (path relative to the
    working directory if the file is inside it; see fronpy.session.script_path)."""
    path = script_path(path)
    if header:
        return f"{dataset_code(name)} = pd.read_csv({path!r})"
    return (f"{dataset_code(name)} = pd.read_csv({path!r}, header=None)\n"
            f"{dataset_code(name)}.columns = [f'x{{i+1}}' for i in range({dataset_code(name)}.shape[1])]")


def load_example_code(name, filename, has_header):
    """Code that loads one of FronPy's example datasets as the GUI does (see read_example_dataset)."""
    path = f"os.path.join(os.path.dirname(fronpy.__file__), 'data', {filename!r})"
    if has_header:
        return f"{dataset_code(name)} = pd.read_csv({path})"
    return (f"{dataset_code(name)} = pd.read_csv({path}, header=None)\n"
            f"{dataset_code(name)}.columns = [f'x{{i+1}}' for i in range({dataset_code(name)}.shape[1])]")


_COLUMN_FUNCTION_CODE = {"log": "np.log", "ln": "np.log", "exp": "np.exp", "sqrt": "np.sqrt", "abs": "np.abs",
                         "mean": "np.mean", "median": "np.median"}


def column_expression_code(expression, frame):
    """
    Python code computing an Add Column formula (see evaluate_column_expression) from the
    DataFrame referred to by the code `frame`, with the same result: each column becomes
    `frame['name'].to_numpy()` (so that, as in the GUI, mean and median include any missing
    values), and the functions become their NumPy equivalents, e.g. 'log(cost / mean(cost))'
    becomes "np.log(df['cost'].to_numpy() / np.mean(df['cost'].to_numpy()))" for frame 'df'.
    """
    backticked = {}

    def replace_backticks(match):
        key = f"_column_{len(backticked)}"
        backticked[key] = match.group(1)
        return key

    tree = ast.parse(re.sub(r"`([^`]+)`", replace_backticks, expression).strip(), mode="eval")
    frame_node = ast.parse(frame, mode="eval").body

    class Translate(ast.NodeTransformer):
        def visit_Call(self, node):
            node.args = [self.visit(a) for a in node.args]
            node.func = ast.parse(_COLUMN_FUNCTION_CODE[node.func.id], mode="eval").body
            return node

        def visit_Name(self, node):
            column = backticked.get(node.id, node.id)
            column_node = ast.Subscript(value=frame_node, slice=ast.Constant(column), ctx=ast.Load())
            return ast.Call(func=ast.Attribute(value=column_node, attr="to_numpy", ctx=ast.Load()), args=[], keywords=[])

    return ast.unparse(ast.fix_missing_locations(Translate().visit(tree)))


def add_column_code(dataset_name, column, expression):
    frame = dataset_code(dataset_name)
    return f"{frame}[{column!r}] = {column_expression_code(expression, frame)}"


def remove_column_code(dataset_name, column):
    return f"{dataset_code(dataset_name)}.drop(columns=[{column!r}], inplace=True)"


_ESTIMATE_FIRST = ('frontier', 'model', 'cost')


def estimate_code(model_name, dataset_name, kwargs):
    """
    Code that estimates a model as the GUI did, from the keyword arguments it passed to
    estimate(): the data become datasets[...], and options left at their defaults (None, an
    empty formula, cost=False) are left out.
    """
    # (an empty lnalpha is kept: it means estimated degrees of freedom, a constant alpha)
    options = {k: v for k, v in kwargs.items()
               if k != 'data' and v is not None and not (isinstance(v, str) and not v.strip() and k != 'lnalpha')
               and not (k == 'cost' and v is False)}
    ordered = {k: options[k] for k in _ESTIMATE_FIRST if k in options}
    ordered.update({k: v for k, v in options.items() if k not in ordered and k != 'startingvalues'})
    if 'startingvalues' in options:
        ordered['startingvalues'] = np.asarray(options['startingvalues'], dtype=float)
    return format_call(model_code_ref(model_name), "fronpy.estimate", [dataset_code(dataset_name)], ordered)


def export_table_code(path, model_names, fmt, full_document, options):
    """Code that writes a results table to `path` as export_results_table does."""
    references = "[" + ", ".join(model_code_ref(n) for n in model_names) + "]"
    kwargs = dict(fmt=fmt)
    if full_document:
        kwargs['full_document'] = True
    kwargs.update(options)
    return (format_call("table", "fronpy.results_table", [references], kwargs) + "\n"
            f"with open({script_path(path)!r}, 'w', encoding='utf-8') as f:\n    f.write(table)")


def export_csv_code(model_name, method, path):
    """Code that saves a model's coefficients ('coef_table') or predictions ('predictions') as CSV."""
    return f"{model_code_ref(model_name)}.{method}().to_csv({script_path(path)!r})"


def run_script_code(path):
    """Code that runs a script file, as File > Run Script does."""
    path = script_path(path)
    return f"exec(compile(open({path!r}, encoding='utf-8').read(), {path!r}, 'exec'))"


# --- The working directory ---
# Relative paths in the console and in scripts are relative to it, the Open and Save dialogs
# start in it, and paths inside it are recorded relative to it in the session script. It is
# remembered between sessions (see fronpy.session.load_settings).

_working_directory_listeners = []   # called with no arguments when the working directory may have changed


def _working_directory_changed():
    for listener in list(_working_directory_listeners):
        listener()


def set_working_directory(path, remember=True):
    """
    Make `path` the working directory (os.chdir), record the change in the session log and,
    if `remember`, save it as the directory to start in next time. Raises OSError if the
    directory cannot be used.
    """
    path = os.path.abspath(path)
    os.chdir(path)
    session_log.change_directory(path)
    if remember:
        settings = load_settings()
        settings["working_directory"] = path
        save_settings(settings)
    _working_directory_changed()
    if _console_writer is not None:
        _console_writer(f"# Working directory: {path}\n")
    return path


def restore_working_directory():
    """Start in the working directory remembered from the last session, if there is one and it
    still exists. Returns it, or None."""
    path = load_settings().get("working_directory")
    if isinstance(path, str) and os.path.isdir(path):
        try:
            os.chdir(path)
        except OSError:
            return None
        if not session_log.blocks:
            session_log.start_directory = os.getcwd()
        return path
    return None


def choose_working_directory(parent=None):
    """File > Set Working Directory: choose a folder and make it the working directory."""
    path = filedialog.askdirectory(parent=parent, initialdir=os.getcwd(), mustexist=True,
                                   title="Choose the working directory")
    if not path:
        return None
    try:
        return set_working_directory(path)
    except OSError as e:
        messagebox.showerror("Error", f"Could not use {path} as the working directory: {e}")
        return None


def _sync_namespace():
    """
    After running code: if it rebound `datasets` or `models` (e.g. a recorded session script
    starts with `datasets = {}`), copy what it put in them into the GUI's dictionaries, and
    point the names back at those, so that the GUI and the console keep sharing them.
    """
    for key, store in (("datasets", datasets), ("models", models)):
        value = _namespace.get(key)
        if value is not store:
            if isinstance(value, dict):
                store.update(value)
            _namespace[key] = store


def run_code(source, filename="<console>"):
    """
    Run console commands or a script (filename: its path) in the shared namespace (see
    fronpy.session.Interpreter). Returns (output, ok). Code is not run while a model is
    being estimated in the Estimate tab, since both capture printed output.
    """
    if not _estimation_lock.acquire(blocking=False):
        return ("A model is being estimated in the Estimate tab. Run this again when it has finished.\n", False)
    try:
        if filename != "<console>":
            _namespace["__file__"] = filename
        with np.errstate(**_NUMPY_ERRSTATE):
            output, ok = interpreter.run(source, filename)
    finally:
        _namespace.pop("__file__", None)
        _estimation_lock.release()
        _sync_namespace()
        _working_directory_changed()      # the code may have called os.chdir
    return output, ok


def run_estimation(kwargs):
    """
    Call estimate(**kwargs), capturing the optimiser's printed output.

    Returns (result, log, error): result is the Frontier object, or None if
    estimation raised an exception, in which case error is that exception. Safe to
    call from a worker thread, since it does not touch any Tk widgets.
    """
    buffer = io.StringIO()
    try:
        # NumPy's floating-point error settings are per thread, so the np.seterr call made
        # when fronpy.funcs is imported does not reach a worker thread. Apply the package's
        # settings here so that estimating in the GUI behaves as it does in a script.
        with contextlib.redirect_stdout(buffer), np.errstate(**_NUMPY_ERRSTATE):
            result = estimate(**kwargs)
        return result, buffer.getvalue(), None
    except Exception as e:
        return None, buffer.getvalue(), e


# Pairs (alternative, null) of FronPy models where the null is a special case of the
# alternative: gamma with mu = 1 is exponential; Nakagami with mu = 0.5 is half normal and
# with mu = 1 is Rayleigh; truncated normal with mu = 0 is half normal.
NESTED_MODEL_PAIRS = {('ng', 'nexp'): 'mu = 1', ('nnak', 'nhn'): 'mu = 0.5', ('nnak', 'nr'): 'mu = 1',
                      ('ntn', 'nhn'): 'mu = 0'}


def lr_test(model_a, model_b):
    """
    Likelihood ratio test between two fitted models. The model with more parameters is
    the alternative. Raises ValueError if the models have the same number of parameters,
    were fitted to different observations, or mix cost and production frontiers.

    Returns a dict with alternative, null, statistic, df, pvalue (chi-squared), the
    restriction tested if the model types are a known nested pair (else None), and
    whether both models converged.
    """
    ka, kb = len(model_a.theta), len(model_b.theta)
    if ka == kb:
        raise ValueError("The two models have the same number of parameters, so neither is a "
                         "restricted version of the other.")
    alt, null = (model_a, model_b) if ka > kb else (model_b, model_a)
    y_alt = np.asarray(alt.yhat) + np.asarray(alt.residual)
    y_null = np.asarray(null.yhat) + np.asarray(null.residual)
    if y_alt.shape != y_null.shape or not np.allclose(y_alt, y_null):
        raise ValueError("The two models were not estimated on the same observations of the same "
                         "dependent variable, so their log-likelihoods cannot be compared.")
    if getattr(alt, 'cost', None) is not None and getattr(null, 'cost', None) is not None and alt.cost != null.cost:
        raise ValueError("One model is a cost frontier and the other a production frontier.")
    if (getattr(null, 'components', 'VU') == 'U' and getattr(alt, 'components', 'VU') == 'VU'
            and fronpy.funcs.NOISE_DISTRIBUTIONS.get(alt.model) == 'normal'
            and inefficiency_model(alt.model) == inefficiency_model(null.model)):
        # the deterministic frontier is the limit sigma_v -> 0 of the model with normal noise: nested, but on
        # the boundary, where the support of the dependent variable depends on the parameters
        return dict(alternative=alt, null=null, statistic=2*(alt.lnlikelihood - null.lnlikelihood),
                    df=len(alt.theta) - len(null.theta), pvalue=float('nan'), boundary=False, nonstandard=True,
                    restriction="sigma_v = 0 (no noise)", converged=fit_converged(alt) and fit_converged(null))
    if (getattr(null, 'components', 'VU') == 'U' and getattr(alt, 'components', 'VU') == 'U'
            and (inefficiency_model(alt.model), inefficiency_model(null.model)) in NESTED_MODEL_PAIRS):
        # two nested deterministic frontiers: the range of the dependent variable depends on the parameters, so the
        # statistic does not have its usual distribution (and mu = 1 is on the boundary of the gamma's mu >= 1)
        return dict(alternative=alt, null=null, statistic=2*(alt.lnlikelihood - null.lnlikelihood),
                    df=len(alt.theta) - len(null.theta), pvalue=float('nan'), boundary=False, nonstandard=True,
                    deterministic_pair=True,
                    restriction=NESTED_MODEL_PAIRS[(inefficiency_model(alt.model), inefficiency_model(null.model))],
                    converged=fit_converged(alt) and fit_converged(null))
    if getattr(alt, 'components', 'VU') != getattr(null, 'components', 'VU'):
        raise ValueError(f"The models have different error components ({'+'.join(getattr(alt, 'components', 'VU'))} and "
                         f"{'+'.join(getattr(null, 'components', 'VU'))}); neither is a restricted version of the other.")
    statistic = 2*(alt.lnlikelihood - null.lnlikelihood)
    df = len(alt.theta) - len(null.theta)
    pvalue = float(chi2.sf(statistic, df)) if np.isfinite(statistic) else float('nan')
    # nested only with the same noise distribution (for Student's t noise, the same fixed alpha); the
    # nested pairs of inefficiency distributions are the same for normal and t noise. With estimated
    # degrees of freedom, the same model with alpha fixed is nested (alpha = alpha_0, an interior
    # point), and so is the model with normal noise (alpha = 0, on the boundary, so that the statistic
    # is a 50:50 mixture of chi2(0) and chi2(1) under the null, and the p-value is halved)
    noise = fronpy.funcs.NOISE_DISTRIBUTIONS
    estimated = lambda m: getattr(m, 'alpha_estimated', False)
    same_ineff = inefficiency_model(alt.model) == inefficiency_model(null.model)
    boundary = False
    if noise.get(alt.model) == 't' and estimated(alt) and not estimated(null) and same_ineff and df == 1:
        if noise.get(null.model) == 't':
            restriction = f"alpha = {null.alpha:.4g} (the degrees of freedom fixed at {1 / null.alpha:.4g})"
        elif noise.get(null.model) == 'normal':
            restriction = "alpha = 0 (normal noise)"
            boundary = True
            pvalue = 0.5 * pvalue if np.isfinite(pvalue) else pvalue
        else:
            restriction = None
    else:
        same_noise = (noise.get(alt.model) == noise.get(null.model) and estimated(alt) == estimated(null)
                      and (noise.get(alt.model) != 't' or estimated(alt)
                           or getattr(alt, 'alpha', None) == getattr(null, 'alpha', None)))
        if not same_noise:
            restriction = None
        elif alt.model == null.model:
            restriction = "the extra parameters = 0"
        else:
            restriction = NESTED_MODEL_PAIRS.get((inefficiency_model(alt.model), inefficiency_model(null.model)))
    return dict(alternative=alt, null=null, statistic=statistic, df=df, pvalue=pvalue, boundary=boundary,
                restriction=restriction, converged=fit_converged(alt) and fit_converged(null))


def format_lr_test(lr, alt_name, null_name):
    """Readable report of an lr_test() result."""
    alt, null = lr['alternative'], lr['null']
    lines = [f"Alternative: {alt_name} ({alt.model}, {len(alt.theta)} parameters, lnL = {alt.lnlikelihood:.4f})",
             f"Null: {null_name} ({null.model}, {len(null.theta)} parameters, lnL = {null.lnlikelihood:.4f})",
             "",
             f"LR = 2(lnL alternative - lnL null) = {lr['statistic']:.4f}",
             f"Degrees of freedom: {lr['df']}",
             ("p-value: not available (see below)" if lr.get('nonstandard') else
              f"p-value (50:50 mixture of chi-squared(0) and chi-squared(1), since alpha = 0 is on the boundary): "
              f"{lr['pvalue']:.4f}" if lr.get('boundary') else f"p-value (chi-squared): {lr['pvalue']:.4f}"),
             ""]
    if lr.get('deterministic_pair'):
        # two nested deterministic frontiers (see lr_test)
        lines.append(f"Restriction: {lr['restriction']}. Both models are deterministic frontiers, in which the range of "
                     f"the dependent variable depends on the parameters, so the statistic does not have its usual "
                     f"chi-squared distribution (Smith, 1985), and no p-value is given.")
        if not lr['converged']:
            lines.append("\nWARNING: at least one of the models did not converge, so this comparison is not reliable.")
        return "\n".join(lines)
    if lr.get('nonstandard'):
        # the deterministic frontier against the same model with normal noise (see lr_test)
        lines.append(f"The null, a deterministic frontier, is the limit of the alternative as sigma_v -> 0 (no noise). "
                     f"This is on the boundary of the parameter space, and the range of the dependent variable depends "
                     f"on the parameters there, so the statistic does not have its usual chi-squared distribution and "
                     f"no p-value is given. A negative statistic means the deterministic frontier has the higher "
                     f"log-likelihood.")
        if not lr['converged']:
            lines.append("\nWARNING: at least one of the models did not converge, so this comparison is not reliable.")
        return "\n".join(lines)
    def noise(m):
        if fronpy.funcs.NOISE_DISTRIBUTIONS.get(m.model) == 't' and getattr(m, 'alpha_estimated', False):
            return "Student's t with estimated degrees of freedom"
        if fronpy.funcs.NOISE_DISTRIBUTIONS.get(m.model) == 't' and getattr(m, 'alpha', None):
            return f"Student's t with {1 / m.alpha:.4g} degrees of freedom"
        return fronpy.funcs.NOISE_NAMES.get(fronpy.funcs.NOISE_DISTRIBUTIONS.get(m.model, 'normal'), 'normal')
    if lr['restriction'] is None and noise(alt) != noise(null):
        lines.append(f"WARNING: the models have different noise distributions ({noise(alt)} and {noise(null)}), so "
                     f"they are not nested and this test is not valid.")
    elif lr['restriction'] is None:
        lines.append(f"WARNING: {null.model} is not a special case of {alt.model}, so these models are not "
                     f"nested and this test is not valid.")
    elif lr['restriction'].startswith("alpha"):
        lines.append(f"Tests the restriction {lr['restriction']}, under which the alternative ({noise(alt)}) reduces "
                     f"to the null ({noise(null)}). Valid if the models are otherwise the same.")
    elif alt.model == null.model:
        lines.append("Valid only if the null model's covariates are a subset of the alternative's.")
    else:
        lines.append(f"Tests the restriction {lr['restriction']}, under which {alt.model} reduces to {null.model}.")
    if not lr.get('boundary'):
        lines.append("The chi-squared p-value is not valid for restrictions on the boundary of the "
                     "parameter space (e.g. testing for the absence of inefficiency).")
    if lr['statistic'] < 0:
        lines.append("\nThe alternative fits worse than the null, which suggests it has not reached its "
                     "maximum. Try starting it from the null model's estimates.")
    if not lr['converged']:
        lines.append("\nWARNING: at least one of the models did not converge, so this test is not reliable.")
    return "\n".join(lines)


def export_results_table(model_names, parent=None, fmt=None, **options):
    """
    Ask for a file name and save the results of the named models as a table (see
    fronpy.results_table; `options` are passed on to it). The format is `fmt` if given,
    otherwise LaTeX, or HTML if the file name ends in .html or .htm. Returns the path, or None.
    """
    stem = _safe_filename(model_names[0] if len(model_names) == 1 else "_".join(model_names))
    filetypes = [("LaTeX table", "*.tex"), ("HTML table (for Word etc.)", "*.html")]
    if fmt == "html":
        filetypes.reverse()
    extension = ".html" if fmt == "html" else ".tex"
    path = filedialog.asksaveasfilename(parent=parent, defaultextension=extension, filetypes=filetypes,
                                        initialfile=f"{stem}_results{extension}", initialdir=os.getcwd())
    if not path:
        return None
    if fmt is None:
        fmt = "html" if path.lower().endswith((".html", ".htm")) else "latex"
    try:
        options.setdefault("names", list(model_names))
        text = results_table([models[n] for n in model_names], fmt=fmt, full_document=(fmt == "html"), **options)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        session_log.record(export_table_code(path, model_names, fmt, fmt == "html", options))
    except Exception as e:
        messagebox.showerror("Error", f"Could not save the table: {e}")
        return None
    if fmt == "html":
        hint = ("Open it in a web browser (or in Word) and copy the table from there; it keeps its formatting "
                "when pasted into Word.")
    else:
        hint = "Include it with \\input{...}; the preamble needs \\usepackage{booktabs} and \\usepackage{amssymb}."
    messagebox.showinfo("Saved", f"Results table saved to {path}\n\n{hint}")
    return path


TABLE_MODEL_TYPE_ROWS = {"Full names (e.g. Normal-gamma)": "full", "Abbreviations (e.g. N-G)": "short", "None": None}


def open_table_builder(initial_names=None):
    """
    Window for building a table comparing models: choose and order the models (one column
    each), edit the column headings and options, see a preview, and copy or export the
    table as LaTeX or HTML.
    """
    chosen = [n for n in (initial_names or list(models)) if n in models]
    headings = {n: n for n in chosen}

    window = tk.Toplevel()
    window.title("Results Table")
    set_window_icon(window)
    window.geometry("1050x720")

    left = ttk.Frame(window)
    left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
    tk.Label(left, text="Models (one column each, in this order):").pack(anchor="w")
    model_list = tk.Listbox(left, width=38, height=12, exportselection=False)
    model_list.pack(fill=tk.X, pady=(2, 4))

    def selected_index():
        selection = model_list.curselection()
        return selection[0] if selection else None

    def refresh_list(select=None):
        model_list.delete(0, tk.END)
        for n in chosen:
            model_list.insert(tk.END, n if headings[n] == n else f"{n}  ->  {headings[n]}")
        if select is not None and chosen:
            model_list.selection_set(min(select, len(chosen) - 1))
        show_heading()

    def move(step):
        i = selected_index()
        if i is None or not 0 <= i + step < len(chosen):
            return
        chosen[i], chosen[i + step] = chosen[i + step], chosen[i]
        refresh_list(select=i + step)
        refresh_preview()

    def remove():
        i = selected_index()
        if i is None:
            return
        del headings[chosen.pop(i)]
        refresh_list(select=i)
        refresh_preview()

    def add():
        name = add_dropdown.get()
        if name in models and name not in chosen:
            chosen.append(name)
            headings[name] = name
            add_dropdown.set("")
            refresh_list(select=len(chosen) - 1)
            refresh_preview()

    order_buttons = ttk.Frame(left)
    order_buttons.pack(fill=tk.X)
    tk.Button(order_buttons, text="Move Up", command=lambda: move(-1)).pack(side=tk.LEFT)
    tk.Button(order_buttons, text="Move Down", command=lambda: move(1)).pack(side=tk.LEFT, padx=4)
    tk.Button(order_buttons, text="Remove", command=remove).pack(side=tk.LEFT)
    add_frame = ttk.Frame(left)
    add_frame.pack(fill=tk.X, pady=(6, 0))
    add_dropdown = ttk.Combobox(add_frame, state="readonly", width=26,
                                postcommand=lambda: add_dropdown.configure(values=[n for n in models if n not in chosen]))
    add_dropdown.pack(side=tk.LEFT)
    tk.Button(add_frame, text="Add Model", command=add).pack(side=tk.LEFT, padx=4)

    tk.Label(left, text="Column heading for the selected model:").pack(anchor="w", pady=(12, 0))
    # Text fields use variables traced on every change, so typing, pasting with the mouse
    # or menu, and setting the text programmatically all update the table.
    heading_var = tk.StringVar(master=window)
    heading_entry = tk.Entry(left, width=40, textvariable=heading_var)
    heading_entry.pack(fill=tk.X)
    showing_heading = [False]

    def show_heading(*args):
        i = selected_index()
        showing_heading[0] = True          # not an edit by the user
        heading_var.set(headings[chosen[i]] if i is not None else "")
        showing_heading[0] = False

    def set_heading(*args):
        i = selected_index()
        if showing_heading[0] or i is None or headings[chosen[i]] == heading_var.get():
            return
        headings[chosen[i]] = heading_var.get()
        model_list.delete(i)
        n = chosen[i]
        model_list.insert(i, n if headings[n] == n else f"{n}  ->  {headings[n]}")
        model_list.selection_set(i)
        refresh_preview()

    model_list.bind("<<ListboxSelect>>", show_heading)
    heading_var.trace_add("write", set_heading)

    options_frame = ttk.LabelFrame(left, text="Options")
    options_frame.pack(fill=tk.X, pady=(12, 0))
    model_type_choice = ttk.Combobox(options_frame, state="readonly", width=34, values=list(TABLE_MODEL_TYPE_ROWS))
    model_type_choice.set(list(TABLE_MODEL_TYPE_ROWS)[0])
    tk.Label(options_frame, text="Model type row:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
    model_type_choice.grid(row=1, column=0, columnspan=2, sticky="w", padx=5)
    digits_var = tk.StringVar(master=window, value="4")
    tk.Label(options_frame, text="Decimal places:").grid(row=2, column=0, sticky="w", padx=5, pady=2)
    tk.Spinbox(options_frame, from_=0, to=8, width=4, textvariable=digits_var,
               command=lambda: refresh_preview()).grid(row=2, column=1, sticky="w")
    natural_var = tk.BooleanVar(master=window, value=True)
    mean_var = tk.BooleanVar(master=window, value=True)
    fixed_var = tk.BooleanVar(master=window, value=True)
    for row, (text, var) in enumerate([("sigma_V, sigma_U and mu on their natural scale", natural_var),
                                       ("Mean efficiency, E[exp(-U)]", mean_var),
                                       ("Fixed values for restricted models (e.g. N-EXP beside N-G)", fixed_var)], start=3):
        ttk.Checkbutton(options_frame, text=text, variable=var,
                        command=lambda: refresh_preview()).grid(row=row, column=0, columnspan=2, sticky="w", padx=5)
    tk.Label(options_frame, text="Caption:").grid(row=6, column=0, sticky="w", padx=5, pady=(6, 0))
    caption_var, label_var = tk.StringVar(master=window), tk.StringVar(master=window)
    caption_entry = tk.Entry(options_frame, width=40, textvariable=caption_var)
    caption_entry.grid(row=7, column=0, columnspan=2, sticky="w", padx=5)
    tk.Label(options_frame, text="LaTeX label:").grid(row=8, column=0, sticky="w", padx=5, pady=(4, 0))
    label_entry = tk.Entry(options_frame, width=40, textvariable=label_var)
    label_entry.grid(row=9, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 6))
    model_type_choice.bind("<<ComboboxSelected>>", lambda e: refresh_preview())
    for var in (caption_var, label_var, digits_var):
        var.trace_add("write", lambda *a: refresh_preview())

    right = ttk.Frame(window)
    right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10), pady=10)
    tk.Label(right, text="Preview:").pack(anchor="w")
    preview_frame = ttk.Frame(right)
    preview_frame.pack(fill=tk.BOTH, expand=True)
    preview = tk.Text(preview_frame, wrap=tk.NONE, font=("Courier New", 9), state=tk.DISABLED)
    preview_y = ttk.Scrollbar(preview_frame, orient=tk.VERTICAL, command=preview.yview)
    preview_x = ttk.Scrollbar(preview_frame, orient=tk.HORIZONTAL, command=preview.xview)
    preview.configure(yscrollcommand=preview_y.set, xscrollcommand=preview_x.set)
    preview_y.pack(side=tk.RIGHT, fill=tk.Y)
    preview_x.pack(side=tk.BOTTOM, fill=tk.X)
    preview.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def table_options():
        try:
            digits = max(0, min(8, int(digits_var.get())))
        except ValueError:
            digits = 4
        return dict(names=[headings[n] for n in chosen], digits=digits,
                    model_types=TABLE_MODEL_TYPE_ROWS[model_type_choice.get()],
                    natural_scale=natural_var.get(), mean_efficiency=mean_var.get(), fixed_values=fixed_var.get(),
                    caption=caption_var.get().strip() or None, label=label_var.get().strip() or None)

    def refresh_preview():
        if not chosen:
            text = "Add at least one model."
        else:
            try:
                text = results_table([models[n] for n in chosen], fmt="text", **table_options())
            except Exception as e:
                text = f"Could not build the table: {e}"
        preview.configure(state=tk.NORMAL)
        preview.delete("1.0", tk.END)
        preview.insert(tk.END, text)
        preview.configure(state=tk.DISABLED)

    def copy_latex():
        if not chosen:
            messagebox.showerror("Error", "Add at least one model to the table.")
            return
        window.clipboard_clear()
        window.clipboard_append(results_table([models[n] for n in chosen], fmt="latex", **table_options()))
        window.update()
        messagebox.showinfo("Copied", "LaTeX code for the table copied to the clipboard.\n\n"
                                      "The preamble needs \\usepackage{booktabs} and \\usepackage{amssymb}.")

    def export(fmt):
        if not chosen:
            messagebox.showerror("Error", "Add at least one model to the table.")
            return
        export_results_table(list(chosen), parent=window, fmt=fmt, **table_options())

    buttons = ttk.Frame(right)
    buttons.pack(fill=tk.X, pady=(6, 0))
    tk.Button(buttons, text="Copy LaTeX", command=copy_latex).pack(side=tk.LEFT)
    tk.Button(buttons, text="Export LaTeX...", command=lambda: export("latex")).pack(side=tk.LEFT, padx=5)
    tk.Button(buttons, text="Export HTML (for Word)...", command=lambda: export("html")).pack(side=tk.LEFT)
    tk.Button(buttons, text="Close", command=window.destroy).pack(side=tk.RIGHT)

    refresh_list(select=0)
    refresh_preview()
    return window


def _safe_filename(name):
    """Model name made safe for use in a file name."""
    return re.sub(r'[^\w.-]+', '_', name).strip('_') or "model"


def _refresh_model_listboxes():
    """Update every open "View Models" list; models that did not converge are flagged."""
    for listbox in list(_model_listboxes):
        if not listbox.winfo_exists():
            _model_listboxes.remove(listbox)
            continue
        listbox.delete(0, tk.END)
        for name, result in models.items():
            listbox.insert(tk.END, model_list_label(name, result))

def resource_path(*parts):
    """
    Path to a file shipped inside the fronpy package, e.g. resource_path('misc', 'FronPy.png').
    Uses importlib.resources (standard library), replacing pkg_resources, which is
    deprecated and not available in newer Python environments without setuptools.
    """
    path = _package_files("fronpy")
    for part in parts:
        path = path / part
    return str(path)


MAX_VIEW_ROWS = 1000   # rows shown in the data viewer (the full dataset is still used everywhere else)

# Functions available in Add Column formulae
_COLUMN_FUNCTIONS = {"log": np.log, "ln": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
                     "mean": np.mean, "median": np.median}
_ALLOWED_EXPRESSION_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
                             ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                             ast.FloorDiv, ast.USub, ast.UAdd)


def evaluate_column_expression(expression, data):
    """
    Evaluate an arithmetic expression in the columns of the DataFrame `data`, e.g.
    'log(cost / mean(cost))'. Allowed: numbers, column names, + - * / ** % //, and the
    functions log (or ln), exp, sqrt, abs, mean and median. A column whose name is not a
    valid Python name, or clashes with one of those functions, can be written in
    backticks, e.g. `fuel price`.

    The expression is checked before it is evaluated, and anything else (attribute access,
    indexing, other functions, strings) is rejected with a ValueError. Unlike a plain
    eval(), this cannot run arbitrary code.
    """
    backticked = {}

    def replace_backticks(match):
        name = match.group(1)
        if name not in data.columns:
            raise ValueError(f"unknown column `{name}`")
        key = f"_column_{len(backticked)}"
        backticked[key] = name
        return key

    text = re.sub(r"`([^`]+)`", replace_backticks, expression)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"the formula is not a valid expression ({e.msg})")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_EXPRESSION_NODES):
            raise ValueError(f"{type(node).__name__} is not allowed in a column formula")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.keywords
                                           or node.func.id not in _COLUMN_FUNCTIONS):
            raise ValueError("only the functions " + ", ".join(_COLUMN_FUNCTIONS) + " can be used")
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            raise ValueError("only numbers can be used as constants")
        if isinstance(node, ast.Name) and node.id not in _COLUMN_FUNCTIONS and node.id not in backticked \
                and node.id not in data.columns:
            raise ValueError(f"unknown column '{node.id}' (use backticks for names with spaces)")
    namespace = {c: data[c].to_numpy() for c in data.columns if isinstance(c, str) and c.isidentifier()}
    namespace.update({key: data[name].to_numpy() for key, name in backticked.items()})
    namespace.update(_COLUMN_FUNCTIONS)
    return eval(compile(tree, "<column formula>", "eval"), {"__builtins__": {}}, namespace)


def set_window_icon(window):
    """Set the FronPy icon for a window: the .ico file on Windows, the .png elsewhere."""
    try:
        if sys.platform.startswith("win"):
            window.iconbitmap(resource_path('misc', 'FronPy.ico'))
        else:
            icon = tk.PhotoImage(master=window, file=resource_path('misc', 'FronPy.png'))
            window.iconphoto(False, icon)
            window._fronpy_icon = icon   # keep a reference so the image is not garbage-collected
    except tk.TclError:
        pass   # icon could not be set; the default icon is used


def load_dataset():
    """Load a dataset and store it in the datasets dictionary."""
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")], initialdir=os.getcwd())
    if file_path:
        def confirm_load(first_row_headers):
            try:
                base_name = os.path.basename(file_path)
                dataset_name = unique_name(base_name, datasets)
                if first_row_headers:
                    datasets[dataset_name] = pd.read_csv(file_path)
                else:
                    datasets[dataset_name] = pd.read_csv(file_path, header=None)
                    datasets[dataset_name].columns = [f"x{i+1}" for i in range(datasets[dataset_name].shape[1])]
                session_log.record(load_csv_code(dataset_name, file_path, first_row_headers))
                if dataset_name == base_name:
                    messagebox.showinfo("Success", f"Loaded {dataset_name}!")
                else:
                    messagebox.showinfo("Success", f"A dataset named {base_name} is already loaded, "
                                                   f"so this one was loaded as {dataset_name}.")
                options_window.destroy()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load dataset: {e}")
        
        # Pop-up window for column options
        options_window = tk.Toplevel()
        options_window.title("Load Dataset Options")
        set_window_icon(options_window)
        options_window.geometry("300x150")
        
        tk.Label(options_window, text="Does the first row contain column names?").pack(pady=10)
        tk.Button(options_window, text="Yes", command=lambda: confirm_load(True)).pack(pady=5)
        tk.Button(options_window, text="No", command=lambda: confirm_load(False)).pack(pady=5)


def open_example_datasets():
    """Window listing the datasets bundled with FronPy, with a description and a Load button."""
    window = tk.Toplevel()
    window.title("Example Datasets")
    set_window_icon(window)

    tk.Label(window, text="Datasets included with FronPy:").pack(pady=5, padx=10, anchor="w")
    files = list_example_datasets()
    file_list = tk.Listbox(window, width=40, height=len(files), exportselection=False)
    for f in files:
        file_list.insert(tk.END, f)
    file_list.pack(padx=10, pady=5, fill=tk.X)

    description = tk.Text(window, wrap=tk.WORD, width=70, height=9, state=tk.DISABLED)
    description.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)

    def selected_file():
        selection = file_list.curselection()
        return files[selection[0]] if selection else None

    def show_description(*args):
        filename = selected_file()
        if filename is None:
            return
        try:
            text = describe_example_dataset(filename)
        except Exception as e:
            text = f"Could not read {filename}: {e}"
        description.configure(state=tk.NORMAL)
        description.delete("1.0", tk.END)
        description.insert(tk.END, text)
        description.configure(state=tk.DISABLED)

    def load_selected():
        filename = selected_file()
        if filename is None:
            messagebox.showerror("Error", "No dataset selected.")
            return
        try:
            df, has_header = read_example_dataset(filename)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load {filename}: {e}")
            return
        dataset_name = unique_name(filename, datasets)
        datasets[dataset_name] = df
        session_log.record(load_example_code(dataset_name, filename, has_header))
        messagebox.showinfo("Success", f"Loaded {filename}" +
                            ("." if dataset_name == filename else f" as {dataset_name}, since {filename} is already loaded."))

    file_list.bind("<<ListboxSelect>>", show_description)
    tk.Button(window, text="Load Selected Dataset", command=load_selected).pack(pady=(0, 10))


def open_data_viewer(parent=None):
    """
    Scrollable, spreadsheet-like view of the loaded datasets, with add/remove column
    functionality. Opens as a pop-out window, or is built inside `parent` (a frame, e.g.
    a tab of the main window) if one is given.
    """

    def populate_table(dataset_name):
        dataset = datasets.get(dataset_name)
        if dataset is not None:
            # Clear the table
            for row in tree.get_children():
                tree.delete(row)

            # Insert column headers
            tree["columns"] = list(dataset.columns)
            tree["show"] = "headings"
            for col in dataset.columns:
                tree.heading(col, text=col)
                # Fixed widths (no stretching to fit the window), so that wide datasets scroll sideways
                tree.column(col, width=90, minwidth=50, anchor="w", stretch=False)

            # Insert rows (at most MAX_VIEW_ROWS, so large datasets do not freeze the viewer)
            shown = dataset.head(MAX_VIEW_ROWS)
            for row in shown.itertuples(index=False):
                tree.insert("", tk.END, values=list(row))
            rows_label.config(text=f"Showing all {len(dataset):,} rows" if len(shown) == len(dataset)
                              else f"Showing the first {len(shown):,} of {len(dataset):,} rows")
        else:
            messagebox.showerror("Error", f"Dataset {dataset_name} not found.")

    def add_column():
        dataset_name = dataset_dropdown.get()
        dataset = datasets.get(dataset_name)
        if not dataset_name or dataset is None:
            messagebox.showerror("Error", "No dataset selected!")
            return

        column_name = col_name_entry.get()
        formula = formula_entry.get()
        if not column_name or not formula:
            messagebox.showerror("Error", "Please provide a column name and formula.")
            return

        try:
            # Evaluate the formula (checked, restricted arithmetic; see evaluate_column_expression)
            datasets[dataset_name][column_name] = evaluate_column_expression(formula, dataset)
            session_log.record(add_column_code(dataset_name, column_name, formula), comment=f"{column_name} = {formula}")
            messagebox.showinfo("Success", f"Added column '{column_name}' to {dataset_name}.")
            populate_table(dataset_name)  # Refresh table
        except Exception as e:
            messagebox.showerror("Error", f"Failed to add column: {e}")

    def remove_column():
        dataset_name = dataset_dropdown.get()
        dataset = datasets.get(dataset_name)
        if not dataset_name or dataset is None:
            messagebox.showerror("Error", "No dataset selected!")
            return

        column_name = remove_col_entry.get()
        if not column_name or column_name not in dataset.columns:
            messagebox.showerror("Error", f"Column '{column_name}' not found in dataset.")
            return

        try:
            datasets[dataset_name].drop(columns=[column_name], inplace=True)
            session_log.record(remove_column_code(dataset_name, column_name))
            messagebox.showinfo("Success", f"Removed column '{column_name}' from {dataset_name}.")
            populate_table(dataset_name)  # Refresh table
        except Exception as e:
            messagebox.showerror("Error", f"Failed to remove column: {e}")

    # Viewer window, or the given frame
    if parent is None:
        viewer = tk.Toplevel()
        viewer.title("Data Viewer")
        set_window_icon(viewer)
        viewer.geometry("1000x700")
        if not datasets:
            messagebox.showerror("Error", "No datasets loaded!")
            viewer.destroy()
            return
    else:
        viewer = parent

    tk.Label(viewer, text="Select Dataset:").pack(pady=5)
    dataset_dropdown = ttk.Combobox(viewer, values=list(datasets.keys()), state="readonly",
                                    postcommand=lambda: dataset_dropdown.configure(values=list(datasets.keys())))
    dataset_dropdown.pack(pady=5)
    dataset_dropdown.bind("<<ComboboxSelected>>", lambda e: populate_table(dataset_dropdown.get()))
    rows_label = tk.Label(viewer, text="")
    rows_label.pack()

    # Scrollable table frame
    frame = ttk.Frame(viewer)
    frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    # Scrollbars
    scrollbar_y = ttk.Scrollbar(frame, orient=tk.VERTICAL)
    scrollbar_x = ttk.Scrollbar(frame, orient=tk.HORIZONTAL)

    # Treeview
    tree = ttk.Treeview(
        frame,
        yscrollcommand=scrollbar_y.set,
        xscrollcommand=scrollbar_x.set,
    )
    # Grid layout: the table takes any extra space, and the scrollbars (which show where you
    # are in the data, and can be dragged) keep theirs, to the right and below
    tree.grid(row=0, column=0, sticky="nsew")
    scrollbar_y.config(command=tree.yview)
    scrollbar_y.grid(row=0, column=1, sticky="ns")
    scrollbar_x.config(command=tree.xview)
    scrollbar_x.grid(row=1, column=0, sticky="ew")
    frame.grid_rowconfigure(0, weight=1)
    frame.grid_columnconfigure(0, weight=1)

    # Add a custom scroll speed (faster scrolling)
    def fast_scrollbar(event):
        """Scroll 5 units per wheel step; Shift+wheel scrolls horizontally."""
        scroll_units = 5  # Change this number for faster/slower scrolling
        if event.num == 4:            # Linux: wheel up arrives as Button-4, with delta 0
            steps = -1
        elif event.num == 5:          # Linux: wheel down arrives as Button-5
            steps = 1
        elif event.delta:             # Windows (multiples of 120) and macOS (small values)
            steps = int(-event.delta / 120) or (-1 if event.delta > 0 else 1)
        else:
            return "break"
        if event.state & 0x0001:      # Shift held: horizontal scroll
            tree.xview_scroll(steps * scroll_units, "units")
        else:
            tree.yview_scroll(steps * scroll_units, "units")
        return "break"                # stop Tk's default handler also scrolling (double scrolling)

    # Bind the fast scroll to the mouse wheel (Windows/macOS) and Button-4/5 (Linux)
    tree.bind("<MouseWheel>", fast_scrollbar)
    tree.bind("<Button-4>", fast_scrollbar)
    tree.bind("<Button-5>", fast_scrollbar)

    # Column manipulation - Add
    add_frame = ttk.Frame(viewer)
    add_frame.pack(fill=tk.X, pady=5, padx=10)

    tk.Label(add_frame, text="Add a new column:").grid(row=0, column=0, columnspan=2, sticky="w", pady=5)
    tk.Label(add_frame, text="Column Name:").grid(row=1, column=0, sticky="e", padx=5)
    col_name_entry = tk.Entry(add_frame, width=20)
    col_name_entry.grid(row=1, column=1, sticky="w")

    tk.Label(add_frame, text="Formula:", anchor="w").grid(row=1, column=2, sticky="e", padx=5)
    formula_entry = tk.Entry(add_frame, width=50)
    formula_entry.grid(row=1, column=3, sticky="w")

    tk.Button(add_frame, text="Add Column", command=add_column).grid(row=1, column=4, sticky="w", padx=5)
    tk.Label(add_frame, fg="grey",
             text="e.g. log(cost / mean(cost)). Functions: log, exp, sqrt, abs, mean, median. "
                  "Use `backticks` for column names with spaces.").grid(row=2, column=1, columnspan=4, sticky="w")

    # Column manipulation - Remove
    remove_frame = ttk.Frame(viewer)
    remove_frame.pack(fill=tk.X, pady=5, padx=10)

    tk.Label(remove_frame, text="Remove a column:").grid(row=0, column=0, columnspan=2, sticky="w", pady=5)
    tk.Label(remove_frame, text="Column Name:").grid(row=1, column=0, sticky="e", padx=5)
    remove_col_entry = tk.Entry(remove_frame, width=20)
    remove_col_entry.grid(row=1, column=1, sticky="w")

    tk.Button(remove_frame, text="Remove Column", command=remove_column).grid(row=1, column=2, sticky="w", padx=5)


# Rows of the estimation form beyond those of the default model (the lnmu or mu equation, and for Student's t noise
# the degrees of freedom and whether to estimate them), and the height of a row, with its padding, in pixels
ESTIMATION_EXTRA_ROWS = 3
ESTIMATION_ROW_PITCH = 35
# Height left on the screen for the window's title bar and the taskbar, in pixels
SCREEN_MARGIN = 80


def fitted_height(window, height):
    """`height`, or the height of the screen showing `window` less SCREEN_MARGIN if that is smaller."""
    return int(min(height, window.winfo_screenheight() - SCREEN_MARGIN))


def scrollable_frame(container):
    """
    A frame that fills `container` (packed into it) and scrolls vertically when the container is
    shorter than the frame's contents, with a scroll bar shown only then. While the contents fit, the
    frame takes the container's full height, so that rows given weight take up the extra space. The
    mouse wheel scrolls it, except over text boxes, lists and drop-down lists, which scroll themselves.
    """
    canvas = tk.Canvas(container, highlightthickness=0, borderwidth=0)
    scrollbar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    inner = ttk.Frame(canvas)
    item = canvas.create_window(0, 0, window=inner, anchor="nw")
    state = dict(scrolling=False, size=None)

    def layout(*args):
        if not canvas.winfo_exists():
            return
        width, height, needed = canvas.winfo_width(), canvas.winfo_height(), inner.winfo_reqheight()
        if (width, height, needed) != state['size']:
            state['size'] = (width, height, needed)
            canvas.itemconfigure(item, width=width, height=max(height, needed))
            canvas.configure(scrollregion=(0, 0, width, max(height, needed)))
            scrolling = needed > height > 1
            if scrolling != state['scrolling']:
                state['scrolling'] = scrolling
                if scrolling:
                    scrollbar.pack(side=tk.RIGHT, fill=tk.Y, before=canvas)
                else:
                    scrollbar.pack_forget()
                    canvas.yview_moveto(0)

    def poll():
        # (rows shown or hidden change the height the contents need without an event, so check periodically)
        if canvas.winfo_exists():
            layout()
            canvas.after(250, poll)

    def scroll(step):
        if state['scrolling']:
            canvas.yview_scroll(step, "units")

    canvas.bind("<Configure>", layout)
    poll()
    # the mouse wheel: one handler for each Tk application (bound once, on its root), which scrolls the registered
    # frame under the pointer; a frame is unregistered when its canvas is destroyed (e.g. its window closed). The
    # registry is kept on the root, since widget paths are unique only within one application.
    root = canvas._root()
    registry = _scrollable_registry(root)
    registry[str(canvas)] = scroll
    canvas.bind("<Destroy>", lambda event: registry.pop(str(canvas), None) if event.widget is canvas else None,
                add="+")
    if not getattr(root, '_fronpy_wheel_bound', False):
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind_all(sequence, _scroll_frame_under_pointer, add="+")
        root._fronpy_wheel_bound = True
    return inner


def _scrollable_registry(root):
    """The scrolling functions of the frames made by scrollable_frame() in the application of `root`, by the path
    of their canvas."""
    if not hasattr(root, '_fronpy_scrollable'):
        root._fronpy_scrollable = {}
    return root._fronpy_scrollable


def _scroll_frame_under_pointer(event):
    """Mouse-wheel handler: scroll the scrollable frame containing the widget under the pointer, if any (text
    boxes, lists and drop-down lists scroll themselves)."""
    widget = event.widget
    if not isinstance(widget, tk.Misc) or isinstance(widget, (tk.Text, tk.Listbox, ttk.Combobox, ttk.Treeview)):
        return
    registry = _scrollable_registry(widget._root())
    path = str(widget)
    owners = [c for c in registry if path == c or path.startswith(c + ".")]
    if not owners:
        return
    if getattr(event, 'num', None) in (4, 5):          # (X11)
        step = -1 if event.num == 4 else 1
    else:
        step = -1 if event.delta > 0 else 1
    registry[max(owners, key=len)](step)


def open_model_estimation(parent=None):
    """
    Model estimation form. Opens as a pop-out window, or is built inside `parent` (a
    frame, e.g. a tab of the main window) if one is given.
    """

    def update_visibility(*args):
        """Lay out the rows from row 5 down: the lnmu or mu equation (if the model has one), then the rest."""
        model_type = model_code(model_type_dropdown.get())
        for widget in (lnmu_label, lnmu_entry, mu_label, mu_entry, df_label, df_entry, estimate_df_label,
                       estimate_df_frame):
            widget.grid_forget()
        rows = []
        if inefficiency_model(model_type) in ('ng', 'nnak'):
            rows.append((lnmu_label, lnmu_entry))
        elif inefficiency_model(model_type) == 'ntn':
            rows.append((mu_label, mu_entry))
        if fronpy.funcs.NOISE_DISTRIBUTIONS.get(model_type) == 't':
            rows.append((df_label, df_entry))
            rows.append((estimate_df_label, estimate_df_frame))
        # the deterministic frontiers have components U only (no noise), and the other models need V
        try:
            deterministic = model_type in fronpy.funcs.DETERMINISTIC_MODELS
            choice = COMPONENT_CHOICES.get(components_dropdown.get())
            if deterministic and choice != "U":
                components_dropdown.set(next(k for k, v in COMPONENT_CHOICES.items() if v == "U"))
                update_components_state()
            elif not deterministic and choice == "U":
                components_dropdown.set(list(COMPONENT_CHOICES)[0])
                update_components_state()
            if deterministic and likelihood_dropdown.get() != CLOSED_FORM:
                likelihood_dropdown.set(CLOSED_FORM)
                update_likelihood_state()
        except NameError:       # (while the form is being built, before these widgets exist)
            pass
        # a model without a closed-form likelihood needs quadrature, simulation or FFT
        if model_type and not has_closed_form(model_type) and likelihood_dropdown.get() == CLOSED_FORM:
            likelihood_dropdown.set(DEFAULT_NUMERICAL)
            update_likelihood_state()
        rows += [(model_name_label, model_name_entry), (cost_label, cost_entry),
                 (starting_values_label, starting_values_entry), (start_from_label, start_from_dropdown),
                 (fit_sequence_label, fit_sequence_check), (panel_label, panel_frame), (likelihood_label, likelihood_frame), (se_label, se_frame),
                 (optimiser_label, optimiser_frame)]
        for row, (label, widget) in enumerate(rows, start=5):
            label.grid(row=row, column=0, padx=10, pady=5, sticky="w")
            widget.grid(row=row, column=1, padx=10, pady=5, sticky="w" if isinstance(widget, ttk.Frame) else "")
        estimate_model_button.grid(row=5 + len(rows), column=0, columnspan=2, pady=10)


    def estimate_model():
        dataset_name = dataset_dropdown.get()
        formula = equation_entry.get()
        lnsigmav = lnsigmav_entry.get()
        lnsigmau = lnsigmau_entry.get()
        model_type = model_code(model_type_dropdown.get())
        cost = cost_var.get()
        starting_values_input = starting_values_entry.get()

        if not dataset_name or dataset_name not in datasets:
            messagebox.showerror("Error", "Please select a valid dataset.")
            return

        if not formula:
            messagebox.showerror("Error", "Please enter a formula.")
            return

        if not model_type:
            messagebox.showerror("Error", "Please select a model type.")
            return

        # Convert starting values input to a NumPy array, if provided
        try:
            starting_values = parse_starting_values(starting_values_input)
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid starting values ({e}). Please enter a comma-separated list of numbers.")
            return

        # Handle lnmu and mu for models in which they do not appear
        lnmu_value = lnmu_entry.get() if inefficiency_model(model_type) in ['ng', 'nnak'] else None
        mu_value = mu_entry.get() if inefficiency_model(model_type) in ['ntn'] else None

        dataset = datasets[dataset_name]

        # Error components and standard-error options
        try:
            options = estimation_options(components_dropdown.get(), firm_dropdown.get(), period_dropdown.get(),
                                         se_dropdown.get(), cluster_dropdown.get())
            options.update(likelihood_options(model_type, likelihood_dropdown.get(), draws_entry.get(),
                                              seed_entry.get(), df_entry.get(), antithetic_var.get(),
                                              burn_entry.get(), draw_type_dropdown.get(), base_entry.get(),
                                              identical_var.get(), scramble_var.get(), shift_var.get(),
                                              estimate_df_var.get(), lnalpha_entry.get(), fft_points_entry.get(),
                                              fft_width_entry.get()))
            options.update(optimiser_options(algorithm_dropdown.get(), tol_entry.get(), gradient_dropdown.get(),
                                             components_dropdown.get(), se_dropdown.get()))
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        components = options.get('components', 'VU')
        lnalpha_value = options.get('lnalpha')       # estimated degrees of freedom (None if not)

        # Starting values taken from a previously estimated model, if one was chosen
        source_name = start_from_dropdown.get()
        start_note = ""
        if source_name and source_name != NO_START_MODEL:
            if starting_values is not None:
                messagebox.showerror("Error", "Either enter starting values or choose a model to start from, not both.")
                return
            if source_name not in models:
                messagebox.showerror("Error", f"Model {source_name} no longer exists.")
                return
            try:
                names = target_param_names(dataset, formula, model_type, lnsigmav, lnsigmau, lnmu_value, mu_value,
                                           components, lnalpha_value)
            except Exception as e:
                messagebox.showerror("Error", f"Could not interpret the model formulae: {e}")
                return
            try:
                starting_values = starting_values_from(models[source_name], names, model_type)
            except ValueError as e:
                messagebox.showerror("Cannot use these starting values", str(e))
                return
            start_note = f"Starting values taken from {source_name}.\n"

        if starting_values is not None:
            try:
                k = expected_param_count(dataset, formula, model_type, lnsigmav, lnsigmau, lnmu_value, mu_value,
                                         components, lnalpha_value)
            except Exception as e:
                messagebox.showerror("Error", f"Could not interpret the model formulae: {e}")
                return
            if len(starting_values) != k:
                messagebox.showerror("Error", f"This model has {k} parameters, but {len(starting_values)} "
                                              f"starting values were given.")
                return

        start_note += describe_options(options)
        # The fit sequence is estimate's default when no starting values are given and the model allows it;
        # unticking the box turns it off
        fit_sequence = fit_sequence_var.get()
        sequence_possible = (components == 'VU' and starting_values is None
                             and not any(f.strip() not in ('', '1') for f in (lnsigmav, lnsigmau, lnmu_value or '',
                                                                              mu_value or ''))
                             and (lnalpha_value or '').strip() in ('', '1'))
        if components == 'U':
            start_note += ("Deterministic frontier: estimated by linear or quadratic programming or their central "
                           "paths, with one-dimensional searches for any shape or location (no starting values or fit "
                           "sequence; standard errors only where the usual theory applies).\n")
        elif fit_sequence and sequence_possible:
            start_note += ("Fit sequence: checking the boundary points and fitting from several starting values "
                           "(this takes longer).\n")
        elif fit_sequence:
            start_note += ("Fit sequence: not used, since starting values were given or the model has time-invariant "
                           "components or equations for its distributional parameters.\n")

        if not _estimation_lock.acquire(blocking=False):
            messagebox.showerror("Busy", "Another model is still being estimated. Please wait for it to finish.")
            return

        # The inefficiency equations in the form are for U, or for W when the components include W
        if 'W' in components:
            inefficiency = dict(lnsigmaw=lnsigmau, lnmuw=lnmu_value, muw=mu_value)
        else:
            inefficiency = dict(lnsigmau=lnsigmau, lnmu=lnmu_value, mu=mu_value)
        kwargs = dict(frontier=formula, data=dataset, lnsigmav=lnsigmav, model=model_type, cost=cost,
                      startingvalues=starting_values, **inefficiency, **options)
        if not fit_sequence:
            kwargs['fit_sequence'] = False
        name_input = model_name_entry.get().strip()   # read widgets now, on the main thread

        # Run the estimation in a worker thread so the GUI stays responsive, and poll for the
        # result from the main window, so the model is still saved if this window is closed.
        estimate_model_button.config(state=tk.DISABLED)
        progress.start(10)
        append_log(f"Estimating {name_input or 'model'} ({model_type}) on {dataset_name}...\n{start_note}")
        outcome = queue.Queue()
        threading.Thread(target=lambda: outcome.put(run_estimation(kwargs)), daemon=True).start()
        main_window = estimation_window.nametowidget(".")   # the application's root window

        def poll():
            try:
                result, log, error = outcome.get_nowait()
            except queue.Empty:
                main_window.after(100, poll)
                return
            _estimation_lock.release()
            finish(result, log, error, name_input, dataset_name, model_type, kwargs, source_name)

        main_window.after(100, poll)

    def finish(result, log, error, name_input, dataset_name, model_type, kwargs, source_name):
        """Handle a completed estimation on the main thread."""
        window_open = bool(estimation_window.winfo_exists())
        if window_open:
            progress.stop()
            estimate_model_button.config(state=tk.NORMAL)
            append_log(log)

        if error is not None:
            if window_open:
                append_log(f"Estimation failed: {error}\n\n")
            messagebox.showerror("Error", f"Model estimation failed: {error}")
            return

        # Use the user-defined model name, or generate a default name; never overwrite an existing model
        requested_name = name_input or f"{dataset_name}_{model_type}_{len(models) + 1}"
        model_name = unique_name(requested_name, models)
        models[model_name] = result
        started = (f"Starting values taken from model {source_name!r}."
                   if source_name and source_name != NO_START_MODEL else None)
        session_log.record(estimate_code(model_name, dataset_name, kwargs), comment=started)
        _refresh_model_listboxes()
        warnings = model_warnings(result)
        other_warnings = [w for w in warnings if not w.startswith("The optimiser did not converge")]
        if window_open:
            append_log(f"Saved as {model_name}: lnL = {result.lnlikelihood:.6f}, "
                       f"{'converged' if fit_converged(result) else 'NOT CONVERGED'}.\n"
                       + "".join(f"WARNING: {w}\n" for w in other_warnings) + "\n")

        renamed = "" if model_name == requested_name else f" (saved as {model_name}, since {requested_name} already exists)"
        if fit_converged(result) and not other_warnings:
            messagebox.showinfo("Success", f"Model {model_name} estimated successfully{renamed}.")
        elif fit_converged(result):
            messagebox.showwarning("Check the estimates",
                                   f"Model {model_name} was estimated{renamed}, but:\n\n"
                                   + "\n\n".join(f"• {w}" for w in other_warnings))
        else:
            messagebox.showwarning("Not converged",
                                   f"Model {model_name} was saved{renamed}, but the optimiser did not converge, "
                                   f"so its estimates should not be relied on.\n\n"
                                   f"Optimiser message: {result.message}\n"
                                   f"Log-likelihood: {result.lnlikelihood}\n\n"
                                   f"Try different starting values, e.g. the estimates from a simpler model."
                                   + "".join(f"\n\n• {w}" for w in other_warnings))

    def append_log(text):
        """Append text to the (read-only) estimation log and scroll to the end."""
        if not text:
            return
        log_text.configure(state=tk.NORMAL)
        log_text.insert(tk.END, text)
        log_text.see(tk.END)
        log_text.configure(state=tk.DISABLED)

    # Main estimation window, or the given frame; the form is built in a frame that scrolls when the window is too
    # short for it (the window is sized to fit it below, where the screen allows)
    if parent is None:
        container = tk.Toplevel()
        container.title("Model Estimation")
        set_window_icon(container)
        container.geometry("620x900")
    else:
        container = parent
    estimation_window = scrollable_frame(container)

    # Add padding around the entire grid
    estimation_window.grid_columnconfigure(0, weight=1, minsize=200)
    estimation_window.grid_columnconfigure(1, weight=1, minsize=300)

    # Configure rows to remove excessive vertical spacing
    row_height = 30  # Set a consistent minimum row height

    for i in range(15):
        estimation_window.grid_rowconfigure(i, weight=0, minsize=row_height)

    # Select dataset
    tk.Label(estimation_window, text="Dataset:").grid(row=0, column=0, padx=10, pady=5, sticky="w")
    dataset_dropdown = ttk.Combobox(estimation_window, values=list(datasets.keys()), state="readonly",
                                    postcommand=lambda: dataset_dropdown.configure(values=list(datasets.keys())))
    dataset_dropdown.grid(row=0, column=1, padx=10, pady=5)

    # Model type dropdown
    tk.Label(estimation_window, text="Model Type:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
    model_type_dropdown = ttk.Combobox(estimation_window, values=[model_label(c) for c in MODEL_ORDER],
                                       state="readonly", width=30)
    model_type_dropdown.grid(row=1, column=1, padx=10, pady=5)
    model_type_dropdown.bind("<<ComboboxSelected>>", update_visibility)

    # Formula entry
    tk.Label(estimation_window, text="Frontier equation:").grid(row=2, column=0, padx=10, pady=5, sticky="w")
    equation_entry = tk.Entry(estimation_window, width=50)
    equation_entry.grid(row=2, column=1, padx=10, pady=5)

    # lnsigmav entry
    tk.Label(estimation_window, text="Equation for lnsigmav:").grid(row=3, column=0, padx=10, pady=5, sticky="w")
    lnsigmav_entry = tk.Entry(estimation_window, width=50)
    lnsigmav_entry.grid(row=3, column=1, padx=10, pady=5)

    # lnsigmau entry
    lnsigmau_label = tk.Label(estimation_window, text="Equation for lnsigmau:")
    lnsigmau_label.grid(row=4, column=0, padx=10, pady=5, sticky="w")
    lnsigmau_entry = tk.Entry(estimation_window, width=50)
    lnsigmau_entry.grid(row=4, column=1, padx=10, pady=5)

    # lnmu label and entry (initially packed inside the grid, but will be hidden when necessary)
    lnmu_label = tk.Label(estimation_window, text="Equation for lnmu:")
    lnmu_entry = tk.Entry(estimation_window, width=50)

    # lnmu label and entry (initially packed inside the grid, but will be hidden when necessary)
    mu_label = tk.Label(estimation_window, text="Equation for mu:")
    mu_entry = tk.Entry(estimation_window, width=50)

    # Degrees of freedom of Student's t noise, shown only for models with t noise
    df_label = tk.Label(estimation_window, text="t noise: degrees of freedom (1/alpha):")
    df_entry = tk.Entry(estimation_window, width=50)
    df_entry.insert(0, DEFAULT_T_DF)
    # ... or estimate them: ln(alpha) = a constant (equation left empty) or a function of covariates
    estimate_df_label = tk.Label(estimation_window, text="t noise: estimate degrees of freedom:")
    estimate_df_frame = ttk.Frame(estimation_window)
    estimate_df_var = tk.BooleanVar(value=False)
    tk.Label(estimate_df_frame, text="Equation for lnalpha:").grid(row=0, column=1, sticky="w", padx=(8, 4))
    lnalpha_entry = tk.Entry(estimate_df_frame, width=24, state=tk.DISABLED)
    lnalpha_entry.grid(row=0, column=2, sticky="w")

    def update_df_state():
        estimated = estimate_df_var.get()
        df_entry.configure(state=tk.DISABLED if estimated else tk.NORMAL)
        lnalpha_entry.configure(state=tk.NORMAL if estimated else tk.DISABLED)

    tk.Checkbutton(estimate_df_frame, text="Estimate", variable=estimate_df_var,
                   command=update_df_state).grid(row=0, column=0, sticky="w")

    # How the likelihood is evaluated: closed form, quadrature, simulation (with draws and seed) or FFT
    likelihood_label = tk.Label(estimation_window, text="Likelihood:")
    likelihood_frame = ttk.Frame(estimation_window)
    likelihood_dropdown = ttk.Combobox(likelihood_frame, state="readonly", width=40,
                                       values=list(APPROXIMATION_CHOICES))
    likelihood_dropdown.set(CLOSED_FORM)
    likelihood_dropdown.grid(row=0, column=0, columnspan=4, sticky="w")
    tk.Label(likelihood_frame, text="Draws:").grid(row=1, column=0, sticky="w", pady=(3, 0))
    draws_entry = tk.Entry(likelihood_frame, width=8)
    draws_entry.insert(0, "1000")
    draws_entry.grid(row=1, column=1, sticky="w", pady=(3, 0))
    tk.Label(likelihood_frame, text="  Seed:").grid(row=1, column=2, sticky="w", pady=(3, 0))
    seed_entry = tk.Entry(likelihood_frame, width=8)
    seed_entry.insert(0, "0")
    seed_entry.grid(row=1, column=3, sticky="w", pady=(3, 0))
    # Antithetic draws (each uniform draw z paired with 1 - z; the default) and the number of
    # initial draws to discard
    antithetic_var = tk.BooleanVar(value=True)
    antithetic_check = tk.Checkbutton(likelihood_frame, text="Antithetic draws (half the draws are 1 - z)",
                                      variable=antithetic_var)
    antithetic_check.grid(row=2, column=0, columnspan=4, sticky="w")
    tk.Label(likelihood_frame, text="Burn:").grid(row=3, column=0, sticky="w")
    burn_entry = tk.Entry(likelihood_frame, width=8)
    burn_entry.insert(0, "10")
    burn_entry.grid(row=3, column=1, sticky="w")
    tk.Label(likelihood_frame, text="  initial draws discarded", fg="grey").grid(row=3, column=2, columnspan=2, sticky="w")
    # Type of draws: Halton (the default, with its prime base) or pseudorandom (with the seed above)
    tk.Label(likelihood_frame, text="Type:").grid(row=4, column=0, sticky="w")
    draw_type_dropdown = ttk.Combobox(likelihood_frame, state="readonly", width=20, values=list(DRAW_TYPE_CHOICES))
    draw_type_dropdown.set(DEFAULT_DRAW_TYPE)
    draw_type_dropdown.grid(row=4, column=1, columnspan=2, sticky="w")
    tk.Label(likelihood_frame, text="  Base:").grid(row=4, column=3, sticky="w")
    base_entry = tk.Entry(likelihood_frame, width=5)
    base_entry.insert(0, "2")
    base_entry.grid(row=4, column=4, sticky="w")
    # The same draws for every observation (or firm): results then do not depend on the row order
    identical_var = tk.BooleanVar(value=False)
    identical_check = tk.Checkbutton(likelihood_frame, text="Same draws for every observation (or firm)",
                                     variable=identical_var)
    identical_check.grid(row=5, column=0, columnspan=5, sticky="w")
    # Randomisation of Halton draws (with the seed): scrambling by random digit permutation (the
    # default) and a random shift
    scramble_var, shift_var = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
    scramble_check = tk.Checkbutton(likelihood_frame, text="Scramble Halton draws", variable=scramble_var)
    scramble_check.grid(row=6, column=0, columnspan=3, sticky="w")
    shift_check = tk.Checkbutton(likelihood_frame, text="Random shift", variable=shift_var)
    shift_check.grid(row=6, column=3, columnspan=2, sticky="w")
    # The FFT grid: at least 2^points points, covering at least width times the range of the residuals
    tk.Label(likelihood_frame, text="FFT grid: 2^").grid(row=7, column=0, sticky="w")
    fft_points_entry = tk.Entry(likelihood_frame, width=8)
    fft_points_entry.insert(0, DEFAULT_FFT_POINTS)
    fft_points_entry.grid(row=7, column=1, sticky="w")
    tk.Label(likelihood_frame, text="  Width:").grid(row=7, column=2, sticky="w")
    fft_width_entry = tk.Entry(likelihood_frame, width=8)
    fft_width_entry.insert(0, DEFAULT_FFT_WIDTH)
    fft_width_entry.grid(row=7, column=3, sticky="w")

    def update_likelihood_state(*args):
        """Draws, their type, antithetic draws and burn apply to simulation only; the base and the
        randomisation to Halton draws; the seed to pseudorandom and randomised Halton draws; the grid
        settings to the FFT approximation."""
        approximation = APPROXIMATION_CHOICES.get(likelihood_dropdown.get(), {}).get('approximation')
        simulation = approximation == 'simulation'
        for entry in (fft_points_entry, fft_width_entry):
            entry.configure(state=tk.NORMAL if approximation == 'fft' else tk.DISABLED)
        halton = DRAW_TYPE_CHOICES.get(draw_type_dropdown.get()) == 'halton'
        for entry in (draws_entry, antithetic_check, burn_entry, identical_check):
            entry.configure(state=tk.NORMAL if simulation else tk.DISABLED)
        draw_type_dropdown.configure(state="readonly" if simulation else "disabled")
        for widget in (base_entry, scramble_check, shift_check):
            widget.configure(state=tk.NORMAL if simulation and halton else tk.DISABLED)
        uses_seed = not halton or scramble_var.get() or shift_var.get()
        seed_entry.configure(state=tk.NORMAL if simulation and uses_seed else tk.DISABLED)

    likelihood_dropdown.bind("<<ComboboxSelected>>", update_likelihood_state)
    draw_type_dropdown.bind("<<ComboboxSelected>>", update_likelihood_state)
    scramble_check.configure(command=update_likelihood_state)
    shift_check.configure(command=update_likelihood_state)
    update_likelihood_state()

    # Model name entry
    model_name_label = tk.Label(estimation_window, text="Model Name:")
    model_name_entry = tk.Entry(estimation_window, width=50)

    # Cost checkbox
    cost_label = tk.Label(estimation_window, text="Cost Function:")
    cost_var = tk.BooleanVar()
    cost_entry = tk.Checkbutton(estimation_window, text="Cost=True", variable=cost_var)

    # Starting values entry
    starting_values_label = tk.Label(estimation_window, text="Starting Values (comma-separated):")
    starting_values_entry = tk.Entry(estimation_window, width=50)

    # Or take starting values from a previously estimated model
    start_from_label = tk.Label(estimation_window, text="Or start from model:")
    start_from_dropdown = ttk.Combobox(
        estimation_window, state="readonly", width=30, values=[NO_START_MODEL] + list(models),
        postcommand=lambda: start_from_dropdown.configure(values=[NO_START_MODEL] + list(models)))
    start_from_dropdown.set(NO_START_MODEL)

    # Check the boundary points (OLS, normal noise, no inefficiency) and fit from several starting values
    # (estimate's fit_sequence option: the default when no starting values are given)
    fit_sequence_label = tk.Label(estimation_window, text="Fit sequence:")
    fit_sequence_var = tk.BooleanVar(value=True)
    fit_sequence_check = tk.Checkbutton(estimation_window, variable=fit_sequence_var,
                                        text="Check boundary points and try several starting values")

    def dataset_columns():
        name = dataset_dropdown.get()
        return [str(c) for c in datasets[name].columns] if name in datasets else []

    # Error components (see estimate's components option); with W, the columns identifying firms
    # and (optionally) periods, and the inefficiency equations are those of W
    panel_label = tk.Label(estimation_window, text="Error components:")
    panel_frame = ttk.Frame(estimation_window)
    components_dropdown = ttk.Combobox(panel_frame, state="readonly", width=36, values=list(COMPONENT_CHOICES))
    components_dropdown.set(list(COMPONENT_CHOICES)[0])
    components_dropdown.grid(row=0, column=0, columnspan=4, sticky="w")

    def update_components_state(*args):
        with_w = 'W' in COMPONENT_CHOICES[components_dropdown.get()]
        # (a firm and period only for time-invariant components; none for V + U or the deterministic frontier)
        state = "readonly" if 'W' in COMPONENT_CHOICES[components_dropdown.get()] else "disabled"
        firm_dropdown.configure(state=state)
        period_dropdown.configure(state=state)
        lnsigmau_label.configure(text="Equation for lnsigmaw:" if with_w else "Equation for lnsigmau:")
        lnmu_label.configure(text="Equation for lnmuw:" if with_w else "Equation for lnmu:")
        mu_label.configure(text="Equation for muw:" if with_w else "Equation for mu:")

    components_dropdown.bind("<<ComboboxSelected>>", update_components_state)
    tk.Label(panel_frame, text="Firm:").grid(row=1, column=0, sticky="w", pady=(3, 0))
    firm_dropdown = ttk.Combobox(panel_frame, state="disabled", width=14,
                                 postcommand=lambda: firm_dropdown.configure(values=dataset_columns()))
    firm_dropdown.grid(row=1, column=1, sticky="w", pady=(3, 0))
    tk.Label(panel_frame, text="  Period:").grid(row=1, column=2, sticky="w", pady=(3, 0))
    period_dropdown = ttk.Combobox(panel_frame, state="disabled", width=12,
                                   postcommand=lambda: period_dropdown.configure(values=[NO_TIME_VAR] + dataset_columns()))
    period_dropdown.grid(row=1, column=3, sticky="w", pady=(3, 0))
    period_dropdown.set(NO_TIME_VAR)

    # Standard errors: default, numerical Hessian, or clustered by a column
    se_label = tk.Label(estimation_window, text="Standard errors:")
    se_frame = ttk.Frame(estimation_window)
    se_dropdown = ttk.Combobox(se_frame, state="readonly", width=34, values=list(SE_CHOICES))
    se_dropdown.set(list(SE_CHOICES)[0])
    se_dropdown.pack(side=tk.LEFT)
    tk.Label(se_frame, text="  Cluster by:").pack(side=tk.LEFT)
    cluster_dropdown = ttk.Combobox(se_frame, state="disabled", width=12,
                                    postcommand=lambda: cluster_dropdown.configure(values=dataset_columns()))
    cluster_dropdown.pack(side=tk.LEFT)
    se_dropdown.bind("<<ComboboxSelected>>", lambda e: cluster_dropdown.configure(
        state="readonly" if SE_CHOICES[se_dropdown.get()] == "cluster" else "disabled"))

    # Optimiser: algorithm, convergence tolerance and gradient (estimate's algorithm, tol and gradient options)
    optimiser_label = tk.Label(estimation_window, text="Optimiser:")
    optimiser_frame = ttk.Frame(estimation_window)
    algorithm_dropdown = ttk.Combobox(optimiser_frame, state="readonly", width=14, values=list(ALGORITHM_CHOICES))
    algorithm_dropdown.set(list(ALGORITHM_CHOICES)[0])
    algorithm_dropdown.pack(side=tk.LEFT)
    tk.Label(optimiser_frame, text="  Tolerance:").pack(side=tk.LEFT)
    tol_entry = tk.Entry(optimiser_frame, width=8)
    tol_entry.insert(0, DEFAULT_TOL)
    tol_entry.pack(side=tk.LEFT)
    tk.Label(optimiser_frame, text="  Gradient:").pack(side=tk.LEFT)
    gradient_dropdown = ttk.Combobox(optimiser_frame, state="readonly", width=16, values=list(GRADIENT_CHOICES))
    gradient_dropdown.set(list(GRADIENT_CHOICES)[0])
    gradient_dropdown.pack(side=tk.LEFT)
    # (the derivative-free algorithms use no gradient)
    algorithm_dropdown.bind("<<ComboboxSelected>>", lambda e: gradient_dropdown.configure(
        state="disabled" if ALGORITHM_CHOICES[algorithm_dropdown.get()] in DERIVATIVE_FREE_ALGORITHMS else "readonly"))

    # Estimate button
    estimate_model_button = tk.Button(estimation_window, text="Estimate Model", command=estimate_model)

    # Progress bar (runs while a model is being estimated) and the estimation log
    progress = ttk.Progressbar(estimation_window, mode="indeterminate")
    # (below the form, whose rows run from 5 to at most 5 + 12 for the button)
    progress.grid(row=20, column=0, columnspan=2, padx=10, pady=5, sticky="ew")
    tk.Label(estimation_window, text="Estimation log:").grid(row=21, column=0, padx=10, sticky="w")
    log_frame = ttk.Frame(estimation_window)
    log_frame.grid(row=22, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="nsew")
    # (8 lines at least; the log takes up any extra height)
    log_text = tk.Text(log_frame, height=8, wrap=tk.NONE, font=("Courier New", 9), state=tk.DISABLED)
    log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=log_text.yview)
    log_text.configure(yscrollcommand=log_scroll.set)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
    log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    estimation_window.grid_rowconfigure(22, weight=1)   # the log takes up any extra height

    # Initially update the lnmu visibility based on default selection
    update_visibility()

    # The height of the form with the most rows (models with a shape parameter and Student's t noise have up to
    # ESTIMATION_EXTRA_ROWS rows more than the default model), for sizing the window
    estimation_window.update_idletasks()
    form_height = estimation_window.winfo_reqheight() + ESTIMATION_EXTRA_ROWS * ESTIMATION_ROW_PITCH
    if parent is None:
        container.geometry(f"{max(620, estimation_window.winfo_reqwidth())}x{fitted_height(container, form_height)}")
    return form_height


def open_view_models(parent=None):
    """
    List of estimated models, to view, compare and export them. Opens as a pop-out
    window, or is built inside `parent` (a frame, e.g. a tab of the main window).
    """
    if parent is None:
        view_window = tk.Toplevel()
        view_window.title("View Models")
        set_window_icon(view_window)
    else:
        view_window = parent

    # Create a listbox to display the model names
    tk.Label(view_window, text="Available Models (Ctrl-click to select two for an LR test, "
                               "or two or more to compare efficiency plots):").pack(pady=5, padx=10)
    models_listbox = tk.Listbox(view_window, width=50, height=10, selectmode=tk.EXTENDED, exportselection=False)
    models_listbox.pack(pady=5, padx=10)

    # Add models to the listbox, and keep it updated as further models are estimated
    _model_listboxes.append(models_listbox)
    _refresh_model_listboxes()

    def selected_names():
        # Listbox labels may carry a "[not converged]" flag, so look models up by position
        names = list(models)
        return [names[i] for i in models_listbox.curselection()]

    def view_selected_model():
        """Display the (first) selected model's results in a new window."""
        names = selected_names()
        if not names:
            messagebox.showerror("Error", "No model selected.")
            return
        open_model_results(names[0])

    def compare_selected_models():
        """Likelihood ratio test between the two selected models."""
        names = selected_names()
        if len(names) != 2:
            messagebox.showerror("Error", "Select exactly two models (Ctrl-click) for a likelihood ratio test.")
            return
        try:
            lr = lr_test(models[names[0]], models[names[1]])
        except ValueError as e:
            messagebox.showerror("Cannot compare these models", str(e))
            return
        alt_name, null_name = names if lr['alternative'] is models[names[0]] else names[::-1]
        messagebox.showinfo("Likelihood ratio test", format_lr_test(lr, alt_name, null_name))

    def compare_efficiency():
        """Efficiency plots of two or more selected models in one diagram."""
        names = selected_names()
        if len(names) < 2:
            messagebox.showerror("Error", "Select two or more models (Ctrl-click) to compare their efficiency plots.")
            return
        if not models_share_observations([models[n] for n in names]):
            if not messagebox.askyesno("Different data",
                                       "These models were not all estimated on the same observations of the "
                                       "same dependent variable, so their efficiencies may not be comparable.\n\n"
                                       "Compare them anyway?"):
                return
        choose_efficiency_plot(names)

    def build_table():
        """Table comparing the selected models (or all models, if none are selected)."""
        if not models:
            messagebox.showerror("Error", "No models have been estimated yet.")
            return
        open_table_builder(selected_names() or list(models))

    button_frame = ttk.Frame(view_window)
    button_frame.pack(pady=5)
    tk.Button(button_frame, text="View Selected Model", command=view_selected_model).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="LR Test (two models)", command=compare_selected_models).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Compare Efficiency Plots...", command=compare_efficiency).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Build Results Table...", command=build_table).pack(side=tk.LEFT, padx=5)

    def influence():
        """Influence plots for the selected models (curves for several; the other plots for one)."""
        names = selected_names()
        if not names:
            messagebox.showerror("Error", "Select one or more models (Ctrl-click) for influence plots.")
            return
        missing = [n for n in names if getattr(models[n], '_estimation', None) is None]
        if missing:
            messagebox.showerror("Error", f"Influence functions are not available for {', '.join(missing)}.")
            return
        open_influence_window(names)

    tk.Button(button_frame, text="Influence...", command=influence).pack(side=tk.LEFT, padx=5)


def open_model_results(model_name):
    """Window showing a model's summary, with copy, export and plot buttons."""
    result = models[model_name]
    viewer = tk.Toplevel()
    viewer.title(f"Model: {model_name}")
    set_window_icon(viewer)

    tk.Label(viewer, text=f"Model: {model_name}", font=("Arial", 14)).pack(pady=10)

    # Warnings about estimates that may not be reliable (see model_warnings)
    warnings = model_warnings(result)
    if warnings:
        warning_frame = tk.Frame(viewer, bg="#fff4e0", highlightbackground="#d08a00", highlightthickness=1)
        warning_frame.pack(padx=10, pady=(0, 5), fill=tk.X)
        tk.Label(warning_frame, text="Check these estimates:", bg="#fff4e0", fg="#7a4a00",
                 font=("Arial", 10, "bold")).pack(anchor="w", padx=8, pady=(5, 0))
        for w in warnings:
            tk.Label(warning_frame, text=f"• {w}", bg="#fff4e0", fg="#7a4a00", justify=tk.LEFT, anchor="w",
                     wraplength=760).pack(anchor="w", fill=tk.X, padx=8, pady=(2, 5))

    try:
        model_output = result.summary()
    except Exception as e:
        model_output = f"Could not produce a summary ({e}). Full output:\n\n{result}"

    # Read-only, scrollable text (still selectable for copying)
    text_frame = ttk.Frame(viewer)
    text_frame.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)
    text = tk.Text(text_frame, wrap=tk.NONE, width=96, height=30, font=("Courier New", 9))
    scroll_y = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text.yview)
    scroll_x = ttk.Scrollbar(text_frame, orient=tk.HORIZONTAL, command=text.xview)
    text.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
    scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
    scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    text.insert(tk.END, model_output)
    text.configure(state=tk.DISABLED)

    def copy_to_clipboard():
        """Copy the model summary to the clipboard."""
        viewer.clipboard_clear()
        viewer.clipboard_append(model_output)
        viewer.update()  # Ensure the clipboard is updated
        messagebox.showinfo("Copied", "Model summary copied to clipboard.")

    def export_csv(method, suffix, what):
        path = filedialog.asksaveasfilename(parent=viewer, defaultextension=".csv",
                                            filetypes=[("CSV Files", "*.csv")],
                                            initialfile=f"{_safe_filename(model_name)}_{suffix}.csv",
                                            initialdir=os.getcwd())
        if not path:
            return
        try:
            getattr(result, method)().to_csv(path)
            session_log.record(export_csv_code(model_name, method, path))
            messagebox.showinfo("Saved", f"{what} saved to {path}")
        except Exception as e:
            messagebox.showerror("Error", f"Could not save {what.lower()}: {e}")

    button_frame = ttk.Frame(viewer)
    button_frame.pack(pady=5)
    tk.Button(button_frame, text="Copy Summary", command=copy_to_clipboard).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Export Coefficients (CSV)",
              command=lambda: export_csv("coef_table", "coefficients", "Coefficients")).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Export Predictions (CSV)",
              command=lambda: export_csv("predictions", "predictions",
                                         "Residuals and efficiency predictions")).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Export Table (LaTeX/HTML)...",
              command=lambda: export_results_table([model_name], parent=viewer)).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Plot Efficiency...",
              command=lambda: choose_efficiency_plot(model_name)).pack(side=tk.LEFT, padx=5)


EFFICIENCY_PLOTS = {"histogram": "Histogram of efficiency",
                    "kde": "Kernel density of efficiency",
                    "scatter": "Scatter plot of efficiency against residuals"}
# Per-model styles in comparison plots: marker shapes and line styles as well as colours,
# so that the diagram still reads when printed in black and white.
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
_LINESTYLES = ["-", "--", "-.", ":"]


def models_share_observations(results):
    """True if all the fitted models were estimated on the same observations of the same dependent variable."""
    ys = [np.asarray(r.yhat) + np.asarray(r.residual) for r in results]
    return all(y.shape == ys[0].shape and np.allclose(y, ys[0]) for y in ys[1:])


def choose_efficiency_plot(model_names):
    """
    Ask which efficiency plot to draw, then draw it with plot_efficiency(): for one model
    (a name), or comparing several models in one diagram (a list of names).
    """
    names = [model_names] if isinstance(model_names, str) else list(model_names)
    single = len(names) == 1
    chooser = tk.Toplevel()
    chooser.title(f"Plot Efficiency: {names[0]}" if single else f"Compare Efficiency: {', '.join(names)}")
    set_window_icon(chooser)
    prompt = ("Which plot of the predicted efficiencies would you like?" if single else
              f"Which plot would you like, comparing the {len(names)} models in one diagram?")
    tk.Label(chooser, text=prompt).pack(padx=15, pady=(10, 5), anchor="w")
    choice = tk.StringVar(master=chooser, value="histogram" if single else "kde")
    for kind, label in EFFICIENCY_PLOTS.items():
        ttk.Radiobutton(chooser, text=label, variable=choice, value=kind).pack(padx=25, pady=2, anchor="w")

    def draw():
        kind = choice.get()
        chooser.destroy()
        plot_efficiency(names[0] if single else names, kind)

    button_frame = ttk.Frame(chooser)
    button_frame.pack(pady=10)
    tk.Button(button_frame, text="Plot", command=draw).pack(side=tk.LEFT, padx=5)
    tk.Button(button_frame, text="Cancel", command=chooser.destroy).pack(side=tk.LEFT, padx=5)


def efficiency_plot_data(model_names, kind="histogram"):
    """
    Everything needed to draw an efficiency plot, computed once so that the matplotlib
    figure and the LaTeX (pgfplots) export show exactly the same thing.

    model_names: one model name, or a list of names to compare in one diagram. kind is
    'histogram', 'kde' (kernel density) or 'scatter' (efficiency against residuals).
    When comparing models, kernel densities are evaluated on a common grid running from
    the lowest predicted efficiency of any of the models to 1 (as in the Stead (2024)
    replication), and histograms use common bins.

    Returns a dict with kind, single, title, xlabel/ylabel (plain text), xlabel_tex/
    ylabel_tex (LaTeX), frontier ('cost', 'production' or None) and series: one dict per
    model with name, legend, converged, mean, n and the data (x and y; for histograms,
    bins and counts). Raises ValueError if a model has nothing to plot.
    """
    from scipy.stats import gaussian_kde

    names = [model_names] if isinstance(model_names, str) else list(model_names)
    if kind not in EFFICIENCY_PLOTS:
        raise ValueError(f"Unknown plot type: {kind}")
    if not names:
        raise ValueError("No models given.")
    series = []
    for name in names:
        result = models[name]
        eff_all = np.asarray(result.eff_bc, dtype=float)
        resid_all = np.asarray(result.residual, dtype=float)
        keep = np.isfinite(eff_all) & np.isfinite(resid_all)
        eff, resid = eff_all[keep], resid_all[keep]
        if eff.size < 2:
            raise ValueError(f"Model {name} has no finite efficiency predictions to plot.")
        if kind == "kde" and np.ptp(eff) == 0:
            raise ValueError(f"All efficiency predictions of model {name} are equal, so there is no density to estimate.")
        converged = fit_converged(result)
        series.append(dict(name=name, converged=converged, mean=float(eff.mean()), n=int(eff.size),
                           legend=f"{name} (mean {eff.mean():.3f})" + ("" if converged else " [not converged]"),
                           eff=eff, resid=resid, cost=getattr(result, "cost", None),
                           components=getattr(result, "components", "VU")))
    single = len(series) == 1

    # Axis labels are formulae: the expected efficiency given that the error E equals the residual.
    # On screen they use matplotlib's mathtext (which has no \boldsymbol); the LaTeX export uses
    # \mathbb{E}, \varepsilon and bold vectors. For models with time-invariant inefficiency W, the
    # prediction for observation it conditions on all of firm i's errors, the vector E_i.
    component_sets = {s["components"] for s in series}
    if component_sets == {"VU"}:
        eff_label = eff_label_tex = r"$\mathbb{E}[\exp(-U_i) \mid E_i = \hat{\varepsilon}_i]$"
    elif component_sets == {"VW"}:
        eff_label = r"$\mathbb{E}[\exp(-W_{it}) \mid \mathbf{E}_i = \hat{\mathbf{\varepsilon}}_i]$"
        eff_label_tex = r"$\mathbb{E}[\exp(-W_{it}) \mid \boldsymbol{E}_i = \hat{\boldsymbol{\varepsilon}}_i]$"
    else:   # a comparison of models with different error components
        eff_label = eff_label_tex = "Predicted efficiency"
    data = dict(kind=kind, single=single, series=series)
    cost_values = {s["cost"] for s in series}
    data["frontier"] = ({True: "cost", False: "production"}.get(cost_values.pop()) if len(cost_values) == 1 else None)
    if kind == "histogram":
        bins = np.histogram_bin_edges(np.concatenate([s["eff"] for s in series]), bins="auto")
        for s in series:
            s["bins"], s["counts"] = bins, np.histogram(s["eff"], bins=bins)[0]
        data.update(xlabel=eff_label, xlabel_tex=eff_label_tex,
                    ylabel="Number of observations", ylabel_tex="Number of observations")
    elif kind == "kde":
        grid = np.linspace(min(s["eff"].min() for s in series), max(1.0, max(s["eff"].max() for s in series)), 1000)
        for s in series:
            s["x"], s["y"] = grid, gaussian_kde(s["eff"])(grid)
        data.update(xlabel=eff_label, xlabel_tex=eff_label_tex, ylabel="Density", ylabel_tex="Density")
    else:
        for s in series:
            s["x"], s["y"] = s["resid"], s["eff"]
        data.update(xlabel=r"$\hat{\varepsilon}_i = y_i - \mathbf{x}_i'\hat{\beta}$",
                    xlabel_tex=r"$\hat{\varepsilon}_i = y_i - \boldsymbol{x}_i'\hat{\boldsymbol{\beta}}$",
                    ylabel=eff_label, ylabel_tex=eff_label_tex)
    frontier_note = f" ({data['frontier']} frontier{'s' if not single else ''})" if data["frontier"] else ""
    if single:
        s = series[0]
        data["title"] = f"{s['name']}: mean efficiency {s['mean']:.3f}, n = {s['n']}{frontier_note}"
    else:
        sizes = {s["n"] for s in series}
        data["title"] = "Efficiency comparison" + (f", n = {sizes.pop()}" if len(sizes) == 1 else "") + frontier_note
    return data


_PGF_LINESTYLES = ["solid", "dashed", "dashdotted", "dotted"]
_PGF_MARKS = ["*", "square*", "triangle*", "diamond*", "pentagon*", "o", "square", "triangle", "diamond", "star"]


def efficiency_plot_pgfplots(data):
    """
    LaTeX code (a tikzpicture using pgfplots) for an efficiency plot from efficiency_plot_data().
    Paste it into a document, or \\input the saved file; the preamble needs \\usepackage{pgfplots}.
    """
    def coords(xs, ys):
        pairs = [f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys)]
        return "\n".join(" ".join(pairs[i:i + 6]) for i in range(0, len(pairs), 6))

    kind, single = data["kind"], data["single"]
    if kind == "scatter":
        legend_pos = {"cost": "south west", "production": "north west"}.get(data["frontier"], "north east")
    else:
        legend_pos = "north west"
    options = ["width=\\linewidth", "height=0.65\\linewidth",
               f"title={{{latex_escape(data['title'])}}}",
               f"xlabel={{{data['xlabel_tex']}}}", f"ylabel={{{data['ylabel_tex']}}}",
               "scaled ticks=false", "tick label style={/pgf/number format/fixed}"]
    if not single:
        options += [f"legend pos={legend_pos}", "legend cell align=left", "legend style={font=\\footnotesize}"]
    lines = [f"% {data['title']}, exported by FronPy {__version__}.",
             "% Requires \\usepackage{amsmath}, \\usepackage{amssymb}, \\usepackage{pgfplots} and",
             "% \\pgfplotsset{compat=1.16} (or later) in the preamble.",
             "\\begin{tikzpicture}", "\\begin{axis}[", "  " + ",\n  ".join(options) + ",", "]"]
    if single and not data["series"][0]["converged"]:
        lines.append("\\node[anchor=north west, text=red, font=\\footnotesize] at (rel axis cs:0.02,0.98) "
                     "{Model did not converge};")
    for i, s in enumerate(data["series"]):
        if kind == "histogram":
            # ybar interval: each point is the left edge of a bar; the last point closes the last bar
            xs, ys = list(s["bins"]), list(s["counts"]) + [s["counts"][-1]]
            style = ("ybar interval, fill=blue!25, draw=white" if single else
                     f"ybar interval, fill=none, thick, {_PGF_LINESTYLES[i % len(_PGF_LINESTYLES)]}")
            lines.append(f"\\addplot{'' if single else '+'}[{style}] coordinates {{")
        elif kind == "kde":
            xs, ys = s["x"], s["y"]
            lines.append(f"\\addplot+[no markers, thick, {_PGF_LINESTYLES[i % len(_PGF_LINESTYLES)]}] coordinates {{")
        else:
            xs, ys = s["x"], s["y"]
            lines.append(f"\\addplot+[only marks, mark={_PGF_MARKS[i % len(_PGF_MARKS)]}, mark size=1.2pt, "
                         f"opacity=0.7] coordinates {{")
        lines += [coords(xs, ys), "};"]
        if not single:
            lines.append(f"\\addlegendentry{{{latex_escape(s['legend'])}}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def plot_efficiency(model_names, kind="histogram"):
    """
    Plot efficiency predictions, E[exp(-U) | E = residual], for one model (a name)
    or for several models in one diagram (a list of names). kind is 'histogram', 'kde'
    (kernel density) or 'scatter' (efficiency against residuals); see efficiency_plot_data.
    Each model gets its own line style or marker shape as well as its own colour, and
    models that did not converge are flagged. The window can save the figure (toolbar)
    or export it as LaTeX (pgfplots). Returns the matplotlib Figure, or None if nothing
    could be plotted.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    if kind not in EFFICIENCY_PLOTS:          # a programming error, not something to show the user
        raise ValueError(f"Unknown plot type: {kind}")
    try:
        data = efficiency_plot_data(model_names, kind)
    except ValueError as e:                   # e.g. a model with no finite efficiency predictions
        messagebox.showerror("Cannot plot", str(e))
        return None
    series, single = data["series"], data["single"]
    names = [s["name"] for s in series]

    window = tk.Toplevel()
    window.title(f"Efficiency: {names[0]}" if single else f"Efficiency comparison: {', '.join(names)}")
    set_window_icon(window)
    fig = Figure(figsize=(7, 4.8), dpi=100)
    ax = fig.add_subplot()
    for i, s in enumerate(series):
        if kind == "histogram":
            if single:
                ax.hist(s["eff"], bins=s["bins"], edgecolor="white")
            else:
                ax.hist(s["eff"], bins=s["bins"], histtype="step", linewidth=1.5,
                        linestyle=_LINESTYLES[i % len(_LINESTYLES)], label=s["legend"])
        elif kind == "kde":
            ax.plot(s["x"], s["y"], linestyle=_LINESTYLES[i % len(_LINESTYLES)], label=s["legend"])
        else:
            ax.scatter(s["x"], s["y"], s=14, alpha=0.7, marker=_MARKERS[i % len(_MARKERS)], label=s["legend"])
    ax.set_xlabel(data["xlabel"])
    ax.set_ylabel(data["ylabel"])
    ax.set_title(data["title"])
    if single:
        if not series[0]["converged"]:
            ax.text(0.02, 0.95, "Model did not converge", transform=ax.transAxes, color="red", va="top")
    else:
        ax.legend()
    fig.tight_layout()

    def export_latex():
        stem = _safe_filename(names[0] if single else "_vs_".join(names))
        path = filedialog.asksaveasfilename(parent=window, defaultextension=".tex",
                                            filetypes=[("LaTeX (pgfplots)", "*.tex")],
                                            initialfile=f"{stem}_{kind}.tex", initialdir=os.getcwd())
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(efficiency_plot_pgfplots(data))
            messagebox.showinfo("Saved", f"LaTeX (pgfplots) code for the plot saved to {path}\n\n"
                                         f"Include it with \\input{{{os.path.basename(path)}}}; the preamble needs "
                                         f"\\usepackage{{amsmath}}, \\usepackage{{amssymb}} and "
                                         f"\\usepackage{{pgfplots}}. To include the figure as an image instead, "
                                         f"save it as PDF or EPS with the toolbar's save button.")
        except OSError as e:
            messagebox.showerror("Error", f"Could not save the LaTeX file: {e}")

    export_bar = ttk.Frame(window)
    export_bar.pack(side=tk.BOTTOM, fill=tk.X)
    tk.Button(export_bar, text="Export as LaTeX (pgfplots)...", command=export_latex).pack(side=tk.RIGHT, padx=5, pady=3)
    canvas = FigureCanvasTkAgg(fig, master=window)
    NavigationToolbar2Tk(canvas, window).update()   # toolbar includes a save-figure button (PNG, PDF, EPS, SVG)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    canvas.draw()
    return fig

# --- Influence functions (see Frontier.influence, influence_curve, efficiency_influence) ---

INFLUENCE_PLOTS = {"curve": "Influence curves (against the residual)",
                   "units": "Influence of each unit on a parameter",
                   "efficiency": "Influence of each unit on the efficiency predictions"}


def influence_levels(result):
    """The levels at which a model's influence can be computed: observations, and firms for panel
    models or pooled models estimated with clustered standard errors."""
    inputs = getattr(result, '_estimation', None) or {}
    firm = inputs.get('groups') is not None or inputs.get('cluster_codes') is not None
    return ['observation', 'firm'] if firm else ['observation']


def influence_parameters(result, scale='estimation'):
    """Names of the columns of a model's influence (parameters, on the given scale)."""
    names = list(result.param_names)
    if scale == 'natural':
        names = [fronpy.funcs.Frontier._NATURAL_SCALE.get(n, n) for n in names]
    return names


def influence_call_code(model_name, kind, level=None, normalise=False, scale='estimation', predictor='bc',
                        epsilon=None):
    """Python code for the influence computation behind a plot (as recorded in the session script)."""
    ref = model_code_ref(model_name)
    if kind == "curve":
        lo, hi, m = epsilon
        return f"{ref}.influence_curve(np.linspace({lo!r}, {hi!r}, {m}), normalise={normalise!r}, scale={scale!r})"
    if kind == "units":
        return f"{ref}.influence(level={level!r}, normalise={normalise!r}, scale={scale!r})"
    return f"{ref}.efficiency_influence({predictor!r}, level={level!r}, normalise={normalise!r})"


def influence_plot_data(model_names, kind, parameter=None, level=None, normalise=False, scale='estimation',
                        epsilon=None, predictor='bc'):
    """
    Everything needed to draw an influence plot (computed here, without Tk, so that it can run in a
    worker thread): kind 'curve' (one or more models; epsilon = (low, high, number of points)),
    'units' or 'efficiency' (one model). Returns a dict with series (name, x, y), labels, title, the
    full table (a DataFrame, for CSV export) and the code that computes it.
    """
    names = [model_names] if isinstance(model_names, str) else list(model_names)
    if kind not in INFLUENCE_PLOTS:
        raise ValueError(f"Unknown influence plot: {kind}")
    if kind != "curve" and len(names) != 1:
        raise ValueError("This plot is for one model; select a single model.")
    norm = "n V s" if normalise else "V s"
    data = dict(kind=kind, series=[], tables={}, code={})
    if kind == "curve":
        lo, hi, m = epsilon
        grid = np.linspace(lo, hi, m)
        for name in names:
            result = models[name]
            table = result.influence_curve(grid, normalise=normalise, scale=scale)
            if parameter not in table.columns:
                raise ValueError(f"Model {name} has no parameter {parameter!r}.")
            data["series"].append(dict(name=name, x=grid, y=table[parameter].to_numpy()))
            data["tables"][name] = table
            if table.attrs.get('note'):     # e.g. residuals where the FFT approximation is unreliable
                data.setdefault("notes", []).append(f"{name}: {table.attrs['note']}")
            data["code"][name] = influence_call_code(name, kind, normalise=normalise, scale=scale, epsilon=epsilon)
        data.update(xlabel="Residual of a hypothetical observation, ε", ylabel=f"Influence on {parameter} ({norm})",
                    xlabel_tex=r"Residual of a hypothetical observation, $\varepsilon$",
                    ylabel_tex=f"Influence on {latex_escape(parameter)} (${'nVs' if normalise else 'Vs'}$)",
                    title=f"Influence curves: {parameter}")
        return data
    name = names[0]
    result = models[name]
    if kind == "units":
        table = result.influence(level=level, normalise=normalise, scale=scale)
        if parameter not in table.columns:
            raise ValueError(f"Model {name} has no parameter {parameter!r}.")
        y = table[parameter].to_numpy()
        data.update(ylabel=f"Influence on {parameter} ({norm})",
                    ylabel_tex=f"Influence on {latex_escape(parameter)} (${'nVs' if normalise else 'Vs'}$)",
                    title=f"{name}: influence of each {level or 'unit'} on {parameter}")
    else:
        table = result.efficiency_influence(predictor, level=level, normalise=normalise)
        y = np.max(np.abs(table.to_numpy()), axis=0)       # each unit's largest influence on any prediction
        which = "E[exp(-U)|e]" if predictor == 'bc' else "exp(-E[U|e])"
        data.update(ylabel=f"Largest |influence| on {which}", ylabel_tex=f"Largest $|$influence$|$ on {latex_escape(which)}",
                    title=f"{name}: influence of each {level or 'unit'} on the efficiency predictions")
    data["series"].append(dict(name=name, x=np.arange(1, len(y) + 1), y=y, labels=[str(i) for i in table.columns]
                               if kind == "efficiency" else [str(i) for i in table.index]))
    data["tables"][name] = table
    data["code"][name] = influence_call_code(name, kind, level=level, normalise=normalise, scale=scale, predictor=predictor)
    if getattr(result, 'influence_note', None):     # e.g. observations where the FFT approximation is unreliable
        data["notes"] = [f"{name}: {result.influence_note}"]
    unit = level or "unit"
    data.update(xlabel=f"{unit.capitalize()} (in the order of the data)", xlabel_tex=f"{unit.capitalize()} (in the order of the data)")
    return data


def influence_plot_pgfplots(data):
    """LaTeX code (pgfplots) for an influence plot from influence_plot_data()."""
    def coords(xs, ys):
        pairs = [f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys)]
        return "\n".join(" ".join(pairs[i:i + 6]) for i in range(0, len(pairs), 6))
    several = len(data["series"]) > 1
    options = ["width=\\linewidth", "height=0.65\\linewidth", f"title={{{latex_escape(data['title'])}}}",
               f"xlabel={{{data['xlabel_tex']}}}", f"ylabel={{{data['ylabel_tex']}}}",
               "scaled ticks=false", "tick label style={/pgf/number format/fixed}"]
    if several:
        options += ["legend pos=north west", "legend cell align=left", "legend style={font=\\footnotesize}"]
    lines = [f"% {data['title']}, exported by FronPy {__version__}.",
             "% Requires \\usepackage{pgfplots} and \\pgfplotsset{compat=1.16} (or later) in the preamble.",
             "\\begin{tikzpicture}", "\\begin{axis}[", "  " + ",\n  ".join(options) + ",", "]"]
    for i, s in enumerate(data["series"]):
        style = (f"no markers, thick, {_PGF_LINESTYLES[i % len(_PGF_LINESTYLES)]}" if data["kind"] == "curve"
                 else "only marks, mark=*, mark size=1.2pt")
        lines += [f"\\addplot+[{style}] coordinates {{", coords(s["x"], s["y"]), "};"]
        if several:
            lines.append(f"\\addlegendentry{{{latex_escape(s['name'])}}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def plot_influence(data):
    """Window with an influence plot (from influence_plot_data), with CSV and LaTeX (pgfplots) export."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    window = tk.Toplevel()
    window.title(data["title"])
    set_window_icon(window)
    fig = Figure(figsize=(7, 4.8), dpi=100)
    ax = fig.add_subplot()
    for i, s in enumerate(data["series"]):
        if data["kind"] == "curve":
            ax.plot(s["x"], s["y"], linestyle=_LINESTYLES[i % len(_LINESTYLES)], label=s["name"])
        else:
            ax.vlines(s["x"], 0, s["y"], linewidth=0.8, alpha=0.6)
            ax.scatter(s["x"], s["y"], s=12)
            for j in np.argsort(-np.abs(s["y"]))[:5]:          # label the five largest
                ax.annotate(s["labels"][j], (s["x"][j], s["y"][j]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="grey", linewidth=0.6)
    ax.set_xlabel(data["xlabel"])
    ax.set_ylabel(data["ylabel"])
    ax.set_title(data["title"])
    if len(data["series"]) > 1:
        ax.legend()
    fig.tight_layout()

    def export(kind):
        stem = _safe_filename("_vs_".join(s["name"] for s in data["series"])) + f"_influence_{data['kind']}"
        if kind == "csv":
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".csv", filetypes=[("CSV Files", "*.csv")],
                                                initialfile=f"{stem}.csv", initialdir=os.getcwd())
        else:
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".tex", filetypes=[("LaTeX (pgfplots)", "*.tex")],
                                                initialfile=f"{stem}.tex", initialdir=os.getcwd())
        if not path:
            return
        try:
            if kind == "csv":
                if len(data["tables"]) == 1:
                    (name, table), = data["tables"].items()
                    table.to_csv(path)
                    session_log.record(f"{data['code'][name]}.to_csv({script_path(path)!r})")
                else:     # several models (curves): one column per model and parameter
                    pd.concat(data["tables"], axis=1).to_csv(path)
                    session_log.record("pd.concat({" + ", ".join(f"{n!r}: {c}" for n, c in data["code"].items())
                                       + f"}}, axis=1).to_csv({script_path(path)!r})")
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(influence_plot_pgfplots(data))
            messagebox.showinfo("Saved", f"Saved to {path}")
        except OSError as e:
            messagebox.showerror("Error", f"Could not save the file: {e}")

    export_bar = ttk.Frame(window)
    export_bar.pack(side=tk.BOTTOM, fill=tk.X)
    tk.Button(export_bar, text="Export as LaTeX (pgfplots)...", command=lambda: export("tex")).pack(side=tk.RIGHT, padx=5, pady=3)
    tk.Button(export_bar, text="Export Influence (CSV)...", command=lambda: export("csv")).pack(side=tk.RIGHT, padx=5, pady=3)
    canvas = FigureCanvasTkAgg(fig, master=window)
    NavigationToolbar2Tk(canvas, window).update()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    canvas.draw()
    return window


def open_influence_window(model_names):
    """
    Window to choose and draw an influence plot for the selected models: influence curves (one or
    more models), or each unit's influence on a parameter or on the efficiency predictions (one
    model). The computation (which may need a numerical Hessian) runs in a worker thread.
    """
    names = [model_names] if isinstance(model_names, str) else list(model_names)
    first = models[names[0]]
    window = tk.Toplevel()
    window.title("Influence: " + ", ".join(names))
    set_window_icon(window)
    grid = dict(padx=8, pady=4, sticky="w")
    tk.Label(window, text="Plot:").grid(row=0, column=0, **grid)
    kind_cb = ttk.Combobox(window, state="readonly", width=48, values=list(INFLUENCE_PLOTS.values()))
    kind_cb.set(INFLUENCE_PLOTS["curve"])
    kind_cb.grid(row=0, column=1, columnspan=3, **grid)
    tk.Label(window, text="Scale:").grid(row=1, column=0, **grid)
    scale_cb = ttk.Combobox(window, state="readonly", width=20, values=["natural", "estimation"])
    scale_cb.set("natural")
    scale_cb.grid(row=1, column=1, **grid)
    normalise_var = tk.BooleanVar(value=False)
    tk.Checkbutton(window, text="Normalise (n V s; default V s)", variable=normalise_var).grid(row=1, column=2, columnspan=2, **grid)
    tk.Label(window, text="Parameter:").grid(row=2, column=0, **grid)
    param_cb = ttk.Combobox(window, state="readonly", width=30)
    param_cb.grid(row=2, column=1, columnspan=3, **grid)
    tk.Label(window, text="Level:").grid(row=3, column=0, **grid)
    level_cb = ttk.Combobox(window, state="readonly", width=20, values=influence_levels(first))
    level_cb.set('firm' if first._estimation.get('groups') is not None else 'observation')
    level_cb.grid(row=3, column=1, **grid)
    tk.Label(window, text="Predictor:").grid(row=3, column=2, **grid)
    predictor_cb = ttk.Combobox(window, state="readonly", width=8, values=["bc", "jlms"])
    predictor_cb.set("bc")
    predictor_cb.grid(row=3, column=3, **grid)
    spread = 3 * float(np.std(first.residual))
    tk.Label(window, text="Residuals from, to:").grid(row=4, column=0, **grid)
    lo_entry, hi_entry = tk.Entry(window, width=10), tk.Entry(window, width=10)
    lo_entry.insert(0, f"{-spread:.3g}"); hi_entry.insert(0, f"{spread:.3g}")
    lo_entry.grid(row=4, column=1, **grid); hi_entry.grid(row=4, column=2, **grid)
    status = tk.Label(window, text="", fg="grey")
    status.grid(row=6, column=0, columnspan=4, **grid)

    def kind():
        return next(k for k, v in INFLUENCE_PLOTS.items() if v == kind_cb.get())

    def refresh(*args):
        common = [p for p in influence_parameters(first, scale_cb.get())
                  if all(p in influence_parameters(models[n], scale_cb.get()) for n in names)]
        param_cb.configure(values=common)
        if param_cb.get() not in common:
            param_cb.set(common[-1] if common else "")
        k = kind()
        param_cb.configure(state="readonly" if k != "efficiency" else "disabled")
        level_cb.configure(state="readonly" if k != "curve" else "disabled")
        predictor_cb.configure(state="readonly" if k == "efficiency" else "disabled")
        for e in (lo_entry, hi_entry):
            e.configure(state=tk.NORMAL if k == "curve" else tk.DISABLED)

    for cb in (kind_cb, scale_cb):
        cb.bind("<<ComboboxSelected>>", refresh)
    refresh()

    def draw():
        k = kind()
        if k != "curve" and len(names) != 1:
            messagebox.showerror("Error", "This plot is for one model: select a single model.", parent=window)
            return
        try:
            epsilon = (float(lo_entry.get()), float(hi_entry.get()), 201)
        except ValueError:
            messagebox.showerror("Error", "The residual range must be two numbers.", parent=window)
            return
        if not epsilon[0] < epsilon[1]:
            messagebox.showerror("Error", "The residual range must go from a smaller to a larger number.", parent=window)
            return
        options = dict(parameter=param_cb.get(), level=level_cb.get(), normalise=normalise_var.get(),
                       scale=scale_cb.get(), epsilon=epsilon, predictor=predictor_cb.get())
        plot_button.config(state=tk.DISABLED)
        status.config(text="Computing (the first time, this includes a numerical Hessian)...")
        outcome = queue.Queue()

        def work():
            try:
                with np.errstate(**_NUMPY_ERRSTATE):
                    outcome.put((influence_plot_data(names, k, **options), None))
            except Exception as e:
                outcome.put((None, e))
        threading.Thread(target=work, daemon=True).start()

        def poll():
            try:
                data, error = outcome.get_nowait()
            except queue.Empty:
                window.after(100, poll)
                return
            plot_button.config(state=tk.NORMAL)
            status.config(text="")
            if error is not None:
                messagebox.showerror("Cannot compute the influence", str(error), parent=window)
                return
            plot_influence(data)
            if data.get("notes"):
                messagebox.showwarning("Part of the curve is not shown" if data["kind"] == "curve" else "Check the influence",
                                       "\n\n".join(data["notes"]), parent=window)
        window.after(100, poll)

    plot_button = tk.Button(window, text="Plot", command=draw)
    plot_button.grid(row=5, column=0, columnspan=4, pady=8)
    return window


def show_about_window():
    """Display the 'About' window with author, version, and licence information."""
    about_window = tk.Toplevel()
    about_window.title("About FronPy")

    # Set the window size and position
    about_window.geometry("500x400")
    about_window.resizable(False, False)

    tk.Label(
        about_window,
        text="FronPy",
        font=("Arial", 18, "bold"),
    ).pack(pady=10)

    tk.Label(
        about_window,
        text=f"Version: {__version__}",
        font=("Arial", 14),
    ).pack(pady=5)

    tk.Label(
        about_window,
        text="Author: Alexander D. Stead",
        font=("Arial", 12),
    ).pack(pady=5)

    email_label = tk.Label(
        about_window,
        text="Email: a.d.stead@leeds.ac.uk",
        font=("Arial", 12),
        fg="blue",  # Makes the email visually distinct
        cursor="hand2",
    )
    email_label.pack(pady=5)

    # Add clickable email functionality
    def open_email(event):
        import webbrowser
        webbrowser.open("mailto:a.d.stead@leeds.ac.uk")

    # Bind only the email label to the click event
    email_label.bind("<Button-1>", open_email)

    license_text = """MIT License

Copyright (c) 2023 Alexander D. Stead"""

    newblock = """
Permission is hereby granted, free of charge, to any person obtaining a copy 
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
"""
    newblock = textwrap.dedent(newblock).replace("\n", " ")
    license_text = license_text + "\n" + "\n" + newblock
    

    newblock = """
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
"""
    newblock = textwrap.dedent(newblock).replace("\n", " ")
    license_text = license_text + "\n" + "\n" + newblock

    newblock = """
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""
    newblock = textwrap.dedent(newblock).replace("\n", " ")
    license_text = license_text + "\n" + "\n" + newblock

    license_label = tk.Text(
        about_window,
        wrap="word",
        height=15,
        width=60,
        font=("Arial", 10),
        padx=10,
        pady=10,
    )
    license_label.insert("1.0", license_text)
    license_label.configure(state="disabled")  # Make it read-only
    license_label.pack(pady=10)

    # Close button
    tk.Button(about_window, text="Close", command=about_window.destroy).pack(pady=10)



def launch_gui():
    """Launch the main GUI."""
    
    # Splash screen setup
    splash_root = tk.Tk()
    splash_root.title("FronPy")
    
    # Remove the top bar (title bar)
    splash_root.overrideredirect(True)
    
    # Load the logo image
    logo_path = resource_path('misc', 'FronPyGUI_splash.png')  # Update with your logo path
    logo = tk.PhotoImage(file=logo_path)
    logo = logo.subsample(2, 2)  # Resize logo as needed

    logo_label = tk.Label(splash_root, image=logo)
    logo_label.image = logo  # Keep reference to the image
    logo_label.pack()  # Get rid of padding for splash screen

    # Set the splash window size and background colour
    splash_root.geometry("512x640")  # Increased size for splash screen
    splash_root.configure(bg='white')

    # Centre the splash screen on the screen
    window_width = 512
    window_height = 640
    screen_width = splash_root.winfo_screenwidth()
    screen_height = splash_root.winfo_screenheight()
    position_top = int(screen_height / 2 - window_height / 2)
    position_left = int(screen_width / 2 - window_width / 2)
    splash_root.geometry(f'{window_width}x{window_height}+{position_left}+{position_top}')

    # Close the splash window after 3 seconds
    splash_root.after(3000, splash_root.destroy)  # 3000 ms = 3 seconds
    
    splash_root.mainloop()

    # Main GUI window setup
    root = tk.Tk()
    build_main_window(root)
    root.mainloop()


def save_session_script(parent=None):
    """Ask for a file name and save the session log as a Python script. Returns the path, or None."""
    path = filedialog.asksaveasfilename(parent=parent, defaultextension=".py", initialfile="fronpy_session.py",
                                        filetypes=[("Python script", "*.py"), ("All files", "*.*")],
                                        initialdir=os.getcwd())
    if not path:
        return None
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(session_log.script())
    except OSError as e:
        messagebox.showerror("Error", f"Could not save the script: {e}")
        return None
    messagebox.showinfo("Saved", f"Session script saved to {path}\n\nRun it with Python, or here with "
                                 f"File > Run Script.")
    return path


def run_script_file(path):
    """
    Run a Python script in the shared namespace (see run_code), showing what it prints in
    the Console tab, and record it in the session log. Returns True if it ran without an error.
    """
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
    except (OSError, UnicodeDecodeError) as e:
        messagebox.showerror("Error", f"Could not read {path}: {e}")
        return False
    if _main_notebook is not None and _console_writer is not None:
        _main_notebook.select(len(_main_notebook.tabs()) - 1)    # the Console tab is the last one
        _main_notebook.update_idletasks()
    if _console_writer is not None:
        _console_writer(f"# Running {path}\n")
    root = _main_notebook.nametowidget(".") if _main_notebook is not None else None
    if root is not None:
        root.config(cursor="watch")
        root.update_idletasks()
    try:
        output, ok = run_code(source, filename=path)
    finally:
        if root is not None:
            root.config(cursor="")
    if ok:
        session_log.record(run_script_code(path), comment=f"Ran the script {os.path.basename(path)}")
    _refresh_model_listboxes()
    if _console_writer is not None:
        _console_writer(output + (f"# Finished {os.path.basename(path)}\n\n" if ok else
                                  f"# {os.path.basename(path)} stopped with an error (see above)\n\n"))
    else:
        (messagebox.showinfo if ok else messagebox.showerror)("Run script", output or "Done.")
    return ok


def run_script_dialog(parent=None):
    """File > Run Script: choose a Python script and run it (see run_script_file)."""
    path = filedialog.askopenfilename(parent=parent, filetypes=[("Python script", "*.py"), ("All files", "*.*")],
                                      initialdir=os.getcwd())
    if path:
        run_script_file(path)


def open_script_view(parent):
    """
    Script tab: the session so far as Python code (see SessionLog), updated as you work,
    with buttons to save, copy or clear it and to run a script.
    """
    tk.Label(parent, justify=tk.LEFT, anchor="w",
             text="The Python code equivalent to this session: loading data, adding columns, estimating models "
                  "and exporting results. Save it to reproduce or adapt the analysis; commands run in the "
                  "Console tab are included.").pack(fill=tk.X, padx=10, pady=(10, 5))
    frame = ttk.Frame(parent)
    frame.pack(fill=tk.BOTH, expand=True, padx=10)
    text = tk.Text(frame, wrap=tk.NONE, font=("Courier New", 9), state=tk.DISABLED)
    scroll_y = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
    scroll_x = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=text.xview)
    text.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
    scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
    scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
    text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def refresh():
        if not text.winfo_exists():
            session_log.listeners.remove(refresh)
            return
        text.configure(state=tk.NORMAL)
        text.delete("1.0", tk.END)
        text.insert(tk.END, session_log.script())
        text.see(tk.END)
        text.configure(state=tk.DISABLED)

    def copy():
        parent.clipboard_clear()
        parent.clipboard_append(session_log.script())
        parent.update()
        messagebox.showinfo("Copied", "Session script copied to the clipboard.")

    def clear():
        if messagebox.askyesno("Clear the session script",
                               "Clear the recorded code? The datasets and models stay loaded, but the script "
                               "will no longer show how they were created."):
            session_log.clear()

    buttons = ttk.Frame(parent)
    buttons.pack(fill=tk.X, padx=10, pady=8)
    tk.Button(buttons, text="Save as Python Script...", command=lambda: save_session_script(parent)).pack(side=tk.LEFT)
    tk.Button(buttons, text="Copy", command=copy).pack(side=tk.LEFT, padx=5)
    tk.Button(buttons, text="Clear", command=clear).pack(side=tk.LEFT)
    tk.Button(buttons, text="Run Script...", command=lambda: run_script_dialog(parent)).pack(side=tk.RIGHT)
    session_log.listeners.append(refresh)
    refresh()


CONSOLE_BANNER = (
    "FronPy console: Python commands, run in the same session as the rest of the GUI.\n"
    "  datasets, models   the loaded datasets and estimated models (dictionaries, by name)\n"
    "  fronpy, np, pd     FronPy, NumPy and pandas\n"
    "e.g.  models['m1'] = fronpy.estimate(datasets['electricity_df.csv'], frontier='np.log(cost) ~ np.log(output)', "
    "model='nhn', cost=True)\n"
    "Enter runs a command (Shift+Enter adds a line); Up and Down recall earlier commands. Estimating here keeps "
    "the window busy until it finishes; the Estimate tab estimates in the background.\n"
    "Relative file paths are relative to the working directory (shown at the bottom of the window; change it "
    "with File > Set Working Directory).\n")


def open_console(parent):
    """Console tab: run Python commands in the shared namespace (see run_code)."""
    global _console_writer
    frame = ttk.Frame(parent)
    frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 0))
    output = tk.Text(frame, wrap=tk.WORD, font=("Courier New", 9), state=tk.DISABLED)
    scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=output.yview)
    output.configure(yscrollcommand=scroll.set)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    output.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    output.tag_configure("input", foreground="#1f4e9a")
    output.tag_configure("error", foreground="#b00020")

    def write(text, tag=None):
        if not output.winfo_exists():
            return
        output.configure(state=tk.NORMAL)
        if tag:
            output.insert(tk.END, text, tag)
        else:
            output.insert(tk.END, text)
        output.see(tk.END)
        output.configure(state=tk.DISABLED)

    entry_frame = ttk.Frame(parent)
    entry_frame.pack(fill=tk.X, padx=10, pady=8)
    tk.Label(entry_frame, text=">>>", font=("Courier New", 9)).pack(side=tk.LEFT, anchor="n")
    entry = tk.Text(entry_frame, height=4, wrap=tk.NONE, font=("Courier New", 9), undo=True)
    entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
    side = ttk.Frame(entry_frame)
    side.pack(side=tk.LEFT, anchor="n")
    history_position = [None]   # index into interpreter.history while recalling commands

    def submit(event=None):
        source = entry.get("1.0", "end-1c")
        if not source.strip():
            return "break"
        if event is not None and not Interpreter.is_complete(source):
            return None    # an unfinished block (e.g. after 'for ...:'): Enter adds a line
        lines = source.rstrip("\n").splitlines()
        write("".join((">>> " if i == 0 else "... ") + line + "\n" for i, line in enumerate(lines)), "input")
        root = parent.nametowidget(".")
        root.config(cursor="watch")
        root.update_idletasks()
        try:
            text, ok = run_code(source)
        finally:
            root.config(cursor="")
        write(text, None if ok else "error")
        if ok and not is_inspection(source):
            session_log.record(source)
        entry.delete("1.0", tk.END)
        history_position[0] = None
        _refresh_model_listboxes()
        return "break"

    def recall(step):
        history = interpreter.history
        if not history:
            return "break"
        position = len(history) if history_position[0] is None else history_position[0]
        position = max(0, min(len(history), position + step))
        history_position[0] = position
        entry.delete("1.0", tk.END)
        if position < len(history):
            entry.insert("1.0", history[position])
        return "break"

    def up(event):
        if entry.index("insert").split(".")[0] == "1":       # on the first line: earlier command
            return recall(-1)

    def down(event):
        if entry.compare("insert linestart", "==", "end-1c linestart"):   # on the last line: later command
            return recall(1)

    entry.bind("<Return>", submit)
    entry.bind("<Shift-Return>", lambda e: None)              # Tk's default: a new line
    entry.bind("<Up>", up)
    entry.bind("<Down>", down)
    tk.Button(side, text="Run", width=8, command=submit).pack()
    tk.Button(side, text="Clear", width=8, command=lambda: (output.configure(state=tk.NORMAL),
                                                          output.delete("1.0", tk.END),
                                                          output.configure(state=tk.DISABLED))).pack(pady=(4, 0))
    write(CONSOLE_BANNER + f"Working directory: {os.getcwd()}\n\n")
    _console_writer = write
    entry.focus_set()


def build_main_window(root, restore_settings=True):
    """
    Build the main FronPy window in `root`: a File/Help menu bar; five tabs, Data (load,
    view and transform datasets), Estimate (the estimation form and log), Models (view,
    compare and export estimated models), Script (the session as Python code) and Console
    (Python commands); and a status bar showing the working directory. If
    `restore_settings`, start in the working directory remembered from the last session.
    Returns the ttk.Notebook.
    """
    if restore_settings:
        restore_working_directory()
    root.title("FronPy")
    set_window_icon(root)
    root.geometry("1000x820")

    menubar = tk.Menu(root, tearoff=0)
    file_menu = tk.Menu(menubar, tearoff=0)
    file_menu.add_command(label="Load Dataset...", command=load_dataset)
    file_menu.add_command(label="Load Example Dataset...", command=open_example_datasets)
    file_menu.add_separator()
    file_menu.add_command(label="Set Working Directory...", command=lambda: choose_working_directory(root))
    file_menu.add_separator()
    file_menu.add_command(label="Run Script...", command=lambda: run_script_dialog(root))
    file_menu.add_command(label="Save Session Script...", command=lambda: save_session_script(root))
    file_menu.add_separator()
    file_menu.add_command(label="Quit", command=root.destroy)
    menubar.add_cascade(label="File", menu=file_menu)
    help_menu = tk.Menu(menubar, tearoff=0)
    help_menu.add_command(label="About FronPy", command=show_about_window)
    menubar.add_cascade(label="Help", menu=help_menu)
    root.config(menu=menubar)

    global _main_notebook
    # Status bar (packed before the tabs, so that it keeps its place when the window is small)
    status = ttk.Frame(root)
    status.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=(0, 4))
    tk.Label(status, text="Working directory:").pack(side=tk.LEFT)
    directory_label = tk.Label(status, anchor="w", fg="#333333")
    directory_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
    tk.Button(status, text="Change...", command=lambda: choose_working_directory(root)).pack(side=tk.RIGHT)

    def show_directory():
        if not directory_label.winfo_exists():
            _working_directory_listeners.remove(show_directory)
            return
        directory_label.config(text=os.getcwd())

    _working_directory_listeners.append(show_directory)
    show_directory()

    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    data_tab, estimate_tab, models_tab = ttk.Frame(notebook), ttk.Frame(notebook), ttk.Frame(notebook)
    script_tab, console_tab = ttk.Frame(notebook), ttk.Frame(notebook)
    notebook.add(data_tab, text="Data")
    notebook.add(estimate_tab, text="Estimate")
    notebook.add(models_tab, text="Models")
    notebook.add(script_tab, text="Script")
    notebook.add(console_tab, text="Console")    # keep it last (see run_script_file)
    _main_notebook = notebook

    load_buttons = ttk.Frame(data_tab)
    load_buttons.pack(fill=tk.X, padx=10, pady=(10, 0))
    tk.Button(load_buttons, text="Load Dataset", command=load_dataset).pack(side=tk.LEFT, padx=5)
    tk.Button(load_buttons, text="Load Example Dataset", command=open_example_datasets).pack(side=tk.LEFT, padx=5)
    open_data_viewer(parent=data_tab)
    form_height = open_model_estimation(parent=estimate_tab)
    open_view_models(parent=models_tab)
    open_script_view(script_tab)
    open_console(console_tab)
    # Tall enough for the estimation form (with the status bar, the tabs and their padding, about 50 pixels), where
    # the screen allows; otherwise the form scrolls
    root.update_idletasks()
    root.geometry(f"1000x{fitted_height(root, max(820, form_height + status.winfo_reqheight() + 50))}")
    return notebook