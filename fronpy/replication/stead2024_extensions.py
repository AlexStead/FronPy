"""
Extensions of the Stead (2024) replication, using features added to FronPy since the paper:

    Stead AD. 2024. Maximum likelihood estimation of normal-gamma and
    normal-Nakagami stochastic frontier models. Journal of Productivity Analysis.
    https://doi.org/10.1007/s11123-024-00742-2

These results are not in the paper. Like the replication module, this one is
installed with FronPy but does nothing unless you run it explicitly.

How to run
----------
From the command line:

    python -m fronpy.replication.stead2024_extensions --outdir stead2024_extensions

or from Python:

    from fronpy.replication import stead2024_extensions
    results = stead2024_extensions.main(outdir="stead2024_extensions")
    results["t"]["electricity"]["tg"].lnlikelihood

To reuse models already fitted by the replication, pass them in:

    from fronpy.replication import stead2024_jpa, stead2024_extensions
    paper = stead2024_jpa.main(outdir="stead2024_results")
    results = stead2024_extensions.main(outdir="stead2024_extensions", paper_models=paper)

With the defaults the run takes about 12 minutes on a typical desktop, most of it
spent on Application 3, which has 34 frontier coefficients. `adaptive=True`
(command line: --adaptive) adds the adaptive quadrature re-estimates in part B,
which take much longer.

Data
----
The same three applications as the replication (see stead2024_jpa):

    Application 1  US electricity generation, cost frontier,       n = 123
    Application 2  Philippine rice farms, production frontier,     n = 344 (43 farms, 8 years)
    Application 3  GB electricity distribution, cost frontier,     n = 184

The replication uses the bundled, already-transformed files without headers. Here
Applications 1 and 2 are built instead from the original data, electricity_df.csv
and rice_df.csv, with named variables, so that the tables show variable names and
the rice data can be used as a panel (part D). The transformations reproduce the
replication's files to within the rounding of the stored values (about 5e-8; this is
checked each time the data are built), so log-likelihoods at the paper's estimates differ
from the paper's in about the seventh significant figure:

  Application 1 (electricity_df.csv -> electricity.csv), arithmetic means over firms:
    lnc    = log(cost / (fprice/mean(fprice)))
    lnq    = log(output/mean(output)),  lnq_sq = lnq^2
    lnw    = log((lprice/mean(lprice)) / (fprice/mean(fprice)))
    lnr    = log((cprice/mean(cprice)) / (fprice/mean(fprice)))
    frontier: lnc ~ lnq + lnq_sq + lnw + lnr

  Application 2 (rice_df.csv -> philippines_ricetl.csv), arithmetic means over all observations:
    lny = log(PROD)
    ln_area = log(AREA/mean(AREA)), ln_labour = log(LABOR/mean(LABOR)), ln_npk = log(NPK/mean(NPK))
    the squares and cross-products of these (not halved): ln_area_sq, ln_area_labour,
    ln_area_npk, ln_labour_sq, ln_labour_npk, ln_npk_sq
    t = YEARDUM (1, ..., 8)
    farm: FMERCODE

The squares and cross-products are columns of the data rather than terms of the
formula, because formulae put second-order terms after all first-order terms,
which would change the order of the coefficients from the paper's. Application 3
(electricitygb_recentred.csv) has no original-data version and is used as in the
replication, with coefficients named x1, x2, ... in its column order.

What it does
------------
A. Numerical likelihoods at the paper's estimates. For each of the paper's five
   models (N-EXP, N-G, N-HN, N-N, N-TN), the log-likelihood at the replication's
   closed-form estimates is recomputed on the data built above, in closed form (a
   check on the data) and by Gauss-Legendre and adaptive quadrature
   (approximation='quadrature' with quadrature_method='gauss-legendre' or 'adaptive').

B. Re-estimation with numerical likelihoods. The paper's headline models, N-G and
   N-N, are re-estimated by Gauss-Legendre quadrature, each starting where the
   paper's estimation started (N-G from N-EXP with ln(mu) = 0, N-N from N-HN with
   ln(mu) = ln(0.5)), and compared with the closed-form estimates: log-likelihood,
   the largest absolute difference in the parameter estimates, and the largest
   absolute difference in the efficiency predictions E[exp(-U)|E=e].
   Re-estimation by maximum simulated likelihood (approximation='simulation') is
   commented out for now: it takes about half an hour, and with 1000 pseudorandom
   draws it is not accurate enough on these data (on Application 2 it lowers lnL by
   about 3). See the commented-out lines in main().

C. Student's t noise. The paper's five inefficiency distributions are combined
   with Student's t noise, V = sigma_V T with T ~ t(1/alpha), alpha fixed (by
   default alpha = 0.2, i.e. 5 degrees of freedom): the models T-EXP, T-G, T-HN,
   T-NAK and T-TN ('texp', 'tg', 'thn', 'tnak', 'ttn'). They have no closed-form
   likelihood and are estimated by Gauss-Legendre quadrature, each starting from
   the closed-form estimates of the normal-noise model with the same inefficiency
   distribution. LR tests of the paper's three restrictions are reported among the
   t-noise models, which are nested in the same way as the normal-noise models when
   alpha is the same. The normal- and t-noise models are not nested (alpha is
   fixed, not estimated), so only the difference in their log-likelihoods is
   reported for them, not a test.

D. Panel models for Application 2 (43 farms observed over 8 years), with the same
   frontier and the five inefficiency distributions:
     * Pooled: the paper's models, whose estimates are unchanged, with standard
       errors clustered by farm (cluster='FMERCODE').
     * Time-invariant inefficiency (Pitt and Lee 1981): components='VW', a single
       draw of inefficiency w_i per farm.
     * Battese and Coelli (1992): W_it = exp(-eta (t - T)) w_i, T = 8, estimated as
       lnsigmaw='t_minus_T', so that eta is minus the coefficient on t - T.
     * Time-invariant inefficiency with Student's t noise (alpha as in part C), by
       Gauss-Legendre quadrature.
   Starting values follow the paper's nesting (N-G from N-EXP, N-N and N-TN from
   N-HN); BC92 starts from the Pitt-Lee estimates with eta = 0, and the t-noise
   models from the normal-noise Pitt-Lee estimates. LR tests: eta = 0 (BC92 against
   Pitt-Lee), and the paper's three restrictions among the Pitt-Lee models, with
   normal and with t noise.

Fits that the optimiser does not report as converged are marked with a dagger in
the tables. In parts C and D, some fits may approach a boundary of the parameter
space, e.g. sigma_U close to 0 (the noise then explains everything), or, for the
truncated normal, mu tending to minus infinity with sigma_U large. The estimates are
reported as they are; check sigma_U and mu in the tables.

Outputs, written to `outdir`:
  * tables_extensions.tex: LaTeX tables for parts A-D (booktabs; the parameter
    tables are produced by fronpy.results_table).
  * approximations_at_paper_estimates.csv, reestimation.csv, t_models.csv,
    panel_models.csv: the data behind the summary tables.
  * predictions_t_<application>.csv: residuals and efficiency predictions
    E[exp(-U)|E=e] of the t-noise models, one row per observation.
  * predictions_panel_rice.csv: farm, year and efficiency predictions of the panel
    models, one row per observation.
  * paper/: the replication outputs (only when `paper_models` is not given).

scipy's optimiser messages are printed to the console for every estimate() call,
preceded by a line naming the model. main() also returns all fitted models.
"""
import argparse
import contextlib
import os
import time

import numpy as np
import pandas as pd
from formulaic import Formula
from scipy.stats import chi2

import fronpy
from fronpy import funcs
from fronpy.replication import stead2024_jpa


# key, label, cost frontier?
APPLICATIONS = [('electricity', 'Application 1', True),
                ('rice', 'Application 2', False),
                ('electricitygb', 'Application 3', True)]
# The replication's (basic) data file for each application
BASIC_FILES = {'electricity': 'electricity.csv', 'rice': 'philippines_ricetl.csv',
               'electricitygb': 'electricitygb_recentred.csv'}
ELECTRICITY_FRONTIER = 'lnc ~ lnq + lnq_sq + lnw + lnr'
RICE_FRONTIER = ('lny ~ ln_area + ln_labour + ln_npk + ln_area_sq + ln_area_labour + ln_area_npk'
                 ' + ln_labour_sq + ln_labour_npk + ln_npk_sq + t')
RICE_FIRM, RICE_YEAR = 'FMERCODE', 'YEARDUM'
# The paper's models: FronPy code, label in the paper, prefix of the replication's model names
PAPER_MODELS = [('nexp', 'N-EXP', 'nexp'), ('ng', 'N-G', 'ng'), ('nhn', 'N-HN', 'nhn'),
                ('nnak', 'N-N', 'nn'), ('ntn', 'N-TN', 'ntn')]
# Student's t noise counterparts of the paper's models, in the same order
T_MODELS = [('texp', 'T-EXP'), ('tg', 'T-G'), ('thn', 'T-HN'), ('tnak', 'T-NAK'), ('ttn', 'T-TN')]
# LR tests of the paper: (alternative, null), with the restriction tested
NESTED = [('ng', 'nexp', r'$\mu=1$'), ('nnak', 'nhn', r'$\mu=0.5$'), ('ntn', 'nhn', r'$\mu=0$')]
GAUSS_LEGENDRE = dict(approximation='quadrature', quadrature_method='gauss-legendre')
ADAPTIVE = dict(approximation='quadrature', quadrature_method='adaptive')


def application_data():
    """
    The data of the three applications: {application: dict(data=..., frontier=..., array=...)}.
    Applications 1 and 2 are DataFrames built from electricity_df.csv and rice_df.csv, with
    a frontier formula; Application 3 is the replication's array (frontier None). `array` is
    the dependent variable and regressors as an array, in the replication's column order.
    Raises RuntimeError if the arrays built from the original data differ from the
    replication's files.
    """
    e = fronpy.dataset('electricity_df.csv', dataframe=True)
    fuel = e['fprice'] / e['fprice'].mean()
    e['lnc'] = np.log(e['cost'] / fuel)
    e['lnq'] = np.log(e['output'] / e['output'].mean())
    e['lnq_sq'] = e['lnq'] ** 2
    e['lnw'] = np.log((e['lprice'] / e['lprice'].mean()) / fuel)
    e['lnr'] = np.log((e['cprice'] / e['cprice'].mean()) / fuel)

    r = fronpy.dataset('rice_df.csv', dataframe=True)
    r['lny'] = np.log(r['PROD'])
    for column, name in (('AREA', 'area'), ('LABOR', 'labour'), ('NPK', 'npk')):
        r[f'ln_{name}'] = np.log(r[column] / r[column].mean())
    for a, b in (('area', 'area'), ('area', 'labour'), ('area', 'npk'),
                 ('labour', 'labour'), ('labour', 'npk'), ('npk', 'npk')):
        r[f'ln_{a}_sq' if a == b else f'ln_{a}_{b}'] = r[f'ln_{a}'] * r[f'ln_{b}']
    r['t'] = r[RICE_YEAR]
    r['t_minus_T'] = r[RICE_YEAR] - r[RICE_YEAR].max()   # for Battese and Coelli (1992), part D

    out = {}
    for app, data, frontier in (('electricity', e, ELECTRICITY_FRONTIER), ('rice', r, RICE_FRONTIER)):
        y, X = Formula(frontier).get_model_matrix(data)
        array = np.column_stack([np.asarray(y, dtype=float).ravel(), np.asarray(X, dtype=float)])
        basic = fronpy.dataset(BASIC_FILES[app])
        if array.shape != basic.shape or np.max(np.abs(array - basic)) > 1e-6:
            raise RuntimeError(f"The data built from the original data for {app} differ from "
                               f"{BASIC_FILES[app]}")
        out[app] = dict(data=data, frontier=frontier, array=array)
    gb = fronpy.dataset(BASIC_FILES['electricitygb'])
    out['electricitygb'] = dict(data=gb, frontier=None, array=gb)
    return out


def _fit(label, data, frontier, **kwargs):
    """estimate(), timed, with a line naming the model before the optimiser's messages."""
    print(f"\n--- {label} ---", flush=True)
    tic = time.perf_counter()
    model = fronpy.estimate(data, frontier=frontier, **kwargs)
    return model, time.perf_counter() - tic


def _nested_start(model, fitted):
    """Starting values as in the paper: N-G from N-EXP, N-N and N-TN from N-HN (fitted:
    {code: Frontier}, with any inefficiency components); otherwise None (COLS)."""
    if model == 'ng':
        return np.append(fitted['nexp'].theta, 0)
    if model == 'nnak':
        return np.append(fitted['nhn'].theta, np.log(0.5))
    if model == 'ntn':
        return np.append(fitted['nhn'].theta, 0)
    return None


def _lr(alternative, null):
    """LR statistic and its chi-squared(1) p-value."""
    statistic = 2 * (alternative.lnlikelihood - null.lnlikelihood)
    return statistic, float(chi2.sf(statistic, 1)) if statistic > 0 else 1.0


def _stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def _f(x, digits=4):
    return "--" if x is None or not np.isfinite(x) else format(x, f'.{digits}f')


def _e(x):
    """A small difference, in scientific notation for LaTeX."""
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def _dagger(model):
    return "" if model.converged() else "$^\\dagger$"


def main(outdir=".", tables="tables_extensions.tex", paper_models=None, alpha=0.2, draws=1000, seed=0,
         adaptive=False):
    """
    Run the extensions of the Stead (2024) replication (see the module docstring).

    Parameters:
        outdir (str): Directory for all outputs; created if it does not exist.
        tables (str): File name, within `outdir`, for the LaTeX tables.
        paper_models (dict, optional): The models returned by stead2024_jpa.main().
                      If None (the default), the replication is run first, with its
                      outputs written to `outdir`/paper.
        alpha (float): 1/(degrees of freedom) of the Student's t noise in parts C and D.
                      Default 0.2 (5 degrees of freedom).
        draws (int), seed (int): Simulation draws per observation and their seed, for the
                      re-estimation by maximum simulated likelihood in part B, which is
                      commented out for now (so these are currently unused).
        adaptive (bool): Also re-estimate N-G and N-N by adaptive quadrature in part B
                      (slow). Default False.

    Returns:
        dict with keys
          'paper': {application: {model code: Frontier}}, the replication's models;
          'reestimated': {application: {(model code, method): Frontier}};
          't': {application: {t-model code: Frontier}};
          'panel': {specification: {model code: Frontier}}, for Application 2, with
                   specifications 'pooled', 'pitt_lee', 'bc92' and 'pitt_lee_t';
        and the summary DataFrames 'at_paper_estimates', 'reestimation', 't_summary'
        and 'panel_summary'.
    """
    os.makedirs(outdir, exist_ok=True)
    if not (alpha > 0):
        raise ValueError("alpha must be > 0")
    if paper_models is None:
        print("Running the Stead (2024) replication first (outputs in "
              f"{os.path.join(outdir, 'paper')})", flush=True)
        paper_models = stead2024_jpa.main(outdir=os.path.join(outdir, 'paper'))
    paper = {app: {code: paper_models[f"{prefix}model_{app}"] for code, _, prefix in PAPER_MODELS}
             for app, *_ in APPLICATIONS}
    apps = application_data()
    cost = {app: c for app, _, c in APPLICATIONS}
    label = {app: name for app, name, _ in APPLICATIONS}
    paper_label = {code: name for code, name, _ in PAPER_MODELS}
    t_label = dict(T_MODELS)
    normal_of = {t: funcs.inefficiency_model(t) for t, _ in T_MODELS}
    t_of = {normal: t for t, normal in normal_of.items()}
    df_label = f"{1 / alpha:g} degrees of freedom"

    # -----------------------------------------------------------------------------
    # A. Log-likelihoods at the paper's closed-form estimates, on the data built from
    #    the original data (closed form, as a check) and by numerical integration
    # -----------------------------------------------------------------------------
    rows = []
    for app, *_ in APPLICATIONS:
        array = apps[app]['array']
        ones = [np.ones((array.shape[0], 1))] * 4   # constant ln(sigma_V), ln(sigma_U), ln(mu) and mu
        for code, name, _ in PAPER_MODELS:
            m = paper[app][code]
            row = dict(application=app, model=name, paper=m.lnlikelihood)
            for method, internal in (('closed_form', None), ('gauss_legendre', 'gauss-legendre'),
                                     ('adaptive', 'quadrature')):
                tic = time.perf_counter()
                row[method] = funcs.lnlikelihood(m.theta, array, None, code, cost[app], *ones,
                                                 None, False, internal)
                row[method + '_ms'] = 1000 * (time.perf_counter() - tic)
            rows.append(row)
    at_paper = pd.DataFrame(rows)
    at_paper.to_csv(os.path.join(outdir, 'approximations_at_paper_estimates.csv'), index=False)

    # -----------------------------------------------------------------------------
    # B. Re-estimation of N-G and N-N with numerical likelihoods
    # -----------------------------------------------------------------------------
    methods = [('Gauss-Legendre', GAUSS_LEGENDRE)]
    # Maximum simulated likelihood, commented out for now (about half an hour, and not
    # accurate enough with 1000 pseudorandom draws; see the module docstring):
    # methods.append((f'Simulation ({draws} draws)', dict(approximation='simulation', draws=draws, seed=seed)))
    if adaptive:
        methods.append(('Adaptive quadrature', ADAPTIVE))
    reestimated, rows = {}, []
    for app, *_ in APPLICATIONS:
        reestimated[app] = {}
        for code in ('ng', 'nnak'):
            closed = paper[app][code]
            for method, options in methods:
                m, seconds = _fit(f"{label[app]}: {paper_label[code]} by {method}", apps[app]['data'],
                                  apps[app]['frontier'], model=code, cost=cost[app],
                                  startingvalues=_nested_start(code, paper[app]), **options)
                reestimated[app][(code, method)] = m
                rows.append(dict(application=app, model=paper_label[code], method=method,
                                 lnL=m.lnlikelihood, lnL_closed_form=closed.lnlikelihood,
                                 max_abs_diff_theta=float(np.max(np.abs(m.theta - closed.theta))),
                                 max_abs_diff_eff=float(np.max(np.abs(m.eff_bc - closed.eff_bc))),
                                 converged=m.converged(), seconds=seconds))
    reestimation = pd.DataFrame(rows)
    reestimation.to_csv(os.path.join(outdir, 'reestimation.csv'), index=False)

    # -----------------------------------------------------------------------------
    # C. Student's t noise
    # -----------------------------------------------------------------------------
    t_fits, rows = {}, []
    for app, *_ in APPLICATIONS:
        t_fits[app] = {}
        for t, name in T_MODELS:
            normal = paper[app][normal_of[t]]
            m, seconds = _fit(f"{label[app]}: {name}, {df_label}, by Gauss-Legendre", apps[app]['data'],
                              apps[app]['frontier'], model=t, cost=cost[app], alpha=alpha,
                              startingvalues=normal.theta, **GAUSS_LEGENDRE)
            t_fits[app][t] = m
            rows.append(dict(application=app, model=name, lnL=m.lnlikelihood,
                             lnL_normal=normal.lnlikelihood, sigma_v=m.sigmav, sigma_u=m.sigmau,
                             mu=getattr(m, 'mu', np.nan), converged=m.converged(), seconds=seconds))
        predictions = {}
        for t, name in T_MODELS:
            predictions[f"{t}_{app}_resid"] = t_fits[app][t].residual
            predictions[f"{t}_{app}_eff"] = t_fits[app][t].eff_bc
        pd.DataFrame(predictions).to_csv(os.path.join(outdir, f'predictions_t_{app}.csv'), index=False)
    t_summary = pd.DataFrame(rows)
    t_summary.to_csv(os.path.join(outdir, 't_models.csv'), index=False)

    # -----------------------------------------------------------------------------
    # D. Panel models for Application 2
    # -----------------------------------------------------------------------------
    rice, frontier = apps['rice']['data'], apps['rice']['frontier']
    panel_options = dict(components='VW', id_var=RICE_FIRM, time_var=RICE_YEAR)
    specifications = [('pooled', 'Pooled, SEs clustered by farm'),
                      ('pitt_lee', 'Time-invariant inefficiency (Pitt and Lee)'),
                      ('bc92', 'Battese and Coelli (1992)'),
                      ('pitt_lee_t', f"Time-invariant inefficiency, Student's t noise ({df_label})")]
    panel = {spec: {} for spec, _ in specifications}
    seconds_of = {}
    for code, name, _ in PAPER_MODELS:
        # pooled: the replication's estimates (the optimiser starts there), clustered SEs
        m, s = _fit(f"Application 2, pooled: {name}, SEs clustered by farm", rice, frontier, model=code,
                    startingvalues=paper['rice'][code].theta, cluster=RICE_FIRM)
        panel['pooled'][code], seconds_of[('pooled', code)] = m, s
    for code, name, _ in PAPER_MODELS:     # in the paper's order, so the nested models come first
        m, s = _fit(f"Application 2, Pitt and Lee: {name}", rice, frontier, model=code,
                    startingvalues=_nested_start(code, panel['pitt_lee']), **panel_options)
        panel['pitt_lee'][code], seconds_of[('pitt_lee', code)] = m, s
    for code, name, _ in PAPER_MODELS:
        # BC92 starts from the Pitt-Lee estimates with eta = 0: the coefficient on t - T is
        # inserted after the intercept of ln(sigma_w), i.e. after the frontier and ln(sigma_v)
        pl = panel['pitt_lee'][code]
        k = len(pl.beta) + 2
        m, s = _fit(f"Application 2, Battese and Coelli (1992): {name}", rice, frontier, model=code,
                    startingvalues=np.insert(pl.theta, k, 0.0), lnsigmaw='t_minus_T', **panel_options)
        panel['bc92'][code], seconds_of[('bc92', code)] = m, s
    for code, name, _ in PAPER_MODELS:
        t = t_of[code]
        m, s = _fit(f"Application 2, Pitt and Lee: {t_label[t]}, {df_label}, by Gauss-Legendre", rice, frontier,
                    model=t, alpha=alpha, startingvalues=panel['pitt_lee'][code].theta, **panel_options,
                    **GAUSS_LEGENDRE)
        panel['pitt_lee_t'][code], seconds_of[('pitt_lee_t', code)] = m, s

    def eta(model):
        names = model.param_names
        j = next((i for i, n in enumerate(names) if n.endswith(':t_minus_T')), None)
        return -model.theta[j] if j is not None else np.nan, model.theta_se[j] if j is not None else np.nan

    rows = []
    for spec, description in specifications:
        for code, name, _ in PAPER_MODELS:
            m = panel[spec][code]
            row = dict(specification=spec, model=t_label[t_of[code]] if spec == 'pitt_lee_t' else name,
                       lnL=m.lnlikelihood, sigma_v=m.sigmav,
                       sigma_inefficiency=getattr(m, 'sigmau', np.nan), mu=getattr(m, 'mu', np.nan),
                       converged=m.converged(), seconds=seconds_of[(spec, code)])
            if spec == 'bc92':
                row['eta'], row['eta_se'] = eta(m)
            rows.append(row)
    panel_summary = pd.DataFrame(rows)
    panel_summary.to_csv(os.path.join(outdir, 'panel_models.csv'), index=False)
    predictions = {'farm': rice[RICE_FIRM].to_numpy(), 'year': rice[RICE_YEAR].to_numpy()}
    for spec, _ in specifications[1:]:
        for code, _, _ in PAPER_MODELS:
            predictions[f"{spec}_{panel[spec][code].model}_eff"] = panel[spec][code].eff_bc
    pd.DataFrame(predictions).to_csv(os.path.join(outdir, 'predictions_panel_rice.csv'), index=False)

    # -----------------------------------------------------------------------------
    # Tables
    # -----------------------------------------------------------------------------
    def application_rule(i):
        if i:
            print("\\midrule")

    with open(os.path.join(outdir, tables), "w") as tables_file, contextlib.redirect_stdout(tables_file):
        print("% Extensions of the Stead (2024) replication; produced by fronpy.replication.stead2024_extensions")
        print("% Requires the booktabs and amssymb packages.")
        print("")
        # A
        print("\\begin{table}[htbp]\\centering")
        print("\\caption{Log-likelihoods at the closed-form estimates, by numerical integration}")
        print("\\begin{tabular}{llrrrrr}")
        print("\\toprule")
        print(" & & \\multicolumn{3}{c}{$\\ln L$} & \\multicolumn{2}{c}{Time (ms)} \\\\")
        print("\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}")
        print("Application & Model & Closed form & Gauss-Legendre & Adaptive & Gauss-Legendre & Adaptive \\\\")
        print("\\midrule")
        for i, (app, *_) in enumerate(APPLICATIONS):
            application_rule(i)
            for j, r in enumerate(at_paper[at_paper.application == app].itertuples()):
                print(f"{label[app].split()[-1] if j == 0 else ''} & {r.model} & {_f(r.closed_form, 6)} & "
                      f"{_f(r.gauss_legendre, 6)} & {_f(r.adaptive, 6)} & {r.gauss_legendre_ms:.0f} & "
                      f"{r.adaptive_ms:.0f} \\\\")
        print("\\bottomrule")
        print("\\multicolumn{7}{l}{\\footnotesize Time: one evaluation of the log-likelihood. Applications 1 "
              "and 2 use the data built from the original data.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_lnl_at_estimates}")
        print("\\end{table}")
        print("")
        # B
        print("\\begin{table}[htbp]\\centering")
        print("\\caption{Re-estimation of N-G and N-N with numerical likelihoods}")
        print("\\begin{tabular}{lllrrrrr}")
        print("\\toprule")
        print("Application & Model & Method & $\\ln L$ & $\\Delta\\ln L$ & $\\max|\\Delta\\theta|$ & "
              "$\\max|\\Delta\\mathrm{eff}|$ & Time (s) \\\\")
        print("\\midrule")
        for i, (app, *_) in enumerate(APPLICATIONS):
            application_rule(i)
            for j, r in enumerate(reestimation[reestimation.application == app].itertuples()):
                dagger = "" if r.converged else "$^\\dagger$"
                difference = r.lnL - r.lnL_closed_form
                print(f"{label[app].split()[-1] if j == 0 else ''} & {r.model} & {r.method}{dagger} & "
                      f"{_f(r.lnL)} & {_e(difference) if abs(difference) < 1e-3 else _f(difference)} & "
                      f"{_e(r.max_abs_diff_theta)} & {_e(r.max_abs_diff_eff)} & {r.seconds:.1f} \\\\")
        print("\\bottomrule")
        print("\\multicolumn{8}{l}{\\footnotesize Differences ($\\Delta$) are from the closed-form "
              "estimates; eff is $E[\\exp(-U)|E=\\varepsilon]$.}\\\\")
        if reestimation.method.str.startswith('Simulation').any():
            print(f"\\multicolumn{{8}}{{l}}{{\\footnotesize Simulation: {draws} pseudorandom draws per "
                  f"observation, seed {seed}.}}\\\\")
        if not reestimation.converged.all():
            print("\\multicolumn{8}{l}{\\footnotesize $^\\dagger$ The optimiser did not report convergence.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_reestimation}")
        print("\\end{table}")
        print("")
        # C: parameter estimates
        for app, *_ in APPLICATIONS:
            print(fronpy.results_table([t_fits[app][t] for t, _ in T_MODELS], fmt='latex',
                                       names=[name for _, name in T_MODELS], model_types=None,
                                       caption=f"Parameter estimates with Student's $t$ noise "
                                               f"({df_label}) -- {label[app]}",
                                       label=f"tab:ext_t_{app}"))
            print("")
        # C: LR tests and comparison with normal noise
        print("\\begin{table}[htbp]\\centering")
        print("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
        print(f"\\caption{{Likelihood ratio tests with Student's $t$ noise ({df_label})}}")
        print("\\begin{tabular}{lllrrr}")
        print("\\toprule")
        print("Application & Alternative & Null & Restriction & LR & $p$-value \\\\")
        print("\\midrule")
        for i, (app, *_) in enumerate(APPLICATIONS):
            application_rule(i)
            for j, (alt, null, restriction) in enumerate(NESTED):
                a, b = t_fits[app][t_of[alt]], t_fits[app][t_of[null]]
                statistic, p = _lr(a, b)
                print(f"{label[app].split()[-1] if j == 0 else ''} & {t_label[t_of[alt]]}{_dagger(a)} & "
                      f"{t_label[t_of[null]]}{_dagger(b)} & {restriction} & {_f(statistic)}\\sym{{{_stars(p)}}} & "
                      f"{_f(p)} \\\\")
        print("\\bottomrule")
        print("\\multicolumn{6}{l}{\\footnotesize $p$-values from $\\chi^2(1)$; "
              "\\sym{*} \\(p<0.10\\), \\sym{**} \\(p<0.05\\), \\sym{***} \\(p<0.01\\)}\\\\")
        if not t_summary.converged.all():
            print("\\multicolumn{6}{l}{\\footnotesize $^\\dagger$ The optimiser did not report convergence.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_t_lr}")
        print("\\end{table}")
        print("")
        print("\\begin{table}[htbp]\\centering")
        print(f"\\caption{{Log-likelihoods with normal and Student's $t$ ({df_label}) noise}}")
        print("\\begin{tabular}{llrrrr}")
        print("\\toprule")
        print("Application & Inefficiency & Normal & Student's $t$ & Difference & $\\sigma_U$ ($t$) \\\\")
        print("\\midrule")
        for i, (app, *_) in enumerate(APPLICATIONS):
            application_rule(i)
            for j, r in enumerate(t_summary[t_summary.application == app].itertuples()):
                dagger = "" if r.converged else "$^\\dagger$"
                print(f"{label[app].split()[-1] if j == 0 else ''} & {r.model.split('-', 1)[1]} & "
                      f"{_f(r.lnL_normal)} & {_f(r.lnL)}{dagger} & {_f(r.lnL - r.lnL_normal)} & "
                      f"{_f(r.sigma_u)} \\\\")
        print("\\bottomrule")
        print("\\multicolumn{6}{l}{\\footnotesize The models are not nested ($\\alpha$ is fixed), so no test "
              "is reported.}\\\\")
        if not t_summary.converged.all():
            print("\\multicolumn{6}{l}{\\footnotesize $^\\dagger$ The optimiser did not report convergence.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_t_lnl}")
        print("\\end{table}")
        print("")
        # D: parameter estimates
        for spec, description in specifications:
            names = ([t_label[t_of[code]] for code, _, _ in PAPER_MODELS] if spec == 'pitt_lee_t'
                     else [name for _, name, _ in PAPER_MODELS])
            print(fronpy.results_table([panel[spec][code] for code, _, _ in PAPER_MODELS], fmt='latex',
                                       names=names, model_types=None,
                                       caption=f"Panel models -- Application 2: {description}",
                                       label=f"tab:ext_panel_{spec}"))
            print("")
        # D: LR tests
        print("\\begin{table}[htbp]\\centering")
        print("\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}")
        print("\\caption{Likelihood ratio tests, panel models -- Application 2}")
        print("\\begin{tabular}{lllrrr}")
        print("\\toprule")
        print("Models & Alternative & Null & Restriction & LR & $p$-value \\\\")
        print("\\midrule")
        groups = [("Battese--Coelli vs Pitt--Lee",
                   [(panel['bc92'][c], panel['pitt_lee'][c], f"BC92 {n}", f"PL {n}", r"$\eta=0$")
                    for c, n, _ in PAPER_MODELS]),
                  ("Pitt--Lee, normal noise",
                   [(panel['pitt_lee'][a], panel['pitt_lee'][b], paper_label[a], paper_label[b], restriction)
                    for a, b, restriction in NESTED]),
                  (f"Pitt--Lee, $t$ noise",
                   [(panel['pitt_lee_t'][a], panel['pitt_lee_t'][b], t_label[t_of[a]], t_label[t_of[b]], restriction)
                    for a, b, restriction in NESTED])]
        any_dagger = False
        for i, (group, tests) in enumerate(groups):
            application_rule(i)
            for j, (a, b, a_name, b_name, restriction) in enumerate(tests):
                statistic, p = _lr(a, b)
                any_dagger |= not (a.converged() and b.converged())
                print(f"{group if j == 0 else ''} & {a_name}{_dagger(a)} & {b_name}{_dagger(b)} & {restriction} & "
                      f"{_f(statistic)}\\sym{{{_stars(p)}}} & {_f(p)} \\\\")
        print("\\bottomrule")
        print("\\multicolumn{6}{l}{\\footnotesize $p$-values from $\\chi^2(1)$; "
              "\\sym{*} \\(p<0.10\\), \\sym{**} \\(p<0.05\\), \\sym{***} \\(p<0.01\\)}\\\\")
        print(f"\\multicolumn{{6}}{{l}}{{\\footnotesize $t$ noise: {df_label}.}}\\\\")
        if any_dagger:
            print("\\multicolumn{6}{l}{\\footnotesize $^\\dagger$ The optimiser did not report convergence.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_panel_lr}")
        print("\\end{table}")
        print("")
        # D: eta and log-likelihoods
        print("\\begin{table}[htbp]\\centering")
        print("\\caption{Log-likelihoods of the panel models, and $\\eta$ in Battese and Coelli (1992) "
              "-- Application 2}")
        print("\\begin{tabular}{lrrrrr}")
        print("\\toprule")
        print(" & \\multicolumn{4}{c}{$\\ln L$} & \\\\")
        print("\\cmidrule(lr){2-5}")
        print(f"Inefficiency & Pooled & Pitt--Lee & BC92 & Pitt--Lee, $t$ noise & $\\eta$ (BC92) \\\\")
        print("\\midrule")
        for code, name, _ in PAPER_MODELS:
            e_hat, e_se = eta(panel['bc92'][code])
            cells = " & ".join(f"{_f(panel[spec][code].lnlikelihood)}{_dagger(panel[spec][code])}"
                               for spec, _ in specifications)
            print(f"{name.split('-', 1)[1]} & {cells} & {_f(e_hat)} ({_f(e_se)}) \\\\")
        print("\\bottomrule")
        print("\\multicolumn{6}{l}{\\footnotesize $W_{it}=\\exp(-\\eta(t-T))w_i$; standard error of $\\eta$ "
              "in parentheses.}\\\\")
        print("\\end{tabular}")
        print("\\label{tab:ext_panel_lnl}")
        print("\\end{table}")

    return dict(paper=paper, reestimated=reestimated, t=t_fits, panel=panel, at_paper_estimates=at_paper,
                reestimation=reestimation, t_summary=t_summary, panel_summary=panel_summary)


def _cli():
    parser = argparse.ArgumentParser(
        prog="python -m fronpy.replication.stead2024_extensions",
        description="Extensions of the Stead (2024) replication: numerical likelihoods, Student's t noise "
                    "and panel models")
    parser.add_argument("--outdir", default=".", help="directory for the output files (default: current directory)")
    parser.add_argument("--tables", default="tables_extensions.tex",
                        help="file name for the LaTeX tables, within OUTDIR (default: tables_extensions.tex)")
    parser.add_argument("--alpha", type=float, default=0.2,
                        help="1/(degrees of freedom) of the Student's t noise (default: 0.2)")
    # For the simulation re-estimates, commented out for now (see main()):
    # parser.add_argument("--draws", type=int, default=1000, help="simulation draws per observation (default: 1000)")
    # parser.add_argument("--seed", type=int, default=0, help="seed for the simulation draws (default: 0)")
    parser.add_argument("--adaptive", action="store_true",
                        help="also re-estimate N-G and N-N by adaptive quadrature (slow)")
    args = parser.parse_args()
    main(outdir=args.outdir, tables=args.tables, alpha=args.alpha, adaptive=args.adaptive)
    print(f"Outputs written to {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    _cli()
