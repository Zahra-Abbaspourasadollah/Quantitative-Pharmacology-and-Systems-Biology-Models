"""
qsp_vitiligo.py

Quantitative systems pharmacology model of follicular reserve and delayed
repigmentation in vitiligo.

Authors: Abbaspourasadollah, Z. and Tavassoly, I.

Contents
--------
The model has two layers and a bridge between them.

  * Mechanistic layer: a 24-state network of melanocytes, follicular
    precursors, the immune response, the topical drug and pigmentation.  Its
    114 parameters are declared and none of them is fitted to a clinical
    endpoint.  The layer is used to generate structural hypotheses.
  * Clinical layer: a reduced response model with eight parameters estimated
    from aggregate clinical counts.  No individual-participant data are used.
  * Bridge: the clinical repair law is fitted to a mechanistic trajectory so
    that the two layers can be compared through a rate and an exponent.
    Equating the rates fixes the follicular density, so the implied density is
    an inference and the exponent is the quantity left for comparison.

The mechanistic parameters must stay independent of the clinical endpoints.
If one of them were tuned to a responder proportion, agreement between the
layers would only restate the fit.

The file also contains the aggregate data, the estimation routines, a virtual
population and the stability analysis of the untreated lesion.

Usage
-----
    python qsp_vitiligo.py            # print the reference numbers
    python qsp_vitiligo.py figures    # write Figures 2-6 into ./figures

    from qsp_vitiligo import *
    ds  = dataset()                   # primary analysis conventions
    r   = fit_repair(nstart=48)       # estimate the five repair parameters
    est = natural(r.x)                # kA, kV, sigma, nu, rho
    pt  = bridge_point(20.736)        # mechanistic rate and exponent at a density
    out = untreated_branches()        # the untreated outcomes of the reserve

Requires numpy and scipy; matplotlib is needed only for the figures.

Reference values
----------------
    composite objective at the optimum     1418.970490441910
    Hessian rank / condition number        5/5, 49.450510
    implied density / k_eff / nu_eff       20.736 / 0.005809 / 0.9364
    preserved branch                       B = 53.38, lambda = -9.94e-03 /d
    depleted plateau                       B = 0.114, drift +5.8e-08 /d
    empty reservoir                        exact equilibrium at B = 0
"""
import copy
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize, least_squares, brentq, fsolve
from scipy.stats import norm

# ==============================================================================
# CLINICAL LAYER  (estimated; equations C1-C11)
# ==============================================================================
#
# Reduced-order response model.  Eight parameters are estimated in this layer:
#
#     k_A, k_V   median repair rates under active treatment and under vehicle
#     sigma      total dispersion of the visit score on the log-rate scale
#     nu         repair exponent
#     rho        correlation between the latent scores of two visits
#     lam90, lam75, hr   first-loss hazards under withdrawal and the multiplier
#                        under continued treatment
#
# No mechanistic rate, drug concentration, follicular density or subtype
# parameter appears in this layer.  The mechanistic layer is compared with it
# only through the bridge.
#
# Estimation coordinates
#     th = [mu_A, log sigma, log nu, mu_V, rho]   (+ logit pi when gated)
# with k = exp(mu)/TREF.  TREF = 168 d is the protocol reference visit.  It is a
# unit constant that fixes where mu is measured from.
#
# Variance decomposition (C4)
# Patient i has log rate   ln(TREF * k_i) = mu + sigma*sqrt(rho)*Z_i
# and the score assessed at visit j is
#     mu + ln(t_j/TREF) + sigma*[sqrt(rho)*Z_i + sqrt(1-rho)*eps_ij]
# with Z_i, eps_ij independent standard normal.  sigma is therefore the total
# dispersion of a visit score, sigma*sqrt(rho) is the between-patient dispersion
# of the log rate, and sigma*sqrt(1-rho) is the within-patient visit component.

TREF = 168.0            # protocol reference visit (days); a unit constant

# Tolerance for collapsing to the nu = 1 (exponential) branch.  The same value
# is used by burden() and Qnu() so that the two cannot disagree about which
# branch a given nu is on -- they are inverse to each other and a mismatch
# would break the hitting-time identity b(Q_nu(h)/k) = 1 - h.
_NU1_TOL = 1e-10


# ----------------------------------------------------------------- repair ---
def burden(t, k, nu):
    """Residual burden b(t) of the repair law  db/dt = -k b^nu,  b(0) = 1  (C1).

    Closed form (C2):
        nu  = 1 :  b = exp(-k t)
        nu != 1 :  b = [1 + (nu-1) k t]^(-1/(nu-1))

    For nu > 1 the burden never reaches zero.  For nu < 1 it reaches zero at
    the finite time t0 = 1/[(1-nu) k] and is held at zero afterwards.

    The power is evaluated as exp(-log1p(x)/(nu-1)), which keeps precision as
    nu approaches 1 and passes smoothly into the exponential limit.
    """
    t = np.asarray(t, float)
    if abs(nu - 1.0) < _NU1_TOL:
        return np.exp(-k * t)
    x = (nu - 1.0) * k * t                     # x > -1 while the burden is positive
    if nu < 1.0:
        # x < 0 here; the burden hits zero exactly when 1 + x = 0.
        alive = x > -1.0
        out = np.zeros_like(t, dtype=float)
        out[alive] = np.exp(-np.log1p(x[alive]) / (nu - 1.0))
        return out
    return np.exp(-np.log1p(x) / (nu - 1.0))


def Qnu(h, nu):
    """Cumulative repair opportunity needed to reach improvement h  (C3).

        Q_nu(h) = int_0^h (1-s)^-nu ds = [(1-h)^(1-nu) - 1] / (nu - 1)

    Q is the quantity that makes the model a probit in log time: a patient is a
    responder at threshold h once k*t >= Q_nu(h), so the response time is
    exactly t = Q_nu(h)/k.  Q is strictly increasing in h and, for h fixed,
    strictly increasing in nu, so nu is identified from the spacing of the
    F-VASI50/75/90 curves and not from their level.

    expm1/log1p keep the difference accurate for small h and for nu near 1.
    """
    if abs(nu - 1.0) < _NU1_TOL:
        return -np.log1p(-h)
    return np.expm1((1.0 - nu) * np.log1p(-h)) / (nu - 1.0)


def logQ(h, nu):
    """ln Q_nu(h); the responder threshold on the log-score scale."""
    return np.log(Qnu(h, nu))


def p_resp(t, mu, sigma, nu, h, pi_gate=0.0):
    """Marginal responder probability at threshold h and time t  (C5).

        P = (1 - pi) * Phi( [mu + ln(t/TREF) - ln Q_nu(h)] / sigma )

    Derivation: responder  <=>  k_i t >= Q_nu(h)
                           <=>  mu - ln TREF + sigma Z + ln t >= ln Q
                           <=>  Z >= c_h(t),
    and P(Z >= c_h) = Phi(-c_h) = Phi(z) with z as written.

    pi_gate is the fraction of patients in whom no repair occurs within the
    analysis window.  A gated patient is never a responder at any threshold or
    visit, so the gate enters as a pure scaling of every response probability.
    pi_gate = 0 recovers the ungated model.
    """
    z = (mu + np.log(t / TREF) - logQ(h, nu)) / sigma
    return (1.0 - pi_gate) * norm.cdf(z)


def c_h(t, mu, sigma, nu, h):
    """Standardised threshold crossing point: responder <=> Z >= c_h  (C5).

    This is the upper-tail cut of the latent visit score.  Everything about the
    selected cohort below is written in terms of c_h, because the selection was
    made on the latent score at one visit and the outcome is read at another.
    """
    return (logQ(h, nu) - mu - np.log(t / TREF)) / sigma


# ------------------------------------------------- selected-cohort copula ---
# The open-label extension cohort consists of participants who had not reached
# F-VASI90 at week 52.  Its week-24 row is therefore conditional on a later
# outcome, and every row needs the joint law of two visit scores.  A Gaussian
# copula with correlation rho is used, which is the correlation implied by the
# shared patient effect in C4.
#
# The integral is over the latent score at the selection visit.  After the
# substitution u = Phi(z) the half-line (-inf, c0] maps onto (0, Phi(c0)] and
# the integrand is smooth and bounded, so 96-node Gauss-Legendre quadrature is
# sufficient (deviation from n = 4000 at most 5.5e-09).
_GL_N = 96
_gl_x, _gl_w = np.polynomial.legendre.leggauss(_GL_N)


def p_selected_multi(t, mu, sigma, nu, hs, rho, t_sel=364.0, h_sel=0.90,
                     pi_gate=0.0, eps=0.0):
    """P(responder at each h in hs, at time t | member of the extension cohort)
    (C6-C9).

    The cohort is a mixture of two strata, because five participants who had
    reached F-VASI90 at week 52 were assigned to it and analysed as observed:

      * a fraction 1-eps selected on not having reached h_sel at t_sel.  Their
        probability is the Gaussian-copula conditional (C7);
      * a fraction eps selected on having reached it.  Their probability is the
        complementary conditional (C8).

    The cohort probability is the mixture of the two (C9).  eps = 0 gives exact
    selection.

    A gated patient is never a responder and is therefore always eligible, so
    the gate reweights the eligible stratum:

        P(eligible) = pi + (1 - pi) * P0,     P0 = Phi(c0),

    and only the ungated part (1-pi) can contribute responders.  The
    misassigned stratum carries no gate factor, because conditioning on
    response at the selection visit already excludes gated patients.

    At t == t_sel the same observation defines eligibility and outcome, so the
    relation is exact truncation (the rho -> 1 limit) and the copula is not
    used.  The function is therefore discontinuous in t at t_sel.
    """
    hs = list(hs)
    c0 = c_h(t_sel, mu, sigma, nu, h_sel)
    P0 = norm.cdf(c0)                       # ungated P(not a responder at selection)
    denom = pi_gate + (1.0 - pi_gate) * P0  # P(eligible), gate included
    if denom <= 0:
        return np.zeros(len(hs))

    if abs(t - t_sel) < 1e-9:
        # ---- exact truncation at the selection visit itself -----------------
        # Eligible stratum:  P(R_h | not R_h_sel) = [P(R_h) - P(R_h_sel)] / [1 - P(R_h_sel)]
        # This holds because the response sets are nested (R_h_sel is contained
        # in R_h for h <= h_sel), so h > h_sel is rejected.
        if any(h > h_sel + 1e-12 for h in hs):
            raise ValueError(
                'p_selected_multi: the same-visit truncation branch assumes nested '
                'thresholds h <= h_sel (got h_sel=%g, hs=%s). Reaching the harder '
                'threshold implies reaching the easier one; for h > h_sel the '
                'eligible stratum is empty and the formula below is not the right '
                'conditional.' % (h_sel, hs))
        p0 = p_resp(t_sel, mu, sigma, nu, h_sel, pi_gate)
        p_el = np.array([(p_resp(t, mu, sigma, nu, h, pi_gate) - p0)
                         / max(1.0 - p0, 1e-12) for h in hs])
        # A week-52 F-VASI90 responder is automatically an F-VASI75 responder,
        # so the misassigned stratum responds with probability 1 at h <= h_sel.
        p_mis = np.ones(len(hs))
        return (1.0 - eps) * p_el + eps * p_mis

    # ---- Gaussian-copula branch -----------------------------------------
    # joint = P(Z_t >= c_h, Z_sel < c0)
    #       = int_{-inf}^{c0} phi(z) * P(Z_t >= c_h | Z_sel = z) dz
    # with Z_t | Z_sel = z  ~  N(rho z, 1 - rho^2).
    u = 0.5 * P0 * (_gl_x + 1.0)            # substitute u = Phi(z) on (0, P0]
    z = norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
    r = min(max(rho, 0.0), 0.999999)        # keep the conditional variance positive
    s = np.sqrt(max(1.0 - r * r, 1e-15))
    out = []
    for h in hs:
        ch = c_h(t, mu, sigma, nu, h)
        joint = 0.5 * P0 * np.sum(_gl_w * norm.cdf((r * z - ch) / s))
        # eligible stratum: only ungated patients can respond, over P(eligible)
        p_el = (1.0 - pi_gate) * joint / denom
        # misassigned stratum: P(R_h, R_sel) / P(R_sel), ungated by construction
        p_mis = (norm.cdf(-ch) - joint) / (1.0 - P0) if (1.0 - P0) > 1e-12 else 1.0
        out.append((1.0 - eps) * p_el + eps * min(max(p_mis, 0.0), 1.0))
    return np.array(out)


def p_selected(t, mu, sigma, nu, h, rho, t_sel=364.0, h_sel=0.90, pi_gate=0.0, eps=0.0):
    """Scalar form of p_selected_multi."""
    return float(p_selected_multi(t, mu, sigma, nu, [h], rho, t_sel, h_sel, pi_gate, eps)[0])


def block_eps(n_misassigned, n_block):
    """Conditional misassignment fraction of a block with denominator n_block.

    The primary analysis uses eps = 5/221 (the week-52 denominator) for all
    three extension visits, whose denominators are 222, 221 and 177.  Supplying
    block_eps(5, n) for each block changes the week-104 selected probabilities
    by at most 0.28 percentage points.
    """
    return float(n_misassigned) / float(n_block)


# ---------------------------------------------------------- maintenance ----
def maintenance_S(t, lam90, lam75, hr, on_treatment):
    """Nested first-loss survival  (C10):  S90 = exp(-lam90 f t), S75 = exp(-lam75 f t),
    with f = hr on continued treatment and f = 1 after withdrawal.

    First loss is the first time the participant drops below the stated
    threshold.  Losing F-VASI90 is at least as easy as losing F-VASI75, so the
    hazards are nested, lam90 >= lam75, and S90 <= S75 at every t.  The common
    multiplier hr summarises the four one-year Kaplan-Meier estimates jointly
    and is not the Cox hazard ratio for relapse reported by the trial.
    """
    f = hr if on_treatment else 1.0
    return np.exp(-lam90 * f * t), np.exp(-lam75 * f * t)


def maintenance_states(t, lam90, lam75, hr, on_treatment):
    """Three-state occupancy  (C11): (H, M, L) = (no loss, lost 90 not 75, lost 75).

    H = S90, M = S75 - S90, L = 1 - S75.  The three sum to 1, and M >= 0
    requires the nesting lam90 >= lam75 imposed in fit_maint.
    """
    f = hr if on_treatment else 1.0
    l90, l75 = lam90 * f, lam75 * f
    H = np.exp(-l90 * t)
    S75 = np.exp(-l75 * t)
    return H, S75 - H, 1.0 - S75

# ==============================================================================
# AGGREGATE CLINICAL DATA  (aggregate counts only)
# ==============================================================================
#
# No individual-patient data.  Every count below is an aggregate taken from the
# source listed for its block in SOURCES.
#
# Two analysis choices are set here:
#
# denominator
#     'observed'  observed-case denominators (primary analysis).
#     'fixed'     fixed-denominator non-responder sensitivity: every visit of a
#                 stream is given the largest denominator of that stream and the
#                 added, unobserved outcomes are placed in the lowest category.
#                 This is one assumption about missing outcomes and not a bound,
#                 since missing participants could also respond at a higher rate.
#
# extension
#     How the five participants who had reached F-VASI90 at week 52 but were
#     assigned to the open-label extension cohort (Harris et al., 2026) are
#     handled.
#     'mixture'            (primary) counts as reported; a fraction eps = 5/221
#                          of the cohort are week-52 F-VASI90 responders and the
#                          rest are selected on week-52 F-VASI90 non-response.
#     'as_published'       counts as reported, exact selection assumed (eps = 0).
#     'w52_only'           remove the five from the week-52 row only (63/216).
#     'bracket_resp'       remove five responders from every visit and threshold.
#     'bracket_nonresp'    remove five non-responders at week 24, the five at
#                          week 52, and assume they were not assessed at week 104.
#     'omit_w52'           drop the week-52 extension row.

PARENT = [
    dict(tag='Active W24', t=168.0, arm='A', n=394,
         thr=[0.50, 0.75, 0.90], counts=[190, 82, 58, 64]),
    dict(tag='Active W52', t=364.0, arm='A', n=350,
         thr=[0.50, 0.75, 0.90], counts=[89, 85, 70, 106]),
]
SELECTED = [
    dict(tag='Selected OLE W24',  t=168.0, n=222, thr=[0.75], counts=[182, 40]),
    dict(tag='Selected OLE W52',  t=364.0, n=221, thr=[0.75], counts=[153, 68]),
    dict(tag='Selected OLE W104', t=728.0, n=177, thr=[0.75, 0.90], counts=[60, 57, 60]),
]
N_MISASSIGNED = 5          # week-52 F-VASI90 responders in the extension cohort
N_RANDOMISED_ACTIVE = 443  # intention-to-treat active arm, TRuE-V1 + TRuE-V2
VEHICLE = [
    dict(tag='TRuE-V1 vehicle W24', t=168.0, n=109,
         thr=[0.50, 0.75, 0.90], p=[0.169, 0.074, 0.022],
         lo=[0.093, 0.022, 0.000], hi=[0.246, 0.126, 0.051]),
    dict(tag='TRuE-V2 vehicle W24', t=168.0, n=109,
         thr=[0.50, 0.75, 0.90], p=[0.209, 0.114, 0.013],
         lo=[0.129, 0.052, 0.000], hi=[0.289, 0.177, 0.038]),
]
MAINT = [
    dict(tag='Withdrawal', on=False, n=56, t=364.0,
         S=[0.240, 0.650], lo=[0.068, 0.491], hi=[0.468, 0.770]),   # [S90, S75]
    dict(tag='Continued',  on=True,  n=55, t=364.0,
         S=[0.737, 0.843], lo=[0.587, 0.711], hi=[0.839, 0.918]),
]
# Retrospective phase 2 subsets, never used in estimation.
PHASE2 = [
    dict(study='Phase 2 dose-ranging', t=168.0, h=0.75, k=4,  n=11),
    dict(study='Phase 2 dose-ranging', t=168.0, h=0.90, k=3,  n=11),
    dict(study='Phase 2 dose-ranging', t=364.0, h=0.75, k=6,  n=10),
    dict(study='Phase 2 dose-ranging', t=364.0, h=0.90, k=4,  n=10),
    dict(study='Phase 2 mechanism-of-action', t=168.0, h=0.75, k=8,  n=20),
    dict(study='Phase 2 mechanism-of-action', t=168.0, h=0.90, k=4,  n=20),
    dict(study='Phase 2 mechanism-of-action', t=364.0, h=0.75, k=14, n=19),
    dict(study='Phase 2 mechanism-of-action', t=364.0, h=0.90, k=9,  n=19),
]
SOURCES = {
    'parent':   'Wolkerstorfer et al., ISPOR Europe 2023, poster PCR256 '
                '(paired VNS and F-VASI assessments; post hoc subset of the 443 '
                'randomised active-arm participants)',
    'selected': 'Harris et al., Br J Dermatol 2026;194:591-593 (observed data)',
    'vehicle':  'Rosmarin et al., N Engl J Med 2022;387:1445-1455, Supplementary '
                'Table S2 (multiple-imputation estimates)',
    'maint':    'Harris et al., Br J Dermatol 2026;194:971-973 (Kaplan-Meier estimates)',
    'phase2':   'Phase 2 posters (post hoc subsets)',
}
DENOMINATORS = ('observed', 'fixed')
EXTENSIONS = ('mixture', 'as_published', 'w52_only', 'bracket_resp',
              'bracket_nonresp', 'omit_w52')


def dataset(denominator='observed', extension='mixture'):
    """Assemble the calibration data under the named analysis conventions."""
    assert denominator in DENOMINATORS and extension in EXTENSIONS
    par, sel = copy.deepcopy(PARENT), copy.deepcopy(SELECTED)
    eps, m = 0.0, N_MISASSIGNED
    if extension == 'mixture':
        eps = m / 221.0
    elif extension == 'w52_only':
        sel[1]['counts'] = [153, 68 - m]; sel[1]['n'] = 221 - m
    elif extension == 'bracket_resp':
        sel[0]['counts'] = [182, 40 - m]; sel[0]['n'] = 222 - m
        sel[1]['counts'] = [153, 68 - m]; sel[1]['n'] = 221 - m
        sel[2]['counts'] = [60, 57, 60 - m]; sel[2]['n'] = 177 - m
    elif extension == 'bracket_nonresp':
        sel[0]['counts'] = [182 - m, 40]; sel[0]['n'] = 222 - m
        sel[1]['counts'] = [153, 68 - m]; sel[1]['n'] = 221 - m
    elif extension == 'omit_w52':
        sel = [b for b in sel if b['tag'] != 'Selected OLE W52']
    if denominator == 'fixed':
        for blocks in (par, sel):
            N = max(b['n'] for b in blocks)
            for b in blocks:
                b['counts'][0] += N - b['n']; b['n'] = N
    return dict(parent=par, selected=sel, vehicle=copy.deepcopy(VEHICLE),
                maint=copy.deepcopy(MAINT), eps=eps,
                denominator=denominator, extension=extension)


def missing_bounds(k, n, N):
    """Bounds on a response fraction in a common cohort of size N when k of the n
    assessed responded: all missing fail, all missing respond."""
    return k / N, (k + N - n) / N


def nested_cov(p, se):
    """Working covariance for nested indicators: C_ij = min(p_i,p_j) - p_i p_j,
    converted to a correlation and rescaled by the reported marginal SEs."""
    p = np.asarray(p, float); se = np.asarray(se, float)
    C = np.minimum.outer(p, p) - np.outer(p, p)
    d = np.sqrt(np.maximum(np.diag(C), 1e-12))
    R = C / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R * np.outer(se, se)


def vehicle_se(blk):
    """SE from interval width/3.92; intervals truncated at zero use the
    untruncated upper half-width/1.96."""
    out = []
    for p, lo, hi in zip(blk['p'], blk['lo'], blk['hi']):
        out.append((hi - p) / 1.96 if lo <= 0.0 else (hi - lo) / 3.92)
    return np.array(out)


def cloglog(S):
    return np.log(-np.log(np.clip(S, 1e-12, 1 - 1e-12)))


def maint_z_se(blk):
    """z = log(-log S); SE from the cloglog-transformed interval."""
    z = cloglog(np.array(blk['S'], float))
    se = (cloglog(np.array(blk['lo'])) - cloglog(np.array(blk['hi']))) / 3.92
    return z, np.abs(se)

# ==============================================================================
# COMPOSITE OBJECTIVE AND ESTIMATION
# ==============================================================================
#
# J_repair is a composite (pseudo-) objective and not a log-likelihood:
#
#   * The two parent blocks (Active W24, n=394; Active W52, n=350) are the same
#     active-arm participants seen at two visits, and the three extension blocks
#     (n=222, 221, 177) are the same cohort seen at three visits.  Each block is
#     entered as an independent multinomial, so within-patient information is
#     counted about twice in the parent stream and three times in the extension
#     stream.
#   * The vehicle term is a Gaussian quadratic form on multiple-imputation
#     percentages, i.e. a summary-statistic penalty.
#
# For this reason no interval, standard error or likelihood-ratio statistic is
# derived from the Hessian of J.  conditioning() returns the Hessian only as an
# identifiability diagnostic (rank and condition number).  Uncertainty is
# obtained from a patient-level parametric bootstrap, which resamples whole
# virtual patients with one shared latent Z and independent visit innovations
# and therefore respects the dependence between visits.

# Estimation coordinates.  sigma and nu are estimated on the log scale because
# both are positive and span an order of magnitude; rho is estimated directly
# because it is bounded in [0,1) and the objective is flat in it near 0.
LAB = ['muA', 'log_sigma', 'log_nu', 'muV', 'rho', 'logit_pi']
X0 = np.array([0.0, np.log(1.4), np.log(1.5), np.log(0.22), 0.66])
LO = np.array([-4., -2., -3., -6., 0.0])     # box for the random starts;
HI = np.array([4., 2., 2., 2., 0.999])       # Nelder-Mead may leave it
DEFAULT = dataset()

# Smallest category probability admitted before renormalisation.  It acts on
# the nested probabilities, so the disjoint categories still sum to one.
_PFLOOR = 1e-12


def unpack(th, gated):
    """Estimation coordinates -> natural scale.  pi is 0 unless the gate is on."""
    muA, ls, ln, muV, rho = th[:5]
    pi = 1.0 / (1.0 + np.exp(-th[5])) if gated else 0.0
    return muA, np.exp(ls), np.exp(ln), muV, rho, pi


def natural(th, gated=False):
    """Reporting view of a parameter vector: rates per day, not log-medians."""
    muA, sig, nu, muV, rho, pi = unpack(th, gated)
    return dict(kA=float(np.exp(muA) / TREF), kV=float(np.exp(muV) / TREF),
                sigma=float(sig), nu=float(nu), rho=float(rho), pi=float(pi))


def cat_probs(p, floor=_PFLOOR):
    """Nested responder probabilities (decreasing in h) -> disjoint categories.

    Input  p  = [P(>=h1), P(>=h2), ...] with h1 < h2 < ... (so p is decreasing).
    Output    = [1-p0, p0-p1, ..., p_{m-2}-p_{m-1}, p_{m-1}],
    the probabilities of the disjoint F-VASI bands the counts are reported in.

    If any category falls below the floor, the nested probabilities are clipped
    into [floor, 1], made monotone with a running minimum and differenced, and
    the result is renormalised so that it remains a probability vector.
    """
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    raw = np.array([1.0 - p[0]] + [p[i] - p[i + 1] for i in range(len(p) - 1)] + [p[-1]])
    if raw.min() >= floor:
        return raw
    q = np.minimum.accumulate(np.clip(p, floor, 1.0))
    out = np.array([1.0 - q[0]] + [q[i] - q[i + 1] for i in range(len(q) - 1)] + [q[-1]])
    out = np.maximum(out, floor)
    return out / out.sum()


def J_repair(th, gated=False, blocks=None, ds=None, drop=()):
    """Negative composite log-objective of the five (or six) repair parameters.

    blocks  subset of {'parent', 'selected', 'vehicle'} to include.
    drop    tags of individual visit rows to leave out (temporal hold-out).

    Infeasible parameters return 1e12, so a derivative-free search that leaves
    the feasible set stalls there and is excluded from the convergence count.
    """
    ds = ds or DEFAULT
    muA, sig, nu, muV, rho, pi = unpack(th, gated)
    if not (sig > 0 and nu > 0 and 0.0 <= rho < 1.0):
        return 1e12
    use = blocks if blocks is not None else ('parent', 'selected', 'vehicle')
    J = 0.0

    # --- parent active arm: multinomial over the nested F-VASI bands ---------
    if 'parent' in use:
        for b in ds['parent']:
            if b['tag'] in drop:
                continue
            pr = cat_probs([p_resp(b['t'], muA, sig, nu, h, pi) for h in b['thr']])
            J -= np.sum(np.array(b['counts']) * np.log(pr))

    # --- extension cohort: same, but through the selection copula ------------
    # ds['eps'] carries the misassignment weight of the analysis convention.
    if 'selected' in use:
        for b in ds['selected']:
            if b['tag'] in drop:
                continue
            pr = cat_probs(p_selected_multi(b['t'], muA, sig, nu, b['thr'], rho,
                                              pi_gate=pi, eps=ds['eps']))
            J -= np.sum(np.array(b['counts']) * np.log(pr))

    # --- vehicle arm: Gaussian summary ---------------------------------------
    # The vehicle values are multiple-imputation percentages with confidence
    # intervals.  They are entered as a correlated normal summary with the
    # working covariance of nested indicators, since converting them to counts
    # would assume a sample size that the imputation does not have.
    if 'vehicle' in use:
        for b in ds['vehicle']:
            if b['tag'] in drop:
                continue
            se = b.get('se', None)
            se = vehicle_se(b) if se is None else np.asarray(se)
            Cv = nested_cov(b['p'], se)
            r = np.array([p_resp(b['t'], muV, sig, nu, h, pi) for h in b['thr']]) \
                - np.array(b['p'])
            J += 0.5 * r @ np.linalg.solve(Cv, r)
    return float(J)


# ------------------------------------------------------------ maintenance ---
def _maint_design(ds):
    """GLS design for the four one-year Kaplan-Meier estimates.

    Rows are ordered (withdrawal-90, withdrawal-75, continued-90, continued-75)
    and the coordinates are b = (log 364*lam90_off, log 364*lam75_off, log hr),
    so that on the complementary log-log scale z = log(-log S) the model is
    linear, z = X b.  The design has rank 3 with 4 observations.

    The covariance is block diagonal by cohort, because the withdrawal and
    continued cohorts are different participants.  Within a cohort it is the
    covariance of nested indicators, min(p_i,p_j) - p_i p_j, converted to a
    correlation and rescaled by the cloglog-scale SEs.
    """
    X = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., 1.], [0., 1., 1.]])
    z, se = [], []
    for blk in ds['maint']:
        if 'z' in blk:
            zz, ss = np.asarray(blk['z']), np.asarray(blk['se'])
        else:
            zz, ss = maint_z_se(blk)
        z += list(zz); se += list(ss)
    z = np.array(z); se = np.array(se)
    Cm = np.zeros((4, 4))
    for i, blk in enumerate(ds['maint']):
        Cm[2*i:2*i+2, 2*i:2*i+2] = nested_cov([1 - blk['S'][0], 1 - blk['S'][1]],
                                                se[2*i:2*i+2])
    return X, z, Cm


def J_maint(bm, ds=None):
    """GLS objective on the log cumulative hazards; bm = (log 364 l90, log 364 l75, log hr)."""
    X, z, Cm = _maint_design(ds or DEFAULT)
    r = X @ bm - z
    return float(0.5 * r @ np.linalg.solve(Cm, r))


def fit_maint(ds=None):
    """Estimate (lam90_off, lam75_off, hr).

    The objective is quadratic.  Nelder-Mead is used for consistency with the
    repair fit.  If the unconstrained fit violates the nesting lam90 >= lam75,
    the problem is solved again with that inequality imposed.  With the present
    data the constraint is inactive.
    """
    ds = ds or DEFAULT
    X, z, Cm = _maint_design(ds)
    res = minimize(J_maint, np.array(list(z[:2]) + [np.log(0.3)]), args=(ds,),
                   method='Nelder-Mead',
                   options=dict(xatol=1e-12, fatol=1e-14, maxiter=40000, maxfev=40000))
    b = res.x
    if b[0] < b[1]:
        con = ({'type': 'ineq', 'fun': lambda v: v[0] - v[1]},)
        b = minimize(J_maint, b, args=(ds,), method='SLSQP', constraints=con,
                     options=dict(maxiter=2000, ftol=1e-14)).x
    l90, l75, hr = np.exp(b[0]) / 364.0, np.exp(b[1]) / 364.0, np.exp(b[2])
    return dict(lam90_off=float(l90), lam75_off=float(l75), hazard_ratio=float(hr),
                J=J_maint(b, ds), b=[float(v) for v in b],
                constraint_active=bool(res.x[0] < res.x[1]))


# -------------------------------------------------------------- estimation ---
def _nm(f, s, tight=True):
    """Nelder-Mead, restarted once from its own result.

    The restart rebuilds a simplex that may have collapsed along one direction.
    """
    r = minimize(f, s, method='Nelder-Mead',
                 options=dict(xatol=1e-10, fatol=1e-12, maxiter=8000, maxfev=8000))
    if tight:
        r = minimize(f, r.x, method='Nelder-Mead',
                     options=dict(xatol=1e-12, fatol=1e-14, maxiter=8000, maxfev=8000))
    return r


def fit_repair(gated=False, blocks=None, nstart=48, seed=20261011, ds=None, drop=(),
               fixed_pi=None, x0=None):
    """Multi-start derivative-free fit of the repair parameters.

    fixed_pi  hold the gate fraction at this value and estimate the other five
              (used by the gate profile and the descriptive screen).
    Returns the scipy result, with .x in estimation coordinates (logit pi
    appended when the gate is on) and .nconv, the number of starts that reached
    the best objective to within 1e-6.

    LO..HI is the box from which the random starts are drawn.  It is not a
    constraint: Nelder-Mead is unbounded, and a start that leaves the feasible
    region stalls at the constant 1e12 returned by J_repair and is not counted
    in nconv.
    """
    rng = np.random.default_rng(seed)
    free_gate = gated and fixed_pi is None
    lp = None
    if fixed_pi is not None:
        lp = np.log(fixed_pi / (1 - fixed_pi)) if fixed_pi > 0 else -40.0
    base = X0 if x0 is None else np.asarray(x0, float)[:5]
    lo, hi = LO, HI
    if free_gate:
        base = np.append(base, -2.0); lo = np.append(LO, -8.0); hi = np.append(HI, 4.0)

    def f(v):
        th = np.append(v, lp) if lp is not None else v
        return J_repair(th, gated or lp is not None, blocks, ds, drop)

    best, vals = None, []
    for i in range(nstart):
        s = base if i == 0 else lo + rng.random(len(lo)) * (hi - lo)
        try:
            r = _nm(f, s)
        except Exception:
            continue
        if np.isfinite(r.fun):
            vals.append(r.fun)
            if best is None or r.fun < best.fun:
                best = r
    best.nconv = int(np.sum(np.array(vals) < best.fun + 1e-6))
    best.nstart = nstart
    if lp is not None:
        best.x = np.append(best.x, lp)
    return best


def conditioning(th, gated=False, blocks=None, ds=None, drop=(), rel=1e-4):
    """Numerical Hessian of the composite objective at th.

    Returns eigenvalues (ascending), condition number and numerical rank.

    The Hessian is used only as an identifiability diagnostic.  Because J
    counts overlapping visits more than once, it is not Fisher information and
    no interval is computed from it.  A rank below n means that the data subset
    does not determine all the repair parameters.
    """
    n = 5 + (1 if gated else 0)
    th = np.asarray(th, float)[:n]
    h = np.maximum(np.abs(th), 1.0) * rel
    f = lambda v: J_repair(v, gated, blocks, ds, drop)
    H = np.zeros((n, n))
    f0 = f(th)
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n); e_j = np.zeros(n); e_i[i] = h[i]; e_j[j] = h[j]
            if i == j:
                H[i, i] = (f(th + e_i) - 2 * f0 + f(th - e_i)) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (f(th + e_i + e_j) - f(th + e_i - e_j)
                                     - f(th - e_i + e_j) + f(th - e_i - e_j)) / (4 * h[i] * h[j])
    ev = np.linalg.eigvalsh(H)
    rank = int(np.sum(ev > 1e-8 * ev[-1]))
    return dict(eig=[float(v) for v in ev], cond=float(ev[-1] / max(ev[0], 1e-300)),
                rank=rank, n=n,
                note='Hessian of a composite objective: identifiability diagnostic only, '
                     'not Fisher information; no interval is derived from it.')


def fit_fast(ds=None, x0=None, gated=False, fixed_pi=None, drop=(), blocks=None, free=None):
    """Single-start bounded quasi-Newton fit followed by a Nelder-Mead polish.

    Used for resampled data sets, where the start is the estimate from the real
    data and a full 48-start search would be wasteful.  `free` lists which of
    the five repair coordinates are estimated; the rest stay at x0.
    """
    lp = None
    if fixed_pi is not None:
        lp = np.log(fixed_pi / (1 - fixed_pi)) if fixed_pi > 0 else -40.0
    free_gate = gated and fixed_pi is None
    base = np.array(X0 if x0 is None else np.asarray(x0, float)[:5], float)
    idx = list(range(5)) if free is None else list(free)
    lo = [LO[i] for i in idx]; hi = [HI[i] for i in idx]
    s = [min(max(base[i], LO[i] + 1e-6), HI[i] - 1e-6) for i in idx]
    if free_gate:
        g0 = x0[5] if (x0 is not None and len(x0) > 5) else -3.0
        s.append(min(max(g0, -11.5), 3.5)); lo.append(-12.0); hi.append(4.0)

    def full(v):
        th = base.copy(); th[idx] = v[:len(idx)]
        if free_gate: th = np.append(th, v[-1])
        elif lp is not None: th = np.append(th, lp)
        return th

    f = lambda v: J_repair(full(v), gated or lp is not None, blocks, ds, drop)
    r = minimize(f, np.array(s), method='L-BFGS-B', bounds=list(zip(lo, hi)),
                 options=dict(maxiter=500, ftol=1e-13, gtol=1e-9))
    r2 = minimize(f, r.x, method='Nelder-Mead',
                  options=dict(xatol=1e-9, fatol=1e-11, maxiter=3000, maxfev=3000))
    best = r2 if r2.fun <= r.fun else r
    best.x = full(best.x)
    return best

# ==============================================================================
# MECHANISTIC LAYER  (declared, 24 states; equations A1-A13, M1-M24)
# ==============================================================================
#
# The mechanistic network.  Auxiliary equations are tagged A1-A13 and state
# equations M1-M24.  No parameter of this layer is fitted to a clinical
# endpoint; the clinical layer is estimated separately and the two are compared
# only through the bridge.
#
# State vector (order fixed by NAMES)
#   Ms, Mr    susceptible / resistant epidermal melanocytes      cells mm^-2
#   Bs, Br    susceptible / resistant follicular precursors      cells mm^-2
#   Mb        melanoblasts in transit                            cells mm^-2
#   R         oxidative stress index (1 = normal skin)
#   H         damage-associated molecular patterns
#   Dc        activated dendritic cells
#   Tn        melanocyte-reactive CD8 clone, draining node       cells
#   Te, Trm   lesional effector / resident memory T cells        cells mm^-2
#   G         interferon-gamma
#   C9, C10   CXCL9, CXCL10
#   L15       IL-15
#   P         keratinocyte phospho-STAT1
#   N         neurogenic tone
#   Adh       melanocyte adhesion index (1 = intact)
#   Asc       surface drug depot                                 ug cm^-2
#   Cve,Cde,Cpl  viable epidermis / dermis / plasma drug         nM
#   Pig       pigmented fraction (0-1)
#   A         lesion area                                        mm^2
#
# Conventions
# * The composition ratios Bs/(Bs+Br) and Ms/(Ms+Mr) are undefined when both
#   pools are empty and are assigned the value 0 there.  This is a boundary
#   convention.  It has no effect on the dynamics, because at Bs+Br = 0 the
#   melanoblast influx is zero (cover(0) = 0, so Mcap = 0 and room = 0).
# * An empty reservoir is an invariant state only when the lesion front is fixed
#   (vf = 0).  An advancing front carries unaffected follicles into the lesion
#   (M3, M4: g(phi B0 - Bs)), so d(Bs+Br)/dt = g B0 > 0 at Bs = Br = 0.
# * Activation seeds melanoblasts without consuming the reservoir unless
#   s_sym > 0.  s_sym = 0 treats activation as an asymmetric, self-renewing
#   division.  This assumption determines whether low reserve leads to late
#   repigmentation or to none, and the clinical endpoints used here do not
#   constrain it.
# * Dosing is applied as a constant stream at the daily-average rate (M19).  The
#   twice-daily schedule is available through simulate_dosed().
# * The reference state is solved numerically.
# * Simulation switches (not model parameters): 'dosing', 'clampB', 't_on',
#   't_off', 'uvb_on', 'uvb_off' and 'pig_advect'.
#
# Implementation notes
# 1. Non-negativity projection.  rhs() begins with x = max(x, 0).  The field is
#    then defined everywhere, but it is constant in x_i for x_i < 0 and its
#    Jacobian is discontinuous across every face x_i = 0.  A Jacobian column
#    taken at a state that sits at zero is therefore one-sided.  In the
#    stability analysis these directions are treated as invasion exponents.
# 2. Pigment and the advancing front (switch 'pig_advect').  Every per-area
#    density receives the dilution/influx term g*(X_in - X): Ms, Mr, Bs, Br
#    take X_in from unaffected skin, and Mb, Te, Trm take X_in = 0.  Pig does
#    not receive this term by default.  With the switch on, the term
#    dPig += g*(cover(B0) - Pig) is added.  For the nonsegmental reference
#    lesion (B = 21, 104 weeks, vf = 0.001) the effect on improvement at week
#    104 is 0.006 percentage points.  The front velocity of the segmental
#    phenotype is 140 times larger (vf = 0.140), and the effect has not been
#    evaluated for that phenotype.

NAMES = ['Ms','Mr','Bs','Br','Mb','R','H','Dc','Tn','Te','Trm','G','C9','C10',
         'L15','P','N','Adh','Asc','Cve','Cde','Cpl','Pig','A']
IDX = {n: i for i, n in enumerate(NAMES)}

UNITS = {
 'Ms':'cells mm^-2','Mr':'cells mm^-2','Bs':'cells mm^-2','Br':'cells mm^-2',
 'Mb':'cells mm^-2','R':'dimensionless (1 = normal skin)','H':'a.u.',
 'Dc':'a.u.','Tn':'cells (nodal clone)','Te':'cells mm^-2','Trm':'cells mm^-2',
 'G':'a.u.','C9':'a.u.','C10':'a.u.','L15':'a.u.','P':'a.u.',
 'N':'dimensionless','Adh':'dimensionless (1 = intact)','Asc':'ug cm^-2',
 'Cve':'nM','Cde':'nM','Cpl':'nM','Pig':'dimensionless (0-1)','A':'mm^2'}


def default_params():
    p = {}
    p['M0']=1200.0; p['B0']=60.0; p['B0ref']=60.0
    p['phi']=0.90; p['kappa_av']=1.00; p['nu_n']=0.60
    p['KRx']=0.55; p['rho0']=0.15; p['dR']=2.0; p['kR0']=2.0
    p['kRmos']=0.70; p['kRN']=0.80; p['kRG']=0.60; p['KRG']=6.0
    p['kH']=1.0; p['nR']=3.0; p['kHk']=0.0025; p['dH']=1.0
    p['kD']=1.0; p['KH']=0.50; p['dD']=0.30
    p['sT']=0.02; p['kexp']=0.060; p['Dc_sys']=0.98; p['Tnmax']=100.0; p['dTn']=0.035
    p['khom']=0.30; p['KC']=60.0; p['gamma']=0.55
    p['rho_react']=0.15; p['Kreact']=4.0; p['kconv']=0.030; p['dTe']=0.150
    p['dTrm0']=0.035; p['phis']=9.0; p['KL15']=8.0; p['eta']=0.60; p['Tmax']=150.0
    p['qG']=15.0; p['omega']=0.70; p['Kag']=300.0; p['qG0']=0.25; p['dG']=30.0
    p['kP']=20.0; p['KG']=4.0; p['nG']=2.0; p['dP']=20.0
    p['q9']=800.0; p['d9']=8.0; p['q10']=600.0; p['q10H']=800.0; p['d10']=8.0
    p['qL']=12.0; p['aL']=2.5; p['KLR']=1.5; p['dL']=1.5
    p['kcyt']=0.020; p['Ksat']=20.0; p['vis0']=0.25
    p['xi0']=0.02; p['xi1']=0.35; p['Kxi']=8.0
    p['muB']=0.300; p['epsB']=0.08; p['Kpriv']=3.0; p['nPriv']=3.0; p['mumb']=0.70
    p['kapo']=0.0020; p['Kapo']=2.2; p['napo']=4.0; p['kdet']=0.025
    p['kadh']=0.10; p['kmmp']=0.35; p['KPa']=0.35; p['kros']=0.030
    p['kact']=0.0200; p['aamp']=8.0; p['Kreg']=8.7908; p['U']=1.0
    # Share of activation events that consume the activated stem cell (symmetric
    # differentiative division).  At 0 every activation is an asymmetric
    # self-renewing division and the reservoir is not drained by activation.
    p['s_sym']=0.0
    p['rB']=0.02; p['Ball']=8.0; p['nAll']=3.0
    p['kdiff']=0.110; p['pMb']=0.260; p['Bcov']=26.0; p['dMb']=0.010
    p['tauN']=30.0; p['taupig']=75.0; p['Kpig']=0.3149; p['npig']=2.0
    p['Bmin_pig']=2.0
    p['vf']=0.001; p['KTn']=15.0; p['nTn']=4.0; p['Afield']=2.0e5
    p['dose_amt']=23.7; p['freq']=2.0; p['adherence']=0.85
    p['t_on']=1e9; p['t_off']=1e9
    # 'continuous' applies the dose as a constant stream at the daily-average
    # rate (M19).  'bolus' applies the twice-daily schedule as discrete
    # applications through simulate_dosed().
    p['dosing']='continuous'
    # Simulation switch: hold the follicular reservoir fixed (used only to
    # pre-equilibrate a lesion to an imposed reservoir density).
    p['clampB']=False
    # 'pig_advect' is not set here.  It is an optional diagnostic switch (see
    # implementation note 2 above) that rhs() reads with
    # p.get('pig_advect', False), so the declared set stays at 114 parameters
    # and six simulation switches.  To use it:
    #     p = phenotype('NSV', 'face'); p['pig_advect'] = True
    p['kpen']=0.050; p['kloss']=0.850; p['hve']=0.010; p['hde']=0.150
    p['kved']=60.0; p['kdev']=0.60; p['kabs']=20.0
    p['Atreat']=1500.0; p['Vpl']=75.0; p['CL']=528.0; p['MW']=306.4
    p['fu_skin']=0.15; p['IC50']=250.0; p['IC50_15']=700.0
    p['uvb_boost']=0.0; p['uvb_on']=1e9; p['uvb_off']=1e9
    return p


def phenotype(kind, site='face'):
    p = default_params()
    if kind.upper() == 'HEALTHY':
        p.update(phi=0.0, kappa_av=0.0, nu_n=0.0, kRmos=0.0, dTn=0.050, Afield=5000.0)
    elif kind.upper() == 'SV':
        p.update(phi=0.97, kappa_av=1.00, nu_n=0.60, kRmos=1.60, dTn=0.050,
                 kexp=0.140, Dc_sys=0.0, epsB=1.00, Afield=5000.0, vf=0.140)
    elif kind.upper() == 'NSV':
        p.update(phi=1.00, kappa_av=0.30, nu_n=0.0, kRmos=0.70, dTn=0.035,
                 kexp=0.060, Dc_sys=0.98, epsB=0.08, Afield=2.0e5, vf=0.001)
    else:
        raise ValueError(kind)
    if site == 'face':
        p.update(U=1.00, B0=60.0, B0ref=60.0)
    else:
        p.update(U=0.30, B0=25.0, B0ref=25.0)
    return p


def hill(x, K, n):
    xn = np.maximum(x, 0.0) ** n
    return xn / (K ** n + xn)


def cover(B, p):
    """Attainable pigmented fraction, normalised to site-normal density."""
    num = 1.0 - np.exp(-np.maximum(B, 0.0) / p['Bcov'])
    den = 1.0 - np.exp(-p['B0ref'] / p['Bcov'])
    return min(1.0, num / den) if np.isscalar(num) else np.minimum(1.0, num / den)


def rhs(t, x, p):
    """Right-hand side of the 24-state network (M1-M24).

    The leading projection keeps the field defined for negative arguments but
    makes it non-smooth on the coordinate planes (implementation note 1 above).
    """
    x = np.maximum(x, 0.0)
    (Ms, Mr, Bs, Br, Mb, R, H, Dc, Tn, Te, Trm, G, C9, C10, L15,
     P, N, Adh, Asc, Cve, Cde, Cpl, Pig, A) = x
    M0, B0 = p['M0'], p['B0']
    Mtot = Ms + Mr + Mb

    # ---- topical PK cascade (A1, M19-M22).  Each transfer term is divided by
    # the volume of the receiving compartment, so drug mass is conserved across
    # every interface: Rvd = hve/hde multiplies into the dermis and divides into
    # the epidermis.  conv = 1e6/MW converts ug/cm^3 to nM; Vde_L = hde*Atreat
    # in litres.  I_JAK and I_15 (A1) act on the unbound epidermal concentration.
    Cu = p['fu_skin'] * Cve
    I_JAK = 1.0 / (1.0 + Cu / p['IC50'])
    I_15 = 1.0 / (1.0 + Cu / p['IC50_15'])
    on = 1.0 if (p['t_on'] <= t < p['t_off']) else 0.0
    if p.get('dosing', 'continuous') == 'bolus':
        on = 0.0          # applications are added between integration segments
    dAsc = on * p['adherence'] * p['freq'] * p['dose_amt'] - (p['kpen'] + p['kloss']) * Asc
    conv = 1.0e6 / p['MW']
    flux = (p['kpen'] * Asc / p['hve']) * conv
    Rvd = p['hve'] / p['hde']
    dCve = flux - p['kved'] * Cve + p['kdev'] * Cde / Rvd
    dCde = p['kved'] * Cve * Rvd - p['kdev'] * Cde - p['kabs'] * Cde
    Vde_L = p['hde'] * p['Atreat'] * 1e-3
    dCpl = p['kabs'] * Cde * (Vde_L / p['Vpl']) - (p['CL'] / p['Vpl']) * Cpl

    # ---- neurogenic tone (M17) and oxidative stress (M6, A3).
    dN = ((1.0 + p['nu_n']) - N) / p['tauN']
    dR = (p['kR0'] + p['kRmos'] * (Ms / M0) + p['kRN'] * (N - 1.0)
          + p['kRG'] * G / (p['KRG'] + G) - p['dR'] * R)

    # ---- cytotoxic pressure on melanocytes (A2, A4, M1, M2).  Resident memory
    # cells contribute through eta*I_15: the drug's effect on the IL-15 axis is
    # the only route by which treatment lowers the Trm contribution.  Tsat is a
    # saturating form so that effector load cannot drive killing without bound.
    Teff = Te + p['eta'] * I_15 * Trm
    Tsat = Teff / (1.0 + Teff / p['Ksat'])
    vis = p['vis0'] + (1.0 - p['vis0']) * P
    xi = p['xi0'] + p['xi1'] * G / (p['Kxi'] + G)
    apo = p['kapo'] * hill(R, p['Kapo'], p['napo'])
    det = p['kdet'] * (1.0 - Adh)
    Js = (p['kappa_av'] * p['kcyt'] * Tsat * vis + apo + det) * Ms
    Jr = (xi * p['kcyt'] * Tsat * vis + 0.5 * apo + det) * Mr

    # boundary convention at complete depletion
    Mden = Ms + Mr
    sTar = (Ms / Mden) if Mden > 0.0 else 0.0
    Mag = Ms + p['epsB'] * Mb * sTar
    phiM = max(p['phi'], 1e-12) * M0
    Agfield = (Mag * A + phiM * max(0.0, p['Afield'] - A)) / (phiM * p['Afield'])
    rho_loc = p['rho0'] + (1.0 - p['rho0']) * min(1.0, Mag / phiM)
    dH = (p['kH'] * hill(max(0.0, R - 1.0), p['KRx'], p['nR']) * min(1.0, Agfield) * rho_loc
          + p['kHk'] * (Js + Jr) - p['dH'] * H)
    dDc = p['kD'] * H / (p['KH'] + H) - p['dD'] * Dc

    # ---- adaptive arm (M9-M11, A7, A8).  Dceff = max(Dc, Dc_sys) lets a
    # systemic source sustain the nodal clone in nonsegmental disease; the
    # niche factor caps the lesional T-cell compartment.
    chiC = hill(C9 + C10, p['KC'], 2.0)
    Dceff = max(Dc, p['Dc_sys'])
    dTn = p['sT'] + p['kexp'] * Dceff * Tn * (1.0 - Tn / p['Tnmax']) - p['dTn'] * Tn
    Phi15 = (L15 / (p['KL15'] + L15)) * I_15
    niche = max(0.0, 1.0 - (Te + Trm) / p['Tmax'])
    dTe = (p['khom'] * Tn * chiC * p['gamma'] * niche
           + p['rho_react'] * Trm * hill(G, p['Kreact'], 2.0) * I_15 * niche
           - p['kconv'] * Te * Phi15 - p['dTe'] * Te)
    dTrm = p['kconv'] * Te * Phi15 * niche - (p['dTrm0'] / (1.0 + p['phis'] * Phi15)) * Trm

    Ag = Mtot / (p['Kag'] + Mtot)
    dG = p['qG'] * (Te + p['omega'] * Trm) * Ag + p['qG0'] * Trm - p['dG'] * G
    dP = p['kP'] * hill(G, p['KG'], p['nG']) * I_JAK - p['dP'] * P
    dC9 = p['q9'] * P - p['d9'] * C9
    # The DAMP-driven arm of CXCL10 carries no I_JAK factor.  Only the
    # STAT1-driven arm (through P) is inhibited directly; DAMP still falls under
    # treatment through reduced cell injury.
    dC10 = p['q10'] * P + p['q10H'] * H - p['d10'] * C10
    dL15 = p['qL'] * (1.0 + p['aL'] * R / (p['KLR'] + R)) - p['dL'] * L15
    dAdh = (p['kadh'] * (1.0 - Adh) - p['kmmp'] * (P / (p['KPa'] + P)) * Adh
            - p['kros'] * max(0.0, R - 1.0) * Adh)

    # ---- reservoir and regeneration (A9-A12, M3-M5).  I_JAK multiplies G in
    # the denominator of Omega, so inhibition raises the regenerative drive.
    # `renew` is the cooperative (Allee) renewal term with exponent nAll.
    uvb = p['uvb_boost'] if (p['uvb_on'] <= t < p['uvb_off']) else 0.0
    Omega = (p['U'] + uvb) / (1.0 + G * I_JAK / p['Kreg'])
    Ddef = max(0.0, 1.0 - (Ms + Mr) / M0)
    act_s = p['kact'] * Omega * Bs * Ddef
    act_r = p['kact'] * Omega * Br * Ddef
    Bden = Bs + Br
    fB = (Bs / Bden) if Bden > 0.0 else 0.0
    privC = hill(G, p['Kpriv'], p['nPriv'])
    allee = hill(Bden, p['Ball'], p['nAll'])
    renew = p['rB'] * (1.0 - Bden / B0) * allee
    # activation drains the reservoir only through the fraction s_sym of
    # activation events that consume the stem cell
    dBs = (-p['muB'] * p['epsB'] * p['kappa_av'] * p['kcyt'] * Tsat * privC * Bs
           + renew * Bs - p['s_sym'] * act_s)
    dBr = (-p['muB'] * p['epsB'] * xi * p['kcyt'] * Tsat * privC * Br
           + renew * Br - p['s_sym'] * act_r)

    Cmax = cover(Bden, p)
    Mcap = M0 * Cmax
    room = max(0.0, 1.0 - (Ms + Mr) / Mcap) if Mcap > 0.0 else 0.0
    prolif = p['pMb'] * Mb * Omega * room
    dMb = (p['aamp'] * (act_s + act_r) + prolif - p['kdiff'] * Mb * room
           - p['mumb'] * p['epsB'] * p['kcyt'] * Tsat * vis * Mb
           * (fB * p['kappa_av'] + (1 - fB) * xi) - p['dMb'] * Mb)
    dMs = -Js + p['kdiff'] * Mb * room * fB
    dMr = -Jr + p['kdiff'] * Mb * room * (1.0 - fB)

    # ---- lesion front (M24) and the dilution it induces (M1-M5, M10, M11).
    # For a per-area density X with influx concentration X_in,
    # d(XA)/dt = A dX + X dA gives dX|adv = (dA/A)(X_in - X).  Ms, Mr, Bs, Br
    # take X_in from unaffected skin; Mb, Te and Trm take X_in = 0 (dilution
    # only).  The signalling variables (R, H, Dc, Tn, G, C9, C10, L15, P, N,
    # Adh) receive no such term.  Pig is governed by 'pig_advect'.
    perim = 2.0 * np.sqrt(np.pi * max(A, 1e-12))
    dA = (p['vf'] * perim * hill(Tn, p['KTn'], p['nTn']) * chiC
          * max(0.0, 1.0 - A / p['Afield']))
    g = dA / A if A > 0.0 else 0.0
    dMs += g * (p['phi'] * M0 - Ms);   dMr += g * ((1 - p['phi']) * M0 - Mr)
    dBs += g * (p['phi'] * B0 - Bs);   dBr += g * ((1 - p['phi']) * B0 - Br)
    dMb -= g * Mb; dTe -= g * Te; dTrm -= g * Trm
    if p.get('clampB', False):
        dBs = 0.0; dBr = 0.0

    # ---- pigmentation (A13, M23).  Pig relaxes towards the attainable
    # pigmented fraction with a time constant that lengthens as the reservoir
    # falls: taup = taupig * sqrt(B0ref / max(Bden, Bmin_pig)).  The floor
    # Bmin_pig keeps the melanisation time bounded for a near-empty reservoir.
    mfrac = (Ms + Mr) / M0
    fpig = hill(mfrac, p['Kpig'], p['npig']) / hill(1.0, p['Kpig'], p['npig'])
    taup = p['taupig'] * np.sqrt(p['B0ref'] / max(Bden, p['Bmin_pig']))
    dPig = (Cmax * min(fpig, 1.0) - Pig) / taup
    if p.get('pig_advect', False):
        # Front advance brings in skin at the unaffected pigmented fraction.
        dPig += g * (cover(p['B0'], p) - Pig)

    d = np.zeros(24)
    for k, v in zip(NAMES, [dMs,dMr,dBs,dBr,dMb,dR,dH,dDc,dTn,dTe,dTrm,dG,dC9,
                            dC10,dL15,dP,dN,dAdh,dAsc,dCve,dCde,dCpl,dPig,dA]):
        d[IDX[k]] = v
    return d


def simulate(p, x0, tend, teval=None, rtol=1e-8, atol=1e-10):
    if teval is None:
        teval = np.linspace(0, tend, int(tend) + 1)
    return solve_ivp(rhs, (0, tend), x0, args=(p,), method='LSODA',
                     t_eval=teval, rtol=rtol, atol=atol, max_step=2.0)


def simulate_dosed(p, x0, tend, teval=None, rtol=1e-8, atol=1e-10):
    """Integrate with the twice-daily schedule rather than its daily average.

    M19 drives the surface compartment with a constant stream at the average
    daily rate.  This routine integrates between applications and adds each dose
    to the surface compartment as a discrete increment.  With dosing set to
    'continuous' it defers to simulate().
    """
    if p.get('dosing', 'continuous') != 'bolus':
        return simulate(p, x0, tend, teval=teval, rtol=rtol, atol=atol)
    if teval is None:
        teval = np.linspace(0, tend, int(tend) + 1)
    teval = np.asarray(teval, dtype=float)
    tau = 1.0 / p['freq']                      # interval between applications
    t0 = max(p['t_on'], 0.0)
    doses = np.arange(t0, min(p['t_off'], tend) + 1e-12, tau) if t0 < tend else np.array([])
    edges = np.unique(np.concatenate([[0.0], doses, [tend]]))
    edges = edges[(edges >= 0.0) & (edges <= tend)]

    x = np.array(x0, dtype=float)
    ts, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if np.any(np.isclose(doses, a)):        # apply the dose at the segment start
            x[IDX['Asc']] += p['adherence'] * p['dose_amt']
        want = teval[(teval >= a) & (teval < b)]
        grid = np.unique(np.concatenate([[a], want, [b]]))
        sol = solve_ivp(rhs, (a, b), x, args=(p,), method='LSODA',
                        t_eval=grid, rtol=rtol, atol=atol, max_step=tau)
        ts.append(sol.t[:-1]); ys.append(sol.y[:, :-1])
        x = np.maximum(sol.y[:, -1], 0.0)
    if np.any(np.isclose(doses, edges[-1])):
        x[IDX['Asc']] += p['adherence'] * p['dose_amt']
    ts.append(np.array([edges[-1]])); ys.append(x.reshape(-1, 1))
    T = np.concatenate(ts); Y = np.concatenate(ys, axis=1)
    keep = np.searchsorted(T, teval)
    keep = np.clip(keep, 0, len(T) - 1)

    class _S:
        pass
    out = _S(); out.t = teval; out.y = Y[:, keep]
    return out


def reference_state(p, tol=1e-10, tend=40000.0):
    """Stationary state of the parameter set p, solved numerically.

    Long relaxation followed by a Newton polish on the free states (lesion area
    and the four drug states are excluded).  Returns the state and the largest
    absolute residual of the free right-hand sides, in the mixed native units of
    the states; scaled_residual() reports the same check per state relative to
    its own scale.  For a disease phenotype this is the lesional attractor of
    that phenotype, not disease-free skin.
    """
    x0 = np.zeros(24)
    x0[IDX['Ms']] = p['phi'] * p['M0']; x0[IDX['Mr']] = (1 - p['phi']) * p['M0']
    x0[IDX['Bs']] = p['phi'] * p['B0']; x0[IDX['Br']] = (1 - p['phi']) * p['B0']
    x0[IDX['R']] = 1.0; x0[IDX['N']] = 1.0 + p['nu_n']; x0[IDX['Adh']] = 1.0
    x0[IDX['L15']] = p['qL'] * (1 + p['aL'] / (p['KLR'] + 1.0)) / p['dL']
    x0[IDX['Pig']] = cover(p['B0'], p); x0[IDX['A']] = 25.0
    s = simulate(p, x0, tend, teval=[0, tend])
    xs = np.maximum(s.y[:, -1], 0.0)
    free = [i for i in range(24) if NAMES[i] not in ('A', 'Asc', 'Cve', 'Cde', 'Cpl')]
    def F(v):
        xx = xs.copy(); xx[free] = v
        return rhs(0.0, xx, p)[free]
    try:
        v = fsolve(F, xs[free], full_output=False, xtol=1e-13)
        xx = xs.copy(); xx[free] = np.maximum(v, 0.0)
        if np.max(np.abs(rhs(0.0, xx, p)[free])) < np.max(np.abs(F(xs[free]))):
            xs = xx
    except Exception:
        pass
    return xs, float(np.max(np.abs(rhs(0.0, xs, p)[free])))


def scaled_residual(x, p):
    """Stationarity check per free state: |dx/dt| divided by max(|x|, floor).

    Returns a dict name -> relative rate (per day).  States held at a boundary
    (value 0 with non-negative derivative) are reported separately so a boundary
    equilibrium is not mistaken for an interior one.
    """
    d = rhs(0.0, np.asarray(x, float), p)
    free = [n for n in NAMES if n not in ('A', 'Asc', 'Cve', 'Cde', 'Cpl')]
    rel, boundary = {}, {}
    for n in free:
        v, dv = x[IDX[n]], d[IDX[n]]
        if v <= 0.0:
            boundary[n] = float(dv)
        else:
            rel[n] = float(abs(dv) / max(abs(v), 1e-9))
    return dict(relative=rel, boundary=boundary,
                max_relative=max(rel.values()) if rel else 0.0)

# ==============================================================================
# BRIDGE BETWEEN THE LAYERS  (equations B1-B2)
# ==============================================================================
#
# A reference facial lesion is brought to its untreated state, its follicular
# reservoir is replaced by a chosen density B, and the mechanistic layer is run
# under the clinical regimen.  Two kinds of summary are taken from the raw
# trajectory of the single-lesion pigmentation proxy
#
#     b_raw(t) = A(t) [1 - Pig(t)] / (A(0) [1 - Pig(0)])                     (B1)
#
# 1. Finite-horizon summaries read directly from b_raw without a curve fit:
#    improvement at a visit, the time at which a given improvement is first
#    reached, and the operational transition density (the lowest B that reaches
#    a stated improvement by a stated visit).
#
# 2. Effective repair parameters (k_eff, nu_eff), obtained by fitting the
#    clinical repair law to the mechanistic trajectory so that the two layers
#    can be compared on the same two numbers.  They summarise a trajectory and
#    depend on the window, the weighting, the clipping, a lag and an asymptote.
#
# k_eff(B) is a one-parameter family, so equating it to the estimated clinical
# rate fixes B.  The quantity that can then be compared between the layers is
# the exponent at that density.
#
# Where the fitted k_eff lies on its lower bound the fitted curve is flat and
# nu_eff is not identified.  fit_effective() flags these fits and bridge_point()
# carries the flag; rows with identified = False should not be used for
# statements about nu_eff(B).

I = IDX          # the bridge section indexes states through this alias
_BASE = {}


def reference_params():
    return phenotype('NSV', 'face')


def _key(p, extra=()):
    return tuple(sorted((k, v) for k, v in p.items())) + tuple(extra)


def lesion_baseline(p=None, pre_days=900.0, kick=0.6):
    """Untreated reference lesion: lesional attractor of p, perturbed and run
    untreated for pre_days.  Cached, because every bridge run starts here."""
    p = dict(p or reference_params())
    key = _key(p, (pre_days, kick))
    if key not in _BASE:
        xs, res = reference_state(p)
        x = xs.copy()
        x[I['N']] = 1.0 + p['nu_n'] + kick
        s0 = simulate(p, x, pre_days, teval=[0, pre_days])
        _BASE[key] = (np.maximum(s0.y[:, -1], 0.0), xs, res)
    xb, xs, res = _BASE[key]
    return xb.copy(), xs.copy(), res


def lesion_at(B, p=None, mode='replace', f=None, pre_days=900.0, clamp_days=900.0):
    """State integrated by the bridge for reservoir density B.

    mode 'replace'  the untreated lesion with Bs, Br replaced at t = 0 (all other
                    states keep the values of the untreated lesion).  Reference.
    mode 'clamped'  as above, then run untreated for clamp_days with the
                    reservoir held at B, so pigment, melanoblasts and immune
                    states are consistent with the imposed reservoir.
    f               fraction of B in the susceptible pool; default keeps the
                    composition of the untreated lesion (0 if both pools are
                    empty, a boundary convention).
    """
    p = dict(p or reference_params())
    xb, _, _ = lesion_baseline(p, pre_days)
    tot = xb[I['Bs']] + xb[I['Br']]
    f0 = xb[I['Bs']] / tot if tot > 0 else 0.0
    f = f0 if f is None else f
    xb[I['Bs']] = f * B; xb[I['Br']] = (1.0 - f) * B
    if mode == 'clamped':
        q = dict(p); q['clampB'] = True
        xb = np.maximum(simulate(q, xb, clamp_days, teval=[0, clamp_days]).y[:, -1], 0.0)
    elif mode != 'replace':
        raise ValueError(mode)
    return xb


def trajectory(B, p=None, weeks=104, mode='replace', f=None, front='expanding',
               step=7.0, treated=True, x0=None, **kw):
    """Run the lesion with reservoir B for `weeks` and return raw outputs."""
    p = dict(p or reference_params())
    x0 = lesion_at(B, p, mode, f, **kw) if x0 is None else np.array(x0, float)
    q = dict(p)
    if treated:
        q['t_on'] = 0.0; q['t_off'] = 1e9
    if front == 'fixed':
        q['vf'] = 0.0
    tend = weeks * 7.0
    te = np.arange(0.0, tend + 1e-9, step)
    s = simulate_dosed(q, x0, tend, teval=te)
    A = s.y[I['A']]; Pig = np.clip(s.y[I['Pig']], 0.0, 1.0)
    v0 = max(x0[I['A']] * (1.0 - min(x0[I['Pig']], 1.0)), 1e-12)
    raw = A * (1.0 - Pig) / v0
    return dict(t=np.asarray(s.t), raw=raw, clip=np.clip(raw, 0.0, 1.0),
                B=s.y[I['Bs']] + s.y[I['Br']], Pig=Pig, A=A, x0=x0, y=s.y, q=q)


def improvement_curve(B, p=None, weeks=104):
    """(t, clipped residual burden): the summary passed to the repair-law fit."""
    tr = trajectory(B, p, weeks)
    return tr['t'], tr['clip']


def improvement_at(B, week, **kw):
    """Raw fractional improvement 1 - b_raw at the visit `week`."""
    tr = trajectory(B, weeks=week, **kw)
    return float(1.0 - tr['raw'][-1])


def time_to(B, x, max_weeks=1560, **kw):
    """First time (days) at which raw improvement reaches x; nan if not within
    max_weeks.  Linear interpolation between weekly outputs."""
    tr = trajectory(B, weeks=max_weeks, **kw)
    imp = 1.0 - tr['raw']
    j = np.where(imp >= x)[0]
    if len(j) == 0:
        return float('nan')
    j = j[0]
    if j == 0:
        return 0.0
    t0, t1, a, b = tr['t'][j - 1], tr['t'][j], imp[j - 1], imp[j]
    return float(t0 + (x - a) / (b - a) * (t1 - t0))


def operational_transition(week, x, lo=0.05, hi=60.0, iters=20, **kw):
    """Lowest initial reservoir density at which raw improvement >= x is reached
    by the visit `week`.  Finite-horizon, model-internal, no curve fit.
    Returns nan if the criterion is not met even at hi."""
    f = lambda B: improvement_at(B, week, **kw) - x
    if f(hi) < 0:
        return float('nan')
    if f(lo) >= 0:
        return lo
    a, c = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + c)
        if f(mid) >= 0: c = mid
        else: a = mid
    return 0.5 * (a + c)


def allee_time(B1, B2, p=None):
    """Time for the reservoir to grow from B1 to B2 when immune killing, front
    influx and activation-associated loss are negligible, i.e. under
    dB/dt = rB (1 - B/B0) B B^n/(Ball^n + B^n)      (M3, M4 with those terms zero).
    For B << Ball this is Ball^n / (n rB) (B1^-n - B2^-n)."""
    p = p or reference_params()
    g = lambda B: 1.0 / (p['rB'] * (1.0 - B / p['B0']) * B * hill(B, p['Ball'], p['nAll']))
    return float(quad(g, B1, B2, limit=200)[0])


# --------------------------------------------------------- repair-law fit ---
def repair_summary(t, k, nu, tau=0.0, binf=0.0):
    tt = np.maximum(np.asarray(t, float) - tau, 0.0)
    return binf + (1.0 - binf) * burden(tt, k, nu)


def fit_effective(t, b, lag=False, asym=False, weights=None, full=False):
    """Fit b(t) = binf + (1-binf) R(t - tau; k, nu) with R the clinical repair law.

    lag=False, asym=False is the law of the clinical layer itself (tau = 0,
    binf = 0) and is the default used for the cross-layer comparison.
    Returns (k_eff, nu_eff), or a dict with tau, binf and rmse when full=True.
    """
    t = np.asarray(t, float); b = np.asarray(b, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)
    x0 = [np.log(0.006), np.log(1.5)]; lo = [np.log(1e-9), np.log(1e-3)]; hi = [np.log(1.0), np.log(30.0)]
    if lag:
        x0.append(np.log(14.0)); lo.append(np.log(1e-3)); hi.append(np.log(t[-1] * 0.9))
    if asym:
        x0.append(-2.5); lo.append(-12.0); hi.append(2.0)

    def unpack(v):
        k, nu = np.exp(v[0]), np.exp(v[1]); j = 2
        tau = np.exp(v[j]) if lag else 0.0; j += 1 if lag else 0
        binf = 1.0 / (1.0 + np.exp(-v[j])) if asym else 0.0
        return k, nu, tau, binf

    def res(v):
        return w * (repair_summary(t, *unpack(v)) - b)

    best = None
    starts = [x0]
    if lag or asym:
        for kk in (0.003, 0.02):
            for nn in (0.6, 1.5):
                s = [np.log(kk), np.log(nn)] + x0[2:]
                starts.append(s)
    for s in starts:
        try:
            r = least_squares(res, s, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12,
                              max_nfev=4000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return (float('nan'), float('nan')) if not full else dict(k=np.nan, nu=np.nan)
    k, nu, tau, binf = unpack(best.x)
    if not full:
        return float(k), float(nu)
    # Fits that end on a bound are flagged.
    #   k_at_bound   the fitted curve is flat, so nu has no effect on the
    #                prediction and its value is arbitrary.
    #   nu_at_bound  nu is censored at the edge of the admitted range.
    # `identified` is False in either case.
    k_at_bound = bool(k < 1.01e-9 or k > 0.99)
    nu_at_bound = bool(nu < 1.01e-3 or nu > 29.9)
    return dict(k=float(k), nu=float(nu), tau=float(tau), binf=float(binf),
                rmse=float(np.sqrt(np.mean((res(best.x) / np.maximum(w, 1e-12)) ** 2))),
                nu_at_bound=nu_at_bound, k_at_bound=k_at_bound,
                identified=bool(not k_at_bound and not nu_at_bound))


def bridge_point(B, p=None, weeks=104, **fitkw):
    """One row of the density scan: trajectory, repair-law summary, flags.

    `identified` is False when the fit ends on a bound (see fit_effective), in
    which case nu_eff carries no information.
    """
    tr = trajectory(B, p, weeks)
    ff = fit_effective(tr['t'], tr['clip'], full=True, **fitkw)
    k, nu = ff['k'], ff['nu']
    return dict(B=float(B), k_eff=k, nu_eff=nu,
                k_at_bound=ff['k_at_bound'], nu_at_bound=ff['nu_at_bound'],
                identified=ff['identified'], rmse=ff['rmse'],
                raw_final=float(tr['raw'][-1]),
                imp_wk24=float(1 - tr['raw'][24]) if weeks >= 24 else None,
                imp_wk52=float(1 - tr['raw'][52]) if weeks >= 52 else None,
                imp_final=float(1 - tr['raw'][-1]), B_final=float(tr['B'][-1]))


def invert_rate(k_target, p=None, lo=4.0, hi=None, **fitkw):
    """Reservoir density at which the fitted mechanistic rate equals k_target.
    Returns None when k_target lies outside the range attained on [lo, hi];
    hi defaults to the site-normal density B0, the upper end of the declared
    physiological range."""
    p = dict(p or reference_params())
    hi = p['B0'] if hi is None else hi
    f = lambda B: bridge_point(B, p, **fitkw)['k_eff'] - k_target
    try:
        if f(hi) < 0 or f(lo) > 0:
            return None
        return float(brentq(f, lo, hi, xtol=0.005))
    except Exception:
        return None


def fitted_rate_transition(p=None, lo=1.0, hi=30.0, tol=1e-6, iters=14):
    """Lowest B at which the rate fitted to the clipped 104-week curve exceeds
    tol.  This depends on the fit window; operational_transition() is the
    criterion that does not."""
    k_at = lambda B: bridge_point(B, p)['k_eff']
    if not k_at(hi) > tol:
        return float('nan')
    a, c = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + c)
        if k_at(mid) > tol: c = mid
        else: a = mid
    return 0.5 * (a + c)


GRID = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 22.0, 30.0, 45.0, 60.0]
FINE = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 21.0, 22.0, 24.0,
        26.0, 28.0, 30.0, 33.0, 36.0, 40.0, 45.0, 50.0, 55.0, 60.0]
BEYOND = [80.0, 120.0]          # above the site-normal density B0; shown for context only

# ==============================================================================
# VIRTUAL POPULATION
# ==============================================================================
#
# Virtual patients are drawn from the estimated distribution of repair rates.
# Patient i has log rate ln k_i = mu_A - ln 168 + sigma sqrt(rho) Z_i, and the
# score assessed at visit v adds an independent visit innovation
# sigma sqrt(1-rho) e_iv.  Innovations are drawn once per patient and visit and
# stored with the population, so each virtual patient has a coherent
# longitudinal sequence and conditional (selected-cohort) quantities can be
# computed as well as marginal ones.
#
# A patient rate can be mapped onto a follicular density through the bridge
# only if it lies inside the range the bridge attains between its lowest fitted
# density and the site-normal density B0.  Rates outside that range are
# reported as unmappable.

VISITS = (84.0, 168.0, 252.0, 364.0, 546.0, 728.0)


def make_vpop(n, muA, sigma, rho, pi=0.0, seed=20261011, visits=VISITS):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    E = rng.standard_normal((n, len(visits)))
    gated = rng.random(n) < pi
    k = np.where(gated, 0.0, np.exp(muA + sigma * np.sqrt(rho) * Z) / TREF)
    score = np.full((n, len(visits)), -np.inf)
    for j, t in enumerate(visits):
        s = np.log(np.maximum(k, 1e-300) * t) + sigma * np.sqrt(1.0 - rho) * E[:, j]
        score[:, j] = np.where(gated, -np.inf, s)
    return dict(k=k, Z=Z, gated=gated, score=score, visits=tuple(visits),
                muA=muA, sigma=sigma, rho=rho, pi=pi)


def responders(vp, t, h, nu):
    """Boolean responder vector at visit t and threshold h."""
    j = vp['visits'].index(float(t))
    return vp['score'][:, j] >= logQ(h, nu)


def responder_fraction(vp, t, h, nu):
    return float(np.mean(responders(vp, t, h, nu)))


def selected_fraction(vp, t, h, nu, t_sel=364.0, h_sel=0.90, eps=0.0, seed=5):
    """Responder fraction at (t, h) in a cohort assembled as the extension was:
    a fraction 1-eps not responders at (t_sel, h_sel), a fraction eps responders."""
    r_sel = responders(vp, t_sel, h_sel, nu); r = responders(vp, t, h, nu)
    p_el = float(np.mean(r[~r_sel])); p_mis = float(np.mean(r[r_sel])) if r_sel.any() else 1.0
    return (1.0 - eps) * p_el + eps * p_mis


def map_reservoir(k, bridge_rows, B0):
    """Map repair rates onto follicular density through the fitted bridge.

    Returns (B, status): B is nan where the rate is unmappable; status is
    'in_range', 'above' (faster than the bridge at B0), 'below' (slower than
    the bridge at its lowest fitted density) or 'gated'.
    """
    rows = sorted([r for r in bridge_rows if r['B'] <= B0 and r['k_eff'] > 1e-6
                   and r['B'] >= 4.0], key=lambda r: r['B'])
    bb = np.array([r['B'] for r in rows]); kk = np.array([r['k_eff'] for r in rows])
    k = np.asarray(k, float)
    B = np.interp(k, kk, bb, left=np.nan, right=np.nan)
    status = np.where(k <= 0, 'gated', np.where(k > kk[-1], 'above',
                      np.where(k < kk[0], 'below', 'in_range')))
    return B, status, dict(k_lo=float(kk[0]), k_hi=float(kk[-1]), B_lo=float(bb[0]),
                           B_hi=float(bb[-1]))

# ==============================================================================
# LOCAL STABILITY OF THE UNTREATED RESERVE BRANCHES
# ==============================================================================
#
# With the lesion front fixed (vf = 0) the untreated reserve goes to one of two
# very different long-run levels, depending on where it starts.
#
# Notes on the linearisation
# 1. Five states are excluded from the Jacobian: the lesion area A, whose
#    equation is zero at vf = 0 and would contribute an exact eigenvalue 0, and
#    the four drug states, which are not part of the untreated dynamics.  This
#    leaves 19 states.
# 2. The nonsegmental parameter set has phi = 1, so nothing feeds the resistant
#    pools and Mr = Br = 0 is an invariant subspace.  Eigenvalues within that
#    subspace (17 states) describe the dynamics of the model.  The 19-state
#    values add the two transverse directions, which indicate whether a
#    resistant subpopulation would grow if it were introduced.
# 3. The two transverse columns are evaluated at the boundary Mr = Br = 0.
#    Because rhs() projects onto the non-negative orthant, jacobian() takes a
#    one-sided difference there.  The resulting values are invasion exponents
#    into the feasible half-space.
#
# Result
#   * One interior attractor, the preserved branch at B = 53.38 cells/mm^2, with
#     stationarity residual 2.7e-15 and leading real part -9.94e-03 /d
#     (relaxation time 101 d).
#   * One absorbing boundary state, the empty reservoir B = 0.  The renewal term
#     rB(1-B/B0) B L(B) is O(B^(n+1)) = O(B^4) as B -> 0, so the term and its
#     derivative vanish there.
#   * No second interior equilibrium.  Starting from B = 1.0 the reserve settles
#     on a quasi-stationary plateau near B = 0.11 cells/mm^2 where it grows very
#     slowly (B = 0.113528 at 10 years and 0.114269 at 320 years; relative rate
#     about 6e-08 /d).  The leading real part there is positive and of the same
#     order as the stationarity residual, so it is not resolved.  The plateau is
#     therefore integrated over several horizons and is not passed to a
#     root-finder.
#
# On any clinical horizon the untreated reserve has two outcomes: a defended
# level near site-normal density, and an effectively absorbing depleted regime.

def jacobian(x, p, idx, hrel=1e-6):
    """Central-difference Jacobian of the free states, restricted to `idx`.

    The step is scaled to the state with an absolute floor of 1e-3, because
    several states are at or near zero.  Where a backward step would go negative
    the difference is one-sided; boundary_states() lists those columns.
    """
    n = len(idx); J = np.zeros((n, n))
    for a, i in enumerate(idx):
        h = max(abs(x[i]), 1e-3) * hrel
        xp, xm = x.copy(), x.copy(); xp[i] += h; xm[i] -= h
        if xm[i] < 0: xm[i] = x[i]
        J[:, a] = (rhs(0.0, xp, p)[idx] - rhs(0.0, xm, p)[idx]) / (xp[i] - xm[i])
    return J


def boundary_states(x, idx, tol=0.0):
    """Names of the states in `idx` sitting at the non-negativity boundary.

    Their Jacobian columns are one-sided, so the corresponding eigenvalues are
    invasion exponents rather than linearisation eigenvalues.
    """
    return [NAMES[i] for i in idx if x[i] <= tol]


def _polish(x, p, idx, rounds=3):
    """Newton polish of the free states, accepted only if the residual falls.

    Repeated because a single fsolve call from a point that is still drifting
    can stop on its own step-size criterion rather than on the residual.
    Returns (state, residual, converged).
    """
    best = x.copy()
    best_res = float(np.max(np.abs(rhs(0.0, best, p)[idx])))
    converged = False
    for _ in range(rounds):
        def F(v):
            y = best.copy(); y[idx] = v
            return rhs(0.0, y, p)[idx]
        v, info, ier, msg = fsolve(F, best[idx], xtol=1e-14, full_output=True)
        cand = best.copy()
        cand[idx] = np.maximum(v, 0.0)
        res = float(np.max(np.abs(rhs(0.0, cand, p)[idx])))
        if res < best_res and np.all(v >= -1e-12):
            best, best_res = cand, res
            converged = converged or (ier == 1)
        else:
            converged = converged or (ier == 1)
            break
    return best, best_res, converged


def untreated_branches(verbose=True):
    """Characterise the untreated outcomes of the reserve (front fixed).

    Returns a dict with the preserved branch, the depleted plateau and the
    empty reservoir.
    """
    ref = reference_params()
    pf = dict(ref); pf['vf'] = 0.0            # front fixed: A is then invariant

    # 19 states: everything except the lesion area and the four drug states.
    s19 = [i for i, n in enumerate(NAMES) if n not in ('A', 'Asc', 'Cve', 'Cde', 'Cpl')]
    # 17 states: the phi = 1 invariant subspace (drop the two resistant pools).
    s17 = [i for i in s19 if NAMES[i] not in ('Mr', 'Br')]
    out = dict(phi=ref['phi'],
               n_states_subspace=len(s17), n_states_reduced=len(s19), n_states_model=24,
               excluded_from_jacobian=['A (identically zero at vf=0: exact eigenvalue 0)',
                                       'Asc', 'Cve', 'Cde', 'Cpl (untreated run)'],
               note='Signs are reported as computed. A positive largest real part means '
                    'the branch is repelling. Compare it with `residual`: an eigenvalue '
                    'smaller than the residual is not resolved.')

    # ---- branch 1: the preserved reserve.  This is an interior attractor, so
    # it is relaxed, polished and linearised.
    tr = trajectory(30.0, weeks=2080, treated=False, front='fixed', step=28.0)
    xe, res, conv = _polish(np.maximum(tr['y'][:, -1], 0.0), pf, s17)
    ev17 = np.linalg.eigvals(jacobian(xe, pf, s17))
    ev19, V = np.linalg.eig(jacobian(xe, pf, s19))
    k = int(np.argmax(ev19.real)); vec = np.abs(V[:, k])
    lead = float(ev17.real.max())
    out['preserved'] = dict(
        kind='interior equilibrium',
        B=float(xe[I['Bs']] + xe[I['Br']]), relaxation_weeks=2080,
        polished=bool(conv), residual=float(res),
        max_real_eig_subspace=lead,                      # signed, 17 states
        eig_resolved_vs_residual=float(abs(lead) / max(res, 1e-300)),
        equilibrium_demonstrated=bool(conv and abs(lead) / max(res, 1e-300) > 1e2 and lead < 0),
        relaxation_time_days=float(1.0 / max(abs(lead), 1e-300)),
        slowest_time_days=float(1.0 / max(abs(ev17.real).min(), 1e-300)),
        max_real_eig_19state=float(ev19.real.max()),     # signed, 19 states
        boundary_states_19=boundary_states(xe, s19),
        boundary_caveat='eigenvalues involving the states listed in boundary_states_19 '
                        'are one-sided invasion exponents, not linearisation eigenvalues',
        transverse_direction=[NAMES[s19[j]] for j in np.argsort(-vec)[:4]],
        Ms=float(xe[I['Ms']]), Pig=float(xe[I['Pig']]), G=float(xe[I['G']]),
        Te=float(xe[I['Te']]), Trm=float(xe[I['Trm']]))
    o = out['preserved']
    if verbose: print('preserved  B = %.4f  residual %.2e  lead Re(lambda) %+.4e  '
          'relaxation %.0f d  [%s]' % (o['B'], o['residual'], o['max_real_eig_subspace'],
          o['relaxation_time_days'],
          'equilibrium demonstrated' if o['equilibrium_demonstrated'] else 'not demonstrated'))

    # ---- branch 2: the depleted plateau.  It is not polished, because there is
    # no interior fixed point.  It is integrated over several horizons so that
    # the drift can be read from the trajectory.
    drift = []
    for wk in (520, 2080, 8320, 16640):
        trd = trajectory(1.0, weeks=wk, treated=False, front='fixed', step=28.0)
        xd = np.maximum(trd['y'][:, -1], 0.0)
        Bd = float(xd[I['Bs']] + xd[I['Br']])
        dB = float(rhs(0.0, xd, pf)[I['Bs']] + rhs(0.0, xd, pf)[I['Br']])
        drift.append(dict(weeks=wk, years=wk / 52.0, B=Bd, dB_dt=dB,
                          relative_rate_per_day=dB / max(Bd, 1e-300)))
    xd = np.maximum(trd['y'][:, -1], 0.0)
    res_d = float(np.max(np.abs(rhs(0.0, xd, pf)[s17])))
    ev17d = np.linalg.eigvals(jacobian(xd, pf, s17))
    ev19d = np.linalg.eigvals(jacobian(xd, pf, s19))
    lead_d = float(ev17d.real.max())
    rel = drift[-1]['relative_rate_per_day']

    # Check that the empty reservoir is an exact equilibrium: set Bs = Br = 0 at
    # the plateau state and read the derivative from the right-hand side.
    xz = xd.copy(); xz[I['Bs']] = 0.0; xz[I['Br']] = 0.0
    dz = rhs(0.0, xz, pf)
    out['empty_reservoir'] = dict(
        kind='absorbing boundary equilibrium',
        B=0.0, dBs_dt=float(dz[I['Bs']]), dBr_dt=float(dz[I['Br']]),
        exact=bool(abs(dz[I['Bs']]) + abs(dz[I['Br']]) == 0.0),
        why='the renewal term rB(1-B/B0) B L(B) is O(B^(nAll+1)) as B -> 0, so both '
            'the term and its derivative vanish; with the front fixed nothing else '
            'feeds the reservoir')

    out['depleted'] = dict(
        kind='quasi-stationary plateau, not an equilibrium',
        B=drift[-1]['B'], relaxation_weeks=drift[-1]['weeks'],
        polished=False, residual=res_d,
        drift=drift,
        dB_dt=drift[-1]['dB_dt'],
        relative_rate_per_day=rel,
        efolding_years=float(1.0 / max(abs(rel), 1e-300) / 365.25),
        max_real_eig_subspace=lead_d,                    # signed, 17 states
        eig_resolved_vs_residual=float(abs(lead_d) / max(res_d, 1e-300)),
        equilibrium_demonstrated=False,
        max_real_eig_19state=float(ev19d.real.max()),
        boundary_states_19=boundary_states(xd, s19),
        interpretation='the reserve here is growing slowly; the leading real part is '
                       'positive and of the same order as the stationarity residual, '
                       'so it is not resolved. The lower long-run state is the empty '
                       'reservoir.',
        Ms=float(xd[I['Ms']]), Pig=float(xd[I['Pig']]), G=float(xd[I['G']]),
        Te=float(xd[I['Te']]), Trm=float(xd[I['Trm']]))
    o = out['depleted']
    if verbose: print('depleted   B = %.6e  residual %.2e  lead Re(lambda) %+.4e  '
          'drift %+.2e /d (e-folding %.2g y)  -- plateau, not an equilibrium'
          % (o['B'], o['residual'], o['max_real_eig_subspace'],
             o['relative_rate_per_day'], o['efolding_years']))
    z = out['empty_reservoir']
    if verbose: print('empty      B = 0       dB/dt = %+.1e  exact equilibrium: %s'
          % (z['dBs_dt'] + z['dBr_dt'], z['exact']))

    return out


# ==============================================================================
# ANALYSES BEHIND THE FIGURES
# ==============================================================================
#
# The routines below produce the quantities shown in Figures 2-6: exact
# intervals of the observed proportions, the patient-level parametric
# bootstrap of the clinical layer, the temporal hold-out, the screen for a
# non-repairing fraction and the scans of the mechanistic layer.  Figure 1 is
# a wiring diagram and is not generated here.

# Estimate of the primary analysis in estimation coordinates
# [mu_A, log sigma, log nu, mu_V, rho]; fit_repair(nstart=48) returns it.
ESTIMATE = np.array([-0.0243313946331044, 0.36604622063409903, 0.4075478793956757,
                     -1.5228868800397044, 0.7047073310109451])

# Results of analyses that are not part of this file: the simultaneous
# compatibility range of nu, and the calibrated upper limit and the largest
# feasible value of the non-repairing fraction (observed-case, fixed
# denominators).  They are drawn as reference marks in Figures 4b and 5a.
REPORTED = dict(nu_simultaneous=(0.665, 2.52), pi_upper=(0.06, 0.20),
                pi_feasible=(0.21, 0.35))

# Rows removed in each temporal hold-out fold, and the rows predicted.
FOLDS = {
    'A':        ('Selected OLE W104',),
    'B':        ('Active W52', 'Selected OLE W52', 'Selected OLE W104'),
    'B-strict': ('Active W52', 'Selected OLE W24', 'Selected OLE W52', 'Selected OLE W104'),
}
HELD = {'A': 'Selected OLE W104', 'B': 'Active W52', 'B-strict': 'Active W52'}


def exact_interval(k, n, level=0.95):
    """Clopper-Pearson interval for k responders among n."""
    from scipy.stats import beta
    a = 0.5 * (1.0 - level)
    lo = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1.0 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def responders_in(block):
    """Number of responders at each threshold of a count block."""
    c = np.array(block['counts'])
    return [int(c[i + 1:].sum()) for i in range(len(block['thr']))]


def repair_rows(ds):
    """The 16 repair rows: label, stream, time, threshold, observed fraction and
    its 95% observation interval (exact for counts, as reported for vehicle)."""
    rows = []
    for stream, name in (('parent', 'Active arm'), ('selected', 'Extension cohort')):
        for b in ds[stream]:
            for h, k in zip(b['thr'], responders_in(b)):
                lo, hi = exact_interval(k, b['n'])
                rows.append(dict(label='%s, week %d, F-VASI%d' % (name, b['t'] / 7, 100 * h),
                                 stream=stream, tag=b['tag'], t=b['t'], h=h, k=k, n=b['n'],
                                 obs=k / b['n'], lo=lo, hi=hi))
    for b, name in zip(ds['vehicle'], ('Vehicle (TRuE-V1)', 'Vehicle (TRuE-V2)')):
        for h, p, lo, hi in zip(b['thr'], b['p'], b['lo'], b['hi']):
            rows.append(dict(label='%s, week %d, F-VASI%d' % (name, b['t'] / 7, 100 * h),
                             stream='vehicle', tag=b['tag'], t=b['t'], h=h, k=None, n=b['n'],
                             obs=p, lo=lo, hi=hi))
    return rows


def predict_row(th, row, eps, gated=False):
    """Model value of one repair row."""
    muA, sig, nu, muV, rho, pi = unpack(th, gated)
    if row['stream'] == 'parent':
        return float(p_resp(row['t'], muA, sig, nu, row['h'], pi))
    if row['stream'] == 'selected':
        return p_selected(row['t'], muA, sig, nu, row['h'], rho, pi_gate=pi, eps=eps)
    return float(p_resp(row['t'], muV, sig, nu, row['h'], pi))


def simulate_data(th, rng, denominator='observed'):
    """One simulated data set of the repair rows (primary extension convention).

    A cohort of 394 patients is drawn with the visit structure of C4.  A random
    350 of them are assessed at week 52.  The extension cohort is drawn from
    those assessed at week 52 as it was in the trial: 217 who had not reached
    F-VASI90 and five who had; 221 and 177 of its members are assessed at weeks
    52 and 104.  With fixed denominators nobody is unassessed: all 394 are
    assessed at week 52 and all 222 members of the cohort at every visit.  The
    vehicle estimates are redrawn from their working normal distribution around
    the model values.
    """
    ds = dataset(denominator, 'mixture')
    muA, sig, nu, muV, rho, _ = unpack(th, False)
    n = 394
    Z = rng.standard_normal(n)
    s = {t: muA + np.log(t / TREF) + sig * (np.sqrt(rho) * Z
                                           + np.sqrt(1.0 - rho) * rng.standard_normal(n))
         for t in (168.0, 364.0, 728.0)}

    def counts(score, thr):
        c = [int(np.sum(score >= logQ(h, nu))) for h in thr]
        return [len(score) - c[0]] + [c[i] - c[i + 1] for i in range(len(c) - 1)] + [c[-1]]

    full = denominator == 'fixed'
    seen52 = rng.permutation(n)[:n if full else 350]
    r90 = s[364.0][seen52] >= logQ(0.90, nu)
    cohort = np.concatenate([rng.permutation(seen52[~r90])[:222 - N_MISASSIGNED],
                             rng.permutation(seen52[r90])[:N_MISASSIGNED]])
    members = {'Active W24': np.arange(n), 'Active W52': seen52,
               'Selected OLE W24': cohort,
               'Selected OLE W52': rng.permutation(cohort)[:222 if full else 221],
               'Selected OLE W104': rng.permutation(cohort)[:222 if full else 177]}
    for stream in ('parent', 'selected'):
        for b in ds[stream]:
            idx = members[b['tag']]
            b['counts'] = counts(s[b['t']][idx], b['thr'])
            b['n'] = len(idx)
    for b in ds['vehicle']:
        se = vehicle_se(b)
        mean = np.array([p_resp(b['t'], muV, sig, nu, h) for h in b['thr']])
        draw = rng.multivariate_normal(mean, nested_cov(b['p'], se))
        b['se'] = se
        b['p'] = list(np.clip(draw, 1e-4, 1.0 - 1e-4))
    return ds


def bootstrap(nrep=2000, th=None, denominator='observed', seed=20261011, drop=(), free=None):
    """Patient-level parametric bootstrap of the repair parameters.

    Every replicate regenerates all repair rows jointly from one simulated
    cohort and is refitted with the same objective.  Returns an array with one
    row of estimation coordinates per replicate.
    """
    th = ESTIMATE if th is None else np.asarray(th, float)
    rng = np.random.default_rng(seed)
    out = np.zeros((nrep, 5))
    for i in range(nrep):
        rep = simulate_data(th, rng, denominator)
        out[i] = fit_fast(ds=rep, x0=th, drop=drop, free=free).x[:5]
    return out


def holdout(fold, denominator='observed', nrep=300, seed=20261011):
    """Temporal hold-out: refit without the rows of the fold and predict the
    held-out row.

    For each held-out threshold the result has the point prediction, a 95%
    prediction interval for the observed proportion (parametric bootstrap from
    the fold estimate combined with binomial sampling at the observed
    denominator), the observation with its exact interval, and the bounds
    obtained if every unobserved outcome had failed or had responded.  In fold
    B-strict rho does not enter the objective and is held fixed.
    """
    ds = dataset(denominator)
    drop = FOLDS[fold]
    free = [0, 1, 2, 3] if fold == 'B-strict' else None
    th = fit_fast(ds=ds, x0=ESTIMATE, drop=drop, free=free).x[:5]
    rows = [r for r in repair_rows(ds) if r['tag'] == HELD[fold]]
    seen = [r for r in repair_rows(dataset('observed')) if r['tag'] == HELD[fold]]
    N = 222 if HELD[fold].startswith('Selected') else 394
    rng = np.random.default_rng(seed)
    draws = np.zeros((nrep, len(rows)))
    for i in range(nrep):
        rep = simulate_data(th, rng, denominator)
        thr = fit_fast(ds=rep, x0=th, drop=drop, free=free).x[:5]
        for j, r in enumerate(rows):
            p = min(max(predict_row(thr, r, ds['eps']), 0.0), 1.0)
            draws[i, j] = rng.binomial(r['n'], p) / r['n']
    out = []
    for j, (r, o) in enumerate(zip(rows, seen)):
        lo, hi = (np.percentile(draws[:, j], [2.5, 97.5]) if nrep > 1 else (np.nan, np.nan))
        out.append(dict(label='%s  [fold %s]' % (r['label'], fold), model=predict_row(th, r, ds['eps']),
                        pi_lo=float(lo), pi_hi=float(hi), obs=r['obs'], lo=r['lo'], hi=r['hi'],
                        bounds=missing_bounds(o['k'], o['n'], N)))
    return out


def gate_screen(denominator='observed', grid=None):
    """Descriptive screen for a non-repairing fraction.

    pi is fixed on a grid, the other five repair parameters are refitted, and
    the number of the 16 repair rows whose prediction lies outside its marginal
    95% observation interval is counted.
    """
    grid = np.arange(0.0, 0.5001, 0.01) if grid is None else np.asarray(grid, float)
    ds = dataset(denominator)
    rows = repair_rows(ds)
    x0 = fit_fast(ds=ds, x0=ESTIMATE).x[:5]
    outside = []
    for pi in grid:
        r = fit_fast(ds=ds, x0=x0, fixed_pi=pi)
        x0 = r.x[:5]
        pred = [predict_row(r.x, row, ds['eps'], gated=True) for row in rows]
        outside.append(sum(not (row['lo'] <= p <= row['hi']) for row, p in zip(rows, pred)))
    return grid, np.array(outside)


# ------------------------------------------------- mechanistic-layer scans ---
def transition_density(week, x, p=None, scale_T=None, lo=0.05, hi=60.0, iters=14, **kw):
    """Operational transition density with optional changes to the simulation.

    As operational_transition(), with the trajectory options passed through kw
    (mode, f, front, pre_days) and with scale_T, a factor applied to lesional T
    cells and interferon-gamma at the start of treatment.
    """
    def improvement(B):
        x0 = None
        if scale_T is not None:
            sub = {k: v for k, v in kw.items() if k in ('mode', 'f', 'pre_days', 'clamp_days')}
            x0 = lesion_at(B, p, **sub)
            for name in ('Te', 'Trm', 'G'):
                x0[I[name]] *= scale_T
        tr = trajectory(B, p, weeks=week, x0=x0, **kw)
        return 1.0 - tr['raw'][-1]
    if improvement(hi) < x:
        return float('nan')
    if improvement(lo) >= x:
        return lo
    a, c = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + c)
        if improvement(mid) >= x: c = mid
        else: a = mid
    return 0.5 * (a + c)


def reserve_after(B, years=40.0, treated=False, front='fixed', p=None):
    """Follicular density after `years` from initial density B."""
    tr = trajectory(B, p, weeks=int(round(years * 52)), treated=treated, front=front, step=28.0)
    return float(tr['B'][-1])


def reserve_boundary(years=40.0, treated=False, front='fixed', p=None, level=None,
                     lo=0.05, hi=60.0, iters=14):
    """Lowest initial density from which the reserve is at or above `level`
    after `years` (default level: half the site-normal density)."""
    p = dict(p or reference_params())
    level = 0.5 * p['B0'] if level is None else level
    ok = lambda B: reserve_after(B, years, treated, front, p) >= level
    if not ok(hi):
        return float('nan')
    a, c = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + c)
        if ok(mid): c = mid
        else: a = mid
    return 0.5 * (a + c)


def sensitivity_cases():
    """Changes to the simulation and to the declared renewal parameters for
    which the 104-week transition density is recomputed (Figure 2f)."""
    ref = reference_params()
    def with_(**kv):
        q = dict(ref); q.update(kv); return q
    return [
        ('renewal rate $r_B$ $\\times$ 0.5', dict(p=with_(rB=0.5 * ref['rB']))),
        ('renewal rate $r_B$ $\\times$ 2',   dict(p=with_(rB=2.0 * ref['rB']))),
        ('$B_{all}$ = 10',                  dict(p=with_(Ball=10.0))),
        ('$B_{all}$ = 6',                   dict(p=with_(Ball=6.0))),
        ('cooperativity $n$ = 4',           dict(p=with_(nAll=4.0))),
        ('cooperativity $n$ = 2',           dict(p=with_(nAll=2.0))),
        ('dose intensity 0.50',             dict(p=with_(adherence=0.50))),
        ('dose intensity 1.00',             dict(p=with_(adherence=1.00))),
        ('lesional T cells, IFN-$\\gamma$ $\\times$ 2',   dict(scale_T=2.0)),
        ('lesional T cells, IFN-$\\gamma$ $\\times$ 0.5', dict(scale_T=0.5)),
        ('fixed lesion front',              dict(front='fixed')),
        ('twice-daily schedule',            dict(p=with_(dosing='bolus'))),
        ('untreated period 1800 d',         dict(pre_days=1800.0)),
        ('untreated period 300 d',          dict(pre_days=300.0)),
        ('baseline equilibrated to $B$',    dict(mode='clamped')),
        ('half of $B$ in resistant pool',   dict(f=0.5)),
        ('all of $B$ in resistant pool',    dict(f=0.0)),
    ]


# ==============================================================================
# FIGURES 2-6
# ==============================================================================
#
# make_figures() writes figure2.png ... figure6.png.  matplotlib is needed only
# for this section.  The full run takes a long time, because Figure 2 repeats
# the mechanistic simulation several hundred times and Figures 4 and 6 refit
# the clinical layer for every bootstrap replicate; quick=True uses coarse
# settings to check the layout.

BLUE, RED, GREEN, PURPLE, ORANGE, GREY = ('#1f4e79', '#c0392b', '#1e8449', '#7d3c98',
                                          '#b9770e', '#7f8c8d')


def _panel(ax, letter, title):
    ax.set_title('%s   %s' % (letter, title), loc='left', fontsize=10)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def figure2(path, iters=14, quick=False):
    """Follicular reserve and the timing of repigmentation (mechanistic layer)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.7))

    # a: raw burden by initial density
    ax = axs[0, 0]
    dens = [60, 21.1, 10, 6, 4, 3, 2.6, 2, 1]
    cols = plt.cm.viridis(np.linspace(0.92, 0.0, len(dens)))
    for B, c in zip(dens, cols):
        tr = trajectory(B, weeks=520)
        ax.plot(tr['t'] / 7, tr['raw'], color=c, label='%g' % B)
    for wk in (104, 260):
        ax.axvline(wk, color=GREY, ls=':')
    ax.set_xticks([0, 104, 260, 416, 520]); ax.set_ylim(0, 1.2)
    ax.set_xlabel('week of treatment'); ax.set_ylabel('raw burden $b_{raw}$')
    ax.legend(title='initial $B$', ncol=2, fontsize=7, title_fontsize=7, frameon=False, loc='center right')
    _panel(ax, 'a', 'raw burden by initial density')

    # b: time to response
    ax = axs[0, 1]
    dens = ([1, 2, 3, 6, 20, 60] if quick else
            [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30, 45, 60])
    t50, t75 = [], []
    for B in dens:
        tr = trajectory(B, weeks=2080)
        imp = 1.0 - tr['raw']
        for x, out in ((0.50, t50), (0.75, t75)):
            j = np.where(imp >= x)[0]
            if len(j) == 0 or j[0] == 0:
                out.append(np.nan); continue
            j = j[0]
            out.append((tr['t'][j - 1] + (x - imp[j - 1]) / (imp[j] - imp[j - 1])
                        * (tr['t'][j] - tr['t'][j - 1])) / 7.0)
    ax.loglog(dens, t50, 'o-', color=BLUE, ms=4, label='50% improvement')
    ax.loglog(dens, t75, 's-', color=RED, ms=4, label='75% improvement')
    Bc = np.linspace(1.0, 6.0, 40)
    ax.loglog(Bc, [allee_time(B, 30.0) / 7.0 for B in Bc], '--', color=GREY,
              label='reservoir regrowth,\nclosed form')
    for wk in (104, 260):
        ax.axhline(wk, color=GREY, ls=':'); ax.text(60, wk * 1.08, 'week %d' % wk, ha='right', fontsize=7, color=GREY)
    ax.set_xticks([1, 2, 3, 5, 10, 20, 60]); ax.set_xticklabels(['1', '2', '3', '5', '10', '20', '60'])
    ax.set_yticks([10, 30, 100, 300, 1000]); ax.set_yticklabels(['10', '30', '100', '300', '1000'])
    ax.minorticks_off()
    ax.set_xlabel('initial density $B$ (cells/mm$^2$)'); ax.set_ylabel('weeks to response')
    ax.legend(fontsize=7, frameon=False)
    _panel(ax, 'b', 'time to response')

    # c: operational transition density
    ax = axs[0, 2]
    visits = [24, 104, 260] if quick else [24, 52, 104, 156, 208, 260, 520]
    for x, c, m in ((0.25, GREEN, '^'), (0.50, BLUE, 'o'), (0.75, RED, 's')):
        ax.semilogy(visits, [transition_density(wk, x, iters=iters) for wk in visits],
                    m + '-', color=c, ms=4, label='%d%% improvement' % (100 * x))
    ax.set_xticks([24, 104, 260, 520])
    ax.set_yticks([1.5, 2, 3, 5, 10, 20, 40]); ax.set_yticklabels(['1.5', '2', '3', '5', '10', '20', '40'])
    ax.minorticks_off()
    ax.set_xlabel('visit (week)'); ax.set_ylabel('transition density (cells/mm$^2$)')
    ax.legend(fontsize=7, frameon=False)
    _panel(ax, 'c', 'lowest density responding by a visit')

    # d: untreated lesion after 40 years
    ax = axs[1, 0]
    dens = [0, 1, 3, 5, 30] if quick else [0, 1, 2, 3, 3.5, 4, 4.5, 5, 10, 30]
    for front, c, m, name in (('fixed', BLUE, 'o', 'fixed'), ('expanding', ORANGE, 's', 'advancing')):
        ax.plot(dens, [reserve_after(B, 40.0, False, front) for B in dens], m + '-', color=c, ms=4, label=name)
        ax.axvline(reserve_boundary(40.0, False, front, level=10.0, lo=1.0, hi=10.0, iters=iters),
                   color=c, ls=':')
    ax.set_xscale('symlog', linthresh=1.0); ax.set_yscale('symlog', linthresh=0.1)
    ax.set_xticks([0, 1, 3, 10, 30]); ax.set_xticklabels(['0', '1', '3', '10', '30'])
    ax.set_yticks([0, 0.1, 1, 10, 50]); ax.set_yticklabels(['0', '0.1', '1', '10', '50'])
    ax.minorticks_off(); ax.set_ylim(-0.02, 80)
    ax.text(0.0, 0.2, 'depleted plateau\n(drifting < 1% per century)', fontsize=6, color=GREY)
    ax.set_xlabel('initial density $B$ (cells/mm$^2$)'); ax.set_ylabel('density after 40 years (cells/mm$^2$)')
    ax.legend(title='lesion front', fontsize=7, title_fontsize=7, frameon=False, loc='lower right')
    _panel(ax, 'd', 'untreated: defended or depleted')

    # e: activation-associated loss
    ax = axs[1, 1]
    shares = [0.0, 0.5, 1.0] if quick else [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
    b104, b260, b40 = [], [], []
    for s_sym in shares:
        q = reference_params(); q['s_sym'] = s_sym
        b104.append(transition_density(104, 0.50, p=q, iters=iters))
        b260.append(transition_density(260, 0.50, p=q, iters=iters))
        b40.append(reserve_boundary(40.0, True, 'expanding', q, iters=iters))
    ax.plot(shares, b104, 'o-', color=BLUE, ms=4, label='responds by week 104')
    ax.plot(shares, b260, 's--', color=RED, ms=4, label='responds by week 260')
    ax.plot(shares, b40, '^:', color=GREEN, ms=5, label='reservoir restored\nwithin 40 years')
    ax.set_ylim(0, 15.5)
    ax.set_xlabel('consumed share of activations $s_{sym}$'); ax.set_ylabel('lowest density (cells/mm$^2$)')
    ax.legend(fontsize=7, frameon=False)
    _panel(ax, 'e', 'activation-associated loss')

    # f: sensitivity of the 104-week transition density
    ax = axs[1, 2]
    ref = transition_density(104, 0.50, iters=iters)
    cases = sensitivity_cases()
    if quick:
        cases = [c for c in cases if 'twice' not in c[0]][:6]
    vals = [(transition_density(104, 0.50, iters=iters, **kw), name) for name, kw in cases]
    vals.sort()
    y = np.arange(len(vals))
    ax.barh(y, [v - ref for v, _ in vals], left=ref, height=0.6,
            color=[RED if v > ref else '#446e9b' for v, _ in vals])
    ax.axvline(ref, color='k', lw=1)
    ax.set_yticks(y); ax.set_yticklabels([name for _, name in vals], fontsize=6)
    ax.set_xlabel('104-week transition density (cells/mm$^2$)')
    _panel(ax, 'f', 'sensitivity (50% criterion)')

    fig.tight_layout(); fig.savefig(path, dpi=250); plt.close(fig)
    return dict(transition_ref=ref, sensitivity=vals, shares=shares, b104=b104, b260=b260, b40=b40)


def figure3(path):
    """Response accrual in the clinical layer."""
    import matplotlib.pyplot as plt
    muA, sig, nu, muV, rho, _ = unpack(ESTIMATE, False)
    ds = dataset()
    rows = repair_rows(ds)
    col = {0.50: BLUE, 0.75: RED, 0.90: GREEN}
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))

    ax = axs[0]
    wk = np.linspace(1, 109, 300)
    for h in (0.50, 0.75, 0.90):
        ax.plot(wk, p_resp(7 * wk, muA, sig, nu, h), color=col[h], lw=2, label='F-VASI%d' % (100 * h))
    for r in (r for r in rows if r['stream'] == 'parent'):
        ax.errorbar(r['t'] / 7, r['obs'], yerr=[[r['obs'] - r['lo']], [r['hi'] - r['obs']]],
                    fmt='o', color=col[r['h']], capsize=3)
    ax.set_ylim(0, 1); ax.set_xlabel('week'); ax.set_ylabel('responder fraction')
    ax.legend(fontsize=8, frameon=False)
    _panel(ax, 'a', 'active arm (parent studies)')

    ax = axs[1]
    wk = np.linspace(1, 40, 200)
    for h in (0.50, 0.75, 0.90):
        ax.plot(wk, p_resp(7 * wk, muV, sig, nu, h), color=col[h], lw=2)
    for r in (r for r in rows if r['stream'] == 'vehicle'):
        off = -1.2 if 'V1' in r['label'] else 1.2          # offset the two trials
        ax.errorbar(r['t'] / 7 + off, r['obs'], yerr=[[r['obs'] - r['lo']], [r['hi'] - r['obs']]],
                    fmt='s', color=col[r['h']], capsize=3)
    ax.set_xlim(0, 40); ax.set_ylim(0, 0.42); ax.set_xlabel('week')
    _panel(ax, 'b', 'vehicle arm, week 24')

    ax = axs[2]
    wk = np.array([w for w in np.linspace(8, 109, 203) if abs(w - 52) > 1e-6])
    for h in (0.75, 0.90):
        ax.plot(wk, [p_selected(7 * w, muA, sig, nu, h, rho, eps=ds['eps']) for w in wk],
                color=col[h], lw=2)
    for r in (r for r in rows if r['stream'] == 'selected'):
        ax.errorbar(r['t'] / 7, r['obs'], yerr=[[r['obs'] - r['lo']], [r['hi'] - r['obs']]],
                    fmt='D', color=col[r['h']], capsize=3)
    ax.axvline(52, color=GREY, ls=':'); ax.text(54, 0.86, 'cohort defined\nat week 52', fontsize=7, color=GREY)
    ax.set_ylim(0, 1); ax.set_xlabel('week')
    _panel(ax, 'c', 'extension cohort')

    fig.tight_layout(); fig.savefig(path, dpi=250); plt.close(fig)


def figure4(path, nboot=2000, quick=False):
    """Cross-layer comparison of rate and exponent."""
    import matplotlib.pyplot as plt
    est = natural(ESTIMATE)
    th_fix = fit_fast(ds=dataset('fixed'), x0=ESTIMATE).x[:5]
    est_fix = natural(th_fix)
    bo = bootstrap(nboot, ESTIMATE, 'observed')
    bf = bootstrap(nboot, th_fix, 'fixed')
    kA = np.exp(bo[:, 0]) / TREF; nuA = np.exp(bo[:, 2])

    grid = [4.0, 10.0, 20.0, 40.0, 60.0] if quick else FINE
    rows = [bridge_point(B) for B in grid]
    Bg = np.array([r['B'] for r in rows]); kg = np.array([r['k_eff'] for r in rows])
    implied = lambda k: float(np.interp(k, kg, Bg))
    B_obs, B_fix = invert_rate(est['kA']) or implied(est['kA']), implied(est_fix['kA'])
    nu_obs = bridge_point(B_obs)['nu_eff']

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    ax = axs[0]
    ax.axhspan(*np.percentile(kA, [2.5, 97.5]), color=RED, alpha=0.2, lw=0)
    ax.plot(Bg, kg, 'o-', color=BLUE, ms=4)
    ax.axhline(est['kA'], color=RED, ls=':'); ax.plot([B_obs, B_obs], [0, est['kA']], color=RED, ls=':')
    ax.axhline(est_fix['kA'], color=PURPLE, ls='--')
    ax.plot(B_obs, est['kA'], 'o', color=RED); ax.plot(B_fix, est_fix['kA'], 'D', color=PURPLE)
    ax.text(61, est['kA'] - 0.0008, '$k_A$, observed case', color=RED, fontsize=7, ha='right')
    ax.text(61, est_fix['kA'] + 0.0003, '$k_A$, fixed denominator', color=PURPLE, fontsize=7, ha='right')
    ax.text(B_obs + 1.5, 0.0006, 'implied $B$', color=RED, fontsize=7)
    ax.set_xlim(0, 62); ax.set_ylim(0, 0.0115)
    ax.set_xlabel('initial density $B$ (cells/mm$^2$)'); ax.set_ylabel('fitted rate $k_{eff}$ (d$^{-1}$)')
    _panel(ax, 'a', 'rate against density')

    ax = axs[1]
    ax.axhspan(*REPORTED['nu_simultaneous'], color=RED, alpha=0.10, lw=0)
    ax.axhspan(*np.percentile(nuA, [2.5, 97.5]), color=RED, alpha=0.22, lw=0)
    keep = [r for r in rows if r['B'] >= 10.0 and r['identified']]
    ax.plot([r['B'] for r in keep], [r['nu_eff'] for r in keep], 'o-', color=BLUE, ms=4)
    ax.axhline(est['nu'], color=RED, ls=':'); ax.axvline(B_obs, color=GREY, ls=':')
    ax.plot(B_obs, nu_obs, 'o', color=RED)
    ax.text(60, 2.40, 'simultaneous range', color=RED, fontsize=7, ha='right', alpha=0.7)
    ax.text(60, est['nu'] + 0.03, 'bootstrap interval\nclinical $\\nu$', color=RED, fontsize=7, ha='right')
    ax.set_xlim(8, 62); ax.set_ylim(0.3, 2.65)
    ax.set_xlabel('initial density $B$ (cells/mm$^2$)'); ax.set_ylabel('fitted exponent $\\nu_{eff}$')
    _panel(ax, 'b', 'exponent against density')

    ax = axs[2]
    for b, c, name in ((bf, PURPLE, 'fixed denominator'), (bo, RED, 'observed case')):
        ax.plot(1e3 * np.exp(b[:, 0]) / TREF, np.exp(b[:, 2]), '.', color=c, ms=3, alpha=0.3)
        ax.plot([], [], 'o', color=c, label=name)
    first = ax.legend(fontsize=7, frameon=False, loc='upper left'); ax.add_artist(first)
    lines = []
    dens = [10.0, 30.0, 60.0] if quick else [B for B in FINE if B >= 10.0]
    for s_sym, ls in ((0.0, '-'), (0.5, '--'), (1.0, ':')):
        q = reference_params(); q['s_sym'] = s_sym
        loc = [bridge_point(B, q) for B in dens]
        loc = [r for r in loc if r['identified']]
        lines += ax.plot([1e3 * r['k_eff'] for r in loc], [r['nu_eff'] for r in loc], ls,
                         color=(BLUE, GREEN, ORANGE)[int(2 * s_sym)], lw=2, label='$s_{sym}=%g$' % s_sym)
    ax.legend(handles=lines, title='mechanistic layer', fontsize=7, title_fontsize=7, frameon=False,
              loc='lower right')
    ax.set_xlim(2.5, 11.5); ax.set_ylim(0.3, 3.35)
    ax.set_xlabel('rate (10$^{-3}$ d$^{-1}$)'); ax.set_ylabel('exponent')
    _panel(ax, 'c', 'joint comparison')

    fig.tight_layout(); fig.savefig(path, dpi=250); plt.close(fig)
    return dict(kA_interval=np.percentile(kA, [2.5, 97.5]), nu_interval=np.percentile(nuA, [2.5, 97.5]),
                B_implied=B_obs, B_implied_fixed=B_fix, nu_mech=nu_obs, estimate_fixed=est_fix)


def figure5(path, quick=False):
    """Aggregate data and a non-repairing stratum; virtual population."""
    import matplotlib.pyplot as plt
    muA, sig, nu, muV, rho, _ = unpack(ESTIMATE, False)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))

    ax = axs[0]
    grid = np.arange(0.0, 0.5001, 0.1 if quick else 0.01)
    for i, (den, c, ls, name) in enumerate((('observed', BLUE, '-', 'observed case'),
                                           ('fixed', PURPLE, '--', 'fixed denominator'))):
        g, out = gate_screen(den, grid)
        ax.step(g, out, where='post', color=c, ls=ls, lw=2, label=name)
        ax.plot(REPORTED['pi_upper'][i], -1.0, 'v', color=c, ms=8)
        ax.plot(REPORTED['pi_feasible'][i], -2.0, 'D', color=c, ms=6, mfc='none', mew=1.5)
    ax.plot([], [], 'v', color=GREY, ms=8, label='calibrated upper limit')
    ax.plot([], [], 'D', color=GREY, ms=6, mfc='none', mew=1.5, label='largest feasible value')
    ax.set_xlim(0, 0.52); ax.set_ylim(-2.8, 16.6); ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel('assumed non-repairing fraction $\\pi$')
    ax.set_ylabel('rows outside their\n95% observation interval')
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    _panel(ax, 'a', 'descriptive screen (16 rows)')

    ax = axs[1]
    vp = make_vpop(20000, muA, sig, rho)
    k_lo, k_hi = bridge_point(4.0)['k_eff'], bridge_point(60.0)['k_eff']
    ax.axvspan(np.log10(k_lo), np.log10(k_hi), color='#aed6f1', alpha=0.5, lw=0)
    ax.hist(np.log10(vp['k']), bins=70, color='#95a5a6', alpha=0.7)
    ax.axvline(np.log10(np.median(vp['k'])), color=RED, ls=':')
    top = ax.get_ylim()[1]
    ax.text(0.5 * (np.log10(k_lo) + np.log10(k_hi)), 1.02 * top, 'bridge\nrange', color=BLUE, fontsize=7, ha='center')
    ax.text(np.log10(k_lo) - 0.1, 0.85 * top, '%.0f%% slower' % (100 * np.mean(vp['k'] < k_lo)), fontsize=7, ha='right')
    ax.text(np.log10(k_hi) + 0.05, 0.82 * top, '%.0f%% faster than\nthe bridge at $B_0$' % (100 * np.mean(vp['k'] > k_hi)),
            fontsize=7)
    ax.set_ylim(0, 1.15 * top)
    ax.set_xlabel('log$_{10}$ patient repair rate (d$^{-1}$)'); ax.set_ylabel('virtual patients')
    _panel(ax, 'b', 'rates and the mappable range')

    ax = axs[2]
    wk = np.linspace(4, 130, 300)
    p0 = p_resp(7 * wk, muA, sig, nu, 0.75); p1 = p_resp(7 * wk, muA, sig, nu, 0.75, 0.20)
    ax.plot(wk, p0, color=BLUE, lw=2, label='$\\pi = 0$')
    ax.plot(wk, p1, '--', color=RED, lw=2, label='assumed $\\pi = 0.20$')
    ax.axhline(0.80, color=RED, ls=':'); ax.text(100, 0.82, 'asymptote of the\nassumed scenario', color=RED, fontsize=7, ha='center')
    for w in (24, 104):
        a, b = p_resp(7.0 * w, muA, sig, nu, 0.75), p_resp(7.0 * w, muA, sig, nu, 0.75, 0.20)
        ax.annotate('', xy=(w, a), xytext=(w, b), arrowprops=dict(arrowstyle='<->', color=GREY))
        ax.text(w + 4, 0.5 * (a + b) - 0.06 * (w == 24), '%.1f pts' % (100 * (a - b)), fontsize=7)
    ax.set_ylim(0, 1); ax.set_xlabel('week'); ax.set_ylabel('F-VASI75 fraction')
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    _panel(ax, 'c', 'an assumed stratum')

    fig.tight_layout(); fig.savefig(path, dpi=250); plt.close(fig)


def figure6(path, nfold=300):
    """Model against observation, by evidential class."""
    import matplotlib.pyplot as plt
    ds = dataset()
    muA, sig, nu, muV, rho, _ = unpack(ESTIMATE, False)
    groups = []

    cal = [dict(label=r['label'], model=predict_row(ESTIMATE, r, ds['eps']), obs=r['obs'],
                lo=r['lo'], hi=r['hi']) for r in repair_rows(ds)]
    m = fit_maint(ds)
    for blk in ds['maint']:
        S = maintenance_S(blk['t'], m['lam90_off'], m['lam75_off'], m['hazard_ratio'], blk['on'])
        for j, h in enumerate((90, 75)):
            cal.append(dict(label='%s, one-year maintenance of F-VASI%d' % (blk['tag'], h),
                            model=float(S[j]), obs=blk['S'][j], lo=blk['lo'][j], hi=blk['hi'][j]))
    groups.append(('Calibration (used in estimation)', BLUE, cal))

    ph2 = []
    for r in PHASE2:
        lo, hi = exact_interval(r['k'], r['n'])
        ph2.append(dict(label='%s, week %d, F-VASI%d' % (r['study'], r['t'] / 7, 100 * r['h']),
                        model=float(p_resp(r['t'], muA, sig, nu, r['h'])), obs=r['k'] / r['n'], lo=lo, hi=hi))
    groups.append(('Retrospective phase 2 transfer comparison (never used in estimation)', GREEN, ph2))

    for den, c, title in (('observed', RED, 'Temporal hold-out, trained and scored observed-case'),
                          ('fixed', PURPLE, 'Temporal hold-out, trained and scored with fixed denominators')):
        rows = []
        for fold in ('A', 'B', 'B-strict'):
            rows += holdout(fold, den, nfold)
        groups.append((title, c, rows))

    nrow = sum(len(g[2]) + 2 for g in groups)
    fig, ax = plt.subplots(figsize=(11.5, 0.2 * nrow + 1.2))
    y, ticks, labels = 0.0, [], []
    for title, c, rows in groups:
        ax.text(-5, y, title, color=c, fontsize=9, fontweight='bold', va='center')
        y -= 1.0
        for r in rows:
            ax.plot([100 * r['lo'], 100 * r['hi']], [y, y], color='#c5cccc', lw=4, solid_capstyle='butt')
            if 'pi_lo' in r:
                ax.plot([100 * r['pi_lo'], 100 * r['pi_hi']], [y - 0.3, y - 0.3], color=c, lw=1.2)
                ax.plot([100 * b for b in r['bounds']], [y + 0.3, y + 0.3], 'k^', ms=4)
            ax.plot([100 * r['obs']] * 2, [y - 0.35, y + 0.35], color='k', lw=1.6)
            inside = r['lo'] <= r['model'] <= r['hi']
            ax.plot(100 * r['model'], y, 'o', color=c, ms=6, mfc=c if inside else 'white', mew=1.5)
            ticks.append(y); labels.append(r['label']); y -= 1.0
        y -= 1.0
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(-6, 100); ax.set_ylim(y, 1.5)
    ax.set_xlabel('responder or maintenance percentage')
    ax.set_title('grey bar: 95% observation interval   |   tick: observed   |   dot: model (open if outside the grey bar)\n'
                 'hold-out rows: coloured line = 95% prediction interval; triangles = bounds if every unobserved '
                 'outcome failed or responded', fontsize=7, loc='left')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=250); plt.close(fig)
    return groups


def make_figures(outdir='figures', which=(2, 3, 4, 5, 6), nboot=500, nfold=100, iters=14, quick=False):
    """Write Figures 2-6 as PNG files into outdir.

    nboot   bootstrap replicates behind the bands and clouds of Figure 4
            (2000 were used for the reported intervals)
    nfold   bootstrap replicates per hold-out fold in Figure 6 (300 reported)
    iters   bisection steps of the transition densities in Figure 2
    quick   coarse grids and few replicates, to check the layout
    """
    import os
    import matplotlib
    matplotlib.use('Agg')
    os.makedirs(outdir, exist_ok=True)
    if quick:
        nboot, nfold, iters = 20, 10, 6
    name = lambda i: os.path.join(outdir, 'figure%d.png' % i)
    out = {}
    if 2 in which: out[2] = figure2(name(2), iters, quick)
    if 3 in which: out[3] = figure3(name(3))
    if 4 in which: out[4] = figure4(name(4), nboot, quick)
    if 5 in which: out[5] = figure5(name(5), quick)
    if 6 in which: out[6] = figure6(name(6), nfold)
    return out


# =============================================================================
# REFERENCE RUN
# =============================================================================
if __name__ == '__main__':
    import sys
    import time
    if len(sys.argv) > 1 and sys.argv[1] == 'figures':
        make_figures(sys.argv[2] if len(sys.argv) > 2 else 'figures')
        sys.exit(0)
    t0 = time.time()

    print('=' * 78)
    print('QSP model of follicular reserve and delayed repigmentation in vitiligo')
    print('=' * 78)

    # ---- clinical layer -----------------------------------------------------
    # Estimate in estimation coordinates [mu_A, log sigma, log nu, mu_V, rho],
    # so that the objective can be checked without a 48-start search.
    # fit_repair(nstart=48) estimates it again from the data.
    TH = np.array([-0.0243313946331044, 0.36604622063409903, 0.4075478793956757, -1.5228868800397044, 0.7047073310109451])
    print('\n1. CLINICAL LAYER (estimated from aggregate counts)')
    ds = dataset()
    print('   conventions: denominator=%s, extension=%s, eps=%.6f'
          % (ds['denominator'], ds['extension'], ds['eps']))
    est = natural(TH)
    print('   kA = %.6f /d   kV = %.6f /d   sigma = %.4f   nu = %.4f   rho = %.4f'
          % (est['kA'], est['kV'], est['sigma'], est['nu'], est['rho']))
    print('   between-patient SD of log rate = %.3f, visit-level SD = %.3f'
          % (est['sigma'] * np.sqrt(est['rho']), est['sigma'] * np.sqrt(1 - est['rho'])))
    J = J_repair(TH, False)
    print('   composite objective J = %.12f   (reference: 1418.970490441910)' % J)
    h = conditioning(TH)
    print('   Hessian rank %d/%d, condition number %.6f (identifiability only;'
          % (h['rank'], h['n'], h['cond']))
    print('   not Fisher information, since J counts overlapping visits more than once)')
    m = fit_maint()
    print('   maintenance: lam90 = %.6f /d, lam75 = %.6f /d, multiplier = %.4f'
          % (m['lam90_off'], m['lam75_off'], m['hazard_ratio']))

    # ---- responder probabilities -------------------------------------------
    muA, sig, nu, muV, rho, _ = unpack(TH, False)
    print('\n2. RESPONDER PROBABILITIES (active arm)')
    print('   %-8s %10s %10s %10s' % ('week', 'F-VASI50', 'F-VASI75', 'F-VASI90'))
    for t in (168.0, 364.0, 728.0):
        print('   %-8d %10.4f %10.4f %10.4f' % (t / 7,
              *[p_resp(t, muA, sig, nu, hh) for hh in (0.50, 0.75, 0.90)]))

    # ---- mechanistic layer and the bridge ----------------------------------
    print('\n3. MECHANISTIC LAYER (declared, not fitted)')
    print('   states = %d, parameter and switch entries = %d'
          % (len(NAMES), len(default_params())))
    print('   reference phenotype: nonsegmental, facial, B0 = %.0f cells/mm^2'
          % reference_params()['B0'])
    print('\n   repair-law summary of the mechanistic trajectory, by initial density:')
    print('   %-8s %-12s %-10s %s' % ('B', 'k_eff (/d)', 'nu_eff', 'identified'))
    for B in (4.0, 8.0, 20.736, 60.0):
        r = bridge_point(B)
        print('   %-8.3f %-12.6g %-10.4f %s' % (B, r['k_eff'], r['nu_eff'],
              'yes' if r['identified'] else 'no (on a bound)'))
    print('\n   Matching the clinical rate k_A = %.6f /d implies B = 20.736 cells/mm^2,'
          % est['kA'])
    print('   where the mechanistic exponent is 0.9364 against a clinical 1.5031.')
    print('   Matching the rate fixes the density, so this is an inference.')

    # ---- finite-horizon statements -----------------------------------------
    print('\n4. FINITE-HORIZON BEHAVIOUR (no curve fit; read off b_raw)')
    for wk in (52, 104, 260):
        BT = operational_transition(wk, 0.50)
        print('   lowest initial density reaching 50%% improvement by week %3d: %.2f cells/mm^2'
              % (wk, BT))

    # ---- untreated branches -------------------------------------------------
    print('\n5. UNTREATED RESERVE, FRONT FIXED')
    untreated_branches(verbose=True)
    print('   The lower branch is a plateau and not an equilibrium. The second')
    print('   long-run state is the empty reservoir, which is exactly absorbing')
    print('   because renewal is O(B^4) as B -> 0.')

    # ---- virtual population -------------------------------------------------
    print('\n6. VIRTUAL POPULATION (simulation of the clinical layer)')
    vp = make_vpop(200000, muA, sig, rho)
    worst = max(abs(responder_fraction(vp, t, hh, nu) - p_resp(t, muA, sig, nu, hh))
                for t in (168.0, 364.0, 728.0) for hh in (0.50, 0.75, 0.90))
    print('   marginal agreement with the analytic model, worst of 9: %.3f points'
          % (100 * worst))
    r90 = responders(vp, 364.0, 0.90, nu); r75 = responders(vp, 728.0, 0.75, nu)
    print('   conditional on week-52 F-VASI90 status: %.4f simulated vs %.4f analytic'
          % (float(np.mean(r75[~r90])), p_selected(728.0, muA, sig, nu, 0.75, rho)))

    print('\n%.0f s' % (time.time() - t0))
