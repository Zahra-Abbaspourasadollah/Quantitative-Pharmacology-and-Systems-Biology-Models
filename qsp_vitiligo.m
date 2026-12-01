function varargout = qsp_vitiligo(varargin)
%QSP_VITILIGO  Quantitative systems pharmacology model of follicular reserve
%   and delayed repigmentation in vitiligo.
%
%   Authors: Abbaspourasadollah, Z. and Tavassoly, I.
%
%   Contents
%   --------
%   The model has two layers and a bridge between them.
%
%     * Mechanistic layer: a 24-state network of melanocytes, follicular
%       precursors, the immune response, the topical drug and pigmentation.
%       Its 114 parameters are declared and none of them is fitted to a
%       clinical endpoint.  The layer is used to generate structural
%       hypotheses.
%     * Clinical layer: a reduced response model with eight parameters
%       estimated from aggregate clinical counts.  No individual-participant
%       data are used.
%     * Bridge: the clinical repair law is fitted to a mechanistic trajectory
%       so that the two layers can be compared through a rate and an
%       exponent.  Equating the rates fixes the follicular density, so the
%       implied density is an inference and the exponent is the quantity left
%       for comparison.
%
%   The mechanistic parameters must stay independent of the clinical
%   endpoints.  If one of them were tuned to a responder proportion,
%   agreement between the layers would only restate the fit.
%
%   The file also contains the aggregate data, the estimation routines, a
%   virtual population and the stability analysis of the untreated lesion.
%
%   Usage
%   -----
%       qsp_vitiligo                      % print the reference numbers
%       qsp_vitiligo('figures')           % write Figures 2-6 into ./figures
%
%       M   = qsp_vitiligo();             % struct of function handles
%       ds  = M.dataset();                % primary analysis conventions
%       r   = M.fit_repair(struct('nstart', 48));   % five repair parameters
%       est = M.natural(r.x);             % kA, kV, sigma, nu, rho
%       pt  = M.bridge_point(20.736);     % mechanistic rate and exponent
%       out = M.untreated_branches();     % untreated outcomes of the reserve
%
%   Numerical methods
%   -----------------
%   ode15s is used for the mechanistic layer, fminsearch for the clinical
%   fits, and a projected Levenberg-Marquardt iteration and a Newton iteration
%   (both in this file) for the repair-law fit and the stationary states.  No
%   toolbox is required.  The file runs in MATLAB R2016b or later and in GNU
%   Octave.
%
%   Reference values
%   ----------------
%       composite objective at the optimum     1418.970490441910
%       Hessian rank / condition number        5/5, 49.4505
%       implied density / k_eff / nu_eff       20.736 / 0.005809 / 0.9364
%       preserved branch                       B = 53.38, lambda = -9.94e-03 /d
%       depleted plateau                       B = 0.114, drift +5.8e-08 /d
%       empty reservoir                        exact equilibrium at B = 0

M = struct();
% clinical layer
M.burden = @burden;                 M.Qnu = @Qnu;
M.logQ = @logQ;                     M.p_resp = @p_resp;
M.c_h = @c_h;                       M.p_selected_multi = @p_selected_multi;
M.p_selected = @p_selected;         M.block_eps = @block_eps;
M.maintenance_S = @maintenance_S;   M.maintenance_states = @maintenance_states;
% data
M.dataset = @dataset;               M.phase2_data = @phase2_data;
M.data_sources = @data_sources;     M.missing_bounds = @missing_bounds;
M.nested_cov = @nested_cov;         M.vehicle_se = @vehicle_se;
M.maint_z_se = @maint_z_se;
% estimation
M.unpack = @unpack;                 M.natural = @natural;
M.cat_probs = @cat_probs;           M.J_repair = @J_repair;
M.J_maint = @J_maint;               M.fit_maint = @fit_maint;
M.fit_repair = @fit_repair;         M.fit_fast = @fit_fast;
M.conditioning = @conditioning;
% mechanistic layer
M.state_names = @state_names;       M.default_params = @default_params;
M.phenotype = @phenotype;           M.hill = @hill;
M.cover = @cover;                   M.rhs = @rhs;
M.simulate = @simulate;             M.simulate_dosed = @simulate_dosed;
M.reference_state = @reference_state;
M.scaled_residual = @scaled_residual;
% bridge
M.reference_params = @reference_params;
M.lesion_baseline = @lesion_baseline;   M.lesion_at = @lesion_at;
M.trajectory = @trajectory;         M.improvement_curve = @improvement_curve;
M.improvement_at = @improvement_at; M.time_to = @time_to;
M.operational_transition = @operational_transition;
M.allee_time = @allee_time;         M.repair_summary = @repair_summary;
M.fit_effective = @fit_effective;   M.bridge_point = @bridge_point;
M.invert_rate = @invert_rate;       M.fitted_rate_transition = @fitted_rate_transition;
% virtual population
M.make_vpop = @make_vpop;           M.responders = @responders;
M.responder_fraction = @responder_fraction;
M.selected_fraction = @selected_fraction;
M.map_reservoir = @map_reservoir;
% stability
M.jacobian = @jacobian;             M.boundary_states = @boundary_states;
M.untreated_branches = @untreated_branches;
M.reference_run = @reference_run;
% analyses behind the figures, and the figures
M.exact_interval = @exact_interval;     M.repair_rows = @repair_rows;
M.predict_row = @predict_row;           M.simulate_data = @simulate_data;
M.bootstrap = @bootstrap;               M.holdout = @holdout;
M.gate_screen = @gate_screen;           M.transition_density = @transition_density;
M.reserve_after = @reserve_after;       M.reserve_boundary = @reserve_boundary;
M.sensitivity_cases = @sensitivity_cases;
M.make_figures = @make_figures;

if nargin > 0 && strcmp(varargin{1}, 'figures')
    make_figures(varargin{2:end});
elseif nargout > 0
    varargout{1} = M;
else
    reference_run();
end
end


% ==============================================================================
% CLINICAL LAYER  (estimated; equations C1-C11)
% ==============================================================================
%
% Reduced-order response model.  Eight parameters are estimated in this layer:
%
%     k_A, k_V   median repair rates under active treatment and under vehicle
%     sigma      total dispersion of the visit score on the log-rate scale
%     nu         repair exponent
%     rho        correlation between the latent scores of two visits
%     lam90, lam75, hr   first-loss hazards under withdrawal and the multiplier
%                        under continued treatment
%
% No mechanistic rate, drug concentration, follicular density or subtype
% parameter appears in this layer.  The mechanistic layer is compared with it
% only through the bridge.
%
% Estimation coordinates
%     th = [mu_A, log sigma, log nu, mu_V, rho]   (+ logit pi when gated)
% with k = exp(mu)/TREF.  TREF = 168 d is the protocol reference visit.  It is a
% unit constant that fixes where mu is measured from.
%
% Variance decomposition (C4)
% Patient i has log rate   ln(TREF * k_i) = mu + sigma*sqrt(rho)*Z_i
% and the score assessed at visit j is
%     mu + ln(t_j/TREF) + sigma*[sqrt(rho)*Z_i + sqrt(1-rho)*eps_ij]
% with Z_i, eps_ij independent standard normal.  sigma is therefore the total
% dispersion of a visit score, sigma*sqrt(rho) is the between-patient dispersion
% of the log rate, and sigma*sqrt(1-rho) is the within-patient visit component.

function v = TREF()
% Protocol reference visit (days); a unit constant.
v = 168.0;
end

function v = NU1_TOL()
% Tolerance for the nu = 1 (exponential) branch.  burden() and Qnu() are
% inverse to each other and must use the same value.
v = 1e-10;
end

function y = normcdf_(x)
y = 0.5 * erfc(-x / sqrt(2));
end

function x = norminv_(u)
x = -sqrt(2) * erfcinv(2 * u);
end

% ----------------------------------------------------------------- repair ---
function b = burden(t, k, nu)
% Residual burden b(t) of the repair law  db/dt = -k b^nu,  b(0) = 1  (C1).
%
% Closed form (C2):
%     nu  = 1 :  b = exp(-k t)
%     nu ~= 1 :  b = [1 + (nu-1) k t]^(-1/(nu-1))
%
% For nu > 1 the burden never reaches zero.  For nu < 1 it reaches zero at
% the finite time t0 = 1/[(1-nu) k] and is held at zero afterwards.
%
% The power is evaluated as exp(-log1p(x)/(nu-1)), which keeps precision as
% nu approaches 1 and passes smoothly into the exponential limit.
if abs(nu - 1.0) < NU1_TOL()
    b = exp(-k * t);
    return
end
x = (nu - 1.0) * k * t;
if nu < 1.0
    alive = x > -1.0;                 % the burden is zero once 1 + x = 0
    b = zeros(size(t));
    b(alive) = exp(-log1p(x(alive)) / (nu - 1.0));
else
    b = exp(-log1p(x) / (nu - 1.0));
end
end

function q = Qnu(h, nu)
% Cumulative repair opportunity needed to reach improvement h  (C3).
%
%     Q_nu(h) = int_0^h (1-s)^-nu ds = [(1-h)^(1-nu) - 1] / (nu - 1)
%
% A patient is a responder at threshold h once k*t >= Q_nu(h), so the response
% time is t = Q_nu(h)/k and the model is a probit in log time.  Q is strictly
% increasing in h and, for h fixed, strictly increasing in nu, so nu is
% identified from the spacing of the F-VASI50/75/90 curves and not from their
% level.
if abs(nu - 1.0) < NU1_TOL()
    q = -log1p(-h);
else
    q = expm1((1.0 - nu) * log1p(-h)) / (nu - 1.0);
end
end

function v = logQ(h, nu)
% ln Q_nu(h); the responder threshold on the log-score scale.
v = log(Qnu(h, nu));
end

function P = p_resp(t, mu, sigma, nu, h, pig)
% Marginal responder probability at threshold h and time t  (C5).
%
%     P = (1 - pi) * Phi( [mu + ln(t/TREF) - ln Q_nu(h)] / sigma )
%
% pig is the fraction of patients in whom no repair occurs within the analysis
% window.  A gated patient is never a responder, so the gate scales every
% response probability.  pig = 0 gives the ungated model.
if nargin < 6, pig = 0.0; end
z = (mu + log(t / TREF()) - logQ(h, nu)) / sigma;
P = (1.0 - pig) * normcdf_(z);
end

function c = c_h(t, mu, sigma, nu, h)
% Standardised threshold crossing point: responder <=> Z >= c_h  (C5).
c = (logQ(h, nu) - mu - log(t / TREF())) / sigma;
end

% ------------------------------------------------- selected-cohort copula ---
% The open-label extension cohort consists of participants who had not reached
% F-VASI90 at week 52.  Its week-24 row is therefore conditional on a later
% outcome, and every row needs the joint law of two visit scores.  A Gaussian
% copula with correlation rho is used, which is the correlation implied by the
% shared patient effect in C4.
%
% The integral is over the latent score at the selection visit.  After the
% substitution u = Phi(z) the half-line (-inf, c0] maps onto (0, Phi(c0)] and
% the integrand is smooth and bounded, so 96-node Gauss-Legendre quadrature is
% sufficient.

function [x, w] = gauss_legendre(n)
% Nodes and weights on [-1, 1] from the Jacobi matrix (Golub-Welsch).
persistent xs ws ns
if isempty(ns) || ns ~= n
    k = 1:n-1;
    beta = k ./ sqrt(4 * k.^2 - 1);
    [V, D] = eig(diag(beta, 1) + diag(beta, -1));
    [xs, order] = sort(diag(D));
    ws = 2 * (V(1, order).^2).';
    ns = n;
end
x = xs; w = ws;
end

function out = p_selected_multi(t, mu, sigma, nu, hs, rho, t_sel, h_sel, pig, epsm)
% P(responder at each h in hs, at time t | member of the extension cohort)
% (C6-C9).
%
% The cohort is a mixture of two strata, because five participants who had
% reached F-VASI90 at week 52 were assigned to it and analysed as observed:
%
%   * a fraction 1-epsm selected on not having reached h_sel at t_sel.  Their
%     probability is the Gaussian-copula conditional (C7);
%   * a fraction epsm selected on having reached it.  Their probability is the
%     complementary conditional (C8).
%
% The cohort probability is the mixture of the two (C9).  epsm = 0 gives exact
% selection.
%
% A gated patient is never a responder and is therefore always eligible, so
% the gate reweights the eligible stratum:
%
%     P(eligible) = pi + (1 - pi) * P0,     P0 = Phi(c0),
%
% and only the ungated part (1-pi) can contribute responders.  The misassigned
% stratum carries no gate factor, because conditioning on response at the
% selection visit already excludes gated patients.
%
% At t == t_sel the same observation defines eligibility and outcome, so the
% relation is exact truncation (the rho -> 1 limit) and the copula is not
% used.  The function is therefore discontinuous in t at t_sel.
if nargin < 7 || isempty(t_sel), t_sel = 364.0; end
if nargin < 8 || isempty(h_sel), h_sel = 0.90; end
if nargin < 9 || isempty(pig), pig = 0.0; end
if nargin < 10 || isempty(epsm), epsm = 0.0; end
hs = hs(:).';
out = zeros(1, numel(hs));
c0 = c_h(t_sel, mu, sigma, nu, h_sel);
P0 = normcdf_(c0);                         % ungated P(not a responder at selection)
denom = pig + (1.0 - pig) * P0;            % P(eligible), gate included
if denom <= 0
    return
end

if abs(t - t_sel) < 1e-9
    % ---- exact truncation at the selection visit itself
    % Eligible stratum:  P(R_h | not R_h_sel) = [P(R_h) - P(R_h_sel)] / [1 - P(R_h_sel)]
    % This holds because the response sets are nested (R_h_sel is contained
    % in R_h for h <= h_sel), so h > h_sel is rejected.
    if any(hs > h_sel + 1e-12)
        error('qsp_vitiligo:nestedThresholds', ...
              ['p_selected_multi: the same-visit truncation branch requires ', ...
               'nested thresholds h <= h_sel (h_sel = %g).'], h_sel);
    end
    p0 = p_resp(t_sel, mu, sigma, nu, h_sel, pig);
    p_el = (p_resp(t, mu, sigma, nu, hs, pig) - p0) / max(1.0 - p0, 1e-12);
    % A week-52 F-VASI90 responder is also an F-VASI75 responder, so the
    % misassigned stratum responds with probability 1 at h <= h_sel.
    out = (1.0 - epsm) * p_el + epsm;
    return
end

% ---- Gaussian-copula branch
% joint = P(Z_t >= c_h, Z_sel < c0)
%       = int_{-inf}^{c0} phi(z) * P(Z_t >= c_h | Z_sel = z) dz
% with Z_t | Z_sel = z  ~  N(rho z, 1 - rho^2).
[glx, glw] = gauss_legendre(96);
u = 0.5 * P0 * (glx + 1.0);                % substitute u = Phi(z) on (0, P0]
z = norminv_(min(max(u, 1e-15), 1 - 1e-15));
r = min(max(rho, 0.0), 0.999999);          % keep the conditional variance positive
s = sqrt(max(1.0 - r * r, 1e-15));
for i = 1:numel(hs)
    ch = c_h(t, mu, sigma, nu, hs(i));
    joint = 0.5 * P0 * sum(glw .* normcdf_((r * z - ch) / s));
    % eligible stratum: only ungated patients can respond, over P(eligible)
    p_el = (1.0 - pig) * joint / denom;
    % misassigned stratum: P(R_h, R_sel) / P(R_sel)
    if (1.0 - P0) > 1e-12
        p_mis = (normcdf_(-ch) - joint) / (1.0 - P0);
    else
        p_mis = 1.0;
    end
    out(i) = (1.0 - epsm) * p_el + epsm * min(max(p_mis, 0.0), 1.0);
end
end

function P = p_selected(t, mu, sigma, nu, h, rho, t_sel, h_sel, pig, epsm)
% Scalar form of p_selected_multi.
if nargin < 7, t_sel = []; end
if nargin < 8, h_sel = []; end
if nargin < 9, pig = []; end
if nargin < 10, epsm = []; end
P = p_selected_multi(t, mu, sigma, nu, h, rho, t_sel, h_sel, pig, epsm);
end

function e = block_eps(n_misassigned, n_block)
% Conditional misassignment fraction of a block with denominator n_block.
%
% The primary analysis uses eps = 5/221 (the week-52 denominator) for all
% three extension visits, whose denominators are 222, 221 and 177.  Supplying
% block_eps(5, n) for each block changes the week-104 selected probabilities
% by at most 0.28 percentage points.
e = n_misassigned / n_block;
end

% ------------------------------------------------------------ maintenance ---
function [S90, S75] = maintenance_S(t, lam90, lam75, hr, on_treatment)
% Nested first-loss survival  (C10):  S90 = exp(-lam90 f t), S75 = exp(-lam75 f t),
% with f = hr on continued treatment and f = 1 after withdrawal.
%
% First loss is the first time the participant drops below the stated
% threshold.  Losing F-VASI90 is at least as easy as losing F-VASI75, so the
% hazards are nested, lam90 >= lam75, and S90 <= S75 at every t.  The common
% multiplier hr summarises the four one-year Kaplan-Meier estimates jointly
% and is not the Cox hazard ratio for relapse reported by the trial.
if on_treatment, f = hr; else, f = 1.0; end
S90 = exp(-lam90 * f * t);
S75 = exp(-lam75 * f * t);
end

function [H, Mid, L] = maintenance_states(t, lam90, lam75, hr, on_treatment)
% Three-state occupancy  (C11): (H, M, L) = (no loss, lost 90 not 75, lost 75).
%
% H = S90, M = S75 - S90, L = 1 - S75.  The three sum to 1, and M >= 0
% requires the nesting lam90 >= lam75 imposed in fit_maint.
[H, S75] = maintenance_S(t, lam90, lam75, hr, on_treatment);
Mid = S75 - H;
L = 1.0 - S75;
end


% ==============================================================================
% AGGREGATE CLINICAL DATA  (aggregate counts only)
% ==============================================================================
%
% No individual-patient data.  Every count below is an aggregate taken from the
% source listed for its block in data_sources().
%
% Two analysis choices are set here:
%
% denominator
%     'observed'  observed-case denominators (primary analysis).
%     'fixed'     fixed-denominator non-responder sensitivity: every visit of a
%                 stream is given the largest denominator of that stream and the
%                 added, unobserved outcomes are placed in the lowest category.
%                 This is one assumption about missing outcomes and not a bound,
%                 since missing participants could also respond at a higher rate.
%
% extension
%     How the five participants who had reached F-VASI90 at week 52 but were
%     assigned to the open-label extension cohort (Harris et al., 2026) are
%     handled.
%     'mixture'            (primary) counts as reported; a fraction eps = 5/221
%                          of the cohort are week-52 F-VASI90 responders and the
%                          rest are selected on week-52 F-VASI90 non-response.
%     'as_published'       counts as reported, exact selection assumed (eps = 0).
%     'w52_only'           remove the five from the week-52 row only (63/216).
%     'bracket_resp'       remove five responders from every visit and threshold.
%     'bracket_nonresp'    remove five non-responders at week 24, the five at
%                          week 52, and assume they were not assessed at week 104.
%     'omit_w52'           drop the week-52 extension row.

function b = count_block(tag, t, n, thr, counts)
b = struct('tag', tag, 't', t, 'n', n, 'thr', thr, 'counts', counts);
end

function ds = dataset(denominator, extension)
% Assemble the calibration data under the named analysis conventions.
if nargin < 1 || isempty(denominator), denominator = 'observed'; end
if nargin < 2 || isempty(extension), extension = 'mixture'; end
assert(any(strcmp(denominator, {'observed', 'fixed'})));
assert(any(strcmp(extension, {'mixture', 'as_published', 'w52_only', ...
                              'bracket_resp', 'bracket_nonresp', 'omit_w52'})));

par = {count_block('Active W24', 168.0, 394, [0.50 0.75 0.90], [190 82 58 64]), ...
       count_block('Active W52', 364.0, 350, [0.50 0.75 0.90], [89 85 70 106])};
sel = {count_block('Selected OLE W24',  168.0, 222, 0.75, [182 40]), ...
       count_block('Selected OLE W52',  364.0, 221, 0.75, [153 68]), ...
       count_block('Selected OLE W104', 728.0, 177, [0.75 0.90], [60 57 60])};
m = 5;                     % week-52 F-VASI90 responders in the extension cohort
epsm = 0.0;
switch extension
    case 'mixture'
        epsm = m / 221.0;
    case 'w52_only'
        sel{2}.counts = [153, 68 - m];      sel{2}.n = 221 - m;
    case 'bracket_resp'
        sel{1}.counts = [182, 40 - m];      sel{1}.n = 222 - m;
        sel{2}.counts = [153, 68 - m];      sel{2}.n = 221 - m;
        sel{3}.counts = [60, 57, 60 - m];   sel{3}.n = 177 - m;
    case 'bracket_nonresp'
        sel{1}.counts = [182 - m, 40];      sel{1}.n = 222 - m;
        sel{2}.counts = [153, 68 - m];      sel{2}.n = 221 - m;
    case 'omit_w52'
        sel = sel([1 3]);
end
if strcmp(denominator, 'fixed')
    par = fix_denominator(par);
    sel = fix_denominator(sel);
end

veh = {struct('tag', 'TRuE-V1 vehicle W24', 't', 168.0, 'n', 109, ...
              'thr', [0.50 0.75 0.90], 'p', [0.169 0.074 0.022], ...
              'lo', [0.093 0.022 0.000], 'hi', [0.246 0.126 0.051]), ...
       struct('tag', 'TRuE-V2 vehicle W24', 't', 168.0, 'n', 109, ...
              'thr', [0.50 0.75 0.90], 'p', [0.209 0.114 0.013], ...
              'lo', [0.129 0.052 0.000], 'hi', [0.289 0.177 0.038])};
% S, lo, hi are ordered [S90, S75]
mnt = {struct('tag', 'Withdrawal', 'on', false, 'n', 56, 't', 364.0, ...
              'S', [0.240 0.650], 'lo', [0.068 0.491], 'hi', [0.468 0.770]), ...
       struct('tag', 'Continued', 'on', true, 'n', 55, 't', 364.0, ...
              'S', [0.737 0.843], 'lo', [0.587 0.711], 'hi', [0.839 0.918])};

ds = struct();
ds.parent = par;  ds.selected = sel;  ds.vehicle = veh;  ds.maint = mnt;
ds.eps = epsm;    ds.denominator = denominator;  ds.extension = extension;
ds.n_misassigned = m;
ds.n_randomised_active = 443;   % intention-to-treat active arm, TRuE-V1 + TRuE-V2
end

function blocks = fix_denominator(blocks)
N = max(cellfun(@(b) b.n, blocks));
for i = 1:numel(blocks)
    blocks{i}.counts(1) = blocks{i}.counts(1) + N - blocks{i}.n;
    blocks{i}.n = N;
end
end

function T = phase2_data()
% Retrospective phase 2 subsets, never used in estimation.
% Columns: study (1 = dose-ranging, 2 = mechanism-of-action), t (days), h, k, n.
T = [1 168 0.75  4 11;  1 168 0.90 3 11;  1 364 0.75  6 10;  1 364 0.90 4 10; ...
     2 168 0.75  8 20;  2 168 0.90 4 20;  2 364 0.75 14 19;  2 364 0.90 9 19];
end

function S = data_sources()
S = struct();
S.parent   = ['Wolkerstorfer et al., ISPOR Europe 2023, poster PCR256 ', ...
              '(paired VNS and F-VASI assessments; post hoc subset of the 443 ', ...
              'randomised active-arm participants)'];
S.selected = 'Harris et al., Br J Dermatol 2026;194:591-593 (observed data)';
S.vehicle  = ['Rosmarin et al., N Engl J Med 2022;387:1445-1455, Supplementary ', ...
              'Table S2 (multiple-imputation estimates)'];
S.maint    = 'Harris et al., Br J Dermatol 2026;194:971-973 (Kaplan-Meier estimates)';
S.phase2   = 'Phase 2 posters (post hoc subsets)';
end

function [lo, hi] = missing_bounds(k, n, N)
% Bounds on a response fraction in a common cohort of size N when k of the n
% assessed responded: all missing fail, all missing respond.
lo = k / N;
hi = (k + N - n) / N;
end

function C = nested_cov(p, se)
% Working covariance for nested indicators: C_ij = min(p_i,p_j) - p_i p_j,
% converted to a correlation and rescaled by the reported marginal SEs.
p = p(:); se = se(:);
C = min(p, p.') - p * p.';
d = sqrt(max(diag(C), 1e-12));
R = C ./ (d * d.');
R(1:numel(p)+1:end) = 1.0;
C = R .* (se * se.');
end

function se = vehicle_se(blk)
% SE from interval width/3.92; intervals truncated at zero use the
% untruncated upper half-width/1.96.
se = (blk.hi - blk.lo) / 3.92;
trunc = blk.lo <= 0.0;
se(trunc) = (blk.hi(trunc) - blk.p(trunc)) / 1.96;
end

function z = cloglog(S)
z = log(-log(min(max(S, 1e-12), 1 - 1e-12)));
end

function [z, se] = maint_z_se(blk)
% z = log(-log S); SE from the cloglog-transformed interval.
z = cloglog(blk.S);
se = abs((cloglog(blk.lo) - cloglog(blk.hi)) / 3.92);
end


% ==============================================================================
% COMPOSITE OBJECTIVE AND ESTIMATION
% ==============================================================================
%
% J_repair is a composite (pseudo-) objective and not a log-likelihood:
%
%   * The two parent blocks (Active W24, n=394; Active W52, n=350) are the same
%     active-arm participants seen at two visits, and the three extension blocks
%     (n=222, 221, 177) are the same cohort seen at three visits.  Each block is
%     entered as an independent multinomial, so within-patient information is
%     counted about twice in the parent stream and three times in the extension
%     stream.
%   * The vehicle term is a Gaussian quadratic form on multiple-imputation
%     percentages, i.e. a summary-statistic penalty.
%
% For this reason no interval, standard error or likelihood-ratio statistic is
% derived from the Hessian of J.  conditioning() returns the Hessian only as an
% identifiability diagnostic (rank and condition number).  Uncertainty is
% obtained from a patient-level parametric bootstrap, which resamples whole
% virtual patients with one shared latent Z and independent visit innovations
% and therefore respects the dependence between visits.
%
% sigma and nu are estimated on the log scale because both are positive and
% span an order of magnitude; rho is estimated directly because it is bounded
% in [0,1) and the objective is flat in it near 0.

function [x0, lo, hi] = repair_box()
% Default start and the box from which the random starts are drawn.
x0 = [0.0, log(1.4), log(1.5), log(0.22), 0.66];
lo = [-4, -2, -3, -6, 0.0];
hi = [ 4,  2,  2,  2, 0.999];
end

function [muA, sig, nu, muV, rho, pig] = unpack(th, gated)
% Estimation coordinates -> natural scale.  pig is 0 unless the gate is on.
if nargin < 2, gated = false; end
muA = th(1); sig = exp(th(2)); nu = exp(th(3)); muV = th(4); rho = th(5);
if gated
    pig = 1.0 / (1.0 + exp(-th(6)));
else
    pig = 0.0;
end
end

function est = natural(th, gated)
% Reporting view of a parameter vector: rates per day, not log-medians.
if nargin < 2, gated = false; end
[muA, sig, nu, muV, rho, pig] = unpack(th, gated);
est = struct('kA', exp(muA) / TREF(), 'kV', exp(muV) / TREF(), ...
             'sigma', sig, 'nu', nu, 'rho', rho, 'pi', pig);
end

function out = cat_probs(p, pfloor)
% Nested responder probabilities (decreasing in h) -> disjoint categories.
%
% Input  p  = [P(>=h1), P(>=h2), ...] with h1 < h2 < ... (so p is decreasing).
% Output    = [1-p1, p1-p2, ..., p_{m-1}-p_m, p_m],
% the probabilities of the disjoint F-VASI bands the counts are reported in.
%
% If any category falls below the floor, the nested probabilities are clipped
% into [floor, 1], made monotone with a running minimum and differenced, and
% the result is renormalised so that it remains a probability vector.
if nargin < 2, pfloor = 1e-12; end
p = min(max(p(:).', 0.0), 1.0);
out = [1.0 - p(1), -diff(p), p(end)];
if min(out) >= pfloor
    return
end
q = cummin(min(max(p, pfloor), 1.0));
out = max([1.0 - q(1), -diff(q), q(end)], pfloor);
out = out / sum(out);
end

function J = J_repair(th, gated, blocks, ds, drop)
% Negative composite log-objective of the five (or six) repair parameters.
%
% blocks  cell array with a subset of {'parent', 'selected', 'vehicle'}.
% drop    cell array of tags of visit rows to leave out (temporal hold-out).
%
% Infeasible parameters return 1e12, so a derivative-free search that leaves
% the feasible set stalls there and is excluded from the convergence count.
if nargin < 2 || isempty(gated), gated = false; end
if nargin < 3 || isempty(blocks), blocks = {'parent', 'selected', 'vehicle'}; end
if nargin < 4 || isempty(ds), ds = dataset(); end
if nargin < 5, drop = {}; end
[muA, sig, nu, muV, rho, pig] = unpack(th, gated);
if ~(sig > 0 && nu > 0 && rho >= 0.0 && rho < 1.0)
    J = 1e12;
    return
end
J = 0.0;

% --- parent active arm: multinomial over the nested F-VASI bands
if any(strcmp('parent', blocks))
    for i = 1:numel(ds.parent)
        b = ds.parent{i};
        if any(strcmp(b.tag, drop)), continue; end
        pr = cat_probs(p_resp(b.t, muA, sig, nu, b.thr, pig));
        J = J - sum(b.counts .* log(pr));
    end
end

% --- extension cohort: same, through the selection copula
% ds.eps carries the misassignment weight of the analysis convention.
if any(strcmp('selected', blocks))
    for i = 1:numel(ds.selected)
        b = ds.selected{i};
        if any(strcmp(b.tag, drop)), continue; end
        pr = cat_probs(p_selected_multi(b.t, muA, sig, nu, b.thr, rho, [], [], pig, ds.eps));
        J = J - sum(b.counts .* log(pr));
    end
end

% --- vehicle arm: Gaussian summary
% The vehicle values are multiple-imputation percentages with confidence
% intervals.  They are entered as a correlated normal summary with the
% working covariance of nested indicators, since converting them to counts
% would assume a sample size that the imputation does not have.
if any(strcmp('vehicle', blocks))
    for i = 1:numel(ds.vehicle)
        b = ds.vehicle{i};
        if any(strcmp(b.tag, drop)), continue; end
        if isfield(b, 'se') && ~isempty(b.se)
            se = b.se;
        else
            se = vehicle_se(b);
        end
        Cv = nested_cov(b.p, se);
        r = (p_resp(b.t, muV, sig, nu, b.thr, pig) - b.p).';
        J = J + 0.5 * (r.' * (Cv \ r));
    end
end
end

% ------------------------------------------------------------ maintenance ---
function [X, z, Cm] = maint_design(ds)
% GLS design for the four one-year Kaplan-Meier estimates.
%
% Rows are ordered (withdrawal-90, withdrawal-75, continued-90, continued-75)
% and the coordinates are b = (log 364*lam90_off, log 364*lam75_off, log hr),
% so that on the complementary log-log scale z = log(-log S) the model is
% linear, z = X b.  The design has rank 3 with 4 observations.
%
% The covariance is block diagonal by cohort, because the withdrawal and
% continued cohorts are different participants.  Within a cohort it is the
% covariance of nested indicators, min(p_i,p_j) - p_i p_j, converted to a
% correlation and rescaled by the cloglog-scale SEs.
X = [1 0 0; 0 1 0; 1 0 1; 0 1 1];
z = zeros(4, 1); se = zeros(4, 1); Cm = zeros(4, 4);
for i = 1:2
    blk = ds.maint{i};
    if isfield(blk, 'z') && ~isempty(blk.z)
        zz = blk.z; ss = blk.se;
    else
        [zz, ss] = maint_z_se(blk);
    end
    k = 2 * i - 1;
    z(k:k+1) = zz(:); se(k:k+1) = ss(:);
    Cm(k:k+1, k:k+1) = nested_cov(1 - blk.S, se(k:k+1));
end
end

function J = J_maint(bm, ds)
% GLS objective on the log cumulative hazards;
% bm = (log 364 l90, log 364 l75, log hr).
if nargin < 2 || isempty(ds), ds = dataset(); end
[X, z, Cm] = maint_design(ds);
r = X * bm(:) - z;
J = 0.5 * (r.' * (Cm \ r));
end

function out = fit_maint(ds)
% Estimate (lam90_off, lam75_off, hr).
%
% The objective is quadratic, so the generalised least-squares solution is
% used directly.  If it violates the nesting lam90 >= lam75, the problem is
% solved again with lam90 = lam75, which is the solution of the
% inequality-constrained problem whenever the constraint binds.  With the
% present data the constraint is inactive.
if nargin < 1 || isempty(ds), ds = dataset(); end
[X, z, Cm] = maint_design(ds);
A = X.' * (Cm \ X);
g = X.' * (Cm \ z);
b = A \ g;
active = b(1) < b(2);
if active
    c = [1 -1 0];
    sol = [A, c.'; c, 0] \ [g; 0];
    b = sol(1:3);
end
out = struct('lam90_off', exp(b(1)) / 364.0, 'lam75_off', exp(b(2)) / 364.0, ...
             'hazard_ratio', exp(b(3)), 'J', J_maint(b, ds), 'b', b.', ...
             'constraint_active', active);
end

% -------------------------------------------------------------- estimation ---
function [x, fval] = nm(f, s)
% Nelder-Mead, restarted once from its own result.  The restart rebuilds a
% simplex that may have collapsed along one direction.
o1 = optimset('TolX', 1e-10, 'TolFun', 1e-12, 'MaxIter', 8000, ...
              'MaxFunEvals', 8000, 'Display', 'off');
o2 = optimset(o1, 'TolX', 1e-12, 'TolFun', 1e-14);
x = fminsearch(f, s, o1);
[x, fval] = fminsearch(f, x, o2);
end

function v = getopt(o, name, default)
if isstruct(o) && isfield(o, name) && ~isempty(o.(name))
    v = o.(name);
else
    v = default;
end
end

function set_seed(seed)
if exist('rng', 'file') || exist('rng', 'builtin')
    rng(seed, 'twister');
else
    rand('twister', seed); randn('twister', seed); %#ok<RAND>
end
end

function best = fit_repair(o)
% Multi-start derivative-free fit of the repair parameters.
%
% o is a struct with optional fields
%     gated     estimate the gate fraction (default false)
%     fixed_pi  hold the gate fraction at this value and estimate the other
%               five (used by the gate profile and the descriptive screen)
%     blocks, drop, ds   passed to J_repair
%     nstart    number of starts (default 48)
%     seed      seed of the random starts (default 20261011)
%     x0        first start (default: the built-in start)
%
% Returns a struct with x in estimation coordinates (logit pi appended when
% the gate is on), fun, and nconv, the number of starts that reached the best
% objective to within 1e-6.
%
% The box is the region from which the random starts are drawn.  It is not a
% constraint: Nelder-Mead is unbounded, and a start that leaves the feasible
% region stalls at the constant 1e12 returned by J_repair and is not counted
% in nconv.
if nargin < 1, o = struct(); end
gated = getopt(o, 'gated', false);
fixed_pi = getopt(o, 'fixed_pi', []);
blocks = getopt(o, 'blocks', []);
drop = getopt(o, 'drop', {});
ds = getopt(o, 'ds', dataset());
nstart = getopt(o, 'nstart', 48);
[X0, lo, hi] = repair_box();
base = getopt(o, 'x0', X0);  base = base(1:5);
set_seed(getopt(o, 'seed', 20261011));

free_gate = gated && isempty(fixed_pi);
lp = [];
if ~isempty(fixed_pi)
    if fixed_pi > 0, lp = log(fixed_pi / (1 - fixed_pi)); else, lp = -40.0; end
end
if free_gate
    base = [base, -2.0]; lo = [lo, -8.0]; hi = [hi, 4.0];
end
use_gate = gated || ~isempty(lp);
f = @(v) J_repair([v(:).', lp], use_gate, blocks, ds, drop);

best = struct('x', [], 'fun', Inf);
vals = [];
for i = 1:nstart
    if i == 1
        s = base;
    else
        s = lo + rand(1, numel(lo)) .* (hi - lo);
    end
    [x, fv] = nm(f, s);
    if isfinite(fv)
        vals(end + 1) = fv; %#ok<AGROW>
        if fv < best.fun
            best.x = x(:).'; best.fun = fv;
        end
    end
end
best.nconv = sum(vals < best.fun + 1e-6);
best.nstart = nstart;
if ~isempty(lp)
    best.x = [best.x, lp];
end
end

function out = conditioning(th, gated, blocks, ds, drop, rel)
% Numerical Hessian of the composite objective at th.
%
% Returns eigenvalues (ascending), condition number and numerical rank.
%
% The Hessian is used only as an identifiability diagnostic.  Because J
% counts overlapping visits more than once, it is not Fisher information and
% no interval is computed from it.  A rank below n means that the data subset
% does not determine all the repair parameters.
if nargin < 2 || isempty(gated), gated = false; end
if nargin < 3, blocks = []; end
if nargin < 4 || isempty(ds), ds = dataset(); end
if nargin < 5, drop = {}; end
if nargin < 6, rel = 1e-4; end
n = 5 + gated;
th = th(1:n); th = th(:).';
h = max(abs(th), 1.0) * rel;
f = @(v) J_repair(v, gated, blocks, ds, drop);
H = zeros(n);
f0 = f(th);
for i = 1:n
    for j = i:n
        ei = zeros(1, n); ej = zeros(1, n); ei(i) = h(i); ej(j) = h(j);
        if i == j
            H(i, i) = (f(th + ei) - 2 * f0 + f(th - ei)) / h(i)^2;
        else
            H(i, j) = (f(th + ei + ej) - f(th + ei - ej) ...
                       - f(th - ei + ej) + f(th - ei - ej)) / (4 * h(i) * h(j));
            H(j, i) = H(i, j);
        end
    end
end
ev = sort(real(eig((H + H.') / 2)));
out = struct('eig', ev.', 'cond', ev(end) / max(ev(1), 1e-300), ...
             'rank', sum(ev > 1e-8 * ev(end)), 'n', n);
end

function best = fit_fast(o)
% Single-start fit for resampled data sets, where the start is the estimate
% from the real data.  Nelder-Mead is run inside the box of the repair
% parameters.  o has the fields of fit_repair and, in addition, 'free', the
% indices of the five repair coordinates that are estimated (the others stay
% at x0).
if nargin < 1, o = struct(); end
gated = getopt(o, 'gated', false);
fixed_pi = getopt(o, 'fixed_pi', []);
blocks = getopt(o, 'blocks', []);
drop = getopt(o, 'drop', {});
ds = getopt(o, 'ds', dataset());
[X0, LO, HI] = repair_box();
x0 = getopt(o, 'x0', X0);
base = x0(1:5);
idx = getopt(o, 'free', 1:5);
lo = LO(idx); hi = HI(idx);
s = min(max(base(idx), lo + 1e-6), hi - 1e-6);
lp = [];
if ~isempty(fixed_pi)
    if fixed_pi > 0, lp = log(fixed_pi / (1 - fixed_pi)); else, lp = -40.0; end
end
free_gate = gated && isempty(fixed_pi);
if free_gate
    if numel(x0) > 5, g0 = x0(6); else, g0 = -3.0; end
    s = [s, min(max(g0, -11.5), 3.5)]; lo = [lo, -12.0]; hi = [hi, 4.0];
end
use_gate = gated || ~isempty(lp);
nfree = numel(idx);

    function thf = full(u)
        thf = base; thf(idx) = u(1:nfree);
        if free_gate
            thf = [thf, u(end)];
        elseif ~isempty(lp)
            thf = [thf, lp];
        end
    end
    function Jb = boxed(w)
        w = w(:).';
        if any(w < lo) || any(w > hi)
            Jb = 1e12;
        else
            Jb = J_repair(full(w), use_gate, blocks, ds, drop);
        end
    end

opt = optimset('TolX', 1e-9, 'TolFun', 1e-11, 'MaxIter', 3000, ...
               'MaxFunEvals', 3000, 'Display', 'off');
v = fminsearch(@boxed, s, opt);
[v, fv] = fminsearch(@boxed, v, opt);
best = struct('x', full(v(:).'), 'fun', fv);
end


% ==============================================================================
% MECHANISTIC LAYER  (declared, 24 states; equations A1-A13, M1-M24)
% ==============================================================================
%
% The mechanistic network.  Auxiliary equations are tagged A1-A13 and state
% equations M1-M24.  No parameter of this layer is fitted to a clinical
% endpoint; the clinical layer is estimated separately and the two are compared
% only through the bridge.
%
% State vector (index in brackets)
%   Ms, Mr    [1,2]    susceptible / resistant epidermal melanocytes   cells mm^-2
%   Bs, Br    [3,4]    susceptible / resistant follicular precursors   cells mm^-2
%   Mb        [5]      melanoblasts in transit                         cells mm^-2
%   R         [6]      oxidative stress index (1 = normal skin)
%   H         [7]      damage-associated molecular patterns
%   Dc        [8]      activated dendritic cells
%   Tn        [9]      melanocyte-reactive CD8 clone, draining node    cells
%   Te, Trm   [10,11]  lesional effector / resident memory T cells     cells mm^-2
%   G         [12]     interferon-gamma
%   C9, C10   [13,14]  CXCL9, CXCL10
%   L15       [15]     IL-15
%   P         [16]     keratinocyte phospho-STAT1
%   N         [17]     neurogenic tone
%   Adh       [18]     melanocyte adhesion index (1 = intact)
%   Asc       [19]     surface drug depot                              ug cm^-2
%   Cve,Cde,Cpl [20-22]  viable epidermis / dermis / plasma drug       nM
%   Pig       [23]     pigmented fraction (0-1)
%   A         [24]     lesion area                                     mm^2
%
% Conventions
% * The composition ratios Bs/(Bs+Br) and Ms/(Ms+Mr) are undefined when both
%   pools are empty and are assigned the value 0 there.  This is a boundary
%   convention.  It has no effect on the dynamics, because at Bs+Br = 0 the
%   melanoblast influx is zero (cover(0) = 0, so Mcap = 0 and room = 0).
% * An empty reservoir is an invariant state only when the lesion front is fixed
%   (vf = 0).  An advancing front carries unaffected follicles into the lesion
%   (M3, M4: g(phi B0 - Bs)), so d(Bs+Br)/dt = g B0 > 0 at Bs = Br = 0.
% * Activation seeds melanoblasts without consuming the reservoir unless
%   s_sym > 0.  s_sym = 0 treats activation as an asymmetric, self-renewing
%   division.  This assumption determines whether low reserve leads to late
%   repigmentation or to none, and the clinical endpoints used here do not
%   constrain it.
% * Dosing is applied as a constant stream at the daily-average rate (M19).  The
%   twice-daily schedule is available through simulate_dosed().
% * The reference state is solved numerically.
% * Simulation switches (not model parameters): 'dosing', 'clampB', 't_on',
%   't_off', 'uvb_on', 'uvb_off' and 'pig_advect'.
%
% Implementation notes
% 1. Non-negativity projection.  rhs() begins with x = max(x, 0).  The field is
%    then defined everywhere, but it is constant in x_i for x_i < 0 and its
%    Jacobian is discontinuous across every face x_i = 0.  A Jacobian column
%    taken at a state that sits at zero is therefore one-sided.  In the
%    stability analysis these directions are treated as invasion exponents.
% 2. Pigment and the advancing front (switch 'pig_advect').  Every per-area
%    density receives the dilution/influx term g*(X_in - X): Ms, Mr, Bs, Br
%    take X_in from unaffected skin, and Mb, Te, Trm take X_in = 0.  Pig does
%    not receive this term by default.  With the switch on, the term
%    dPig += g*(cover(B0) - Pig) is added.  For the nonsegmental reference
%    lesion (B = 21, 104 weeks, vf = 0.001) the effect on improvement at week
%    104 is 0.006 percentage points.  The front velocity of the segmental
%    phenotype is 140 times larger (vf = 0.140), and the effect has not been
%    evaluated for that phenotype.

function names = state_names()
names = {'Ms','Mr','Bs','Br','Mb','R','H','Dc','Tn','Te','Trm','G','C9','C10', ...
         'L15','P','N','Adh','Asc','Cve','Cde','Cpl','Pig','A'};
end

function p = default_params()
p = struct();
p.M0 = 1200.0; p.B0 = 60.0; p.B0ref = 60.0;
p.phi = 0.90; p.kappa_av = 1.00; p.nu_n = 0.60;
p.KRx = 0.55; p.rho0 = 0.15; p.dR = 2.0; p.kR0 = 2.0;
p.kRmos = 0.70; p.kRN = 0.80; p.kRG = 0.60; p.KRG = 6.0;
p.kH = 1.0; p.nR = 3.0; p.kHk = 0.0025; p.dH = 1.0;
p.kD = 1.0; p.KH = 0.50; p.dD = 0.30;
p.sT = 0.02; p.kexp = 0.060; p.Dc_sys = 0.98; p.Tnmax = 100.0; p.dTn = 0.035;
p.khom = 0.30; p.KC = 60.0; p.gamma = 0.55;
p.rho_react = 0.15; p.Kreact = 4.0; p.kconv = 0.030; p.dTe = 0.150;
p.dTrm0 = 0.035; p.phis = 9.0; p.KL15 = 8.0; p.eta = 0.60; p.Tmax = 150.0;
p.qG = 15.0; p.omega = 0.70; p.Kag = 300.0; p.qG0 = 0.25; p.dG = 30.0;
p.kP = 20.0; p.KG = 4.0; p.nG = 2.0; p.dP = 20.0;
p.q9 = 800.0; p.d9 = 8.0; p.q10 = 600.0; p.q10H = 800.0; p.d10 = 8.0;
p.qL = 12.0; p.aL = 2.5; p.KLR = 1.5; p.dL = 1.5;
p.kcyt = 0.020; p.Ksat = 20.0; p.vis0 = 0.25;
p.xi0 = 0.02; p.xi1 = 0.35; p.Kxi = 8.0;
p.muB = 0.300; p.epsB = 0.08; p.Kpriv = 3.0; p.nPriv = 3.0; p.mumb = 0.70;
p.kapo = 0.0020; p.Kapo = 2.2; p.napo = 4.0; p.kdet = 0.025;
p.kadh = 0.10; p.kmmp = 0.35; p.KPa = 0.35; p.kros = 0.030;
p.kact = 0.0200; p.aamp = 8.0; p.Kreg = 8.7908; p.U = 1.0;
% Share of activation events that consume the activated stem cell (symmetric
% differentiative division).  At 0 every activation is an asymmetric
% self-renewing division and the reservoir is not drained by activation.
p.s_sym = 0.0;
p.rB = 0.02; p.Ball = 8.0; p.nAll = 3.0;
p.kdiff = 0.110; p.pMb = 0.260; p.Bcov = 26.0; p.dMb = 0.010;
p.tauN = 30.0; p.taupig = 75.0; p.Kpig = 0.3149; p.npig = 2.0;
p.Bmin_pig = 2.0;
p.vf = 0.001; p.KTn = 15.0; p.nTn = 4.0; p.Afield = 2.0e5;
p.dose_amt = 23.7; p.freq = 2.0; p.adherence = 0.85;
p.t_on = 1e9; p.t_off = 1e9;
% 'continuous' applies the dose as a constant stream at the daily-average
% rate (M19).  'bolus' applies the twice-daily schedule as discrete
% applications through simulate_dosed().
p.dosing = 'continuous';
% Simulation switch: hold the follicular reservoir fixed (used only to
% pre-equilibrate a lesion to an imposed reservoir density).
p.clampB = false;
% 'pig_advect' is not set here.  It is an optional diagnostic switch (see
% implementation note 2 above), so the declared set stays at 114 parameters
% and six simulation switches.  To use it:
%     p = phenotype('NSV', 'face'); p.pig_advect = true;
p.kpen = 0.050; p.kloss = 0.850; p.hve = 0.010; p.hde = 0.150;
p.kved = 60.0; p.kdev = 0.60; p.kabs = 20.0;
p.Atreat = 1500.0; p.Vpl = 75.0; p.CL = 528.0; p.MW = 306.4;
p.fu_skin = 0.15; p.IC50 = 250.0; p.IC50_15 = 700.0;
p.uvb_boost = 0.0; p.uvb_on = 1e9; p.uvb_off = 1e9;
end

function p = phenotype(kind, site)
if nargin < 2, site = 'face'; end
p = default_params();
switch upper(kind)
    case 'HEALTHY'
        p.phi = 0.0; p.kappa_av = 0.0; p.nu_n = 0.0; p.kRmos = 0.0;
        p.dTn = 0.050; p.Afield = 5000.0;
    case 'SV'
        p.phi = 0.97; p.kappa_av = 1.00; p.nu_n = 0.60; p.kRmos = 1.60;
        p.dTn = 0.050; p.kexp = 0.140; p.Dc_sys = 0.0; p.epsB = 1.00;
        p.Afield = 5000.0; p.vf = 0.140;
    case 'NSV'
        p.phi = 1.00; p.kappa_av = 0.30; p.nu_n = 0.0; p.kRmos = 0.70;
        p.dTn = 0.035; p.kexp = 0.060; p.Dc_sys = 0.98; p.epsB = 0.08;
        p.Afield = 2.0e5; p.vf = 0.001;
    otherwise
        error('qsp_vitiligo:phenotype', 'unknown phenotype %s', kind);
end
if strcmp(site, 'face')
    p.U = 1.00; p.B0 = 60.0; p.B0ref = 60.0;
else
    p.U = 0.30; p.B0 = 25.0; p.B0ref = 25.0;
end
end

function y = hill(x, K, n)
xn = max(x, 0.0) .^ n;
y = xn ./ (K ^ n + xn);
end

function c = cover(B, p)
% Attainable pigmented fraction, normalised to site-normal density.
num = 1.0 - exp(-max(B, 0.0) / p.Bcov);
den = 1.0 - exp(-p.B0ref / p.Bcov);
c = min(1.0, num / den);
end

function d = rhs(t, x, p)
% Right-hand side of the 24-state network (M1-M24).
%
% The leading projection keeps the field defined for negative arguments but
% makes it non-smooth on the coordinate planes (implementation note 1 above).
x = max(x, 0.0);
Ms = x(1);  Mr = x(2);  Bs = x(3);  Br = x(4);  Mb = x(5);  R = x(6);
H = x(7);   Dc = x(8);  Tn = x(9);  Te = x(10); Trm = x(11); G = x(12);
C9 = x(13); C10 = x(14); L15 = x(15); P = x(16); N = x(17); Adh = x(18);
Asc = x(19); Cve = x(20); Cde = x(21); Cpl = x(22); Pig = x(23); A = x(24);
M0 = p.M0; B0 = p.B0;
Mtot = Ms + Mr + Mb;

% ---- topical PK cascade (A1, M19-M22).  Each transfer term is divided by
% the volume of the receiving compartment, so drug mass is conserved across
% every interface: Rvd = hve/hde multiplies into the dermis and divides into
% the epidermis.  conv = 1e6/MW converts ug/cm^3 to nM; Vde_L = hde*Atreat
% in litres.  I_JAK and I_15 (A1) act on the unbound epidermal concentration.
Cu = p.fu_skin * Cve;
I_JAK = 1.0 / (1.0 + Cu / p.IC50);
I_15 = 1.0 / (1.0 + Cu / p.IC50_15);
on = double(p.t_on <= t && t < p.t_off);
if strcmp(p.dosing, 'bolus')
    on = 0.0;             % applications are added between integration segments
end
dAsc = on * p.adherence * p.freq * p.dose_amt - (p.kpen + p.kloss) * Asc;
conv = 1.0e6 / p.MW;
flux = (p.kpen * Asc / p.hve) * conv;
Rvd = p.hve / p.hde;
dCve = flux - p.kved * Cve + p.kdev * Cde / Rvd;
dCde = p.kved * Cve * Rvd - p.kdev * Cde - p.kabs * Cde;
Vde_L = p.hde * p.Atreat * 1e-3;
dCpl = p.kabs * Cde * (Vde_L / p.Vpl) - (p.CL / p.Vpl) * Cpl;

% ---- neurogenic tone (M17) and oxidative stress (M6, A3).
dN = ((1.0 + p.nu_n) - N) / p.tauN;
dR = p.kR0 + p.kRmos * (Ms / M0) + p.kRN * (N - 1.0) ...
     + p.kRG * G / (p.KRG + G) - p.dR * R;

% ---- cytotoxic pressure on melanocytes (A2, A4, M1, M2).  Resident memory
% cells contribute through eta*I_15: the drug's effect on the IL-15 axis is
% the only route by which treatment lowers the Trm contribution.  Tsat is a
% saturating form so that effector load cannot drive killing without bound.
Teff = Te + p.eta * I_15 * Trm;
Tsat = Teff / (1.0 + Teff / p.Ksat);
vis = p.vis0 + (1.0 - p.vis0) * P;
xi = p.xi0 + p.xi1 * G / (p.Kxi + G);
apo = p.kapo * hill(R, p.Kapo, p.napo);
det = p.kdet * (1.0 - Adh);
Js = (p.kappa_av * p.kcyt * Tsat * vis + apo + det) * Ms;
Jr = (xi * p.kcyt * Tsat * vis + 0.5 * apo + det) * Mr;

% boundary convention at complete depletion
Mden = Ms + Mr;
if Mden > 0.0, sTar = Ms / Mden; else, sTar = 0.0; end
Mag = Ms + p.epsB * Mb * sTar;
phiM = max(p.phi, 1e-12) * M0;
Agfield = (Mag * A + phiM * max(0.0, p.Afield - A)) / (phiM * p.Afield);
rho_loc = p.rho0 + (1.0 - p.rho0) * min(1.0, Mag / phiM);
dH = p.kH * hill(max(0.0, R - 1.0), p.KRx, p.nR) * min(1.0, Agfield) * rho_loc ...
     + p.kHk * (Js + Jr) - p.dH * H;
dDc = p.kD * H / (p.KH + H) - p.dD * Dc;

% ---- adaptive arm (M9-M11, A7, A8).  Dceff = max(Dc, Dc_sys) lets a
% systemic source sustain the nodal clone in nonsegmental disease; the
% niche factor caps the lesional T-cell compartment.
chiC = hill(C9 + C10, p.KC, 2.0);
Dceff = max(Dc, p.Dc_sys);
dTn = p.sT + p.kexp * Dceff * Tn * (1.0 - Tn / p.Tnmax) - p.dTn * Tn;
Phi15 = (L15 / (p.KL15 + L15)) * I_15;
niche = max(0.0, 1.0 - (Te + Trm) / p.Tmax);
dTe = p.khom * Tn * chiC * p.gamma * niche ...
      + p.rho_react * Trm * hill(G, p.Kreact, 2.0) * I_15 * niche ...
      - p.kconv * Te * Phi15 - p.dTe * Te;
dTrm = p.kconv * Te * Phi15 * niche - (p.dTrm0 / (1.0 + p.phis * Phi15)) * Trm;

Ag = Mtot / (p.Kag + Mtot);
dG = p.qG * (Te + p.omega * Trm) * Ag + p.qG0 * Trm - p.dG * G;
dP = p.kP * hill(G, p.KG, p.nG) * I_JAK - p.dP * P;
dC9 = p.q9 * P - p.d9 * C9;
% The DAMP-driven arm of CXCL10 carries no I_JAK factor.  Only the
% STAT1-driven arm (through P) is inhibited directly; DAMP still falls under
% treatment through reduced cell injury.
dC10 = p.q10 * P + p.q10H * H - p.d10 * C10;
dL15 = p.qL * (1.0 + p.aL * R / (p.KLR + R)) - p.dL * L15;
dAdh = p.kadh * (1.0 - Adh) - p.kmmp * (P / (p.KPa + P)) * Adh ...
       - p.kros * max(0.0, R - 1.0) * Adh;

% ---- reservoir and regeneration (A9-A12, M3-M5).  I_JAK multiplies G in
% the denominator of Omega, so inhibition raises the regenerative drive.
% renew is the cooperative (Allee) renewal term with exponent nAll.
if p.uvb_on <= t && t < p.uvb_off, uvb = p.uvb_boost; else, uvb = 0.0; end
Omega = (p.U + uvb) / (1.0 + G * I_JAK / p.Kreg);
Ddef = max(0.0, 1.0 - (Ms + Mr) / M0);
act_s = p.kact * Omega * Bs * Ddef;
act_r = p.kact * Omega * Br * Ddef;
Bden = Bs + Br;
if Bden > 0.0, fB = Bs / Bden; else, fB = 0.0; end
privC = hill(G, p.Kpriv, p.nPriv);
allee = hill(Bden, p.Ball, p.nAll);
renew = p.rB * (1.0 - Bden / B0) * allee;
% activation drains the reservoir only through the fraction s_sym of
% activation events that consume the stem cell
dBs = -p.muB * p.epsB * p.kappa_av * p.kcyt * Tsat * privC * Bs ...
      + renew * Bs - p.s_sym * act_s;
dBr = -p.muB * p.epsB * xi * p.kcyt * Tsat * privC * Br ...
      + renew * Br - p.s_sym * act_r;

Cmax = cover(Bden, p);
Mcap = M0 * Cmax;
if Mcap > 0.0, room = max(0.0, 1.0 - (Ms + Mr) / Mcap); else, room = 0.0; end
prolif = p.pMb * Mb * Omega * room;
dMb = p.aamp * (act_s + act_r) + prolif - p.kdiff * Mb * room ...
      - p.mumb * p.epsB * p.kcyt * Tsat * vis * Mb ...
        * (fB * p.kappa_av + (1 - fB) * xi) - p.dMb * Mb;
dMs = -Js + p.kdiff * Mb * room * fB;
dMr = -Jr + p.kdiff * Mb * room * (1.0 - fB);

% ---- lesion front (M24) and the dilution it induces (M1-M5, M10, M11).
% For a per-area density X with influx concentration X_in,
% d(XA)/dt = A dX + X dA gives dX|adv = (dA/A)(X_in - X).  Ms, Mr, Bs, Br
% take X_in from unaffected skin; Mb, Te and Trm take X_in = 0 (dilution
% only).  The signalling variables (R, H, Dc, Tn, G, C9, C10, L15, P, N,
% Adh) receive no such term.  Pig is governed by 'pig_advect'.
perim = 2.0 * sqrt(pi * max(A, 1e-12));
dA = p.vf * perim * hill(Tn, p.KTn, p.nTn) * chiC * max(0.0, 1.0 - A / p.Afield);
if A > 0.0, g = dA / A; else, g = 0.0; end
dMs = dMs + g * (p.phi * M0 - Ms);   dMr = dMr + g * ((1 - p.phi) * M0 - Mr);
dBs = dBs + g * (p.phi * B0 - Bs);   dBr = dBr + g * ((1 - p.phi) * B0 - Br);
dMb = dMb - g * Mb;  dTe = dTe - g * Te;  dTrm = dTrm - g * Trm;
if p.clampB
    dBs = 0.0; dBr = 0.0;
end

% ---- pigmentation (A13, M23).  Pig relaxes towards the attainable
% pigmented fraction with a time constant that lengthens as the reservoir
% falls: taup = taupig * sqrt(B0ref / max(Bden, Bmin_pig)).  The floor
% Bmin_pig keeps the melanisation time bounded for a near-empty reservoir.
mfrac = (Ms + Mr) / M0;
fpig = hill(mfrac, p.Kpig, p.npig) / hill(1.0, p.Kpig, p.npig);
taup = p.taupig * sqrt(p.B0ref / max(Bden, p.Bmin_pig));
dPig = (Cmax * min(fpig, 1.0) - Pig) / taup;
if isfield(p, 'pig_advect') && p.pig_advect
    % Front advance brings in skin at the unaffected pigmented fraction.
    dPig = dPig + g * (cover(p.B0, p) - Pig);
end

d = [dMs; dMr; dBs; dBr; dMb; dR; dH; dDc; dTn; dTe; dTrm; dG; dC9; dC10; ...
     dL15; dP; dN; dAdh; dAsc; dCve; dCde; dCpl; dPig; dA];
end

function Y = ode_at(p, x0, tgrid, maxstep)
% Integrate rhs over tgrid and return the states (24 x numel(tgrid)).
%
% Output is requested on a grid no coarser than one day, with additional
% early times, and then subsampled, which bounds the number of solver steps
% per output interval.  The initial
% step is small because the drug states change quickly after an application.
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'MaxStep', maxstep, ...
              'InitialStep', 1e-10);
tgrid = tgrid(:).';
early = tgrid(1) + 10.^(-8:0);
tfine = unique([tgrid, tgrid(1):1.0:tgrid(end), early(early < tgrid(end))]);
[~, Y] = ode15s(@(t, x) rhs(t, x, p), tfine, x0(:), opts);
if numel(tfine) == 2
    Y = Y([1 end], :);
else
    Y = Y(ismember(tfine, tgrid), :);
end
Y = Y.';
end

function s = simulate(p, x0, tend, teval)
if nargin < 4 || isempty(teval), teval = linspace(0, tend, floor(tend) + 1); end
s = struct('t', teval(:).', 'y', ode_at(p, x0, teval, 2.0));
end

function s = simulate_dosed(p, x0, tend, teval)
% Integrate with the twice-daily schedule rather than its daily average.
%
% M19 drives the surface compartment with a constant stream at the average
% daily rate.  This routine integrates between applications and adds each dose
% to the surface compartment as a discrete increment.  With dosing set to
% 'continuous' it calls simulate().
if nargin < 4 || isempty(teval), teval = linspace(0, tend, floor(tend) + 1); end
if ~strcmp(p.dosing, 'bolus')
    s = simulate(p, x0, tend, teval);
    return
end
teval = teval(:).';
tau = 1.0 / p.freq;                         % interval between applications
t0 = max(p.t_on, 0.0);
if t0 < tend
    doses = t0:tau:(min(p.t_off, tend) + 1e-12);
else
    doses = [];
end
edges = unique([0.0, doses, tend]);
edges = edges(edges >= 0.0 & edges <= tend);

x = x0(:);
T = []; Y = [];
for i = 1:numel(edges) - 1
    a = edges(i); b = edges(i + 1);
    if any(abs(doses - a) < 1e-9)           % apply the dose at the segment start
        x(19) = x(19) + p.adherence * p.dose_amt;
    end
    want = teval(teval >= a & teval < b);
    tgrid = unique([a, want, b]);
    Yg = ode_at(p, x, tgrid, tau);
    T = [T, tgrid(1:end-1)];                %#ok<AGROW>
    Y = [Y, Yg(:, 1:end-1)];                %#ok<AGROW>
    x = max(Yg(:, end), 0.0);
end
if any(abs(doses - edges(end)) < 1e-9)
    x(19) = x(19) + p.adherence * p.dose_amt;
end
T = [T, edges(end)]; Y = [Y, x];
keep = zeros(size(teval));
for i = 1:numel(teval)
    j = find(T >= teval(i), 1);
    if isempty(j), j = numel(T); end
    keep(i) = j;
end
s = struct('t', teval, 'y', Y(:, keep));
end

function idx = free_states()
% All states except the lesion area and the four drug states.
idx = [1:18, 23];
end

function [v, converged] = newton_fd(F, v0)
% Damped Newton iteration with a finite-difference Jacobian.
v = v0(:); f = F(v); n = numel(v);
converged = false;
for it = 1:60
    Jm = zeros(n);
    for j = 1:n
        h = 1e-7 * max(abs(v(j)), 1e-4);
        vp = v; vp(j) = vp(j) + h;
        Jm(:, j) = (F(vp) - f) / h;
    end
    dv = -pinv(Jm) * f;
    a = 1.0; accepted = false;
    while a > 1e-8
        vn = v + a * dv; fn = F(vn);
        if norm(fn) < norm(f)
            accepted = true;
            break
        end
        a = a / 2;
    end
    if ~accepted
        break
    end
    small = norm(vn - v) <= 1e-13 * (1 + norm(v));
    v = vn; f = fn;
    if small || norm(f, Inf) < 1e-14
        converged = true;
        break
    end
end
converged = converged || norm(f, Inf) < 1e-12;
end

function [xs, res] = reference_state(p, tend)
% Stationary state of the parameter set p, solved numerically.
%
% Long relaxation followed by a Newton polish on the free states (lesion area
% and the four drug states are excluded).  Returns the state and the largest
% absolute residual of the free right-hand sides, in the mixed native units of
% the states; scaled_residual() reports the same check per state relative to
% its own scale.  For a disease phenotype this is the lesional attractor of
% that phenotype, not disease-free skin.
if nargin < 2, tend = 40000.0; end
x0 = zeros(24, 1);
x0(1) = p.phi * p.M0;  x0(2) = (1 - p.phi) * p.M0;
x0(3) = p.phi * p.B0;  x0(4) = (1 - p.phi) * p.B0;
x0(6) = 1.0;  x0(17) = 1.0 + p.nu_n;  x0(18) = 1.0;
x0(15) = p.qL * (1 + p.aL / (p.KLR + 1.0)) / p.dL;
x0(23) = cover(p.B0, p);  x0(24) = 25.0;
s = simulate(p, x0, tend, [0, tend]);
xs = max(s.y(:, end), 0.0);
fr = free_states();
F = @(v) sub_rhs(xs, fr, v, p);
v = newton_fd(F, xs(fr));
xx = xs; xx(fr) = max(v, 0.0);
if max(abs(sub_rhs(xx, fr, xx(fr), p))) < max(abs(F(xs(fr))))
    xs = xx;
end
res = max(abs(F(xs(fr))));
end

function f = sub_rhs(x, idx, v, p)
% Right-hand side of the states idx, with those states set to v.
x(idx) = v;
d = rhs(0.0, x, p);
f = d(idx);
end

function out = scaled_residual(x, p)
% Stationarity check per free state: |dx/dt| divided by max(|x|, floor).
%
% Returns the relative rate (per day) of each free state.  States held at a
% boundary (value 0) are reported separately with their derivative, so that a
% boundary equilibrium is not mistaken for an interior one.
names = state_names();
d = rhs(0.0, x(:), p);
out = struct('relative', struct(), 'boundary', struct(), 'max_relative', 0.0);
for i = free_states()
    if x(i) <= 0.0
        out.boundary.(names{i}) = d(i);
    else
        r = abs(d(i)) / max(abs(x(i)), 1e-9);
        out.relative.(names{i}) = r;
        out.max_relative = max(out.max_relative, r);
    end
end
end


% ==============================================================================
% BRIDGE BETWEEN THE LAYERS  (equations B1-B2)
% ==============================================================================
%
% A reference facial lesion is brought to its untreated state, its follicular
% reservoir is replaced by a chosen density B, and the mechanistic layer is run
% under the clinical regimen.  Two kinds of summary are taken from the raw
% trajectory of the single-lesion pigmentation proxy
%
%     b_raw(t) = A(t) [1 - Pig(t)] / (A(0) [1 - Pig(0)])                     (B1)
%
% 1. Finite-horizon summaries read directly from b_raw without a curve fit:
%    improvement at a visit, the time at which a given improvement is first
%    reached, and the operational transition density (the lowest B that reaches
%    a stated improvement by a stated visit).
%
% 2. Effective repair parameters (k_eff, nu_eff), obtained by fitting the
%    clinical repair law to the mechanistic trajectory so that the two layers
%    can be compared on the same two numbers.  They summarise a trajectory and
%    depend on the window, the weighting, the clipping, a lag and an asymptote.
%
% k_eff(B) is a one-parameter family, so equating it to the estimated clinical
% rate fixes B.  The quantity that can then be compared between the layers is
% the exponent at that density.
%
% Where the fitted k_eff lies on its lower bound the fitted curve is flat and
% nu_eff is not identified.  fit_effective() flags these fits and bridge_point()
% carries the flag; rows with identified = false should not be used for
% statements about nu_eff(B).

function p = reference_params()
p = phenotype('NSV', 'face');
end

function key = param_key(p, extra)
fn = sort(fieldnames(p));
parts = cell(1, numel(fn));
for i = 1:numel(fn)
    v = p.(fn{i});
    if ischar(v)
        parts{i} = [fn{i}, '=', v, ';'];
    else
        parts{i} = sprintf('%s=%.17g;', fn{i}, double(v));
    end
end
key = [parts{:}, sprintf('%.17g;', extra)];
end

function [xb, xs, res] = lesion_baseline(p, pre_days, kick)
% Untreated reference lesion: lesional attractor of p, perturbed and run
% untreated for pre_days.  The result is cached, because every bridge run
% starts from it.
persistent cache
if isempty(cache), cache = containers.Map(); end
if nargin < 1 || isempty(p), p = reference_params(); end
if nargin < 2 || isempty(pre_days), pre_days = 900.0; end
if nargin < 3 || isempty(kick), kick = 0.6; end
key = param_key(p, [pre_days, kick]);
if ~isKey(cache, key)
    [xs, res] = reference_state(p);
    x = xs;
    x(17) = 1.0 + p.nu_n + kick;
    s0 = simulate(p, x, pre_days, [0, pre_days]);
    cache(key) = {max(s0.y(:, end), 0.0), xs, res};
end
c = cache(key);
xb = c{1}; xs = c{2}; res = c{3};
end

function xb = lesion_at(B, p, mode, f, pre_days, clamp_days)
% State integrated by the bridge for reservoir density B.
%
% mode 'replace'  the untreated lesion with Bs, Br replaced at t = 0 (all other
%                 states keep the values of the untreated lesion).  Reference.
% mode 'clamped'  as above, then run untreated for clamp_days with the
%                 reservoir held at B, so pigment, melanoblasts and immune
%                 states are consistent with the imposed reservoir.
% f               fraction of B in the susceptible pool; default keeps the
%                 composition of the untreated lesion (0 if both pools are
%                 empty, a boundary convention).
if nargin < 2 || isempty(p), p = reference_params(); end
if nargin < 3 || isempty(mode), mode = 'replace'; end
if nargin < 4, f = []; end
if nargin < 5 || isempty(pre_days), pre_days = 900.0; end
if nargin < 6 || isempty(clamp_days), clamp_days = 900.0; end
xb = lesion_baseline(p, pre_days);
tot = xb(3) + xb(4);
if isempty(f)
    if tot > 0, f = xb(3) / tot; else, f = 0.0; end
end
xb(3) = f * B; xb(4) = (1.0 - f) * B;
switch mode
    case 'clamped'
        q = p; q.clampB = true;
        s = simulate(q, xb, clamp_days, [0, clamp_days]);
        xb = max(s.y(:, end), 0.0);
    case 'replace'
    otherwise
        error('qsp_vitiligo:mode', 'unknown mode %s', mode);
end
end

function tr = trajectory(B, p, o)
% Run the lesion with reservoir B and return raw outputs.
%
% o is a struct with optional fields: weeks (104), mode ('replace'), f,
% front ('expanding' or 'fixed'), step (7 d), treated (true), x0, pre_days,
% clamp_days.
if nargin < 2 || isempty(p), p = reference_params(); end
if nargin < 3, o = struct(); end
weeks = getopt(o, 'weeks', 104);
x0 = getopt(o, 'x0', []);
if isempty(x0)
    x0 = lesion_at(B, p, getopt(o, 'mode', 'replace'), getopt(o, 'f', []), ...
                   getopt(o, 'pre_days', 900.0), getopt(o, 'clamp_days', 900.0));
end
x0 = x0(:);
q = p;
if getopt(o, 'treated', true)
    q.t_on = 0.0; q.t_off = 1e9;
end
if strcmp(getopt(o, 'front', 'expanding'), 'fixed')
    q.vf = 0.0;
end
tend = weeks * 7.0;
te = 0.0:getopt(o, 'step', 7.0):(tend + 1e-9);
s = simulate_dosed(q, x0, tend, te);
A = s.y(24, :);
Pig = min(max(s.y(23, :), 0.0), 1.0);
v0 = max(x0(24) * (1.0 - min(x0(23), 1.0)), 1e-12);
raw = A .* (1.0 - Pig) / v0;
tr = struct('t', s.t, 'raw', raw, 'clip', min(max(raw, 0.0), 1.0), ...
            'B', s.y(3, :) + s.y(4, :), 'Pig', Pig, 'A', A, 'x0', x0, ...
            'y', s.y, 'q', q);
end

function [t, b] = improvement_curve(B, p, weeks)
% (t, clipped residual burden): the summary passed to the repair-law fit.
if nargin < 2, p = []; end
if nargin < 3, weeks = 104; end
tr = trajectory(B, p, struct('weeks', weeks));
t = tr.t; b = tr.clip;
end

function v = improvement_at(B, week, o)
% Raw fractional improvement 1 - b_raw at the visit `week`.
if nargin < 3, o = struct(); end
o.weeks = week;
tr = trajectory(B, getopt(o, 'p', []), o);
v = 1.0 - tr.raw(end);
end

function t = time_to(B, x, o)
% First time (days) at which raw improvement reaches x; NaN if not within
% o.max_weeks (default 1560).  Linear interpolation between weekly outputs.
if nargin < 3, o = struct(); end
o.weeks = getopt(o, 'max_weeks', 1560);
tr = trajectory(B, getopt(o, 'p', []), o);
imp = 1.0 - tr.raw;
j = find(imp >= x, 1);
if isempty(j)
    t = NaN;
elseif j == 1
    t = 0.0;
else
    t = tr.t(j-1) + (x - imp(j-1)) / (imp(j) - imp(j-1)) * (tr.t(j) - tr.t(j-1));
end
end

function BT = operational_transition(week, x, o)
% Lowest initial reservoir density at which raw improvement >= x is reached
% by the visit `week`.  Finite-horizon, no curve fit.  Returns NaN if the
% criterion is not met even at o.hi.  Bisection on [o.lo, o.hi] = [0.05, 60]
% with o.iters = 20 steps.
if nargin < 3, o = struct(); end
lo = getopt(o, 'lo', 0.05); hi = getopt(o, 'hi', 60.0); iters = getopt(o, 'iters', 20);
f = @(B) improvement_at(B, week, o) - x;
if f(hi) < 0
    BT = NaN;
    return
end
if f(lo) >= 0
    BT = lo;
    return
end
a = lo; c = hi;
for i = 1:iters
    mid = 0.5 * (a + c);
    if f(mid) >= 0, c = mid; else, a = mid; end
end
BT = 0.5 * (a + c);
end

function T = allee_time(B1, B2, p)
% Time for the reservoir to grow from B1 to B2 when immune killing, front
% influx and activation-associated loss are negligible, i.e. under
%     dB/dt = rB (1 - B/B0) B B^n/(Ball^n + B^n)   (M3, M4 with those terms zero).
% For B << Ball this is Ball^n / (n rB) (B1^-n - B2^-n).
if nargin < 3 || isempty(p), p = reference_params(); end
g = @(B) 1.0 ./ (p.rB * (1.0 - B / p.B0) .* B .* hill(B, p.Ball, p.nAll));
T = integral(g, B1, B2);
end

% --------------------------------------------------------- repair-law fit ---
function b = repair_summary(t, k, nu, tau, binf)
if nargin < 4, tau = 0.0; end
if nargin < 5, binf = 0.0; end
b = binf + (1.0 - binf) * burden(max(t - tau, 0.0), k, nu);
end

function [v, cost] = lsq_box(resfun, v0, lo, hi)
% Levenberg-Marquardt least squares with box constraints.  Variables on a
% bound whose gradient points out of the box are held fixed for the step.
v = min(max(v0(:), lo(:)), hi(:)); lo = lo(:); hi = hi(:);
n = numel(v);
r = resfun(v); cost = 0.5 * (r.' * r);
lam = 1e-3;
for it = 1:500
    Jm = zeros(numel(r), n);
    for j = 1:n
        h = 1e-6 * max(1.0, abs(v(j)));
        vp = v; vm = v;
        vp(j) = min(v(j) + h, hi(j)); vm(j) = max(v(j) - h, lo(j));
        Jm(:, j) = (resfun(vp) - resfun(vm)) / (vp(j) - vm(j));
    end
    g = Jm.' * r;
    free = ~((v <= lo & g > 0) | (v >= hi & g < 0));
    if ~any(free) || norm(g(free)) < 1e-15
        break
    end
    Af = Jm(:, free).' * Jm(:, free);
    improved = false;
    while lam < 1e14
        dv = zeros(n, 1);
        dv(free) = -(Af + lam * diag(max(diag(Af), 1e-14))) \ g(free);
        vn = min(max(v + dv, lo), hi);
        rn = resfun(vn); cn = 0.5 * (rn.' * rn);
        if cn < cost
            improved = true;
            break
        end
        lam = lam * 10;
    end
    if ~improved
        break
    end
    done = (cost - cn) <= 1e-15 * cost && norm(vn - v) <= 1e-10 * (1 + norm(v));
    v = vn; r = rn; cost = cn; lam = max(lam / 10, 1e-12);
    if done
        break
    end
end
end

function ff = fit_effective(t, b, lag, asym, weights)
% Fit b(t) = binf + (1-binf) R(t - tau; k, nu) with R the clinical repair law.
%
% lag = false, asym = false is the law of the clinical layer itself (tau = 0,
% binf = 0) and is the default used for the cross-layer comparison.
% Returns a struct with k, nu, tau, binf, rmse and the bound flags.
if nargin < 3 || isempty(lag), lag = false; end
if nargin < 4 || isempty(asym), asym = false; end
t = t(:); b = b(:);
if nargin < 5 || isempty(weights), w = ones(size(t)); else, w = weights(:); end
x0 = [log(0.006); log(1.5)]; lo = [log(1e-9); log(1e-3)]; hi = [log(1.0); log(30.0)];
if lag
    x0(end+1) = log(14.0); lo(end+1) = log(1e-3); hi(end+1) = log(t(end) * 0.9);
end
if asym
    x0(end+1) = -2.5; lo(end+1) = -12.0; hi(end+1) = 2.0;
end

    function [kf, nuf, tauf, binff] = unpack_fit(u)
        kf = exp(u(1)); nuf = exp(u(2)); jj = 3;
        tauf = 0.0; binff = 0.0;
        if lag, tauf = exp(u(jj)); jj = jj + 1; end
        if asym, binff = 1.0 / (1.0 + exp(-u(jj))); end
    end
    function rr = res(u)
        [kr, nur, taur, binfr] = unpack_fit(u);
        rr = w .* (repair_summary(t, kr, nur, taur, binfr) - b);
    end

starts = {x0};
if lag || asym
    for kk = [0.003, 0.02]
        for nn = [0.6, 1.5]
            s = x0; s(1) = log(kk); s(2) = log(nn);
            starts{end+1} = s; %#ok<AGROW>
        end
    end
end
best = []; bestcost = Inf;
for i = 1:numel(starts)
    [v, c] = lsq_box(@res, starts{i}, lo, hi);
    if c < bestcost
        best = v; bestcost = c;
    end
end
if lag
    % The residual has kinks in tau at the output times, so the result is
    % refined with a derivative-free search inside the box.
    sse = @(v) 0.5 * sum(res(min(max(v(:), lo(:)), hi(:))).^2);
    opt = optimset('TolX', 1e-10, 'TolFun', 1e-14, 'MaxIter', 4000, ...
                   'MaxFunEvals', 4000, 'Display', 'off');
    for pass = 1:3
        [v, c] = fminsearch(sse, best, opt);
        [v, c] = lsq_box(@res, min(max(v(:), lo(:)), hi(:)), lo, hi);
        if c < bestcost, best = v; bestcost = c; else, break; end
    end
end
[k, nu, tau, binf] = unpack_fit(best);
% Fits that end on a bound are flagged.
%   k_at_bound   the fitted curve is flat, so nu has no effect on the
%                prediction and its value is arbitrary.
%   nu_at_bound  nu is censored at the edge of the admitted range.
% identified is false in either case.
k_at_bound = k < 1.01e-9 || k > 0.99;
nu_at_bound = nu < 1.01e-3 || nu > 29.9;
ff = struct('k', k, 'nu', nu, 'tau', tau, 'binf', binf, ...
            'rmse', sqrt(mean((res(best) ./ max(w, 1e-12)).^2)), ...
            'nu_at_bound', nu_at_bound, 'k_at_bound', k_at_bound, ...
            'identified', ~k_at_bound && ~nu_at_bound);
end

function row = bridge_point(B, p, weeks, lag, asym)
% One row of the density scan: trajectory, repair-law summary, flags.
%
% identified is false when the fit ends on a bound (see fit_effective), in
% which case nu_eff carries no information.
if nargin < 2, p = []; end
if nargin < 3 || isempty(weeks), weeks = 104; end
if nargin < 4, lag = false; end
if nargin < 5, asym = false; end
tr = trajectory(B, p, struct('weeks', weeks));
ff = fit_effective(tr.t, tr.clip, lag, asym);
row = struct('B', B, 'k_eff', ff.k, 'nu_eff', ff.nu, ...
             'k_at_bound', ff.k_at_bound, 'nu_at_bound', ff.nu_at_bound, ...
             'identified', ff.identified, 'rmse', ff.rmse, ...
             'raw_final', tr.raw(end), 'imp_wk24', NaN, 'imp_wk52', NaN, ...
             'imp_final', 1 - tr.raw(end), 'B_final', tr.B(end));
if weeks >= 24, row.imp_wk24 = 1 - tr.raw(25); end
if weeks >= 52, row.imp_wk52 = 1 - tr.raw(53); end
end

function B = invert_rate(k_target, p, lo, hi)
% Reservoir density at which the fitted mechanistic rate equals k_target.
% Returns NaN when k_target lies outside the range attained on [lo, hi];
% hi defaults to the site-normal density B0, the upper end of the declared
% physiological range.
if nargin < 2 || isempty(p), p = reference_params(); end
if nargin < 3 || isempty(lo), lo = 4.0; end
if nargin < 4 || isempty(hi), hi = p.B0; end
f = @(B) getfield(bridge_point(B, p), 'k_eff') - k_target; %#ok<GFLD>
if f(hi) < 0 || f(lo) > 0
    B = NaN;
    return
end
B = fzero(f, [lo, hi], optimset('TolX', 0.005));
end

function BT = fitted_rate_transition(p, lo, hi, tol, iters)
% Lowest B at which the rate fitted to the clipped 104-week curve exceeds
% tol.  This depends on the fit window; operational_transition() is the
% criterion that does not.
if nargin < 1, p = []; end
if nargin < 2 || isempty(lo), lo = 1.0; end
if nargin < 3 || isempty(hi), hi = 30.0; end
if nargin < 4 || isempty(tol), tol = 1e-6; end
if nargin < 5 || isempty(iters), iters = 14; end
k_at = @(B) getfield(bridge_point(B, p), 'k_eff'); %#ok<GFLD>
if ~(k_at(hi) > tol)
    BT = NaN;
    return
end
a = lo; c = hi;
for i = 1:iters
    mid = 0.5 * (a + c);
    if k_at(mid) > tol, c = mid; else, a = mid; end
end
BT = 0.5 * (a + c);
end


% ==============================================================================
% VIRTUAL POPULATION
% ==============================================================================
%
% Virtual patients are drawn from the estimated distribution of repair rates.
% Patient i has log rate ln k_i = mu_A - ln 168 + sigma sqrt(rho) Z_i, and the
% score assessed at visit v adds an independent visit innovation
% sigma sqrt(1-rho) e_iv.  Innovations are drawn once per patient and visit and
% stored with the population, so each virtual patient has a coherent
% longitudinal sequence and conditional (selected-cohort) quantities can be
% computed as well as marginal ones.
%
% A patient rate can be mapped onto a follicular density through the bridge
% only if it lies inside the range the bridge attains between its lowest fitted
% density and the site-normal density B0.  Rates outside that range are
% reported as unmappable.

function vp = make_vpop(n, muA, sigma, rho, pig, seed, visits)
if nargin < 5 || isempty(pig), pig = 0.0; end
if nargin < 6 || isempty(seed), seed = 20261011; end
if nargin < 7 || isempty(visits), visits = [84 168 252 364 546 728]; end
set_seed(seed);
Z = randn(n, 1);
E = randn(n, numel(visits));
gated = rand(n, 1) < pig;
k = exp(muA + sigma * sqrt(rho) * Z) / TREF();
k(gated) = 0.0;
score = log(max(k, 1e-300) * visits(:).') + sigma * sqrt(1.0 - rho) * E;
score(gated, :) = -Inf;
vp = struct('k', k, 'Z', Z, 'gated', gated, 'score', score, 'visits', visits(:).', ...
            'muA', muA, 'sigma', sigma, 'rho', rho, 'pi', pig);
end

function r = responders(vp, t, h, nu)
% Logical responder vector at visit t and threshold h.
r = vp.score(:, vp.visits == t) >= logQ(h, nu);
end

function f = responder_fraction(vp, t, h, nu)
f = mean(responders(vp, t, h, nu));
end

function f = selected_fraction(vp, t, h, nu, t_sel, h_sel, epsm)
% Responder fraction at (t, h) in a cohort assembled as the extension was:
% a fraction 1-epsm not responders at (t_sel, h_sel), a fraction epsm responders.
if nargin < 5 || isempty(t_sel), t_sel = 364.0; end
if nargin < 6 || isempty(h_sel), h_sel = 0.90; end
if nargin < 7 || isempty(epsm), epsm = 0.0; end
r_sel = responders(vp, t_sel, h_sel, nu);
r = responders(vp, t, h, nu);
p_el = mean(r(~r_sel));
if any(r_sel), p_mis = mean(r(r_sel)); else, p_mis = 1.0; end
f = (1.0 - epsm) * p_el + epsm * p_mis;
end

function [B, status, rng_] = map_reservoir(k, rows, B0)
% Map repair rates onto follicular density through the fitted bridge.
%
% rows is a struct array of bridge_point results.  B is NaN where the rate is
% unmappable; status is 'in_range', 'above' (faster than the bridge at B0),
% 'below' (slower than the bridge at its lowest fitted density) or 'gated'.
bb = [rows.B]; kk = [rows.k_eff];
ok = bb <= B0 & kk > 1e-6 & bb >= 4.0;
[bb, order] = sort(bb(ok)); kk = kk(ok); kk = kk(order);
B = interp1(kk, bb, k);
status = repmat({'in_range'}, size(k));
status(k < kk(1)) = {'below'};
status(k > kk(end)) = {'above'};
status(k <= 0) = {'gated'};
rng_ = struct('k_lo', kk(1), 'k_hi', kk(end), 'B_lo', bb(1), 'B_hi', bb(end));
end


% ==============================================================================
% LOCAL STABILITY OF THE UNTREATED RESERVE BRANCHES
% ==============================================================================
%
% With the lesion front fixed (vf = 0) the untreated reserve goes to one of two
% very different long-run levels, depending on where it starts.
%
% Notes on the linearisation
% 1. Five states are excluded from the Jacobian: the lesion area A, whose
%    equation is zero at vf = 0 and would contribute an exact eigenvalue 0, and
%    the four drug states, which are not part of the untreated dynamics.  This
%    leaves 19 states.
% 2. The nonsegmental parameter set has phi = 1, so nothing feeds the resistant
%    pools and Mr = Br = 0 is an invariant subspace.  Eigenvalues within that
%    subspace (17 states) describe the dynamics of the model.  The 19-state
%    values add the two transverse directions, which indicate whether a
%    resistant subpopulation would grow if it were introduced.
% 3. The two transverse columns are evaluated at the boundary Mr = Br = 0.
%    Because rhs() projects onto the non-negative orthant, jacobian() takes a
%    one-sided difference there.  The resulting values are invasion exponents
%    into the feasible half-space.
%
% Result
%   * One interior attractor, the preserved branch at B = 53.38 cells/mm^2, with
%     leading real part -9.94e-03 /d (relaxation time 101 d).
%   * One absorbing boundary state, the empty reservoir B = 0.  The renewal term
%     rB(1-B/B0) B L(B) is O(B^(n+1)) = O(B^4) as B -> 0, so the term and its
%     derivative vanish there.
%   * No second interior equilibrium.  Starting from B = 1.0 the reserve settles
%     on a quasi-stationary plateau near B = 0.11 cells/mm^2 where it grows very
%     slowly (relative rate about 6e-08 /d).  The leading real part there is
%     positive and of the same order as the stationarity residual, so it is not
%     resolved.  The plateau is therefore integrated over several horizons and
%     is not passed to a root-finder.
%
% On any clinical horizon the untreated reserve has two outcomes: a defended
% level near site-normal density, and an effectively absorbing depleted regime.

function Jm = jacobian(x, p, idx, hrel)
% Central-difference Jacobian of the free states, restricted to idx.
%
% The step is scaled to the state with an absolute floor of 1e-3, because
% several states are at or near zero.  Where a backward step would go negative
% the difference is one-sided; boundary_states() lists those columns.
if nargin < 4, hrel = 1e-6; end
x = x(:);
n = numel(idx); Jm = zeros(n);
for a = 1:n
    i = idx(a);
    h = max(abs(x(i)), 1e-3) * hrel;
    xp = x; xm = x; xp(i) = xp(i) + h; xm(i) = xm(i) - h;
    if xm(i) < 0, xm(i) = x(i); end
    dp = rhs(0.0, xp, p); dm = rhs(0.0, xm, p);
    Jm(:, a) = (dp(idx) - dm(idx)) / (xp(i) - xm(i));
end
end

function names = boundary_states(x, idx, tol)
% Names of the states in idx at the non-negativity boundary.  Their Jacobian
% columns are one-sided, so the corresponding eigenvalues are invasion
% exponents rather than linearisation eigenvalues.
if nargin < 3, tol = 0.0; end
all_names = state_names();
names = all_names(idx(x(idx) <= tol));
end

function [best, best_res, converged] = polish(x, p, idx)
% Newton polish of the states idx, accepted only if the residual falls.
best = x(:);
best_res = max(abs(sub_rhs(best, idx, best(idx), p)));
[v, converged] = newton_fd(@(v) sub_rhs(best, idx, v, p), best(idx));
cand = best; cand(idx) = max(v, 0.0);
res = max(abs(sub_rhs(cand, idx, cand(idx), p)));
if res < best_res && all(v >= -1e-12)
    best = cand; best_res = res;
end
end

function out = untreated_branches(verbose)
% Characterise the untreated outcomes of the reserve (front fixed).
%
% Returns a struct with the preserved branch, the depleted plateau and the
% empty reservoir.  Real parts are reported with their sign: a positive
% leading real part means that the branch is repelling, and a value smaller
% than the stationarity residual is not resolved.
if nargin < 1, verbose = true; end
names = state_names();
ref = reference_params();
pf = ref; pf.vf = 0.0;                    % front fixed: A is then invariant

s19 = free_states();                      % all but the area and the drug states
s17 = setdiff(s19, [2 4]);                % phi = 1 invariant subspace (no Mr, Br)
out = struct('phi', ref.phi, 'n_states_subspace', numel(s17), ...
             'n_states_reduced', numel(s19), 'n_states_model', 24);

% ---- branch 1: the preserved reserve.  This is an interior attractor, so
% it is relaxed, polished and linearised.
o = struct('weeks', 2080, 'treated', false, 'front', 'fixed', 'step', 28.0);
tr = trajectory(30.0, [], o);
[xe, res, conv] = polish(max(tr.y(:, end), 0.0), pf, s17);
ev17 = eig(jacobian(xe, pf, s17));
[V, D] = eig(jacobian(xe, pf, s19));
ev19 = diag(D);
[~, k] = max(real(ev19));
[~, order] = sort(abs(V(:, k)), 'descend');
lead = max(real(ev17));
b1 = struct();
b1.kind = 'interior equilibrium';
b1.B = xe(3) + xe(4);
b1.relaxation_weeks = 2080;
b1.polished = conv;
b1.residual = res;
b1.max_real_eig_subspace = lead;                         % signed, 17 states
b1.eig_resolved_vs_residual = abs(lead) / max(res, 1e-300);
b1.equilibrium_demonstrated = conv && b1.eig_resolved_vs_residual > 1e2 && lead < 0;
b1.relaxation_time_days = 1.0 / max(abs(lead), 1e-300);
b1.slowest_time_days = 1.0 / max(min(abs(real(ev17))), 1e-300);
b1.max_real_eig_19state = max(real(ev19));               % signed, 19 states
b1.boundary_states_19 = boundary_states(xe, s19);
b1.transverse_direction = names(s19(order(1:4)));
b1.Ms = xe(1); b1.Pig = xe(23); b1.G = xe(12); b1.Te = xe(10); b1.Trm = xe(11);
out.preserved = b1;
if verbose
    if b1.equilibrium_demonstrated, msg = 'equilibrium demonstrated'; else, msg = 'not demonstrated'; end
    fprintf(['preserved  B = %.4f  residual %.2e  lead Re(lambda) %+.4e  ', ...
             'relaxation %.0f d  [%s]\n'], b1.B, b1.residual, lead, ...
            b1.relaxation_time_days, msg);
end

% ---- branch 2: the depleted plateau.  It is not polished, because there is
% no interior fixed point.  It is integrated over several horizons so that
% the drift can be read from the trajectory.
horizons = [520, 2080, 8320, 16640];
drift = struct('weeks', {}, 'years', {}, 'B', {}, 'dB_dt', {}, 'relative_rate_per_day', {});
for i = 1:numel(horizons)
    o.weeks = horizons(i);
    trd = trajectory(1.0, [], o);
    xd = max(trd.y(:, end), 0.0);
    dd = rhs(0.0, xd, pf);
    Bd = xd(3) + xd(4); dB = dd(3) + dd(4);
    drift(i) = struct('weeks', horizons(i), 'years', horizons(i) / 52.0, 'B', Bd, ...
                      'dB_dt', dB, 'relative_rate_per_day', dB / max(Bd, 1e-300));
end
res_d = max(abs(sub_rhs(xd, s17, xd(s17), pf)));
lead_d = max(real(eig(jacobian(xd, pf, s17))));
rel = drift(end).relative_rate_per_day;

% Check that the empty reservoir is an exact equilibrium: set Bs = Br = 0 at
% the plateau state and read the derivative from the right-hand side.
xz = xd; xz(3) = 0.0; xz(4) = 0.0;
dz = rhs(0.0, xz, pf);
out.empty_reservoir = struct('kind', 'absorbing boundary equilibrium', 'B', 0.0, ...
    'dBs_dt', dz(3), 'dBr_dt', dz(4), 'exact', abs(dz(3)) + abs(dz(4)) == 0.0);

b2 = struct();
b2.kind = 'quasi-stationary plateau, not an equilibrium';
b2.B = drift(end).B;
b2.relaxation_weeks = drift(end).weeks;
b2.polished = false;
b2.residual = res_d;
b2.drift = drift;
b2.dB_dt = drift(end).dB_dt;
b2.relative_rate_per_day = rel;
b2.efolding_years = 1.0 / max(abs(rel), 1e-300) / 365.25;
b2.max_real_eig_subspace = lead_d;                       % signed, 17 states
b2.eig_resolved_vs_residual = abs(lead_d) / max(res_d, 1e-300);
b2.equilibrium_demonstrated = false;
b2.max_real_eig_19state = max(real(eig(jacobian(xd, pf, s19))));
b2.boundary_states_19 = boundary_states(xd, s19);
b2.Ms = xd(1); b2.Pig = xd(23); b2.G = xd(12); b2.Te = xd(10); b2.Trm = xd(11);
out.depleted = b2;
if verbose
    fprintf(['depleted   B = %.6e  residual %.2e  lead Re(lambda) %+.4e  ', ...
             'drift %+.2e /d (e-folding %.2g y)  -- plateau, not an equilibrium\n'], ...
            b2.B, b2.residual, lead_d, rel, b2.efolding_years);
    fprintf('empty      B = 0       dB/dt = %+.1e  exact equilibrium: %d\n', ...
            dz(3) + dz(4), out.empty_reservoir.exact);
end
end


% ==============================================================================
% ANALYSES BEHIND THE FIGURES
% ==============================================================================
%
% The routines below produce the quantities shown in Figures 2-6: exact
% intervals of the observed proportions, the patient-level parametric
% bootstrap of the clinical layer, the temporal hold-out, the screen for a
% non-repairing fraction and the scans of the mechanistic layer.  Figure 1 is
% a wiring diagram and is not generated here.

function th = ESTIMATE()
% Estimate of the primary analysis in estimation coordinates
% [mu_A, log sigma, log nu, mu_V, rho]; fit_repair with 48 starts returns it.
th = [-0.0243313946331044, 0.36604622063409903, 0.4075478793956757, ...
      -1.5228868800397044, 0.7047073310109451];
end

function R = REPORTED()
% Results of analyses that are not part of this file: the simultaneous
% compatibility range of nu, and the calibrated upper limit and the largest
% feasible value of the non-repairing fraction (observed-case, fixed
% denominators).  They are drawn as reference marks in Figures 4b and 5a.
R = struct('nu_simultaneous', [0.665 2.52], 'pi_upper', [0.06 0.20], ...
           'pi_feasible', [0.21 0.35]);
end

function [drop, held] = fold_rows(fold)
% Rows removed in each temporal hold-out fold, and the row predicted.
switch fold
    case 'A'
        drop = {'Selected OLE W104'};  held = 'Selected OLE W104';
    case 'B'
        drop = {'Active W52', 'Selected OLE W52', 'Selected OLE W104'};  held = 'Active W52';
    case 'B-strict'
        drop = {'Active W52', 'Selected OLE W24', 'Selected OLE W52', 'Selected OLE W104'};
        held = 'Active W52';
    otherwise
        error('qsp_vitiligo:fold', 'unknown fold %s', fold);
end
end

function [lo, hi] = exact_interval(k, n, level)
% Clopper-Pearson interval for k responders among n.
if nargin < 3, level = 0.95; end
a = 0.5 * (1.0 - level);
if k > 0, lo = betaincinv(a, k, n - k + 1); else, lo = 0.0; end
if k < n, hi = betaincinv(1.0 - a, k + 1, n - k); else, hi = 1.0; end
end

function q = pctl(x, pr)
% Percentiles with linear interpolation between order statistics.
x = sort(x(:)); n = numel(x);
pos = (n - 1) * pr(:) / 100 + 1;
i0 = floor(pos); i1 = min(i0 + 1, n);
q = (x(i0) + (pos - i0) .* (x(i1) - x(i0))).';
end

function rows = repair_rows(ds)
% The 16 repair rows: label, stream, time, threshold, observed fraction and
% its 95% observation interval (exact for counts, as reported for vehicle).
rows = struct('label', {}, 'stream', {}, 'tag', {}, 't', {}, 'h', {}, 'k', {}, ...
              'n', {}, 'obs', {}, 'lo', {}, 'hi', {});
streams = {'parent', 'selected'}; names = {'Active arm', 'Extension cohort'};
for s = 1:2
    blocks = ds.(streams{s});
    for i = 1:numel(blocks)
        b = blocks{i};
        for j = 1:numel(b.thr)
            k = sum(b.counts(j+1:end));
            [lo, hi] = exact_interval(k, b.n);
            rows(end+1) = struct('label', sprintf('%s, week %d, F-VASI%d', names{s}, b.t / 7, round(100 * b.thr(j))), ...
                'stream', streams{s}, 'tag', b.tag, 't', b.t, 'h', b.thr(j), 'k', k, 'n', b.n, ...
                'obs', k / b.n, 'lo', lo, 'hi', hi); %#ok<AGROW>
        end
    end
end
names = {'Vehicle (TRuE-V1)', 'Vehicle (TRuE-V2)'};
for i = 1:numel(ds.vehicle)
    b = ds.vehicle{i};
    for j = 1:numel(b.thr)
        rows(end+1) = struct('label', sprintf('%s, week %d, F-VASI%d', names{i}, b.t / 7, round(100 * b.thr(j))), ...
            'stream', 'vehicle', 'tag', b.tag, 't', b.t, 'h', b.thr(j), 'k', NaN, 'n', b.n, ...
            'obs', b.p(j), 'lo', b.lo(j), 'hi', b.hi(j)); %#ok<AGROW>
    end
end
end

function P = predict_row(th, row, epsm, gated)
% Model value of one repair row.
if nargin < 4, gated = false; end
[muA, sig, nu, muV, rho, pig] = unpack(th, gated);
switch row.stream
    case 'parent'
        P = p_resp(row.t, muA, sig, nu, row.h, pig);
    case 'selected'
        P = p_selected(row.t, muA, sig, nu, row.h, rho, [], [], pig, epsm);
    otherwise
        P = p_resp(row.t, muV, sig, nu, row.h, pig);
end
end

function c = score_counts(score, thr, nu)
% Disjoint category counts of a vector of visit scores.
r = zeros(1, numel(thr));
for j = 1:numel(thr)
    r(j) = sum(score >= logQ(thr(j), nu));
end
c = [numel(score) - r(1), -diff(r), r(end)];
end

function ds = simulate_data(th, denominator)
% One simulated data set of the repair rows (primary extension convention).
%
% A cohort of 394 patients is drawn with the visit structure of C4.  A random
% 350 of them are assessed at week 52.  The extension cohort is drawn from
% those assessed at week 52 as it was in the trial: 217 who had not reached
% F-VASI90 and five who had; 221 and 177 of its members are assessed at weeks
% 52 and 104.  With fixed denominators nobody is unassessed: all 394 are
% assessed at week 52 and all 222 members of the cohort at every visit.  The
% vehicle estimates are redrawn from their working normal distribution around
% the model values.
if nargin < 2, denominator = 'observed'; end
ds = dataset(denominator, 'mixture');
[muA, sig, nu, muV, rho] = unpack(th, false);
n = 394;
Z = randn(n, 1);
tv = [168 364 728];
S = zeros(n, 3);
for j = 1:3
    S(:, j) = muA + log(tv(j) / TREF()) + sig * (sqrt(rho) * Z + sqrt(1.0 - rho) * randn(n, 1));
end
full = strcmp(denominator, 'fixed');
if full, n52 = n; n2 = 222; n3 = 222; else, n52 = 350; n2 = 221; n3 = 177; end
seen52 = randperm(n); seen52 = seen52(1:n52).';
r90 = S(seen52, 2) >= logQ(0.90, nu);
non = seen52(~r90); non = non(randperm(numel(non)));
yes = seen52(r90);  yes = yes(randperm(numel(yes)));
m = ds.n_misassigned;
cohort = [non(1:min(222 - m, numel(non))); yes(1:min(m, numel(yes)))];
c52 = cohort(randperm(numel(cohort)));   c52 = c52(1:min(n2, numel(c52)));
c104 = cohort(randperm(numel(cohort)));  c104 = c104(1:min(n3, numel(c104)));
members = struct('parent', {{(1:n).', seen52}}, 'selected', {{cohort, c52, c104}});
streams = {'parent', 'selected'};
for s = 1:2
    blocks = ds.(streams{s});
    idx = members.(streams{s});
    for i = 1:numel(blocks)
        col = find(tv == blocks{i}.t);
        blocks{i}.counts = score_counts(S(idx{i}, col), blocks{i}.thr, nu);
        blocks{i}.n = numel(idx{i});
    end
    ds.(streams{s}) = blocks;
end
for i = 1:numel(ds.vehicle)
    b = ds.vehicle{i};
    se = vehicle_se(b);
    mu = p_resp(b.t, muV, sig, nu, b.thr);
    L = chol(nested_cov(b.p, se) + 1e-14 * eye(numel(se)), 'lower');
    b.se = se;
    b.p = min(max(mu + (L * randn(numel(se), 1)).', 1e-4), 1.0 - 1e-4);
    ds.vehicle{i} = b;
end
end

function out = bootstrap(nrep, th, denominator, seed, drop, free)
% Patient-level parametric bootstrap of the repair parameters.
%
% Every replicate regenerates all repair rows jointly from one simulated
% cohort and is refitted with the same objective.  Returns one row of
% estimation coordinates per replicate.
if nargin < 1 || isempty(nrep), nrep = 2000; end
if nargin < 2 || isempty(th), th = ESTIMATE(); end
if nargin < 3 || isempty(denominator), denominator = 'observed'; end
if nargin < 4 || isempty(seed), seed = 20261011; end
if nargin < 5, drop = {}; end
if nargin < 6, free = []; end
set_seed(seed);
out = zeros(nrep, 5);
for i = 1:nrep
    rep = simulate_data(th, denominator);
    r = fit_fast(struct('ds', rep, 'x0', th, 'drop', {drop}, 'free', free));
    out(i, :) = r.x(1:5);
end
end

function out = holdout(fold, denominator, nrep, seed)
% Temporal hold-out: refit without the rows of the fold and predict the
% held-out row.
%
% For each held-out threshold the result has the point prediction, a 95%
% prediction interval for the observed proportion (parametric bootstrap from
% the fold estimate combined with binomial sampling at the observed
% denominator), the observation with its exact interval, and the bounds
% obtained if every unobserved outcome had failed or had responded.  In fold
% B-strict rho does not enter the objective and is held fixed.
if nargin < 2 || isempty(denominator), denominator = 'observed'; end
if nargin < 3 || isempty(nrep), nrep = 300; end
if nargin < 4 || isempty(seed), seed = 20261011; end
ds = dataset(denominator);
[drop, held] = fold_rows(fold);
free = [];
if strcmp(fold, 'B-strict'), free = 1:4; end
r = fit_fast(struct('ds', ds, 'x0', ESTIMATE(), 'drop', {drop}, 'free', free));
th = r.x(1:5);
rows = repair_rows(ds);                   rows = rows(strcmp({rows.tag}, held));
seen = repair_rows(dataset('observed'));  seen = seen(strcmp({seen.tag}, held));
if strncmp(held, 'Selected', 8), N = 222; else, N = 394; end
set_seed(seed);
draws = zeros(nrep, numel(rows));
for i = 1:nrep
    rep = simulate_data(th, denominator);
    rr = fit_fast(struct('ds', rep, 'x0', th, 'drop', {drop}, 'free', free));
    for j = 1:numel(rows)
        pj = min(max(predict_row(rr.x(1:5), rows(j), ds.eps), 0.0), 1.0);
        draws(i, j) = sum(rand(rows(j).n, 1) < pj) / rows(j).n;
    end
end
out = struct('label', {}, 'model', {}, 'pi_lo', {}, 'pi_hi', {}, 'obs', {}, 'lo', {}, ...
             'hi', {}, 'bounds', {});
for j = 1:numel(rows)
    if nrep > 1, q = pctl(draws(:, j), [2.5 97.5]); else, q = [NaN NaN]; end
    [b1, b2] = missing_bounds(seen(j).k, seen(j).n, N);
    out(j) = struct('label', sprintf('%s  [fold %s]', rows(j).label, fold), ...
        'model', predict_row(th, rows(j), ds.eps), 'pi_lo', q(1), 'pi_hi', q(2), ...
        'obs', rows(j).obs, 'lo', rows(j).lo, 'hi', rows(j).hi, 'bounds', [b1 b2]);
end
end

function [grid, outside] = gate_screen(denominator, grid)
% Descriptive screen for a non-repairing fraction.
%
% pi is fixed on a grid, the other five repair parameters are refitted, and
% the number of the 16 repair rows whose prediction lies outside its marginal
% 95% observation interval is counted.
if nargin < 1 || isempty(denominator), denominator = 'observed'; end
if nargin < 2 || isempty(grid), grid = 0:0.01:0.5; end
ds = dataset(denominator);
rows = repair_rows(ds);
r = fit_fast(struct('ds', ds, 'x0', ESTIMATE()));
x0 = r.x(1:5);
outside = zeros(size(grid));
for i = 1:numel(grid)
    r = fit_fast(struct('ds', ds, 'x0', x0, 'fixed_pi', grid(i), 'gated', true));
    x0 = r.x(1:5);
    for j = 1:numel(rows)
        pj = predict_row(r.x, rows(j), ds.eps, true);
        outside(i) = outside(i) + ~(rows(j).lo <= pj && pj <= rows(j).hi);
    end
end
end

% ------------------------------------------------- mechanistic-layer scans ---
function BT = transition_density(week, x, o, iters)
% Operational transition density with optional changes to the simulation.
%
% As operational_transition(), with the trajectory options in o (p, mode, f,
% front, pre_days) and with o.scale_T, a factor applied to lesional T cells
% and interferon-gamma at the start of treatment.
if nargin < 3 || isempty(o), o = struct(); end
if nargin < 4 || isempty(iters), iters = 14; end
lo = 0.05; hi = 60.0;
o.weeks = week;
f = @(B) scaled_improvement(B, o) - x;
if f(hi) < 0
    BT = NaN;
    return
end
if f(lo) >= 0
    BT = lo;
    return
end
a = lo; c = hi;
for i = 1:iters
    mid = 0.5 * (a + c);
    if f(mid) >= 0, c = mid; else, a = mid; end
end
BT = 0.5 * (a + c);
end

function v = scaled_improvement(B, o)
p = getopt(o, 'p', []);
sc = getopt(o, 'scale_T', []);
if ~isempty(sc)
    x0 = lesion_at(B, p, getopt(o, 'mode', 'replace'), getopt(o, 'f', []), ...
                   getopt(o, 'pre_days', 900.0), getopt(o, 'clamp_days', 900.0));
    x0([10 11 12]) = sc * x0([10 11 12]);
    o.x0 = x0;
end
tr = trajectory(B, p, o);
v = 1.0 - tr.raw(end);
end

function B = reserve_after(B0, years, treated, front, p)
% Follicular density after `years` from initial density B0.
if nargin < 5, p = []; end
tr = trajectory(B0, p, struct('weeks', round(years * 52), 'treated', treated, ...
                              'front', front, 'step', 28.0));
B = tr.B(end);
end

function Bb = reserve_boundary(years, treated, front, p, level, lo, hi, iters)
% Lowest initial density from which the reserve is at or above `level` after
% `years` (default level: half the site-normal density).
if nargin < 4 || isempty(p), p = reference_params(); end
if nargin < 5 || isempty(level), level = 0.5 * p.B0; end
if nargin < 6 || isempty(lo), lo = 0.05; end
if nargin < 7 || isempty(hi), hi = 60.0; end
if nargin < 8 || isempty(iters), iters = 14; end
ok = @(B) reserve_after(B, years, treated, front, p) >= level;
if ~ok(hi)
    Bb = NaN;
    return
end
a = lo; c = hi;
for i = 1:iters
    mid = 0.5 * (a + c);
    if ok(mid), c = mid; else, a = mid; end
end
Bb = 0.5 * (a + c);
end

function cases = sensitivity_cases()
% Changes to the simulation and to the declared renewal parameters for which
% the 104-week transition density is recomputed (Figure 2f).
ref = reference_params();
    function o = with_(name, value)
        q = ref; q.(name) = value; o = struct('p', q);
    end
cases = { ...
    'renewal rate r_B \times 0.5',            with_('rB', 0.5 * ref.rB); ...
    'renewal rate r_B \times 2',              with_('rB', 2.0 * ref.rB); ...
    'B_{all} = 10',                           with_('Ball', 10.0); ...
    'B_{all} = 6',                            with_('Ball', 6.0); ...
    'cooperativity n = 4',                    with_('nAll', 4.0); ...
    'cooperativity n = 2',                    with_('nAll', 2.0); ...
    'dose intensity 0.50',                    with_('adherence', 0.50); ...
    'dose intensity 1.00',                    with_('adherence', 1.00); ...
    'lesional T cells, IFN-\gamma \times 2',   struct('scale_T', 2.0); ...
    'lesional T cells, IFN-\gamma \times 0.5', struct('scale_T', 0.5); ...
    'fixed lesion front',                     struct('front', 'fixed'); ...
    'twice-daily schedule',                   with_('dosing', 'bolus'); ...
    'untreated period 1800 d',                struct('pre_days', 1800.0); ...
    'untreated period 300 d',                 struct('pre_days', 300.0); ...
    'baseline equilibrated to B',             struct('mode', 'clamped'); ...
    'half of B in resistant pool',            struct('f', 0.5); ...
    'all of B in resistant pool',             struct('f', 0.0)};
end


% ==============================================================================
% FIGURES 2-6
% ==============================================================================
%
% make_figures() writes figure2.png ... figure6.png.  The full run takes a long
% time, because Figure 2 repeats the mechanistic simulation several hundred
% times and Figures 4 and 6 refit the clinical layer for every bootstrap
% replicate; the option quick uses coarse settings to check the layout.

function c = palette(name)
switch name
    case 'blue',   c = [31 78 121] / 255;
    case 'red',    c = [192 57 43] / 255;
    case 'green',  c = [30 132 73] / 255;
    case 'purple', c = [125 60 152] / 255;
    case 'orange', c = [185 119 14] / 255;
    otherwise,     c = [127 140 141] / 255;
end
end

function c = tint(c, w)
% Mix a colour with white (w = 1 gives white).
c = c + w * (1 - c);
end

function fig = new_figure(w, h)
fig = figure('Visible', 'off', 'Units', 'pixels', 'Position', [50 50 w h], ...
             'PaperPositionMode', 'auto', 'Color', 'w');
end

function panel(letter, name)
title(sprintf('%s   %s', letter, name), 'FontWeight', 'normal', 'FontSize', 10);
set(gca, 'Box', 'off', 'TickDir', 'out', 'FontSize', 8);
end

function band(xr, yr, c)
patch([xr(1) xr(2) xr(2) xr(1)], [yr(1) yr(1) yr(2) yr(2)], c, 'EdgeColor', 'none');
end

function ebar(x, y, lo, hi, marker, c)
% Marker with an interval from lo to hi.
w = 0.6;
plot([x x], [lo hi], '-', 'Color', c, 'LineWidth', 1.2);
plot([x - w, x + w], [lo lo], '-', 'Color', c); plot([x - w, x + w], [hi hi], '-', 'Color', c);
plot(x, y, marker, 'Color', c, 'MarkerFaceColor', c, 'MarkerSize', 6);
end

function v = slog(v, lin)
% Symmetric log transform, linear below lin.
v = sign(v) .* log10(1 + abs(v) / lin);
end

function out = figure2(path, iters, quick)
% Follicular reserve and the timing of repigmentation (mechanistic layer).
if nargin < 2 || isempty(iters), iters = 14; end
if nargin < 3, quick = false; end
BLUE = palette('blue'); RED = palette('red'); GREEN = palette('green');
ORANGE = palette('orange'); GREY = palette('grey');
fig = new_figure(1250, 770);

% a: raw burden by initial density
subplot(2, 3, 1); hold on;
dens = [60 21.1 10 6 4 3 2.6 2 1];
cols = [0.76 0.87 0.16; 0.48 0.82 0.32; 0.21 0.72 0.47; 0.12 0.62 0.54; 0.16 0.50 0.56; ...
        0.21 0.37 0.55; 0.27 0.24 0.51; 0.28 0.10 0.43; 0.27 0.00 0.33];
h = zeros(1, numel(dens)); lab = cell(1, numel(dens));
for i = 1:numel(dens)
    tr = trajectory(dens(i), [], struct('weeks', 520));
    h(i) = plot(tr.t / 7, tr.raw, 'Color', cols(i, :), 'LineWidth', 1.2);
    lab{i} = sprintf('%g', dens(i));
end
plot([104 104], [0 1.2], ':', 'Color', GREY); plot([260 260], [0 1.2], ':', 'Color', GREY);
set(gca, 'XTick', [0 104 260 416 520]); xlim([-10 530]); ylim([0 1.2]);
xlabel('week of treatment'); ylabel('raw burden b_{raw}');
lg = legend(h, lab, 'Location', 'east'); set(lg, 'Box', 'off', 'FontSize', 7);
panel('a', 'raw burden by initial density (legend: initial B)');

% b: time to response
subplot(2, 3, 2); hold on;
if quick
    dens = [1 2 3 6 20 60];
else
    dens = [1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 3.5 4 5 6 8 10 15 20 30 45 60];
end
t50 = NaN(size(dens)); t75 = NaN(size(dens));
for i = 1:numel(dens)
    tr = trajectory(dens(i), [], struct('weeks', 2080));
    imp = 1.0 - tr.raw;
    t50(i) = first_crossing(tr.t, imp, 0.50) / 7.0;
    t75(i) = first_crossing(tr.t, imp, 0.75) / 7.0;
end
Bc = linspace(1.0, 6.0, 40);
closed = arrayfun(@(B) allee_time(B, 30.0) / 7.0, Bc);
h1 = plot(dens, t50, 'o-', 'Color', BLUE, 'MarkerFaceColor', BLUE, 'MarkerSize', 4);
h2 = plot(dens, t75, 's-', 'Color', RED, 'MarkerFaceColor', RED, 'MarkerSize', 4);
h3 = plot(Bc, closed, '--', 'Color', GREY);
plot([0.9 70], [104 104], ':', 'Color', GREY); plot([0.9 70], [260 260], ':', 'Color', GREY);
text(60, 104 * 1.15, 'week 104', 'HorizontalAlignment', 'right', 'FontSize', 7, 'Color', GREY);
text(60, 260 * 1.15, 'week 260', 'HorizontalAlignment', 'right', 'FontSize', 7, 'Color', GREY);
set(gca, 'XScale', 'log', 'YScale', 'log', 'XTick', [1 2 3 5 10 20 60], ...
    'XTickLabel', {'1', '2', '3', '5', '10', '20', '60'}, 'YTick', [10 30 100 300 1000], ...
    'YTickLabel', {'10', '30', '100', '300', '1000'}, 'XMinorTick', 'off', 'YMinorTick', 'off');
xlim([0.9 70]); ylim([8 2500]);
xlabel('initial density B (cells/mm^2)'); ylabel('weeks to response');
lg = legend([h1 h2 h3], {'50% improvement', '75% improvement', 'reservoir regrowth, closed form'}, ...
            'Location', 'northeast'); set(lg, 'Box', 'off', 'FontSize', 7);
panel('b', 'time to response');

% c: operational transition density
subplot(2, 3, 3); hold on;
if quick, visits = [24 104 260]; else, visits = [24 52 104 156 208 260 520]; end
crit = [0.25 0.50 0.75]; cc = {GREEN, BLUE, RED}; mk = {'^-', 'o-', 's-'};
h = zeros(1, 3);
for j = 1:3
    v = arrayfun(@(wk) transition_density(wk, crit(j), [], iters), visits);
    h(j) = plot(visits, v, mk{j}, 'Color', cc{j}, 'MarkerFaceColor', cc{j}, 'MarkerSize', 4);
end
set(gca, 'YScale', 'log', 'XTick', [24 104 260 520], 'YTick', [1.5 2 3 5 10 20 40], ...
    'YTickLabel', {'1.5', '2', '3', '5', '10', '20', '40'}, 'YMinorTick', 'off');
xlim([0 540]); ylim([1.3 45]);
xlabel('visit (week)'); ylabel('transition density (cells/mm^2)');
lg = legend(h, {'25% improvement', '50% improvement', '75% improvement'}, 'Location', 'northeast');
set(lg, 'Box', 'off', 'FontSize', 7);
panel('c', 'lowest density responding by a visit');

% d: untreated lesion after 40 years (symmetric log axes)
subplot(2, 3, 4); hold on;
if quick, dens = [0 1 3 5 30]; else, dens = [0 1 2 3 3.5 4 4.5 5 10 30]; end
fronts = {'fixed', 'expanding'}; cc = {BLUE, ORANGE}; mk = {'o-', 's-'};
h = zeros(1, 2);
for j = 1:2
    v = arrayfun(@(B) try_reserve(B, fronts{j}), dens);
    h(j) = plot(slog(dens, 1.0), slog(v, 0.1), mk{j}, 'Color', cc{j}, 'MarkerFaceColor', cc{j}, 'MarkerSize', 4);
    bd = reserve_boundary(40.0, false, fronts{j}, [], 10.0, 1.0, 10.0, iters);
    plot(slog([bd bd], 1.0), slog([0 80], 0.1), ':', 'Color', cc{j});
end
set(gca, 'XTick', slog([0 1 3 10 30], 1.0), 'XTickLabel', {'0', '1', '3', '10', '30'}, ...
    'YTick', slog([0 0.1 1 10 50], 0.1), 'YTickLabel', {'0', '0.1', '1', '10', '50'});
xlim([-0.1 slog(35, 1.0)]); ylim([-0.1 slog(80, 0.1)]);
text(0, slog(0.2, 0.1), {'depleted plateau', '(drifting < 1% per century)'}, 'FontSize', 6, 'Color', GREY);
xlabel('initial density B (cells/mm^2)'); ylabel('density after 40 years (cells/mm^2)');
lg = legend(h, {'front fixed', 'front advancing'}, 'Location', 'southeast'); set(lg, 'Box', 'off', 'FontSize', 7);
panel('d', 'untreated: defended or depleted');

% e: activation-associated loss
subplot(2, 3, 5); hold on;
if quick, shares = [0 0.5 1]; else, shares = [0 0.05 0.10 0.25 0.50 0.75 1.0]; end
b104 = zeros(size(shares)); b260 = b104; b40 = b104;
for i = 1:numel(shares)
    q = reference_params(); q.s_sym = shares(i);
    b104(i) = transition_density(104, 0.50, struct('p', q), iters);
    b260(i) = transition_density(260, 0.50, struct('p', q), iters);
    b40(i) = reserve_boundary(40.0, true, 'expanding', q, [], [], [], iters);
end
h1 = plot(shares, b104, 'o-', 'Color', BLUE, 'MarkerFaceColor', BLUE, 'MarkerSize', 4);
h2 = plot(shares, b260, 's--', 'Color', RED, 'MarkerFaceColor', RED, 'MarkerSize', 4);
h3 = plot(shares, b40, '^:', 'Color', GREEN, 'MarkerFaceColor', GREEN, 'MarkerSize', 5);
xlim([-0.05 1.05]); ylim([0 15.5]);
xlabel('consumed share of activations s_{sym}'); ylabel('lowest density (cells/mm^2)');
lg = legend([h1 h2 h3], {'responds by week 104', 'responds by week 260', ...
            'reservoir restored within 40 years'}, 'Location', 'northwest');
set(lg, 'Box', 'off', 'FontSize', 7);
panel('e', 'activation-associated loss');

% f: sensitivity of the 104-week transition density
subplot(2, 3, 6); hold on;
ref = transition_density(104, 0.50, [], iters);
cases = sensitivity_cases();
if quick
    cases = cases(1:6, :);
end
vals = zeros(1, size(cases, 1));
for i = 1:size(cases, 1)
    vals(i) = transition_density(104, 0.50, cases{i, 2}, iters);
end
[vals, order] = sort(vals); names = cases(order, 1);
for i = 1:numel(vals)
    if vals(i) > ref, c = RED; else, c = [68 110 155] / 255; end
    band([ref vals(i)], [i - 0.3, i + 0.3], c);
end
plot([ref ref], [0 numel(vals) + 1], 'k-');
set(gca, 'YTick', 1:numel(vals), 'YTickLabel', names);
ylim([0.3 numel(vals) + 0.7]);
xlabel('104-week transition density (cells/mm^2)');
panel('f', 'sensitivity (50% criterion)');
set(gca, 'FontSize', 6);

print(fig, path, '-dpng', '-r200'); close(fig);
out = struct('transition_ref', ref, 'sensitivity', vals, 'shares', shares, ...
             'b104', b104, 'b260', b260, 'b40', b40);
out.sensitivity_names = names;
end

function v = try_reserve(B, front)
% Untreated density after 40 years; NaN with a warning if the solver stops.
try
    v = reserve_after(B, 40.0, false, front);
catch err
    warning('qsp_vitiligo:solver', 'untreated run from B = %g not completed: %s', B, err.message);
    v = NaN;
end
end

function t = first_crossing(tt, imp, x)
% First time at which imp reaches x, by linear interpolation; NaN if never.
j = find(imp >= x, 1);
if isempty(j) || j == 1
    t = NaN;
else
    t = tt(j-1) + (x - imp(j-1)) / (imp(j) - imp(j-1)) * (tt(j) - tt(j-1));
end
end

function figure3(path)
% Response accrual in the clinical layer.
[muA, sig, nu, muV, rho] = unpack(ESTIMATE(), false);
ds = dataset();
rows = repair_rows(ds);
thr = [0.50 0.75 0.90];
cc = {palette('blue'), palette('red'), palette('green')};
GREY = palette('grey');
fig = new_figure(1200, 410);

subplot(1, 3, 1); hold on;
wk = linspace(1, 109, 300); h = zeros(1, 3);
for j = 1:3
    h(j) = plot(wk, p_resp(7 * wk, muA, sig, nu, thr(j)), 'Color', cc{j}, 'LineWidth', 2);
end
for r = rows(strcmp({rows.stream}, 'parent'))
    c = cc{thr == r.h};
    ebar(r.t / 7, r.obs, r.lo, r.hi, 'o', c);
end
ylim([0 1]); xlabel('week'); ylabel('responder fraction');
lg = legend(h, {'F-VASI50', 'F-VASI75', 'F-VASI90'}, 'Location', 'northwest'); set(lg, 'Box', 'off');
panel('a', 'active arm (parent studies)');

subplot(1, 3, 2); hold on;
wk = linspace(1, 40, 200);
for j = 1:3
    plot(wk, p_resp(7 * wk, muV, sig, nu, thr(j)), 'Color', cc{j}, 'LineWidth', 2);
end
for r = rows(strcmp({rows.stream}, 'vehicle'))
    c = cc{thr == r.h};
    if isempty(strfind(r.label, 'V1')), off = 1.2; else, off = -1.2; end   % offset the two trials
    ebar(r.t / 7 + off, r.obs, r.lo, r.hi, 's', c);
end
xlim([0 40]); ylim([0 0.42]); xlabel('week');
panel('b', 'vehicle arm, week 24');

subplot(1, 3, 3); hold on;
wk = linspace(8, 109, 203); wk = wk(abs(wk - 52) > 1e-6);
for j = 2:3
    v = arrayfun(@(w) p_selected(7 * w, muA, sig, nu, thr(j), rho, [], [], 0, ds.eps), wk);
    plot(wk, v, 'Color', cc{j}, 'LineWidth', 2);
end
for r = rows(strcmp({rows.stream}, 'selected'))
    c = cc{thr == r.h};
    ebar(r.t / 7, r.obs, r.lo, r.hi, 'd', c);
end
plot([52 52], [0 1], ':', 'Color', GREY);
text(54, 0.9, {'cohort defined', 'at week 52'}, 'FontSize', 7, 'Color', GREY);
ylim([0 1]); xlabel('week');
panel('c', 'extension cohort');

print(fig, path, '-dpng', '-r200'); close(fig);
end

function out = figure4(path, nboot, quick)
% Cross-layer comparison of rate and exponent.
if nargin < 2 || isempty(nboot), nboot = 2000; end
if nargin < 3, quick = false; end
BLUE = palette('blue'); RED = palette('red'); GREEN = palette('green');
PURPLE = palette('purple'); ORANGE = palette('orange'); GREY = palette('grey');
est = natural(ESTIMATE());
r = fit_fast(struct('ds', dataset('fixed'), 'x0', ESTIMATE()));
th_fix = r.x(1:5); est_fix = natural(th_fix);
bo = bootstrap(nboot, ESTIMATE(), 'observed');
bf = bootstrap(nboot, th_fix, 'fixed');
kA = exp(bo(:, 1)) / TREF(); nuA = exp(bo(:, 3));
R = REPORTED();

if quick
    grid = [4 10 20 40 60];
else
    grid = [4 5 6 7 8 9 10 12 14 16 18 20 21 22 24 26 28 30 33 36 40 45 50 55 60];
end
rows = arrayfun(@(B) bridge_point(B), grid);
Bg = [rows.B]; kg = [rows.k_eff];
B_obs = invert_rate(est.kA); B_fix = interp1(kg, Bg, est_fix.kA);
at = bridge_point(B_obs); nu_obs = at.nu_eff;
fig = new_figure(1200, 420);

subplot(1, 3, 1); hold on;
band([0 62], pctl(kA, [2.5 97.5]), tint(RED, 0.8));
plot(Bg, kg, 'o-', 'Color', BLUE, 'MarkerFaceColor', BLUE, 'MarkerSize', 4, 'LineWidth', 1.5);
plot([0 62], [est.kA est.kA], ':', 'Color', RED); plot([B_obs B_obs], [0 est.kA], ':', 'Color', RED);
plot([0 62], [est_fix.kA est_fix.kA], '--', 'Color', PURPLE);
plot(B_obs, est.kA, 'o', 'Color', RED, 'MarkerFaceColor', RED);
plot(B_fix, est_fix.kA, 'd', 'Color', PURPLE, 'MarkerFaceColor', PURPLE);
text(61, est.kA - 0.0007, 'k_A, observed case', 'Color', RED, 'FontSize', 7, 'HorizontalAlignment', 'right');
text(61, est_fix.kA + 0.0004, 'k_A, fixed denominator', 'Color', PURPLE, 'FontSize', 7, 'HorizontalAlignment', 'right');
text(B_obs + 1.5, 0.0006, 'implied B', 'Color', RED, 'FontSize', 7);
xlim([0 62]); ylim([0 0.0115]);
xlabel('initial density B (cells/mm^2)'); ylabel('fitted rate k_{eff} (d^{-1})');
panel('a', 'rate against density');

subplot(1, 3, 2); hold on;
band([8 62], R.nu_simultaneous, tint(RED, 0.9));
band([8 62], pctl(nuA, [2.5 97.5]), tint(RED, 0.75));
keep = rows(Bg >= 10 & [rows.identified]);
plot([keep.B], [keep.nu_eff], 'o-', 'Color', BLUE, 'MarkerFaceColor', BLUE, 'MarkerSize', 4, 'LineWidth', 1.5);
plot([8 62], [est.nu est.nu], ':', 'Color', RED); plot([B_obs B_obs], [0.3 2.65], ':', 'Color', GREY);
plot(B_obs, nu_obs, 'o', 'Color', RED, 'MarkerFaceColor', RED);
text(60, 2.42, 'simultaneous range', 'Color', tint(RED, 0.3), 'FontSize', 7, 'HorizontalAlignment', 'right');
text(60, est.nu + 0.12, {'bootstrap interval', 'clinical \nu'}, 'Color', RED, 'FontSize', 7, 'HorizontalAlignment', 'right');
xlim([8 62]); ylim([0.3 2.65]);
xlabel('initial density B (cells/mm^2)'); ylabel('fitted exponent \nu_{eff}');
panel('b', 'exponent against density');

subplot(1, 3, 3); hold on;
h1 = plot(1e3 * exp(bf(:, 1)) / TREF(), exp(bf(:, 3)), '.', 'Color', tint(PURPLE, 0.35), 'MarkerSize', 6);
h2 = plot(1e3 * kA, nuA, '.', 'Color', tint(RED, 0.35), 'MarkerSize', 6);
if quick, dens = [10 30 60]; else, dens = grid(grid >= 10); end
shares = [0 0.5 1]; ls = {'-', '--', ':'}; cc = {BLUE, GREEN, ORANGE};
h = zeros(1, 3);
for j = 1:3
    q = reference_params(); q.s_sym = shares(j);
    loc = arrayfun(@(B) bridge_point(B, q), dens);
    loc = loc([loc.identified]);
    h(j) = plot(1e3 * [loc.k_eff], [loc.nu_eff], ls{j}, 'Color', cc{j}, 'LineWidth', 2);
end
xlim([2.5 11.5]); ylim([0.3 3.35]);
xlabel('rate (10^{-3} d^{-1})'); ylabel('exponent');
lg = legend([h2 h1 h], {'observed case', 'fixed denominator', 'mechanistic, s_{sym} = 0', ...
            'mechanistic, s_{sym} = 0.5', 'mechanistic, s_{sym} = 1'}, 'Location', 'northwest');
set(lg, 'Box', 'off', 'FontSize', 7);
panel('c', 'joint comparison');

print(fig, path, '-dpng', '-r200'); close(fig);
out = struct('kA_interval', pctl(kA, [2.5 97.5]), 'nu_interval', pctl(nuA, [2.5 97.5]), ...
             'B_implied', B_obs, 'B_implied_fixed', B_fix, 'nu_mech', nu_obs, 'estimate_fixed', est_fix);
end

function figure5(path, quick)
% Aggregate data and a non-repairing stratum; virtual population.
if nargin < 2, quick = false; end
BLUE = palette('blue'); RED = palette('red'); PURPLE = palette('purple'); GREY = palette('grey');
[muA, sig, nu, ~, rho] = unpack(ESTIMATE(), false);
R = REPORTED();
fig = new_figure(1200, 410);

subplot(1, 3, 1); hold on;
if quick, grid = 0:0.1:0.5; else, grid = 0:0.01:0.5; end
den = {'observed', 'fixed'}; cc = {BLUE, PURPLE}; ls = {'-', '--'};
h = zeros(1, 4);
for i = 1:2
    [g, cnt] = gate_screen(den{i}, grid);
    h(i) = stairs(g, cnt, ls{i}, 'Color', cc{i}, 'LineWidth', 2);
    plot(R.pi_upper(i), -1.0, 'v', 'Color', cc{i}, 'MarkerFaceColor', cc{i}, 'MarkerSize', 8);
    plot(R.pi_feasible(i), -2.0, 'd', 'Color', cc{i}, 'MarkerSize', 7, 'LineWidth', 1.5);
end
h(3) = plot(NaN, NaN, 'v', 'Color', GREY, 'MarkerFaceColor', GREY, 'MarkerSize', 8);
h(4) = plot(NaN, NaN, 'd', 'Color', GREY, 'MarkerSize', 7, 'LineWidth', 1.5);
xlim([0 0.52]); ylim([-2.8 16.6]); set(gca, 'YTick', [0 4 8 12 16]);
xlabel('assumed non-repairing fraction \pi'); ylabel({'rows outside their', '95% observation interval'});
lg = legend(h, {'observed case', 'fixed denominator', 'calibrated upper limit', ...
            'largest feasible value'}, 'Location', 'northwest'); set(lg, 'Box', 'off', 'FontSize', 7);
panel('a', 'descriptive screen (16 rows)');

subplot(1, 3, 2); hold on;
vp = make_vpop(20000, muA, sig, rho);
lo = bridge_point(4.0); hi = bridge_point(60.0);
k_lo = lo.k_eff; k_hi = hi.k_eff;
edges = linspace(min(log10(vp.k)), max(log10(vp.k)), 71);
cnt = histc(log10(vp.k), edges); cnt = cnt(1:end-1); %#ok<HISTC>
top = max(cnt);
band(log10([k_lo k_hi]), [0 1.15 * top], [0.84 0.92 0.97]);
bar(0.5 * (edges(1:end-1) + edges(2:end)), cnt, 1.0, 'FaceColor', [0.62 0.67 0.68], 'EdgeColor', 'none');
plot(log10(median(vp.k)) * [1 1], [0 1.05 * top], ':', 'Color', RED);
text(mean(log10([k_lo k_hi])), 1.08 * top, 'bridge range', 'Color', BLUE, 'FontSize', 7, 'HorizontalAlignment', 'center');
text(log10(k_lo) - 0.1, 0.85 * top, sprintf('%.0f%% slower', 100 * mean(vp.k < k_lo)), ...
     'FontSize', 7, 'HorizontalAlignment', 'right');
text(log10(k_hi) + 0.05, 0.82 * top, {sprintf('%.0f%% faster than', 100 * mean(vp.k > k_hi)), 'the bridge at B_0'}, ...
     'FontSize', 7);
ylim([0 1.15 * top]);
xlabel('log_{10} patient repair rate (d^{-1})'); ylabel('virtual patients');
panel('b', 'rates and the mappable range');

subplot(1, 3, 3); hold on;
wk = linspace(4, 130, 300);
h1 = plot(wk, p_resp(7 * wk, muA, sig, nu, 0.75), 'Color', BLUE, 'LineWidth', 2);
h2 = plot(wk, p_resp(7 * wk, muA, sig, nu, 0.75, 0.20), '--', 'Color', RED, 'LineWidth', 2);
plot([0 135], [0.8 0.8], ':', 'Color', RED);
text(100, 0.85, {'asymptote of the', 'assumed scenario'}, 'Color', RED, 'FontSize', 7, 'HorizontalAlignment', 'center');
for w = [24 104]
    a = p_resp(7 * w, muA, sig, nu, 0.75); b = p_resp(7 * w, muA, sig, nu, 0.75, 0.20);
    plot([w w], [b a], '-', 'Color', GREY, 'LineWidth', 1.5);
    text(w + 4, 0.5 * (a + b) - 0.06 * (w == 24), sprintf('%.1f pts', 100 * (a - b)), 'FontSize', 7);
end
xlim([0 135]); ylim([0 1]); xlabel('week'); ylabel('F-VASI75 fraction');
lg = legend([h1 h2], {'\pi = 0', 'assumed \pi = 0.20'}, 'Location', 'southeast'); set(lg, 'Box', 'off');
panel('c', 'an assumed stratum');

print(fig, path, '-dpng', '-r200'); close(fig);
end

function groups = figure6(path, nfold)
% Model against observation, by evidential class.
if nargin < 2 || isempty(nfold), nfold = 300; end
ds = dataset();
[muA, sig, nu] = unpack(ESTIMATE(), false);
row = @(label, model, obs, lo, hi) struct('label', label, 'model', model, 'pi_lo', NaN, ...
        'pi_hi', NaN, 'obs', obs, 'lo', lo, 'hi', hi, 'bounds', [NaN NaN]);

cal = row('', 0, 0, 0, 0); cal(1) = [];
for r = repair_rows(ds)
    cal(end+1) = row(r.label, predict_row(ESTIMATE(), r, ds.eps), r.obs, r.lo, r.hi); %#ok<AGROW>
end
m = fit_maint(ds);
for i = 1:numel(ds.maint)
    blk = ds.maint{i};
    [S90, S75] = maintenance_S(blk.t, m.lam90_off, m.lam75_off, m.hazard_ratio, blk.on);
    S = [S90 S75]; lev = [90 75];
    for j = 1:2
        cal(end+1) = row(sprintf('%s, one-year maintenance of F-VASI%d', blk.tag, lev(j)), ...
                         S(j), blk.S(j), blk.lo(j), blk.hi(j)); %#ok<AGROW>
    end
end

ph = phase2_data(); studies = {'Phase 2 dose-ranging', 'Phase 2 mechanism-of-action'};
ph2 = cal([]);
for i = 1:size(ph, 1)
    [lo, hi] = exact_interval(ph(i, 4), ph(i, 5));
    ph2(end+1) = row(sprintf('%s, week %d, F-VASI%d', studies{ph(i, 1)}, ph(i, 2) / 7, round(100 * ph(i, 3))), ...
                     p_resp(ph(i, 2), muA, sig, nu, ph(i, 3)), ph(i, 4) / ph(i, 5), lo, hi); %#ok<AGROW>
end

folds = {'A', 'B', 'B-strict'};
ho = cell(1, 2); den = {'observed', 'fixed'};
for d = 1:2
    ho{d} = cal([]);
    for f = 1:3
        ho{d} = [ho{d}, holdout(folds{f}, den{d}, nfold)];
    end
end
groups = struct('title', {'Calibration (used in estimation)', ...
    'Retrospective phase 2 transfer comparison (never used in estimation)', ...
    'Temporal hold-out, trained and scored observed-case', ...
    'Temporal hold-out, trained and scored with fixed denominators'}, ...
    'color', {palette('blue'), palette('green'), palette('red'), palette('purple')}, ...
    'rows', {cal, ph2, ho{1}, ho{2}});

nrow = 0;
for g = groups, nrow = nrow + numel(g.rows) + 2; end
fig = new_figure(1150, 20 * nrow + 120);
axes('Position', [0.33 0.06 0.64 0.90]); hold on;
y = 0; ticks = []; labels = {};
for g = groups
    text(-5, y, g.title, 'Color', g.color, 'FontSize', 9, 'FontWeight', 'bold');
    y = y - 1;
    for r = g.rows
        plot(100 * [r.lo r.hi], [y y], '-', 'Color', [0.77 0.80 0.80], 'LineWidth', 4);
        if ~isnan(r.bounds(1))
            plot(100 * [r.pi_lo r.pi_hi], [y y] - 0.3, '-', 'Color', g.color, 'LineWidth', 1.2);
            plot(100 * r.bounds, [y y] + 0.3, 'k^', 'MarkerFaceColor', 'k', 'MarkerSize', 4);
        end
        plot(100 * [r.obs r.obs], [y - 0.35, y + 0.35], 'k-', 'LineWidth', 1.6);
        if r.lo <= r.model && r.model <= r.hi, face = g.color; else, face = [1 1 1]; end
        plot(100 * r.model, y, 'o', 'Color', g.color, 'MarkerFaceColor', face, 'MarkerSize', 6, 'LineWidth', 1.5);
        ticks(end+1) = y; labels{end+1} = r.label; %#ok<AGROW>
        y = y - 1;
    end
    y = y - 1;
end
[ticks, order] = sort(ticks);
set(gca, 'YTick', ticks, 'YTickLabel', labels(order), 'FontSize', 7, 'Box', 'off', 'TickDir', 'out');
xlim([-6 100]); ylim([y 1.5]);
xlabel('responder or maintenance percentage');
title({'grey bar: 95% observation interval   |   tick: observed   |   dot: model (open if outside the grey bar)', ...
       'hold-out rows: coloured line = 95% prediction interval; triangles = bounds if every unobserved outcome failed or responded'}, ...
      'FontSize', 7, 'FontWeight', 'normal');
print(fig, path, '-dpng', '-r200'); close(fig);
end

function out = make_figures(outdir, o)
% Write Figures 2-6 as PNG files into outdir.
%
% o is a struct with optional fields
%     which   figures to draw (default 2:6)
%     nboot   bootstrap replicates behind the bands and clouds of Figure 4
%             (default 500; 2000 were used for the reported intervals)
%     nfold   bootstrap replicates per hold-out fold in Figure 6
%             (default 100; 300 reported)
%     iters   bisection steps of the transition densities in Figure 2 (14)
%     quick   coarse grids and few replicates, to check the layout
if nargin < 1 || isempty(outdir), outdir = 'figures'; end
if nargin < 2, o = struct(); end
which_ = getopt(o, 'which', 2:6);
nboot = getopt(o, 'nboot', 500); nfold = getopt(o, 'nfold', 100);
iters = getopt(o, 'iters', 14); quick = getopt(o, 'quick', false);
if quick
    nboot = 20; nfold = 10; iters = 6;
end
if ~exist(outdir, 'dir'), mkdir(outdir); end
name = @(i) fullfile(outdir, sprintf('figure%d.png', i));
out = struct();
if any(which_ == 2), out.figure2 = figure2(name(2), iters, quick); end
if any(which_ == 3), figure3(name(3)); end
if any(which_ == 4), out.figure4 = figure4(name(4), nboot, quick); end
if any(which_ == 5), figure5(name(5), quick); end
if any(which_ == 6), out.figure6 = figure6(name(6), nfold); end
end


% ==============================================================================
% REFERENCE RUN
% ==============================================================================
function reference_run()
t0 = tic;
bar = repmat('=', 1, 78);
fprintf('%s\nQSP model of follicular reserve and delayed repigmentation in vitiligo\n%s\n', bar, bar);

% ---- clinical layer
% Estimate in estimation coordinates [mu_A, log sigma, log nu, mu_V, rho],
% so that the objective can be checked without a 48-start search.
% fit_repair(struct('nstart', 48)) estimates it again from the data.
TH = [-0.0243313946331044, 0.36604622063409903, 0.4075478793956757, ...
      -1.5228868800397044, 0.7047073310109451];
fprintf('\n1. CLINICAL LAYER (estimated from aggregate counts)\n');
ds = dataset();
fprintf('   conventions: denominator=%s, extension=%s, eps=%.6f\n', ...
        ds.denominator, ds.extension, ds.eps);
est = natural(TH);
fprintf('   kA = %.6f /d   kV = %.6f /d   sigma = %.4f   nu = %.4f   rho = %.4f\n', ...
        est.kA, est.kV, est.sigma, est.nu, est.rho);
fprintf('   between-patient SD of log rate = %.3f, visit-level SD = %.3f\n', ...
        est.sigma * sqrt(est.rho), est.sigma * sqrt(1 - est.rho));
fprintf('   composite objective J = %.12f   (reference: 1418.970490441910)\n', J_repair(TH));
h = conditioning(TH);
fprintf('   Hessian rank %d/%d, condition number %.6f (identifiability only;\n', ...
        h.rank, h.n, h.cond);
fprintf('   not Fisher information, since J counts overlapping visits more than once)\n');
m = fit_maint();
fprintf('   maintenance: lam90 = %.6f /d, lam75 = %.6f /d, multiplier = %.4f\n', ...
        m.lam90_off, m.lam75_off, m.hazard_ratio);

% ---- responder probabilities
[muA, sig, nu, ~, rho] = unpack(TH, false);
fprintf('\n2. RESPONDER PROBABILITIES (active arm)\n');
fprintf('   %-8s %10s %10s %10s\n', 'week', 'F-VASI50', 'F-VASI75', 'F-VASI90');
for t = [168 364 728]
    fprintf('   %-8d %10.4f %10.4f %10.4f\n', t / 7, p_resp(t, muA, sig, nu, [0.50 0.75 0.90]));
end

% ---- mechanistic layer and the bridge
fprintf('\n3. MECHANISTIC LAYER (declared, not fitted)\n');
fprintf('   states = %d, parameter and switch entries = %d\n', ...
        numel(state_names()), numel(fieldnames(default_params())));
rp = reference_params();
fprintf('   reference phenotype: nonsegmental, facial, B0 = %.0f cells/mm^2\n', rp.B0);
fprintf('\n   repair-law summary of the mechanistic trajectory, by initial density:\n');
fprintf('   %-8s %-12s %-10s %s\n', 'B', 'k_eff (/d)', 'nu_eff', 'identified');
for B = [4.0 8.0 20.736 60.0]
    r = bridge_point(B);
    if r.identified, flag = 'yes'; else, flag = 'no (on a bound)'; end
    fprintf('   %-8.3f %-12.6g %-10.4f %s\n', B, r.k_eff, r.nu_eff, flag);
end
fprintf('\n   Matching the clinical rate k_A = %.6f /d implies B = 20.736 cells/mm^2,\n', est.kA);
fprintf('   where the mechanistic exponent is 0.9364 against a clinical 1.5031.\n');
fprintf('   Matching the rate fixes the density, so this is an inference.\n');

% ---- finite-horizon statements
fprintf('\n4. FINITE-HORIZON BEHAVIOUR (no curve fit; read off b_raw)\n');
for wk = [52 104 260]
    fprintf('   lowest initial density reaching 50%% improvement by week %3d: %.2f cells/mm^2\n', ...
            wk, operational_transition(wk, 0.50));
end

% ---- untreated branches
fprintf('\n5. UNTREATED RESERVE, FRONT FIXED\n');
untreated_branches(true);
fprintf('   The lower branch is a plateau and not an equilibrium. The second\n');
fprintf('   long-run state is the empty reservoir, which is exactly absorbing\n');
fprintf('   because renewal is O(B^4) as B -> 0.\n');

% ---- virtual population
fprintf('\n6. VIRTUAL POPULATION (simulation of the clinical layer)\n');
vp = make_vpop(200000, muA, sig, rho);
worst = 0;
for t = [168 364 728]
    for hh = [0.50 0.75 0.90]
        worst = max(worst, abs(responder_fraction(vp, t, hh, nu) - p_resp(t, muA, sig, nu, hh)));
    end
end
fprintf('   marginal agreement with the analytic model, worst of 9: %.3f points\n', 100 * worst);
r90 = responders(vp, 364, 0.90, nu); r75 = responders(vp, 728, 0.75, nu);
fprintf('   conditional on week-52 F-VASI90 status: %.4f simulated vs %.4f analytic\n', ...
        mean(r75(~r90)), p_selected(728, muA, sig, nu, 0.75, rho));

fprintf('\n%.0f s\n', toc(t0));
end
