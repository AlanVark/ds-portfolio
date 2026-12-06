# Statistical methods reference

Every formula below is implemented in `src/exptoolkit/` with numpy/math only and tested against hard-coded
reference values (and against scipy/statsmodels in CI). Notation: arm T (treatment) and C (control), sizes
n_T, n_C, sample means x̄, sample variances s² (denominator n - 1), significance level α, z_q = Φ⁻¹(q).
Estimates are always **T minus C** (or T / C for ratios). Two-sided tests throughout.

## 1. Distributions (`distributions.py`)

| Function | Definition used |
|---|---|
| Normal CDF | Φ(x) = ½ erfc(-x/√2) (`math.erfc`, full double precision); upper tail ½ erfc(x/√2) to keep tail accuracy |
| Normal quantile | Acklam rational approximation (rel. error 1.15e-9) refined by two Halley steps: x ← x - u/(1 + x u/2), u = (Φ(x) - p)√(2π) e^{x²/2} |
| Regularized incomplete beta | I_x(a,b) = x^a (1-x)^b / (a B(a,b)) · CF(a,b,x), modified Lentz continued fraction (Numerical Recipes §6.4); symmetry I_x(a,b) = 1 - I_{1-x}(b,a) when x > (a+1)/(a+b+2) |
| Regularized incomplete gamma | P(a,x) by series e^{-x} x^a / Γ(a+1) Σ x^n / ((a+1)…(a+n)) for x < a+1; otherwise Q(a,x) by Lentz continued fraction |
| Student t | two-sided p = I_{ν/(ν+t²)}(ν/2, ½) (computed directly, no 1 - cdf cancellation); CDF = 1 - p/2 for t > 0 |
| t quantile | closed forms for ν = 1 (tan) and ν = 2; otherwise Cornish-Fisher start, then Newton steps on the survival function with a bisection safeguard (tolerance 1e-13 relative) |
| Chi-square | F(x; k) = P(k/2, x/2); p-value Q(k/2, x/2) |
| F | F(x; d1, d2) = I_{d1 x / (d1 x + d2)}(d1/2, d2/2) |
| Binomial | P(X ≤ k) = I_{1-p}(n - k, k + 1) |

Reference values tested: z_{0.975} = 1.959963984540054, t_{0.975,10} = 2.228138851964939, t_{0.975,1} =
12.706204736174698, χ²_{0.95,10} = 18.307038053275146, F_{0.95;5,10} = 3.3258345304130112, plus closed forms
(t with ν = 1, 2; χ² with k = 2; F with d1 = 2; F(1, ν) = t²_ν).

## 2. Tests (`stattests.py`)

Each returns `StatResult(test, estimand, estimate, ci_low, ci_high, p_value, statistic, df, n, assumptions,
warnings, details)`.

### Welch t (default for means)
Δ = x̄_T - x̄_C, SE = √(s²_T/n_T + s²_C/n_C),
ν = SE⁴ / [ (s²_T/n_T)²/(n_T-1) + (s²_C/n_C)²/(n_C-1) ] (Welch-Satterthwaite), t = Δ/SE,
CI = Δ ± t_{1-α/2,ν} SE. Relative lift r = x̄_T/x̄_C - 1 with delta-method SE
√(Var(x̄_T)/x̄_C² + x̄_T² Var(x̄_C)/x̄_C⁴).
Check: Cochran's rule n ≥ 25 g₁² (g₁ = sample skewness) for the normal sampling distribution.

### Student t (pooled)
s²_p = ((n_T-1)s²_T + (n_C-1)s²_C)/(n_T+n_C-2), SE = s_p √(1/n_T + 1/n_C), ν = n_T + n_C - 2.
Check: variance ratio ≤ 2 or size ratio ≤ 1.25, otherwise warn "use Welch" (validation shows the pooled test
over-rejects when the smaller arm is noisier).

### Paired t
d_i = x_{T,i} - x_{C,i} over complete, aligned pairs; d̄ ± t_{1-α/2,n-1} s_d/√n. Refuses (DesignError) if the
arrays have different lengths, pair ids are duplicated or no ids match.

### Two-proportion z
p̂_T, p̂_C, p̄ = (x_T + x_C)/(n_T + n_C).
Pooled test SE₀ = √(p̄(1-p̄)(1/n_T + 1/n_C)); unpooled SE₁ = √(p̂_T(1-p̂_T)/n_T + p̂_C(1-p̂_C)/n_C).
z = Δ/SE₀ (or SE₁), CI = Δ ± z_{1-α/2} SE₁ (Wald). Identity checked in tests: z² equals the Pearson χ² of the
2x2 table. Check: every expected cell n·p̄, n·(1-p̄) ≥ 5, otherwise warn and recommend Fisher.

### Fisher exact (2x2)
Hypergeometric P(a = k) = C(c₁,k) C(N-c₁, r₁-k) / C(N, r₁) with fixed margins; two-sided p = Σ P(k) over
tables with P(k) ≤ P(observed)(1 + 1e-7). CI for the risk difference: Agresti-Caffo (add one success and one
failure to each arm, then Wald).

### Chi-square test of independence (r x c)
E_ij = R_i C_j / N, X² = Σ (O - E)²/E (optional Yates for 2x2: Σ(|O-E| - ½)²/E), ν = (r-1)(c-1).
Effect size Cramér's V = √(X² / (N (min(r,c) - 1))). Check (Cochran): all E ≥ 1 and ≤ 20% of E < 5.

### McNemar (paired binary)
Table [[a, b], [c, d]], b = A yes / B no, c = A no / B yes. Exact: p = min(1, 2 P(X ≤ min(b,c))), X ~ Bin(b+c, ½).
Continuity-corrected: χ² = (|b - c| - 1)²/(b + c), 1 df. `auto` uses exact when b + c < 25.
Estimate (b - c)/n, SE = √(b + c - (b-c)²/n)/n.

### Mann-Whitney U (tie-corrected)
Average ranks over the pooled sample; U_T = R_T - n_T(n_T+1)/2; μ = n_T n_C/2;
σ² = n_T n_C/12 · [(N+1) - Σ(t³ - t)/(N(N-1))] over tie groups of size t;
z = (U_T - μ ∓ ½)/σ (continuity). Effect: rank-biserial r = 2U_T/(n_T n_C) - 1 = P(T > C) - P(T < C);
CI via Hanley-McNeil variance of A = U_T/(n_T n_C):
Var(A) = [A(1-A) + (n_T-1)(Q₁ - A²) + (n_C-1)(Q₂ - A²)]/(n_T n_C), Q₁ = A/(2-A), Q₂ = 2A²/(1+A).
Checks: n ≥ 10 per arm; ties ≤ 50% (with zero-inflated outcomes U mostly tests P(Y > 0)).

### Permutation (randomization) test
Sharp null: no unit's outcome depends on assignment. Statistic Δ = mean difference; B random re-assignments
holding n_T fixed; p = (1 + #{|Δ*| ≥ |Δ|})/(B + 1) (never zero), Monte Carlo SE √(p(1-p)/B). CI reported from
a percentile bootstrap (labelled as such).

### Bootstrap difference
Resample within each arm B times; percentile CI [q_{α/2}, q_{1-α/2}] of stat(T*) - stat(C*); shift-method
p = (1 + #{|Δ* - Δ| ≥ |Δ|})/(B + 1). Statistics: mean, median, trimmed mean.

### Yuen trimmed-mean test
g = ⌊γn⌋ trimmed each tail, h = n - 2g, trimmed mean x̄_t, winsorized variance s²_w,
d = (n - 1) s²_w / (h(h - 1)); T = (x̄_tT - x̄_tC)/√(d_T + d_C),
ν = (d_T + d_C)² / (d_T²/(h_T - 1) + d_C²/(h_C - 1)). Refuses to report a p-value (warning) when one value
covers more than 1 - 2γ of each arm (e.g. 99% zero spend): the trimmed sample is constant.

### OLS with HC1 / CR1
β̂ = (X'X)⁻¹X'y, e = y - Xβ̂.
Classical: σ̂²(X'X)⁻¹, σ̂² = e'e/(n - k).
HC1: n/(n-k) · (X'X)⁻¹ [Σ e_i² x_i x_i'] (X'X)⁻¹, t reference with n - k df.
CR1: G/(G-1) · (n-1)/(n-k) · (X'X)⁻¹ [Σ_g (X_g'e_g)(X_g'e_g)'] (X'X)⁻¹, t reference with G - 1 df.
Treatment effect regression: y = a + τD + b'(X - X̄) + ε with pre-treatment covariates only (centring keeps τ
the average effect). Identities tested: classical SE = Student pooled SE; CR1 with singleton clusters = HC1.
Warns when G < 30.

### Cluster means Welch
Aggregate to one mean per cluster, then Welch across clusters (valid when whole clusters are randomized;
estimand weights clusters equally). Refuses if treatment varies within a cluster.

### Poisson / count rate comparison
Rates λ̂ = ΣX/ΣE per arm (E = exposure). RR = λ̂_T/λ̂_C, log-scale Wald SE √(1/X_T + 1/X_C).
Pearson dispersion φ̂ = [Σ_T (x - λ̂_T e)²/(λ̂_T e) + Σ_C (…)]/(n_T + n_C - 2).
If φ̂ ≤ 1.5: exact conditional test X_T | X_T + X_C ~ Bin(X_T + X_C, E_T/(E_T + E_C)),
p = min(1, 2 min(P(X ≤ x_T), P(X ≥ x_T))).
If φ̂ > 1.5: quasi-Poisson Wald, SE × √φ̂. 0.5 is added to both counts for the CI when an arm has zero events.

### Delta method for ratio metrics
Per randomization unit i: numerator N_i, denominator D_i (e.g. clicks and views per user).
R = N̄/D̄, Var(R) ≈ (1/n) [s²_N/D̄² - 2 N̄ s_ND/D̄³ + N̄² s²_D/D̄⁴]; Δ = R_T - R_C with SE √(Var_T + Var_C),
z-test; relative lift via Var(log R) = Var(R)/R². The naive per-event binomial SE √(R(1-R)/ΣD), which treats
views as independent, is reported for contrast (validation shows it over-rejects).
Checks: n ≥ 30 units per arm; CV of D̄ < 0.2.

## 3. Design (`design.py`, `sequential.py`, `planning.py`)

| Quantity | Formula |
|---|---|
| Power, means | 1 - β = Φ(δ/SE - z_{1-α/2}) + Φ(-δ/SE - z_{1-α/2}), SE = σ√(1/n_C + 1/n_T) |
| n per arm, means | n_C = (z_{1-α/2} + z_{1-β})² σ² (1 + 1/k) / δ², k = n_T/n_C |
| MDE, means | δ = (z_{1-α/2} + z_{1-β}) σ √(1/n_C + 1/n_T) |
| n per arm, proportions | n = [z_{1-α/2}√(2p̄q̄) + z_{1-β}√(p₁q₁ + p₂q₂)]² / δ² |
| Power, proportions | Φ((δ - z_{1-α/2} SE₀)/SE₁) + Φ((-δ - z_{1-α/2} SE₀)/SE₁) |
| MDE, proportions | bisection on the power function |
| n per arm, rates | (z_{1-α/2} + z_{1-β})² (1/λ_C + 1/λ_T) / (log RR)² |
| Simulated power | rejection rate over R replicates, MC SE √(p̂(1-p̂)/R) |
| Design effect | DEFF = 1 + ((1 + CV²) m̄ - 1) ICC (Eldridge et al. 2006, CV of cluster size) |
| ICC (one-way ANOVA) | (MSB - MSW)/(MSB + (n₀ - 1) MSW), n₀ = (N - Σn_g²/N)/(G - 1) |
| CUPED | θ = Cov(Y, X)/Var(X) on the pooled sample (arm-blind) or a pre-experiment window; Y_adj = Y - θ(X - X̄); Var(Y_adj) = Var(Y)(1 - ρ²) |
| SRM | χ² = Σ (O_j - N π_j)²/(N π_j), df = arms - 1; flag at p < 0.001 |
| Bonferroni | p̃ = min(1, m p) |
| Holm | sort p₍₁₎ ≤ … ≤ p₍m₎; p̃₍ᵢ₎ = max_{j≤i} min(1, (m - j + 1) p₍ⱼ₎) |
| Benjamini-Hochberg | p̃₍ᵢ₎ = min_{j≥i} min(1, m p₍ⱼ₎ / j) |
| Planning α | sized at α/m for the m confirmatory comparisons (Bonferroni bound; Holm is never less powerful) |

### Group-sequential boundaries (alpha spending)
O'Brien-Fleming-type spending (Lan & DeMets 1983), two-sided: α(t) = 4 - 4Φ(z_{1-α/4}/√t), i.e. the one-sided
function 2 - 2Φ(z_{1-a/2}/√t) with a = α/2 per side, doubled (the gsDesign / ldbounds convention; the
tempting α(t) = 2 - 2Φ(z_{1-α/2}/√t) spends more early and gives 4.38, 3.10, 2.55, 2.25, 2.06 instead); Pocock-type:
α(t) = α log(1 + (e - 1)t). The score process S(t) = Z(t)√t is Brownian motion under H₀. Look 1:
b₁ = Φ⁻¹(1 - α(t₁)/2). Look k: the sub-density f_{k-1}(u) of S on the continuation region |u| < b_{k-1}√t_{k-1}
is propagated by f_k(s) = ∫ f_{k-1}(u) φ((s - u)/√Δ)/√Δ du (Simpson quadrature, 801 nodes), and b_k is solved by
bisection so that ∫ f_{k-1}(u) [Φ̄((b_k√t_k - u)/√Δ) + Φ((-b_k√t_k - u)/√Δ)] du = α(t_k) - α(t_{k-1}).
Tested against the published 5-look OBF values (4.877, 3.357, 2.680, 2.290, 2.031).
Max-sample inflation for planning: drift θ giving the target power with the boundaries (simulated with common
random numbers), inflation = (θ_seq/(z_{1-α/2} + z_{1-β}))².

## 4. Validation logic (`validation.py`)

Under H₀ a valid level-α test rejects with probability ≤ α. With R replicates the Monte Carlo SE of the
estimated rate is √(α(1-α)/R); a test "holds alpha" when its rate ≤ α + 3·SE and is "calibrated" when within
±3·SE. Power simulations are compared with the analytic formulas above; CUPED is compared with ρ²; peeking is
measured on the same simulated paths for three stopping rules. All seeds are stored with the results.
