# Applied data science portfolio

[![ci](https://github.com/AlanVark/ds-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/AlanVark/ds-portfolio/actions/workflows/ci.yml)
[![site](https://img.shields.io/badge/site-alanvark.github.io-0066FF)](https://alanvark.github.io/ds-portfolio/)

**Alan Varkey** · [Portfolio site](https://alanvark.github.io/ds-portfolio/) · [LinkedIn](https://www.linkedin.com/in/alanvarkey1) · [GitHub](https://github.com/AlanVark) · alan.varkey01@gmail.com

Eight production-style projects, each answering one operational decision on public or synthetic data.
Every project is a self-contained Python package with a counted data-cleaning step, baselines, leakage
tests, uncertainty estimates, a typed config and data contract, versioned run artifacts, a CLI, a read-only
API, a Dockerfile, a runbook, and written reports (technical design, model card where relevant, business memo).

| # | Project | Headline metric (committed sample run) | Data | Tests |
|---|---|---|---|---:|
| 01 | [Causal impact of a policy rollout](projects/causal-impact-platform) | Primary ATT (DiD): **-0.185 $/unit [-0.202, -0.169]** | Synthetic station-week panel with known true effect; real: Hillstrom MineThatData e-mail experiment 2008 | 77 |
| 02 | [Demand forecasting and staffing](projects/demand-forecasting-service) | Store MASE, champion vs seasonal naive: **0.743 vs 0.940 (-21.0%)** | Synthetic M5-schema snapshot with planted issues, 192 series x 1,100 days; M5 loader (tested on a fixture; real M5 not used for results) | 83 |
| 03 | [Fleet mix optimization](projects/fleet-optimization) | Cost of planning to P50: **+$1,303/day (SE 15)** | Synthetic last-mile network: 4 vehicle types x 6 zones; real: Solomon VRPTW benchmark C101/R101/RC101 25-customer and C101/R101 100-customer | 72 |
| 04 | [Predictive maintenance](projects/predictive-maintenance) | Precision@40 (2% budget): **0.625 [0.450, 0.800]** | real: UCI AI4I 2020 Predictive Maintenance; real: NASA C-MAPSS FD001 turbofan engines | 68 |
| 05 | [Experimentation toolkit](projects/experimentation-toolkit) | Mens e-mail visit lift: **+7.66 pp [7.00, 8.32]** | real: Hillstrom MineThatData 2008 e-mail experiment; Synthetic experiments with known truth | 87 |
| 06 | [Churn risk vs offer response](projects/churn-decision-engine) | Test ROC-AUC, champion vs recency rule: **0.784 vs 0.728** | real: UCI Online Retail II, 1,067,371 transactions 2009-2011; real: Hillstrom MineThatData randomized email experiment, 64,000 customers | 83 |
| 07 | [KPI driver diagnostics](projects/kpi-diagnostics) | Route mix contribution: **+0.139 $/pkg** | Synthetic operational cost facts with planted drivers and a truth table; Synthetic site master with 5 IANA time zones and a DST change | 88 |
| 08 | [Grounded analytics assistant](projects/grounded-analytics-assistant) | Answer accuracy (test): **93.9% [88.9, 98.0]** | Synthetic governed document corpus; Synthetic daily operational tables for 8 generic logistics sites, Jan-Jun 2026, with planted incidents and dirty rows | 137 |

**695 tests pass** in the development sandbox. Cross-checks against scikit-learn, SciPy,
statsmodels, LightGBM and Prophet, the FastAPI tests, lint, security scans and Docker builds run in GitHub
Actions (`.github/workflows/ci.yml`); check the Actions tab for their current status.

## Why the core methods are hand-written
Logistic regression, gradient-boosted trees, random forests, ETS, the simplex/branch-and-bound solver,
Kaplan-Meier/Weibull/Cox, BM25/TF-IDF retrieval and the t/chi-square/F distributions are implemented in
NumPy. That shows the mechanics, and CI then checks each one against the standard library implementation.

## Running a project
```bash
cd projects/<project>
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
make demo                                             # synthetic data, no downloads
python scripts/download_data.py                       # real public data where the project uses it
```

## Site
`site/` is published by GitHub Pages on every push to `main`. Each project page links to the committed
sample-run report; the Pages build checks byte-for-byte that the published report is the committed run.

See [PUBLISHING.md](PUBLISHING.md) before making the repository public.

All data is public or synthetic. Nothing here represents any employer's data, systems or outcomes.

## About me
I plan labor and capacity for a large fulfillment network and build the Python tools that automate that
planning. Before that I was a Research Data Analyst at the Purkayastha Lab for Health Innovation and a Business
Analyst at Tata Consultancy Services for three years. MS in Applied Data Science, Indiana University. I'm
looking for applied scientist and data scientist roles in operations, forecasting, experimentation and causal
inference. The best way to reach me is [LinkedIn](https://www.linkedin.com/in/alanvarkey1) or alan.varkey01@gmail.com.
