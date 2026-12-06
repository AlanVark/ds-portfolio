# Publishing this portfolio

## 1. Before anything goes public
* Check your employer's policy on publishing personal projects and open-source code, and get any approval it
  requires, especially because these projects are modelled on logistics operations.
* Use only public or synthetic data. No internal metric names, site codes, screenshots, documents or numbers.
* Do not describe any synthetic result as an employer outcome.

## 2. GitHub (public link anyone can open)
```bash
cd alan-ds-portfolio
git init -b main
git add .
git commit -m "Portfolio scaffold and causal impact platform"
git remote add origin https://github.com/AlanVark/ds-portfolio.git
git push -u origin main
```
Then in the repository: **Settings -> Pages -> Build and deployment -> Source: GitHub Actions**.
After the `pages` workflow finishes, the site is at `https://alanvark.github.io/ds-portfolio/`.
The `ci` workflow runs tests, lint, security checks and a Docker build on every push and pull request; its
green badge is evidence a reviewer can check without cloning anything.

## 3. Internal copy (for reviewers inside your company)
Any of these work side by side with the public repo:
* An internal code repository mirror of the same Git history.
* An internal wiki page that links to the public site, the repo and each project report.
* A shared workspace folder containing `site/` and the generated `report.html` files, which open offline.

## 4. Updating a project
1. Change code, run `pytest` and the project's `make demo` locally.
2. Regenerate the committed sample run with the command in the project's `PORTFOLIO_SUMMARY.json`
   (`cli_demo`), update `artifacts/sample_run/LATEST`, and copy its `report.html` to
   `site/projects/<project>/report.html`. The Pages build fails if these two files differ.
3. Update README numbers from the new `results.json`; never edit a number by hand.

## 5. Before you share the link
* Open the Actions tab and confirm `ci` is green for all eight projects. The cross-checks against
  scikit-learn, SciPy and statsmodels run there for the first time.
* Read each business memo once yourself; you should be able to defend every assumption in an interview.
