# Rule recovery under correlated predictors

**Can a model predict accurately while selecting the wrong variables?** In 400 fits with near copies of the real predictors, every test-fold R² reached 0.95. In **163 fits (40.75%)**, the set of variables in the fitted equation differed from the generating equation.

The experiment has known ground truth. It separates identifying the right terms, predicting new cases and remaining reliable after a change in the input distribution.

[Four-page study](reports/Case_Study.pdf) · [Download the bilingual explorer](https://github.com/xyq100000-gif/interpretable-ml-rule-recovery/raw/refs/heads/main/index.html) · [Methods](docs/methods.md)

Open the downloaded **index.html** in a browser. Switch from near copies to exact copies. In **Proxy drift**, move the test-time correlation or change one term in the worked example. Switch to **中文** for Chinese. All calculations in the viewer run offline.

![Four hundred fits grouped by which variables the equation recovered](reports/dashboard.png)


## What changes when a substitute stops working?

The score is 4 + 7z₇ − 3z₈ plus independent noise. Each signal has a substitute during training. In a paired test, replace only the substitutes with independent noise. Keep the original predictors, outcomes and trained equations fixed.

| Training setting | Original equation recovered | Original MAE | Disrupted MAE | Analytic MAE at zero correlation |
| --- | ---: | ---: | ---: | ---: |
| Correlation 0.999 | 59.25% | 0.802 | 1.808 | 1.812 |
| Exact copies | 27.00% | 0.799 | 5.174 | 5.151 |

Of the 163 near-copy mismatches, 93 retained both original terms and added another. Seventy omitted one original. Grouping terms by their known source recovers the correct family coefficients in every fit in both settings. Only exact copies are interchangeable by design. See the [joint counts](results/joint.csv), [variable audit](results/support.csv), [paired perturbations](results/transport.csv) and [analytic sensitivity curve](results/risk.csv).

## Test the evaluation itself

Each setting uses 100 independent synthetic datasets of 256 cases. Four outer folds score predictions. Three inner folds rebuild feature screening, scaling and model selection. The 400 fits per setting have overlapping training rows. Uncertainty calculations use **datasets** as the independent units.

* **Random-label check.** Four balanced-in-expectation classes and 512 independent features give 25.16% accuracy with nested validation. Screening and scaling globally, then choosing and scoring k on the same cases, gives a misleading 31.51%. The paired gap is 6.35 percentage points with an approximate 95% simulation interval of 5.62 to 7.07. The [seven protocols](results/leakage.csv) isolate those steps.
* **Upstream errors.** A predicted group routes cases to a rank rule. In the reference setting, 1,699 routing errors spoiled an otherwise correct rank and 15 rescued one. The resulting gap between known and predicted groups is 6.58 percentage points. [Inspect the accounting](results/cascade.csv).
* **Wrong assumptions.** The sparse integer search is competitive when the generating law is sparse and integer. Under an eight-term law it loses to ridge regression, with MAE of 3.468 against 0.837. [Check the alternative laws](results/sensitivity.csv).

## A second round on new simulated data

After the first comparison, 200 fresh replicate IDs per setting each supplied 192 training cases and 64 untouched test cases. Routing by the nearest centroid instead of nearest neighbours raised reference rank accuracy from 91.46% to 92.63%, a paired gain of 1.16 points before rounding.

Listing plausible equations increased inclusion of the true near-copy formula from 56% to 74.5%. Averaging the list after a disruption made prediction **worse**, with MAE rising from 1.824 to 3.904. The [confirmation table](results/confirmation.csv) also records the contrasting exact-copy result. These are separate simulations under the same generator.

## Reproduce the evidence

Use Python 3.14 in a fresh environment. The checked Windows run used CPython 3.14.3. After installation, the commands below work offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py --checksums
.\.venv\Scripts\python.exe reproduce.py
.\.venv\Scripts\python.exe presentation/build.py
```

On macOS or Linux use `python3.14` and `.venv/bin/python`. The first command checks integrity only. The second regenerates 13 aggregate files in memory, compares their hashes and runs 31 tests. No data downloads are needed. Different numerical libraries can change near ties and rounding.

The final command rebuilds the bilingual viewer in memory and compares it to the published HTML. Add `--out preview.html` to write a new file. For optional interface tests, make Playwright 1.62.1 available to Node.js and run `node presentation/check.cjs runs/browser` with Edge or set `BROWSER_PATH` to a Chromium executable. The [print source](presentation/brief.html) is a fixed narrative snapshot. Use A4, no margins and background graphics.

## Project history

The earlier exercise motivated the three prediction tasks. Its labelled data and assessment materials are outside the new simulation. The [historical comparison](docs/methods.md#historical-comparison) uses aggregate results and is optional. The inherited [licence file](LICENSE) contains placeholder text only. All new experiments use generated inputs. This follow-up was developed with AI assistance.

[Original study](https://github.com/xyq100000-gif/interpretable-ml-rule-recovery/tree/archive-v1-rule-pipeline) · [Original commit](https://github.com/xyq100000-gif/interpretable-ml-rule-recovery/commit/db3b80c03ed079ecca94e3fa31053ba615663225)

