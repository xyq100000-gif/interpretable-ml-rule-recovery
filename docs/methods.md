# Can a model recover the rule that generated its predictions?

In the near-copy experiment, **all 400 outer fits reached a held-out R² of at least 0.95**. In 163 of those fits, the equation used a different set of variables from the generating equation. These paired counts come from the same fits in [joint.csv](../results/joint.csv). The discrepancy matters when a predictor stops tracking its proxy.

The study separates three questions. Can a model predict a group, called a *clan* here? Can it recover the ordered rank rule inside that group when the group itself must be predicted? Can it identify a numerical score equation when other measurements carry almost the same information?

## Reproduce the study

Use Python 3.14.3 with the packages in [requirements.txt](../requirements.txt). From the repository root, install them with `python -m pip install -r requirements.txt`. The complete experiment needs no external data.

```sh
python reproduce.py
```

The command checks existing aggregate files, regenerates both studies in memory, compares output bytes and runs the unit tests. The numeric libraries use a single thread during fitting. CSV values have eight decimal places. Different numeric libraries or processor architectures can change rounding or ties. Investigate differences before deliberately replacing the tables with `python reproduce.py --write`.

Run `python reproduce.py --checksums` for a quick file check using the standard library. [SHA256SUMS](../results/SHA256SUMS) covers the CSV and JSON files in that directory. A match checks file integrity only. Run `python -m unittest discover -s tests -v` for the tests alone.

## Data with known answers

The main experiment generates 100 independent datasets of 256 cases per setting. The seed is 71173 and the replicate IDs are 0 through 99. Within a replicate, settings share latent draws and noise so comparisons are paired. The generator permutes column order before fitting. Only the evaluator receives the mapping back to the generating columns.

Let the original predictors be independent standard normals z₁ through zₚ. Each noise term below is an independent standard normal multiplied by its indicated scale.

- **Clan** takes values 0 through 3. The signs of noisy z₁ and z₂ give two binary digits, with z₁ carrying weight two.
- **Rank** takes values 0 through 2. Clans 0 through 3 use noisy z₃ through z₆ respectively. Count how many of the two cutpoints the measurement reaches. Reverse the order for clans 1 and 2. In clan order, the pairs are (−0.60, 0.30), (−0.30, 0.55), (−0.45, 0.45) and (−0.25, 0.65).
- **Score** follows 4 + 7z₇ − 3z₈ + noise. It is predicted directly from the features. Only rank depends on the predicted clan.

| Setting | Predictors | Noise scales for clan, rank and score | Change |
| --- | --- | --- | --- |
| reference | 16 | 0.10, 0, 1 | Eight signal variables and eight distractors |
| wide | 512 | 0.10, 0, 1 | More distractors |
| noise | 16 | 0.65, 0.40, 6 | Noisier outcomes |
| wide_noise | 512 | 0.65, 0.40, 6 | Both changes |
| proxy | 16 | 0.10, 0, 1 | Eight substitute measurements with correlation 0.999 |
| copies | 16 | 0.10, 0, 1 | Eight exact copies |
| null and null_wide | 16 and 512 | Independent uniform clans | Only the four-class leakage check |

A proxy replaces an independent distractor u with ρz + √(1 − ρ²)u. The paired disruption test replaces it with u again on held-out rows. The original features, outcomes and fitted models stay fixed. This intervention measures sensitivity to one defined change in dependence. It does not estimate how often such a change occurs.

## Fit and evaluate without sharing held-out information

Four shuffled outer folds are stratified by clan. Each fit sees 192 training cases. The remaining 64 supply predictions once. Within each training partition, three fresh stratified folds choose the neighbour count, formula size cap and ridge penalty. Each inner fit rebuilds its own screening, standardisation and candidate models. Each selected procedure is then fitted again on the 192 cases. The separate leakage audit runs after these estimates have been computed.

**Clan.** Order predictors by between-clan variation divided by within-clan variation. The plain method uses the first two. The main method skips second predictors having absolute training correlation at least 0.95 with the first, falling back to the plain choice if needed. Standardise each chosen column using training means and population standard deviations. Choose k from 1, 3, 5, 7 and 9 by inner accuracy, preferring smaller values on ties. Neighbour vote ties use total squared distance and then class index. Compare the majority class and nearest centroid on the selected pair.

**Rank.** Within each known training clan, search every predictor, both directions and every pair of cuts between distinct values. All three intervals must contain observations. A running maximum finds the most accurate cuts after sorting. For cuts i < j and cumulative counts L, M and R of the three ordered classes, the number correct is L(i) − M(i) + M(j) − R(j) + R(n). Compare a depth-two decision tree with at least three cases per leaf. Both predictors route through the same predicted clan.

**Score.** Keep up to eight distinct, nonconstant columns with the largest absolute marginal correlations. Enumerate subsets up to a cap between zero and three. Round least-squares slopes to integers, remove zero terms, then recompute and round the intercept. For each cap keep the candidate with the lowest training squared error. Select the cap by inner mean absolute error (MAE). This restricted search can miss weak marginal signals and better integer solutions. The dense ridge comparator uses all standardised columns and selects its penalty from 0.1, 10, 100 and 1,000 by the same inner MAE criterion.

## What counts as recovery

[summary.csv](../results/summary.csv) separates predictive scores from structural matches. Accuracy and MAE use 256 out-of-fold predictions per replicate. R² uses the same predictions and the replicate-wide observed mean. Structural rates first average the four fitted models per replicate. Rank rates give equal weight to each of the four clan rules per fit.

- A clan pair hit requires both original column identities, irrespective of order.
- A rank rule hit requires the original feature and the correct direction. A cut hit additionally requires both estimated cutpoints within 0.15 original predictor units of their true values.
- Formula support counts the nonzero predictor identities. An exact formula additionally requires every signed integer coefficient and the intercept.
- Family metrics map each proxy to its original and sum coefficients on the same underlying variable. Only exact copies are mathematically interchangeable. The family metric at correlation 0.999 is a diagnostic grouping.

[examples.json](../results/examples.json) shows fitted and generating rules for the first outer fold of replicate zero. The displayed feature names use the permuted order. [design.json](../results/design.json) records the main simulation settings.

For uncertainty, compute a statistic or paired difference within each independently generated dataset, then average across datasets. The Monte Carlo standard error is the sample standard deviation divided by the square root of the number of replicates. The approximate 95% intervals use a Student t multiplier. They describe simulation precision under this generator. Overlapping folds are dependent. A zero estimated standard error can occur when a rate is constant across the simulations. [uncertainty.csv](../results/uncertainty.csv) and [contrasts.csv](../results/contrasts.csv) give the estimates and signed differences, calculated as first metric minus reference metric.

## Diagnostic results

**Leakage.** In the 512-predictor random-label control, nested plain kNN scored 25.16% against chance accuracy of 25%. Globally screening and scaling the predictors, then choosing and reporting k on the scored folds, yielded 31.51%. The paired difference was 6.35 percentage points with a 95% simulation interval of 5.62 to 7.07. At fixed k = 9, global screening alone raised accuracy from 25.62% to 30.12%. Global scaling alone gave 25.75%. [leakage.csv](../results/leakage.csv) keeps these deliberately invalid procedures separate. The nested row uses plain kNN so the redundancy filter cannot confound the comparisons.

**Routing.** To isolate the effect of routing errors, score the same rank rules once with the true clan and once with the predicted clan. In the reference setting, rank accuracy fell from 97.96% with the known clan to 91.39% with the predicted one. Of 2,561 routing errors, 1,699 spoiled a correct rank and 15 rescued an incorrect rank. The other 847 left correctness unchanged. Accordingly the accuracy gap is (1,699 − 15) / 25,600. [cascade.csv](../results/cascade.csv) gives the same accounting for each setting. In the noisy setting the feature and direction were correct throughout, yet only 27.25% of clan rules also met the cutpoint tolerance.

**Substitutes.** In the proxy setting, the redundancy filter improved clan accuracy from 50.71% to 89.97%. A simple centroid comparator reached 92.01%. Under the paired proxy disruption in [transport.csv](../results/transport.csv), formula MAE increased from 0.802 to 1.808. With exact copies, all equations matched the generating feature families, but only 27% matched the original names. No observation in that setting distinguishes an original column from an identical copy.

**Model assumptions.** [sensitivity.csv](../results/sensitivity.csv) changes the score law while preserving the reference predictors, noise draws, population signal variance and folds. Fractional signals use the direction (7.4, −2.6). Dense signals use (1.2, −2.2, 2.7, −1.4, 1.8, −2.4, 5.6, −2.6). Both vectors have been rescaled to length √58 and use intercept 4.4. The integer model beat ridge under the integer law by 0.038 MAE units. With fractional coefficients, refitting continuous slopes on the chosen support reduced MAE from 0.968 to 0.805. With eight active terms the integer model lost to ridge by 3.468 versus 0.837 MAE.

## Follow-up on independent simulations

The first results motivated two new decisions. Test whether the better clan baseline improves downstream ranks, and whether a list of plausible formulas is more useful than a single explanation. The earlier tables were frozen. [confirmation.csv](../results/confirmation.csv) uses 200 new replicate IDs, 10000 through 10199. In each replicate the first 192 rows train the models and the last 64 form one untouched test set. The same training-only inner procedure chooses tuning parameters.

Switching the route to the nearest centroid, keeping the rank rules fixed, raised reference rank accuracy from 91.46% to 92.63%. The paired increase was 1.16 percentage points with an interval of 0.77 to 1.56. Under exact-copy disruption, the difference was close to zero.

Each term also received a list of substitutes with positive training correlation at least 0.95. All simulated measurements have common units. Choose one variable per group without changing the coefficient or intercept. If groups overlap, retain only the original equation. The table reports the average list size and whether the original formula appeared anywhere in the list. This is a descriptive candidate list without a statistical coverage guarantee.

With exact copies, one equation matched the named original 28% of the time. The set of four included it every time. With near copies, that rate rose from 56% to 74.5% across an average of 3.235 candidates. Overlap forced the single-equation fallback in 51 of 200 fits.

Averaging all candidate predictions proved risky. When near copies stopped tracking their originals, MAE increased from 1.824 for the single equation to 3.904 for the average. Under exact-copy disruption, averaging reduced MAE from 4.940 to 4.321. These two perturbations support different decisions.

## How quickly does proxy drift increase risk?

This follow-up uses the same fitted equations as the two main substitute experiments. It adds no training panels or new tuning. [The support table](../results/support.csv) counts the coefficients assigned to substitutes. In 93 of the 163 near-copy mismatches both generating variables remained and one more variable entered. The other 70 omitted one original variable. Among exact copies, 196 fits omitted one original and 96 omitted both. The tables count fits, with 100 independent simulation replicates per setting.

After mapping every proxy back to its source, all 800 fits here recover the correct coefficients per family and the intercept. The code checks this identity before applying the formula. Let $b_j$ be the fitted coefficient on proxy $j$, with zero for an unused proxy. Set $E=\sum_j b_j^2$. In a fresh sample let the proxy be $\rho z_j+\sqrt{1-\rho^2}u_j$ with independent standard normal inputs and independent unit Gaussian outcome noise. The error is a sum of the noise and $b_j$ times each proxy difference. Each difference has mean zero and variance $2(1-\rho)$. It follows that the conditional expected absolute error for a fixed equation is

$$
\sqrt{\frac{2}{\pi}\left(1+2(1-\rho)E\right)}.
$$

[The analytic table](../results/risk.csv) averages the expression over equations, with four folds averaged inside each of 100 replicates for the Monte Carlo standard error. The [implementation](../rule_lab/risk.py) obtains the coefficients by repeating the original inner selection and training procedure, with no access to the outer test cases. Its 16 evaluation correlations form an exploratory sensitivity grid. The viewer also computes the expression continuously. At zero correlation the expected MAEs are 1.812 and 5.151 for models trained with near and exact copies respectively. Their finite-sample test MAEs were 1.808 and 5.174. This calculation does not extend unchanged to unknown feature families, biased intercepts, non-Gaussian variables or misspecified coefficients.

## Historical comparison

The earlier exercise had 250 labelled records. Its original five repeated five-fold splits gave 94.16% clan accuracy at the selected k of 9. At fixed k = 9, all four combinations of global and fold-local screening and scaling gave the same 94.16% on that sample. Repeating k selection inside each training partition yielded 93.36%. The difference cannot be attributed to screening alone.

The revised procedure on those same outer splits gave 96.96% rank accuracy with a known clan and 93.84% after routing. Its score equation reached mean out-of-fold R² of 0.99955 and MAE of 28.57 in the historical units. The generating mechanism for these records is unavailable, so exact structural recovery cannot be verified. The repeated splits reuse the same synthetic cases and do not create independent samples.

This optional comparison needs a separately held, authorised CSV. Run `python audit_local.py LOCAL_CSV` to print aggregate results. The historical records and accompanying materials are excluded from the reproducible simulation. The inherited [LICENSE](../LICENSE) contains only a placeholder and leaves the scope of reuse unspecified.
