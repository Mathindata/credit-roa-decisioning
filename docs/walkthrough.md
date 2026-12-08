# Walkthrough: the math and the choices

This file explains each step of the project and why it is done that way.
Read it with the code open: each section names the file it belongs to.

## 1. The question a lender actually asks (`decision.py`)

A model that says "this person will default" is not enough. The lender's question is:

> If I lend A dollars at rate i to this person, what do I expect to earn per dollar?

Write p for the probability of default. There are two outcomes:

* repaid, probability 1 - p, return r_good (interest earned, as a fraction of A)
* defaulted, probability p, return r_bad (a loss, so r_bad < 0)

Expected return per dollar:

    E[r] = (1 - p) * r_good + p * r_bad

Approve if E[r] >= h, where h is a hurdle we choose.

Two things follow from this formula.

**It is linear in p.** The slope is dE[r]/dp = r_bad - r_good. For example, with r_good = 0.15 and
r_bad = -0.45 (check your own values in reports/report.md), the slope is -0.6. So if p is off by 0.05, E[r] is off by about
0.03, which is 3 cents per dollar. On loans that earn 5 cents per dollar on average,
that is a big error. The decision uses the VALUE of p, not just its rank among applicants.

**ROA and total profit pull in different directions.** ROA = profit / money lent.
Raise h and you keep only the safest loans: ROA goes up. But you also decline many
loans that would have made money, so total profit eventually falls. A business picks a
point on this curve. Here we pick the h that maximizes total profit on the validation
year while approving at least 50% of applicants (`--min-approval`).

### Why a cost of funds is needed

The money lent is not free: a lender borrows it or could invest it elsewhere.
Say that costs `k` per year. A 36-month amortizing loan of A dollars has about A/2
outstanding over 3 years, so it uses about 1.5 dollar-years of capital per dollar lent.
The funding cost per dollar lent is then c = 1.5 k (c = 0.06 for k = 4%).
Net profit of a loan is A (r - c), so a loan adds expected net profit exactly when
E[r] > c. **If p is calibrated, the best hurdle is h = c.**

The training script picks h on the validation year by maximizing realized net profit,
and prints the chosen h next to c. If the two are close, the model's probabilities
can be used as numbers, which is a direct business check of calibration.

Without a cost of funds (c = 0), the rule approves every loan with E[r] > 0. Lending
Club already charged riskier people higher rates, so nearly every LC-approved loan has
E[r] > 0, and the model has nothing to decline. That is what the first real run showed.

### Where r_good and r_bad come from

* r_good: repaid loans pay interest, but many borrowers pay early, so they earn less
  than the full schedule. We fit a straight line r_good = a + b * int_rate on repaid
  training loans.
* r_bad: the average realized return of defaulted training loans
  (some payments, then some recovery, minus the collection fee).

Realized profit per loan = total_pymnt - collection_recovery_fee - funded_amnt.
This ignores Lending Club's servicing fee and the time value of money. Both are fine
first-order simplifications to say out loud in an interview.

## 2. Leakage: which columns are allowed (`config.py`)

The Lending Club file has 151 columns. Many are written AFTER the loan starts:
payments received, recoveries, last payment date, last FICO, and so on.
Any of these as a feature gives an AUC near 0.99, and a model that is useless on a
new applicant, because at decision time those columns do not exist yet.

Rule: a feature must be known on the day the person applies. `config.py` lists the
allowed columns; `tests/test_pipeline.py` checks that no outcome column became a feature.

**Lending Club's own pricing.** `grade`, `sub_grade`, `int_rate` and `installment` are
outputs of LC's risk model. Feeding them in means partly copying LC's model. By default
they are left out of the features (but int_rate is still used in the profit formula,
because the price is given and our job is approve or decline). Train with
`--use-lc-pricing` to see how much they add. Comparing both runs is a good talking point.

## 3. Which loans to keep (`data.py`)

The file ends in 2018Q4. A 36-month loan issued in 2017 has usually not finished.
The 2017 loans that DO have a final status are mostly early defaults and early payoffs,
so keeping them would make 2017 look much riskier than it was. This is a selection
effect, and it is easy to miss.

Fix: keep only 36-month loans issued at least 36 months before the data ends
(issued up to Dec 2015), with a final status (Fully Paid or Charged Off).

## 4. Split by time, never at random (`data.py`)

    train: issued 2007 to 2013    fit the models
    valid: issued 2014            fit the calibrator, choose the hurdle h, choose the model
    test:  issued 2015            look once, report the numbers

A random split lets the model see 2015 loans during training. Real use is always
"train on the past, decide about the future", and default rates drift over time
(economy, LC's own policy changes). The time split measures that honestly.

## 5. Two models (`models.py`)

**Logistic regression (a GLM).**
P(default | x) = 1 / (1 + exp(-(b0 + b . x))). The quantity b0 + b . x is the log-odds,
log(p / (1 - p)). A coefficient b_j is the change in log-odds per unit of feature j
(per standard deviation here, since features are standardized). Easy to explain to a
credit team, a regulator, or a customer who was declined.

**Gradient boosted trees (XGBoost).**
The model is a sum of many small trees, F(x) = f_1(x) + ... + f_M(x), and
p = 1 / (1 + exp(-F(x))). Tree m is fit to the gradient of the log loss left by the
first m - 1 trees, a step of gradient descent in function space. Trees split on
thresholds, so they capture interactions (high DTI hurts more when income is low)
and odd shapes without hand-made features.

On real Lending Club data XGBoost usually wins on AUC by a little. On the synthetic
data the GLM wins, because the synthetic defaults were generated from a logistic
formula, so the GLM is the true model there.

## 6. Ranking vs calibration (`metrics.py`)

* **AUC** = probability that a random defaulter scores higher than a random
  non-defaulter. It only depends on the ORDER of scores. Halve every score: same AUC.
* **Brier** = mean (p - y)^2 and **log loss** = -mean[y log p + (1 - y) log(1 - p)].
  Both depend on the VALUES. Halve every score: both get worse.
* **ECE**: sort loans into 10 bins by p. In each bin compare average p with the actual
  default rate. ECE = weighted average gap. The reliability plot draws these bins;
  perfect calibration lies on the diagonal.

A test (`test_auc_ignores_scale_but_brier_does_not`) checks the halving claim.

## 7. Calibration (`models.py`, `IsotonicCalibrator`)

Isotonic regression finds the non-decreasing function g that minimizes
sum (y_i - g(p_i))^2 over the validation loans. It is a step function, so it can fix
any monotone distortion, and because it is monotone it never changes the ranking (AUC).

Why fit it on 2014 and not on the training years? Two reasons:
1. Trees are over-confident on the data they were trained on, so a calibrator fit
   there learns the wrong correction.
2. Default rates drift. Fitting on the most recent full year moves the average
   prediction toward the current level. If default rates rose after the training
   years, the raw curves in the reliability plot sit above the diagonal (the model
   under-predicts), and the calibrated curves move onto it. Check this in your plot.

Platt scaling (a logistic regression on the score) is the other common choice. It has
only 2 parameters, so it is better when the calibration set is small.

## 8. LTV (`decision.py`, `customer_ltv`)

Customer lifetime value is the value of the first loan plus the expected, discounted
value of later loans. Lending Club has no repeat-customer id, so it cannot be learned
here. The function shows the structure under stated assumptions:
a customer who repays comes back with probability q, each later loan is worth about V,
and each cycle is discounted by d. With g = d * q * (1 - p):

    LTV = V * (1 + g + g^2 + ... + g^H)

The API takes q as `repeat_prob` (0 by default). With repeat data, as at Affirm, each
piece (return probability, future loan size, future default risk) becomes its own model.

## 9. What the backtest can and cannot say

Lending Club already declined many applicants. We only see loans LC approved, so our
model learns "risk among LC-approved people". Declining some of these is a fair
backtest; approving people LC declined is not, because we never saw how they behave.
This is called reject inference, and real lenders handle it with small randomized
approval tests. Worth mentioning in an interview.

## 10. Reason codes (`models.py`, `ScoringModel.contributions`)

A lender has to tell a declined applicant the main reasons. For a tree ensemble, the exact
tool is the Shapley value. Write the model's raw output (log-odds of default) as f(x).
For one applicant, the Shapley value of feature j is the average, over all orders in which
the features could be "revealed", of how much revealing feature j changes the expected
output. Two properties make it the right tool here:

* **They add up:** f(x) = E[f] + sum over j of phi_j. Every bit of the score is assigned to
  some feature, nothing is left over. A test checks this.
* **For trees they are exact and fast.** XGBoost computes them with TreeSHAP
  (`pred_contribs=True`), no sampling, no extra library.

For the GLM the same idea is simply phi_j = b_j * (x_j - average x_j). Centering matters:
without it, everyone in the most common category would get a large "reason" for nothing.

One-hot columns are summed back into their original feature (all `purpose_*` columns become
`purpose`). The API returns the 3 features with the largest positive phi_j, the ones that
pushed this person's risk up the most, with plain-language labels from `config.REASON_LABELS`.

The calibrated probability is a monotone function of f(x), so a feature that raises f(x)
also raises the calibrated p. The reasons stay valid after calibration.

## 11. Monotone constraints (`config.MONOTONE`, `--monotone`)

A tree model can learn odd shapes from a few unusual loans: for example, predicted risk
dipping at a very high DTI. With a monotone constraint, XGBoost only accepts splits that keep
the model's output non-decreasing (or non-increasing) in that feature, everything else held
fixed. A test checks that predicted risk never falls as DTI rises.

Why bother if AUC barely moves (check your run): the model matches what credit analysts and
regulators expect, an applicant cannot get a better score by looking worse on one feature,
and reason codes point in sensible directions.

## 12. Refit for deployment (`--deploy-refit`)

The time split answers "how good would this have been?". Once that is answered, the newest
data should not be wasted: the served model is refit on the training and validation years,
and its two calibrators and the hurdle are fit on the newest year (2015). The reported numbers
stay those of the evaluation run, because the refit model has no untouched test year left.
