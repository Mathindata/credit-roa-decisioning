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
