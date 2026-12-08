# Results

Data: data\accepted_2007_to_2018Q4.csv.gz
Split (36-month loans): train to 2013-12-31 (100,422), valid to 2014-12-31 (162,570), test to 2015-12-31 (283,026).
LC pricing features used: False. Bureau features used: True (training from 2013-01-01). Monotone constraints: True

## Probability of default, test year

| model | AUC | Brier | log loss | ECE raw | ECE calibrated | mean pred | default rate |
|---|---|---|---|---|---|---|---|
| glm | 0.683 | 0.1201 | 0.3942 | 0.0177 | 0.0116 | 0.137 | 0.149 |
| xgb | 0.685 | 0.1199 | 0.3932 | 0.0171 | 0.0113 | 0.138 | 0.149 |

## Decision rule, test year backtest (realized profit)

Cost of funds: 4.0% a year, = 0.060 per dollar lent (ideal hurdle if p is calibrated).

| policy | hurdle | approval rate | default rate | ROA | net ROA | total profit | net profit |
|---|---|---|---|---|---|---|---|
| approve all | | 100% | 0.149 | 0.0635 | +0.0035 | 230,269,432 | 12,811,384 |
| glm | +0.0600 | 80.3% | 0.141 | 0.0686 | +0.0086 | 202,230,787 | 25,394,524 |
| xgb | +0.0600 | 85.2% | 0.140 | 0.0682 | +0.0082 | 213,198,484 | 25,573,819 |

Profit model (fit on train): r_good = -0.0000 + 0.01343 * int_rate, r_bad = -0.3547
Served model: **xgb** (chosen by validation log loss), hurdle +0.0600
Served model refit on 2013-01 to 2014-12 (262,992 loans) and calibrated on 2015-01 to 2015-12; all numbers in this report come from the evaluation run.

## Return calibration (is E[r] right?)

Line fit: realized return = a + b * E[r]. Perfect: a = 0, b = 1.
Rows marked 'valid' and 'test' use the raw E[r]. 'test, calibrated' uses E[r] after the
isotonic map fit on the validation year (the hurdle and the decisions above use this one).

| model | period | a | b | mean E[r] | mean realized | mean gap |
|---|---|---|---|---|---|---|
| glm | valid | +0.0332 | 0.593 | +0.0933 | +0.0885 | -0.0049 |
| glm | test | +0.0335 | 0.381 | +0.0795 | +0.0638 | -0.0157 |
| glm | test, calibrated | +0.0116 | 0.652 | +0.0801 | +0.0638 | -0.0163 |
| xgb | valid | +0.0283 | 0.645 | +0.0932 | +0.0885 | -0.0048 |
| xgb | test | +0.0297 | 0.430 | +0.0792 | +0.0638 | -0.0154 |
| xgb | test, calibrated | +0.0100 | 0.678 | +0.0794 | +0.0638 | -0.0157 |

Validation bins for **xgb** (sorted by E[r], gap = realized - predicted):

| bin | mean E[r] | mean realized | gap | loans |
|---|---|---|---|---|
| 1 | +0.0302 | +0.0458 | +0.0156 | 16,257 |
| 2 | +0.0567 | +0.0655 | +0.0088 | 16,257 |
| 3 | +0.0680 | +0.0724 | +0.0045 | 16,257 |
| 4 | +0.0769 | +0.0787 | +0.0017 | 16,257 |
| 5 | +0.0857 | +0.0851 | -0.0006 | 16,257 |
| 6 | +0.0951 | +0.0904 | -0.0047 | 16,257 |
| 7 | +0.1055 | +0.0981 | -0.0074 | 16,257 |
| 8 | +0.1172 | +0.1033 | -0.0139 | 16,257 |
| 9 | +0.1321 | +0.1115 | -0.0206 | 16,257 |
| 10 | +0.1651 | +0.1341 | -0.0310 | 16,257 |

Missing-information check for **xgb**: among the 20% of validation loans with the lowest E[r], the gap by Lending Club grade. If LC knew good things our model cannot see, the gap is larger for the better grades.

| LC grade | loans | mean E[r] | mean realized | gap |
|---|---|---|---|---|
| A | 11,466 | +0.0474 | +0.0632 | +0.0157 |
| B | 9,587 | +0.0418 | +0.0618 | +0.0200 |
| C | 8,189 | +0.0415 | +0.0480 | +0.0065 |
| D | 2,862 | +0.0408 | +0.0351 | -0.0057 |
| E | 472 | +0.0411 | +0.0272 | -0.0138 |

## What drives the served model

Mean absolute contribution to the log-odds of default on 20,000 test loans (TreeSHAP for XGBoost, coefficient x value for the GLM). The last column is the correlation between the feature value and its contribution: + means a higher value raises predicted risk.

| feature | mean abs contribution | direction |
|---|---|---|
| fico | 0.1980 | -0.98 |
| log_annual_inc | 0.1506 | -0.92 |
| dti | 0.1207 | +0.96 |
| loan_to_income | 0.1143 | +0.96 |
| acc_open_past_24mths | 0.1133 | +0.96 |
| mths_since_recent_inq | 0.0848 | -0.68 |
| purpose | 0.0725 |  |
| num_tl_op_past_12m | 0.0720 | +0.93 |
| log_bc_open_to_buy | 0.0653 | -0.88 |
| home_ownership | 0.0600 |  |
| mths_since_recent_bc | 0.0588 | -0.86 |
| mo_sin_rcnt_tl | 0.0564 | -0.70 |
| log_total_il_high_credit_limit | 0.0505 | -0.70 |
| revol_util | 0.0503 | +0.79 |
| loan_amnt | 0.0479 | +0.79 |

![reliability](reliability.png)

![return reliability](return_reliability.png)

![frontier](roa_frontier.png)