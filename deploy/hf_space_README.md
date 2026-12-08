---
title: Credit ROA Decisioning
emoji: 💳
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

Approve/decline API for 36-month consumer loans: calibrated probability of default
(XGBoost / logistic regression, trained on Lending Club 2007 to 2013), expected
return per dollar, and an ROA-based decision rule.

Open `/docs` on this Space to try it.
Code and full write-up: https://github.com/Mathindata/credit-roa-decisioning
