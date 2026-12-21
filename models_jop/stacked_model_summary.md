# Stacked logistic models — feedback, attention, and election interactions

All models: politician and topic fixed effects; politician-clustered standard errors.
A1/B1: feedback only. A2/B2: add own recent attention and other politicians' popularity.
E1/E2: continuous feedback advantage × election-period interaction, without/with controls.
T1: continuous feedback advantage has separate slopes for each substantive topic, with both controls.
Election periods: 2011-08-26 to 2011-09-15, 2015-05-27 to 2015-06-18 (UTC dates).

| Feedback | Model | Rows | AIC | Fit (seconds) |
|---|---|---:|---:|---:|
| likes | A1 | 1,198,440 | 601908.6 | 1.9 |
| likes | A2 | 1,198,440 | 558803.6 | 2.5 |
| likes | B1 | 1,198,440 | 601164.1 | 1.5 |
| likes | B2 | 1,198,440 | 556561.3 | 2.5 |
| likes | E1 | 1,198,440 | 601859.0 | 2.2 |
| likes | E2 | 1,198,440 | 558792.6 | 3.2 |
| likes | T1 | 1,198,440 | 557746.1 | 11.4 |
| comments | A1 | 1,198,440 | 610603.6 | 1.5 |
| comments | A2 | 1,198,440 | 559147.9 | 2.2 |
| comments | B1 | 1,198,440 | 600097.8 | 1.4 |
| comments | B2 | 1,198,440 | 556123.0 | 2.3 |
| comments | E1 | 1,198,440 | 610581.2 | 2.2 |
| comments | E2 | 1,198,440 | 559144.2 | 3.1 |
| comments | T1 | 1,198,440 | 558161.8 | 11.5 |
| shares | A1 | 1,198,440 | 619710.0 | 1.5 |
| shares | A2 | 1,198,440 | 559378.5 | 2.2 |
| shares | B1 | 1,198,440 | 600898.5 | 1.4 |
| shares | B2 | 1,198,440 | 556013.1 | 2.2 |
| shares | E1 | 1,198,440 | 619685.1 | 2.2 |
| shares | E2 | 1,198,440 | 559376.6 | 3.1 |
| shares | T1 | 1,198,440 | 558745.8 | 10.1 |

AMEs use counterfactual `fixest::predict()` probability contrasts.
Continuous contrasts increase each observed value by its full-sample SD; binary contrasts compare 0 to 1.
Topic-specific AMEs average within each topic; plots rank topics by likes AME.
Election AMEs set election status to 0/1 for the SAME reference observations, rather than averaging separately over observed periods.
All model AMEs: 1000 politician-cluster bootstrap replications (seed 20261123, 32 parallel workers, 1 fitting threads/worker), percentile 95% CIs including refitted fixed effects; election AME differences get two-sided centered-bootstrap p-values.
Reused A2/E2/T1 draws from models after source-run validation and endpoint audits.
AMEs evaluated on the full retained estimation sample.
