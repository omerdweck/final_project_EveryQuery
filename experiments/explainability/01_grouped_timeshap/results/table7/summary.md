# Table 7: EveryQuery grouped TimeSHAP vs XGBoost TreeSHAP

3733 held-out ICU-24h rows over 38 tasks (up to 50 positive + 50 negative per task, one row per patient). EQ explains the probability of its own Table 7 evaluation (final query, prior answers in place); XGBoost is the model trained on the same last 256 events. Both in log-odds, both folded into the same clinical groups.

## Checks

- EQ full-history logit vs the evaluated prediction: median |diff| 0.002, max 0.021 (both bf16).
- EQ efficiency error: max 0.000 logit.
- XGBoost: 31% of its |SHAP| goes to groups **absent** from the history (a tree splits on 'count = 0'), 0% to the event-count features. TimeSHAP can only credit events that happened, so the comparison is on present groups; 91% of XGBoost's present-group |SHAP| maps onto an EQ group.

## Agreement

| pair | row Spearman | row top-5 overlap | chance top-5 | task-level Spearman (mean |attr|) | task top-10 |
|---|---|---|---|---|---|
| EQ vs XGBoost | 0.14 | 0.23 | 0.04 | 0.67 | 0.47 |
| EQ vs EQ (second training seed) | 0.63 | 0.46 | 0.04 | 0.88 | 0.62 |

Weak-event tasks (EQ AUROC significantly below XGBoost, 20 tasks): row Spearman 0.12, top-5 0.25; other tasks (18): 0.16, 0.21. Spearman between a task's AUROC gap and its agreement: 0.15.

![agreement](../figures/table7_agreement.png)

## Per task

| target | horizon (d) / bound | ΔAUROC | weak | row Spearman | row top-5 | EQ top-3 (mean abs) | XGBoost top-3 |
|---|---|---|---|---|---|---|---|
| `LAB//RESULT//51237//UNK//value_[2.6,inf)` | 2.0 | -0.079 | yes | 0.11 | 0.25 | LAB//220048; LAB//220277; LAB//220210 | LAB//51237; LAB//227467; LAB//227465 |
| `MEDS_DEATH` | ICU_DISCHARGE | -0.069 | yes | 0.24 | 0.29 | SUBJECT_FLUID_OUTPUT//226559; LAB//220277; LAB//220180 | LAB//223901; LAB//223900; LAB//220210 |
| `LAB//RESULT//50983//mEq/L//value_[-inf,133.0)` | 2.0 | -0.066 | yes | 0.13 | 0.21 | LAB//220048; LAB//50983; LAB//220045 | LAB//50983; LAB//220645; LAB//50902 |
| `LAB//RESULT//50882//mEq/L//value_[-inf,20.0)` | 1.0 | -0.063 | yes | 0.18 | 0.24 | LAB//220048; LAB//220045; SUBJECT_FLUID_OUTPUT//226559 | LAB//50882; LAB//227443; LAB//50804 |
| `LAB//RESULT//50971//mEq/L//value_[-inf,3.5)` | 1.0 | -0.062 | yes | 0.11 | 0.16 | LAB//220048; SUBJECT_FLUID_OUTPUT//226559; LAB//220277 | LAB//50971; SUBJECT_FLUID_OUTPUT//226559; LAB//227442 |
| `LAB//RESULT//51222//g/dL//value_[-inf,7.9)` | 1.0 | -0.051 | yes | 0.20 | 0.31 | LAB//220048; LAB//220277; LAB//220180 | LAB//220277; LAB//220228; LAB//51221 |
| `ICU_DISCHARGE` | 1.0 | -0.046 | yes | 0.04 | 0.21 | LAB//220048; LAB//220277; LAB//224080 | LAB//223900; LAB//220048; LAB//220045 |
| `PROCEDURE//START//225441` | 2.0 | -0.041 | yes | 0.08 | 0.28 | SUBJECT_FLUID_OUTPUT//226559; LAB//220048; LAB//50912 | SUBJECT_FLUID_OUTPUT//226559; LAB//50912; LAB//225323 |
| `ICU_DISCHARGE` | 7.0 | -0.040 | yes | 0.04 | 0.17 | LAB//220277; LAB//226732; LAB//223900 | LAB//223900; LAB//220739; LAB//220048 |
| `LAB//RESULT//50912//mg/dL//value_[2.3,inf)` | 2.0 | -0.040 | yes | 0.17 | 0.33 | SUBJECT_FLUID_OUTPUT//226559; LAB//50912; LAB//220048 | LAB//50912; LAB//220615; SUBJECT_FLUID_OUTPUT//226559 |
| `ICU_DISCHARGE` | 2.0 | -0.039 | yes | 0.07 | 0.22 | LAB//220048; LAB//220277; LAB//224080 | LAB//223900; LAB//220048; LAB//220045 |
| `ICU_DISCHARGE` | 3.0 | -0.035 | yes | 0.07 | 0.19 | LAB//220048; LAB//220277; LAB//226732 | LAB//223900; LAB//220048; LAB//220739 |
| `INFUSION_START//221749//value_[3.0013728,inf)` | 1.0 | -0.034 | yes | 0.09 | 0.23 | INFUSION//221749; LAB//220048; LAB//220045 | INFUSION//221749; LAB//220045; LAB//223900 |
| `LAB//RESULT//51265//K/uL//value_[-inf,86.0)` | 2.0 | -0.034 | yes | 0.13 | 0.24 | LAB//51265; LAB//220277; LAB//220048 | LAB//51265; LAB//227457; LAB//224642 |
| `LAB//RESULT//50912//mg/dL//value_[2.3,inf)` | 3.0 | -0.033 | yes | 0.19 | 0.34 | SUBJECT_FLUID_OUTPUT//226559; LAB//50912; LAB//220615 | LAB//50912; LAB//220615; SUBJECT_FLUID_OUTPUT//226559 |
| `MEDICATION//START//Vancomycin` | 1.0 | -0.029 | yes | 0.16 | 0.27 | LAB//220048; LAB//220277; LAB//220210 | LAB//223901; MEDICATION//Vancomycin; INFUSION//225798 |
| `PROCEDURE//START//225794` | 1.0 | -0.027 | yes | 0.07 | 0.24 | LAB//220048; LAB//220210; LAB//223834 | LAB//220277; LAB//220210; LAB//223795 |
| `LAB//RESULT//50931//mg/dL//value_[191.0,inf)` | 1.0 | -0.024 | yes | 0.08 | 0.23 | LAB//220048; LAB//225664; LAB//220277 | LAB//225664; LAB//220621; LAB//50931 |
| `MEDICATION//START//Piperacillin-Tazobactam` | 1.0 | -0.016 |  | 0.09 | 0.21 | LAB//220048; LAB//220277; LAB//220045 | INFUSION//225893; MEDICATION//Piperacillin-Tazobactam; LAB//223900 |
| `LAB//RESULT//50820//units//value_[-inf,7.26)` | 0.5 | -0.013 |  | 0.14 | 0.19 | LAB//220048; LAB//220045; LAB//220210 | LAB//50820; LAB//223830; LAB//223900 |
| `LAB//RESULT//50885//mg/dL//value_[2.6,inf)` | 3.0 | -0.012 | yes | 0.18 | 0.32 | LAB//220045; LAB//220179; SUBJECT_FLUID_OUTPUT//226559 | LAB//50947; LAB//50885; LAB//220045 |
| `PROCEDURE//START//225792` | 1.0 | -0.011 |  | 0.07 | 0.16 | LAB//220048; LAB//220277; LAB//220210 | LAB//220210; LAB//223834; INFUSION//226452 |
| `MEDICATION//START//CefePIME` | 1.0 | -0.006 |  | 0.15 | 0.19 | LAB//220048; LAB//220277; LAB//220210 | LAB//223900; MEDICATION//CefePIME; LAB//220045 |
| `MEDICATION//START//Ciprofloxacin HCl` | 1.0 | -0.006 |  | 0.04 | 0.10 | LAB//220048; LAB//220277; LAB//224080 | INFUSION//225859; LAB//223795; LAB//220045 |
| `LAB//RESULT//50813//mmol/L//value_[4.0,inf)` | 0.5 | -0.006 |  | 0.15 | 0.27 | LAB//220045; LAB//50813; LAB//220179 | LAB//50813; LAB//225668; LAB//223901 |
| `LAB//RESULT//50821//mm Hg//value_[-inf,43.0)` | 1.0 | -0.005 |  | 0.16 | 0.13 | LAB//220048; LAB//220277; LAB//220045 | LAB//50821; LAB//52033; LAB//220050 |
| `MEDS_DEATH` | 365.0 | -0.001 |  | 0.32 | 0.31 | LAB//220180; LAB//223761; LAB//220210 | LAB//223900; LAB//220045; LAB//223901 |
| `MEDS_DEATH` | 90.0 | +0.000 |  | 0.32 | 0.34 | LAB//223761; LAB//220180; LAB//220277 | LAB//223900; LAB//220045; LAB//223761 |
| `MEDS_DEATH` | 28.0 | +0.001 |  | 0.33 | 0.30 | LAB//223761; LAB//220045; SUBJECT_FLUID_OUTPUT//226559 | LAB//223900; LAB//220045; SUBJECT_FLUID_OUTPUT//226559 |
| `INFUSION_START//221906//value_[0.32051384,inf)` | 1.0 | +0.002 |  | 0.13 | 0.18 | INFUSION//221906; LAB//220048; LAB//220045 | INFUSION//221906; LAB//223901; LAB//220179 |
| `PROCEDURE//START//225792` | 0.5 | +0.002 |  | 0.07 | 0.15 | LAB//220048; LAB//220277; LAB//220210 | INFUSION//226452; LAB//220210; LAB//223834 |
| `LAB//RESULT//50813//mmol/L//value_[4.0,inf)` | 0.25 | +0.002 |  | 0.13 | 0.23 | LAB//50813; LAB//220045; LAB//220048 | LAB//50813; LAB//225668; LAB//223901 |
| `INFUSION_START//221906//value_[0.32051384,inf)` | 0.5 | +0.003 |  | 0.12 | 0.21 | INFUSION//221906; LAB//220048; LAB//220045 | INFUSION//221906; LAB//223901; LAB//224650 |
| `MEDS_DEATH` | 1.0 | +0.008 |  | 0.22 | 0.22 | LAB//220048; LAB//224080; LAB//220045 | LAB//223901; LAB//220277; LAB//220210 |
| `PROCEDURE//START//224385` | 1.0 | +0.010 |  | 0.08 | 0.18 | LAB//220048; SUBJECT_FLUID_OUTPUT//226559; LAB//220277 | LAB//220210; LAB//223834; LAB//223900 |
| `MEDS_DEATH` | 3.0 | +0.011 |  | 0.28 | 0.27 | LAB//220048; LAB//220045; LAB//223761 | LAB//223901; LAB//220045; LAB//223900 |
| `MEDICATION//START//Levofloxacin` | 1.0 | +0.013 |  | 0.07 | 0.14 | LAB//220048; LAB//220277; SUBJECT_FLUID_OUTPUT//226559 | LAB//224084; LAB//220210; LAB//229858 |
| `MEDICATION//START//Meropenem` | 1.0 | +0.022 | yes | 0.15 | 0.21 | LAB//220048; LAB//220045; LAB//220210 | INFUSION//225883; LAB//220045; LAB//220180 |
