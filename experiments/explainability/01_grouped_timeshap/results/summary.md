# Explainability method 1: grouped TimeSHAP (REF_N10M)

Generated 2026-12-21T14:49:05 by `code/summarize.py`. Model: `/home/omerdw/final_project/data/v3.1/results/grid_REF_N10M/2026-12-16/20-23-46`.

## Run

- 3926 held-out contexts (1931 positive) over 20 panel codes, 30-day horizon; 32768 coalitions, feature level `fine`; 14.6 GPU-hours.
- Median players per context: event 14, feature 80, cell 9.
- Efficiency (sum of attributions = f(full) - f(empty)): median error 1.9e-06, max 0.04 logit (bf16 forward passes).

## Validation (H2)

- **Deletion** (500 random contexts, event level): removing players in attribution order drops the logit by 1.47 on average along the curve vs 0.34 for random orders; better than random in 99% of contexts.
- **Cascading randomization** (Spearman vs the trained model's explanation, event level): trained 0.99, layers 5-5 random 0.70, layers 4-5 random 0.54, layers 3-5 random 0.40, layers 2-5 random 0.40, layers 1-5 random 0.37, layers 0-5 random -0.05.
- **Second training seed** (REF_N10M_s2, same contexts): Spearman 0.58 / top-5 overlap 0.61 (event), 0.56 / 0.49 (feature). Re-running the same model agrees at 0.96-0.99, so this gap is the models, not sampling noise: it is the within-arm baseline for H3.

![validation](figures/validation.png)

## When: time profile of the drivers

Share of total |attribution| by how long before the prediction the event happened (mean over contexts, primary code). The last row is the share of the history's events in each bucket: a bucket matters more than its size when its attribution share is larger.

| group | 0h (last hour) | 1-6h | 7-24h | 1-3 days | 3-30 days | >30 days | demographics |
|---|---|---|---|---|---|---|---|
| rare / weak | 14% | 35% | 17% | 14% | 6% | 13% | 2% |
| rare / strong | 14% | 34% | 18% | 16% | 6% | 11% | 2% |
| common / weak | 14% | 34% | 19% | 15% | 6% | 9% | 3% |
| common / strong | 17% | 40% | 14% | 12% | 5% | 10% | 2% |
| *share of history events* | *11%* | *35%* | *16%* | *17%* | *7%* | *12%* | *1%* |

![time profile](figures/time_profile.png)

## What: kind of data

| group | LAB | MEDICATION | INFUSION | DIAGNOSIS | ADT | DEMOGRAPHICS | other |
|---|---|---|---|---|---|---|---|
| rare / weak | 70% | 20% | 2% | 2% | 2% | 1% | 4% |
| rare / strong | 67% | 22% | 2% | 2% | 2% | 1% | 4% |
| common / weak | 68% | 21% | 2% | 1% | 3% | 1% | 5% |
| common / strong | 70% | 17% | 4% | 1% | 2% | 1% | 5% |
| *share of history events* | *80%* | *13%* | *2%* | *1%* | *1%* | *1%* | *3%* |

![data kind](figures/category_share.png)

## Does the code predict itself?

Among positive contexts: is the target's own clinical group (same lab item, same drug, same ICD-3) already in the history, and is it the single largest driver?

| group | positives | own group in history | own group is top-1 driver | its mean attribution |
|---|---|---|---|---|
| common / strong | 499 | 23% | 5% | +0.69 |
| common / weak | 500 | 29% | 2% | +0.14 |
| rare / strong | 467 | 18% | 4% | +0.63 |
| rare / weak | 465 | 24% | 14% | +1.39 |

## Top drivers per code (positive contexts)

Mean |attribution| per positive context (0 where the group is absent); sign = mean signed attribution; 'in' = share of positive contexts whose history contains the group.

| code | group | 1st | 2nd | 3rd |
|---|---|---|---|---|
| `DIAGNOSIS//ICD//10//B961` | rare / weak | `LAB//51006` -0.02 (in 81%) | `LAB//50912` -0.15 (in 81%) | `MEDICATION//CefTRIAXone` +0.16 (in 23%) |
| `DIAGNOSIS//ICD//10//E559` | common / weak | `MEDICATION//Vitamin D` +0.32 (in 26%) | `ADT (admissions, transfers)` +0.14 (in 51%) | `LAB//50947` +0.20 (in 88%) |
| `DRG//HCFA//897` | rare / strong | `MEDICATION//Thiamine` +0.59 (in 56%) | `ADT (admissions, transfers)` +0.45 (in 59%) | `MEDICATION//FoLIC Acid` +0.46 (in 58%) |
| `HOSPITAL_DISCHARGE//HOME HEALTH CARE` | common / weak | `ADT (admissions, transfers)` +0.03 (in 51%) | `LAB//50931` +0.09 (in 70%) | `LAB//50983` +0.07 (in 72%) |
| `INFUSION_START//226372` | common / strong | `LAB//51275` +0.48 (in 84%) | `MEDICATION//Aspirin` +0.33 (in 39%) | `LAB//50852` +0.27 (in 25%) |
| `LAB//224696//cmH2O//value_[23.0,25.0)` | common / strong | `LAB//226732` -0.22 (in 66%) | `SUBJECT_FLUID_OUTPUT//226559` +0.16 (in 75%) | `LAB//223872` +0.19 (in 45%) |
| `LAB//227293//UNK//value_[1.0,inf)` | common / strong | `LAB//220074` +0.75 (in 45%) | `LAB//227293` +0.52 (in 41%) | `SUBJECT_FLUID_OUTPUT//226559` +0.41 (in 81%) |
| `LAB//229659//UNK//value_[120.0,130.0)` | rare / strong | `LAB//229689` +0.16 (in 56%) | `SUBJECT_FLUID_OUTPUT//226559` -0.13 (in 56%) | `LAB//224088` +0.13 (in 60%) |
| `LAB//RESULT//50822//mEq/L//value_[4.9,5.4)` | common / weak | `LAB//50912` +0.24 (in 75%) | `LAB//51275` +0.22 (in 56%) | `LAB//51006` +0.11 (in 74%) |
| `LAB//RESULT//50864//ng/mL//value_[2.6,3.1)` | rare / weak | `LAB//50864` +1.13 (in 55%) | `LAB//50885` +0.41 (in 87%) | `LAB//50878` +0.41 (in 88%) |
| `LAB//RESULT//51053//mg/dL//value_[112.0,120.0)` | rare / weak | `LAB//51006` -0.00 (in 77%) | `ADT (admissions, transfers)` +0.00 (in 45%) | `LAB//51059` +0.14 (in 20%) |
| `LAB//RESULT//51125//%//value_[5.0,8.0)` | rare / strong | `MEDICATION//Lactulose` +0.43 (in 44%) | `LAB//50885` +0.36 (in 83%) | `LAB//50862` +0.34 (in 64%) |
| `LAB//RESULT//51493//#/hpf` | common / weak | `LAB//51463` +0.18 (in 36%) | `LAB//51478` +0.15 (in 40%) | `ADT (admissions, transfers)` -0.03 (in 45%) |
| `MEDICATION//START//Citalopram//00904608461` | rare / weak | `MEDICATION//Citalopram` +0.36 (in 37%) | `ADT (admissions, transfers)` +0.21 (in 70%) | `MEDICATION//UNK` +0.14 (in 62%) |
| `MEDICATION//START//Dermoplast Spray//16864068002` | common / strong | `ADT (admissions, transfers)` +0.64 (in 90%) | `LAB//52172` +0.38 (in 100%) | `DEMOGRAPHICS` +0.36 (in 80%) |
| `MEDICATION//START//Mouth Care Oral Rinse//17856200205` | rare / strong | `LAB//229604` +0.68 (in 54%) | `SUBJECT_FLUID_OUTPUT//226559` -0.24 (in 58%) | `MEDICATION//Aspirin` +0.23 (in 19%) |
| `MEDICATION//START//OxyCODONE (Immediate Release)//60687040677` | rare / strong | `LAB//53161` +0.36 (in 37%) | `MEDICATION//OxyCODONE (Immediate Release)` +0.35 (in 39%) | `ADT (admissions, transfers)` +0.07 (in 44%) |
| `MEDICATION//STOP//Albumin 5% (12.5g / 250mL)//00944049505` | common / strong | `INFUSION//220949` +0.21 (in 57%) | `SUBJECT_WEIGHT_AT_INFUSION//KG` +0.08 (in 73%) | `LAB//220051` +0.11 (in 54%) |
| `MEDICATION//STOP//Potassium Chloride//00409665106` | common / weak | `MEDICATION//UNK` +0.31 (in 58%) | `LAB//50970` +0.19 (in 65%) | `SUBJECT_FLUID_OUTPUT//226559` +0.15 (in 39%) |
| `SUBJECT_FLUID_OUTPUT//226571//mL//value_[200.0,300.0)` | rare / weak | `LAB//220277` +0.00 (in 82%) | `LAB//220179` -0.07 (in 60%) | `ADT (admissions, transfers)` +0.00 (in 18%) |

## Caveats

- Event players: each clock hour of the current admission is one player, earlier admissions are one player each. When the 256-event window holds no admission start, the whole window counts as the current admission, so hour players can lie months back; the time buckets use the real distance.
- Temporal pruning (eta) never merged history: even the oldest unit alone moves the logit by 0.45-4.5, so the TimeSHAP assumption that old events matter little does not hold here.
- Attributions are in logit units of the 30-day query; they explain the model, not the patient.
