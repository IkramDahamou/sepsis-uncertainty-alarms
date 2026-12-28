# Protocol (version 0.2, 21 December 2026)

*English translation of `docs/PROTOCOLE.md`, made on 22 December 2026. The French file is the original; if the two differ, the French text applies. The section "Analysis rule for step 4: HiRID" was written on 22 December 2026, before any access to HiRID data. Deviations from this protocol are to be reported in the article.*

To be reviewed with the co-authors, then frozen **before** the first training run.

## Data

**Project choice:** no data from Beth Israel (hospital A of the Challenge, MIMIC). *(Changed by amendment 1, at the end of this document.)*

**Stage 1, development: Emory** (Atlanta, USA), as measured on the data:

| | Patients | With sepsis |
|---|---|---|
| Training | 11,000 | 628 |
| Validation | 2,000 | 114 |
| Calibration | 3,000 | 172 |
| Internal test | 4,000 | 228 |
| **Total** | **20,000** | **1,142 (5.7%)** |

761,995 patient-hours, of which 1.41% are positive. Missing values: 31.1% for vital signs, 96.2% for laboratory values. 223 patients are positive from the first hour.

**Stage 2, external test: HiRID** (Bern, Switzerland): about 34,000 admissions, 2008 to 2016, one value every 2 minutes.

## Hypotheses

- **H1.** At equal alarm burden, a rule that uses σ detects more sepsis in time than the same rule based on p alone.
- **H2.** σ detects errors better than the distance to the threshold, −abs(p − threshold). Article 1 suggests it does not.
- **H3.** Any advantage of σ decreases from Emory to HiRID.

A negative result is publishable if it is precise: we report the difference and its confidence interval, not only a p-value.

## Primary outcome

Difference in **patient-level sensitivity** (at least one alarm from 12 h before to 3 h after sepsis onset) between the rule with σ and the rule with p alone, at **at most 1 false alarm per 24 patient-hours**, measured first on the Emory test set, then on HiRID. The threshold is chosen on the Emory calibration set. The burden actually obtained on HiRID is always reported.

*To be validated with a clinician: the acceptable burden.*

Secondary outcomes: official Challenge utility score, AUROC, AUPRC, calibration, lead time, error detection, risk-coverage curve.

## Methods compared

1. Partial clinical scores (qSOFA and SOFA cannot be computed in full: no GCS and no vasopressors)
2. Gradient boosting (strong reference on tabular data)
3. Causal GRU or LSTM, then causal CNN + LSTM
4. Uncertainty: MC Dropout (BatchNorm in inference mode), deep ensemble of 5 models, conformal prediction, distance to the threshold

Alarm policies: simple threshold, hysteresis (k consecutive hours), silencing after an alarm, with or without σ.

## Analysis rule for step 2 (written before seeing the results)

- The LSTM configuration (size, dropout) is chosen with seed 0, on the validation AUROC. Results use seeds 1 to 10.
- Rule without uncertainty: alarm if p ≥ threshold. Rule with uncertainty: alarm if p + α·σ ≥ threshold, with α between −2 and 2.
- α and the thresholds come from the calibration set, at 1 false alarm per 24 patient-hours. In case of a tie, α = 0 is kept.
- Main result: difference in patient-level sensitivity, mean over models, 95% CI by patient bootstrap.
- Conformal prediction based on p alone amounts to changing the threshold: it is not a different alarm rule. A score based on something other than p would be needed.
- The limit of 1 false alarm per 24 h remains provisional, pending clinical advice.

## Rules against leakage

- Split by patient, never by hour.
- At hour t, only measurements up to t are used: the last value is carried forward, never interpolated. The BiLSTM of article 1 is allowed only on a window that ends at t.
- Medians, normalisation, hyperparameters and thresholds come from Emory only.
- The label is **already shifted 6 h earlier**: sepsis onset = first positive hour + 6. Do not shift it a second time.
- Patients positive from the first hour have a poorly known onset: main analysis with them, sensitivity analysis without them.
- The absence of a measurement is informative and depends on the hospital: test with and without missing-data indicators.
- The Emory test set (4,000 patients), then HiRID, are opened only once, when models and thresholds are frozen.
- Only variables present in both databases are used in the main model.

## Statistics

Bootstrap **by patient** (2,000 resamples), 10 training seeds, paired comparisons, Holm correction for H1 to H3. Reporting according to TRIPOD+AI.

## Stages

1. Review the state of the art and freeze this protocol
2. Gradient boosting on Emory: check that the scores are plausible
3. Causal sequence models
4. Uncertainty and alarm policies, tuned on Emory
5. Single opening of the Emory test set
6. External test on HiRID
7. Manuscript

**Decision point after stage 4:** if σ adds nothing even on Emory, the article becomes a methodological caution, plus the comparison of alarm policies.

## Making HiRID comparable with Emory

1. Reduce HiRID from one value every 2 minutes to one value per hour.
2. Match variables and units.
3. **Build the sepsis label**: it is not a ready-made column as in the Challenge. It must be computed according to Sepsis-3 (suspected infection + SOFA increase of 2 points).
4. Check whether microbiological cultures exist in HiRID. If not, suspected infection will rely on antibiotics, and the definition will differ from that of Emory. See the method of Moor et al. 2023, who used a Swiss database.

## Risks

- **A single training hospital**: 628 patients with sepsis is few for a deep network.
- **228 patients with sepsis in the test set**: a small difference between methods could remain undetected. Complement with patient-level cross-validation.
- **No HiRID, no external test.** Emory alone is enough for development, not for a Q1 journal. Fallback databases: AmsterdamUMCdb, SICdb.
- **Change of country and of definition at the same time**: the effect of the population must be separated from that of the label.

## Analysis rule for step 4: HiRID (fixed on 22/12/2026, before any access to the data)

- Models, normalisation, thresholds and α: **those of Emory, frozen** (gradient boosting from step 1, LSTM 128/0.3 seeds 1–10, 2 ensembles). Nothing is retrained or recalibrated on HiRID.
- Harmonisation: corrected only from the table of `step4_hirid_check.py` (units, presence), never from performance.
- Primary outcome: same comparison as in step 2 (patient-level sensitivity, p alone versus p + α·σ, target 1 FA / 24 h fixed on the Emory calibration set), with the burden actually observed in Bern.
- Secondary: the same comparison with thresholds adjusted to equal burden on HiRID ("sens_diff_matched"), to separate the effect of the change in burden from that of uncertainty; error detection by type of decision; AUROC/AUPRC.
- Planned sensitivity analysis: without patients positive from the first hour.
- Only aggregate results leave the local computer.

## Amendment 1: Challenge hospital A as external test (28/12/2026)

**Status of amendment 1: APPROVED** (agreement of C. Daoui reported by I. Dahamou on 28/12/2026, before any prediction on hospital A).

**Change.** The initial choice of "no data from Beth Israel" is lifted. Hospital A of the Challenge 2019 (Beth Israel Deaconess Medical Center, Boston; 20,336 patients) becomes the first external test. HiRID remains planned as a second external test if access is granted before submission.

**Reason.** Access to HiRID is delayed by the credentialing procedure. Hospital A is openly available, with the same variables and the same sepsis definition.

**What was known when this was decided.** The results of the Emory internal test were known. No data from hospital A had been downloaded or analysed in this project. Performance published by other teams on this hospital was known (Aaron et al. 2026). To be stated in the article.

**Analysis rule, fixed before any prediction on hospital A:**
- Models, normalisation, thresholds and α: **those of Emory, frozen**. Nothing is retrained or recalibrated. All patients of hospital A are included.
- Before the evaluation, only a description is allowed (counts, missing values, distributions: `step5_bidmc_check.py`). It is not used to modify the models.
- Primary outcome: difference in patient-level sensitivity between p + α·σ and p alone, simple rule, target of 1 false alarm per 24 patient-hours fixed on the Emory calibration set. The burden actually observed is always reported.
- If the two rules do not have the same burden in hospital A, the difference in sensitivity alone is not conclusive: it is read together with the comparison at equal burden ("sens_diff_matched").
- Secondary: error detection by type of decision, other alarm rules, AUROC, AUPRC.
- Sensitivity analysis: without patients positive from the first hour.
- H3 is assessed first from Emory to hospital A, then to HiRID if available.
- The evaluation is run only once. Any analysis added afterwards is reported as post hoc.

**Limitations.** Both hospitals are in the USA: this test does not answer the question of a change of country. Transfer between these two hospitals has already been studied; the contribution concerns uncertainty at equal alarm burden.
