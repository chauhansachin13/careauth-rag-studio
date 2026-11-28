---
policy_id: POL-CARD-101
title: Cardiac MRI & Coronary CT Angiography (CCTA)
specialty: Cardiology & Advanced Cardiovascular Imaging
effective_date: 2026-01-01
payer_plan: CareAuth Commercial & Medicare Advantage Clinical Policy
cpt_codes: 75561, 75563, 75574, 75573, 75572
icd10_examples: I20.9, I25.10, I42.1, I50.9, R07.9
prior_auth_validity_days: 90
appeal_window_days: 60
---

# POL-CARD-101: Cardiac MRI & Coronary CT Angiography

## 1. Policy Overview & Covered Codes
This clinical coverage policy defines medical necessity criteria, step-therapy prerequisites, and documentation standards for advanced non-invasive cardiac imaging:
- **CPT 75561**: Cardiac magnetic resonance imaging (CMR) for morphology and function without contrast, followed by contrast material and further sequences.
- **CPT 75563**: Cardiac MRI for morphology and function with stress imaging and contrast.
- **CPT 75574**: Computed tomographic angiography, heart, coronary arteries and bypass grafts (CCTA), with contrast, including 3D image postprocessing.
- **CPT 75573**: Congenital heart disease CT angiography with contrast.
- **CPT 75572**: Cardiac CT for structure and morphology (non-coronary, e.g., left atrial appendage / pulmonary vein mapping).

## 2. Medical Necessity Criteria
Advanced cardiac imaging is considered medically necessary when **at least one** of the following clinical indications is documented:
- **Coronary CT Angiography (CPT 75574)**: Evaluation of stable chest pain or anginal equivalent in symptomatic patients with **intermediate pretest probability** (15%–85% Diamond-Forrester score) of obstructive coronary artery disease (CAD), OR low-to-intermediate acute chest pain in the emergency setting with negative serial troponins and non-ischemic ECG.
- **Cardiac MRI with LGE (CPT 75561 / 75563)**:
  - Suspected **myocarditis**, cardiac sarcoidosis, amyloidosis, or hypertrophic cardiomyopathy (HCM) characterization when transthoracic echocardiogram (TTE) is inconclusive or insufficient for risk stratification.
  - Myocardial viability assessment (late gadolinium enhancement) prior to revascularization (PCI or CABG) in patients with ischemic cardiomyopathy (LVEF <= 40%).
  - Stress CMR (CPT 75563) in patients with known or suspected CAD unable to exercise adequately or with baseline ECG abnormalities (LBBB, paced rhythm, LVH with strain) that preclude interpretable exercise treadmill ECG.
- **Pre-Procedural Structural Mapping (CPT 75572 / 75573)**: Pre-ablation pulmonary vein anatomy for atrial fibrillation or pre-TAVR annular sizing.

## 3. Step-Therapy & Conservative Prerequisites
Before authorization of elective outpatient CMR or CCTA, clinicians must document completion of appropriate first-line diagnostic evaluation unless an acute exemption applies:
- **First-Line Baseline Requirement**: A resting 12-lead ECG and transthoracic echocardiogram (TTE) within the past 12 months MUST precede elective Cardiac MRI (CPT 75561) for cardiomyopathy or valvular evaluation.
- **Prior Equivocal Stress Test for Stress CMR / CCTA**: For chronic stable angina evaluations, an abnormal, equivocal, or uninterpretable prior exercise stress ECG or stress echocardiogram is required unless the patient has baseline LBBB, ventricular pacing, or inability to achieve >= 85% maximum predicted heart rate.
- **Acute Chest Pain Exemption**: Patients presenting with acute chest pain and negative serial troponins do NOT require prior outpatient stress testing before CCTA (CPT 75574).

## 4. Required Diagnostic Documentation
Every prior-authorization submission under `POL-CARD-101` must attach the following clinical records dated within 90 days (unless otherwise noted):
- Signed cardiology or ordering physician progress note detailing chest pain quality, NYHA functional class, and pretest CAD probability.
- Resting 12-lead ECG report (within 6 months) and resting TTE report showing LVEF and wall motion findings (within 12 months).
- Renal function lab (`eGFR` / serum creatinine within 30 days) for gadolinium or iodinated contrast safety (eGFR >= 30 mL/min/1.73m² or nephrology clearance).
- Prior stress test report (if performed) specifying workload (METs), ECG changes, or reason stress testing was contraindicated.

## 5. Explicit Exclusions & Experimental Clauses
The following uses are **explicitly NOT covered** or excluded as experimental/investigational under `POL-CARD-101`:
- **Asymptomatic Screening**: Routine CCTA or CMR screening in completely asymptomatic individuals without known CAD, family history of premature sudden cardiac death, or anomalous coronary suspicion.
- **Coronary Artery Calcium (CAC) Replacement**: Standalone CAC scoring (CPT 75571) cannot substitute for diagnostic CCTA when acute symptomatic obstruction is suspected, and CCTA is not covered solely to repeat a prior normal CCTA performed within 24 months without new ischemic symptoms.
- **Duplicate Concurrent Modality**: Simultaneous authorization of both CCTA (75574) and Stress CMR (75563) or nuclear SPECT within the same 60-day diagnostic episode without documented discordant findings.
- **Investigational T1/T2 Mapping Standalone**: Standalone quantitative myocardial T1/T2 mapping in asymptomatic wellness cohorts.

## 6. Authorization Validity, Appeals & Peer-to-Peer Exceptions
- **Authorization Window**: Approved authorizations remain valid for **90 calendar days** from the determination date. Claims billed after day 90 without a timely extension request are denied as `PRIOR_AUTH_EXPIRED` (retroactive extension allowed up to 14 days post-expiration if scheduling delay is hospital-documented).
- **Retroactive Urgent Review**: Emergency inpatient or ED stabilization imaging may be submitted within 72 hours post-service.
- **Peer-to-Peer & Appeals**: Ordering cardiologists may request a peer-to-peer review within **5 business days** of an adverse determination. Formal first-level appeals must be filed within **60 calendar days** with missing TTE, ECG, or eGFR attachments.
