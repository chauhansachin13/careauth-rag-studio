---
policy_id: POL-ONC-204
title: Oncology Targeted Biologics & Biomarker Prerequisite
specialty: Medical Oncology & Precision Medicine
effective_date: 2026-01-01
payer_plan: CareAuth Commercial & Medicare Advantage Clinical Policy
cpt_codes: J9271, J9228, J9355, J9035, 81455, 81445
icd10_examples: C34.90, C50.919, C18.9, C43.9, C64.9
prior_auth_validity_days: 180
appeal_window_days: 60
---

# POL-ONC-204: Oncology Targeted Biologics & Biomarker Prerequisite

## 1. Policy Overview & Covered Codes
This policy governs targeted antineoplastic biologics, immune checkpoint inhibitors, and companion genomic profiling panels:
- **HCPCS J9271**: Pembrolizumab injection (anti-PD-1 checkpoint inhibitor), per 1 mg.
- **HCPCS J9228**: Ipilimumab injection (anti-CTLA-4 antibody), per 1 mg.
- **HCPCS J9355**: Trastuzumab injection (HER2-directed monoclonal antibody), per 10 mg.
- **HCPCS J9035**: Bevacizumab injection (anti-VEGF monoclonal antibody), per 10 mg.
- **CPT 81445 / 81455**: Targeted genomic sequence analysis panel (5–50 genes / >=51 genes) in solid organ neoplasms.

## 2. Medical Necessity Criteria
Targeted oncology biologics are medically necessary when **all** general criteria and biomarker-specific criteria are met:
- **Histologic Confirmation & Staging**: Biopsy-proven malignancy (AJCC staging documented) matching FDA-approved labeling or **NCCN Drugs & Biologics Compendium Category 1 or 2A** recommendation.
- **Functional Performance Status**: Documented ECOG performance status **0, 1, or 2** (or Karnofsky >= 60%) within 30 days of treatment initiation.
- **Biomarker & Companion Diagnostic Alignment**:
  - **Pembrolizumab (J9271)** monotherapy first-line NSCLC requires PD-L1 Tumor Proportion Score (TPS) >= 1% AND absence of actionable EGFR exon 19/21 or ALK rearrangements (unless progression after targeted TKI therapy). For MSI-H/dMMR or TMB-High (>=10 mut/Mb) solid tumors, validated IHC/PCR/NGS confirmation is mandatory.
  - **Trastuzumab (J9355)** requires confirmed **HER2 overexpression/amplification** defined as IHC 3+ OR IHC 2+ with confirmatory FISH/ISH amplification ratio >= 2.0.
  - **Solid Tumor NGS Panel (CPT 81455)** is medically necessary once per metastatic/recurrent diagnosis (Stage IIIB–IV) when multiple actionable biomarkers (EGFR, ALK, ROS1, BRAF, RET, MET, NTRK, KRAS G12C, ERBB2) guide first-line or subsequent therapy selection.

## 3. Step-Therapy & Conservative Prerequisites
- **First-Line vs Second-Line Sequencing**: For metastatic solid tumors without a first-line FDA/NCCN biomarker indication, documented progression, intolerance, or contraindication to at least **one prior line of standard platinum-based or cytotoxic chemotherapy** is required before immunotherapy or anti-VEGF escalation.
- **Biosimilar Preferred Step-Therapy**: Reference biologics (e.g., reference trastuzumab or bevacizumab) require documented clinical intolerance, hypersensitivity, or documented unavailability of preferred biosimilar agents (e.g., trastuzumab-anns / bevacizumab-awwb) unless grandfathered on active maintenance therapy without progression.
- **Biomarker-Before-Biologic Rule**: Targeted kinase inhibitors or checkpoint monotherapy in non-squamous NSCLC cannot be authorized before EGFR/ALK/PD-L1 testing results are finalized (exception: rapidly deteriorating clinical crisis documented by medical oncologist).

## 4. Required Diagnostic Documentation
Submissions under `POL-ONC-204` must include:
- Surgical pathology / cytology report confirming histologic subtype and AJCC stage.
- **Companion Diagnostic / Biomarker Report**: CLIA-certified lab report showing PD-L1 TPS/CPS score, HER2 IHC/FISH, RAS/BRAF mutation status, or MSI-H/TMB-H result.
- Medical oncology consultation note from the past 30 days recording ECOG performance status, weight/BSA dosing calculation, and prior systemic regimens with dates and progression evidence (RECIST imaging).

## 5. Explicit Exclusions & Experimental Clauses
The following requests are **excluded or investigational** under `POL-ONC-204`:
- **Off-Label Unvalidated Combinations**: Use of checkpoint inhibitors or biologics lacking FDA approval AND lacking NCCN Category 1 or 2A support (e.g., NCCN Category 3 or single-case Phase I anecdotal rationale).
- **Dual Checkpoint Blockade Outside Approved Indications**: Concurrent pembrolizumab + ipilimumab outside FDA/NCCN-endorsed regimens (e.g., metastatic melanoma, RCC, NSCLC, mesothelioma, HCC).
- **Repeat Broad NGS Without Progression**: Repeating 500-gene tissue or liquid biopsy NGS (CPT 81455) within 6 months without radiographic disease progression or new resistance-mutation clinical trial eligibility.
- **ECOG 3–4 Poor Performance Status**: Routine initiation of cytotoxic/biologic escalation in ECOG 3–4 patients without documented reversible acute cause.

## 6. Authorization Validity, Appeals & Peer-to-Peer Exceptions
- **Authorization Window**: Approved initial therapy authorizations are valid for **180 calendar days** (up to 6–9 treatment cycles); continuation requires interval staging CT/PET confirming absence of progression. Claims administered past the authorization end date without renewal are denied as `PRIOR_AUTH_EXPIRED`.
- **Expedited 24-Hour Oncology Review**: Urgent oncology requests where treatment delay risks rapid organ compromise receive expedited 24-hour determination.
- **Appeals**: Peer-to-peer consultation with a board-certified medical oncologist is available within **3 business days**; formal appeals with NCCN Category 2A citations or missing biomarker reports must be submitted within **60 calendar days**.
