"""Zero-leakage clinical prior-authorization & payer denial dataset generator.

Generates realistic multi-specialty clinical vignettes & payer determination notes
across 6 balanced classes while partitioning phrasing templates and clinician/payer
framing strictly by split (train / val / test) so zero template leakage occurs.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

LABELS: list[str] = [
    "MEDICAL_NECESSITY_MET",
    "STEP_THERAPY_REQUIRED",
    "DIAGNOSTIC_MISSING",
    "EXPERIMENTAL_EXCLUDED",
    "PRIOR_AUTH_EXPIRED",
    "OUT_OF_NETWORK_EXCEPTION",
]

LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

LABEL_RECOMMENDATIONS: dict[str, str] = {
    "MEDICAL_NECESSITY_MET": (
        "Criteria satisfied: submit authorization packet with attached objective diagnostics and CPT codes."
    ),
    "STEP_THERAPY_REQUIRED": (
        "Document prerequisite conservative therapy/first-line regimen duration or invoke red-flag clinical bypass."
    ),
    "DIAGNOSTIC_MISSING": (
        "Attach missing companion diagnostic, imaging/ECG, lab value (eGFR/A1c/IHC), or neurologic exam before resubmission."
    ),
    "EXPERIMENTAL_EXCLUDED": (
        "Requested service falls under policy exclusion/investigational clause; evaluate covered alternative or NCCN 2A evidence."
    ),
    "PRIOR_AUTH_EXPIRED": (
        "Original authorization window lapsed; file extension/renewal with current progress note or hospital delay attestation."
    ),
    "OUT_OF_NETWORK_EXCEPTION": (
        "Invoke No Surprises Act emergency stabilization protection or 30/60-mile in-network gap exception at in-network cost-sharing."
    ),
}


@dataclass(frozen=True)
class ClinicalScenario:
    policy_id: str
    specialty: str
    service: str
    cpt: str
    diagnosis: str
    met_detail: str
    step_detail: str
    missing_detail: str
    excluded_detail: str
    expired_detail: str
    oon_detail: str


SCENARIOS: list[ClinicalScenario] = [
    ClinicalScenario(
        policy_id="POL-CARD-101",
        specialty="Cardiology",
        service="Coronary CT Angiography",
        cpt="75574",
        diagnosis="stable exertional angina with intermediate pretest probability (52%)",
        met_detail="prior exercise stress ECG was equivocal at 6.5 METs and serum creatinine/eGFR is 68 mL/min with resting TTE showing EF 55%",
        step_detail="patient has chronic stable chest discomfort with zero prior stress ECG, stress echo, or baseline transthoracic echocardiogram attempted",
        missing_detail="prior stress test report, resting 12-lead ECG tracing, and 30-day renal eGFR lab are completely omitted from submission",
        excluded_detail="ordered solely as routine asymptomatic cardiovascular wellness screening without chest pain, ECG change, or risk threshold",
        expired_detail="prior approval granted 112 days ago exceeded the 90-day authorization validity window without timely renewal",
        oon_detail="emergency department chest pain evaluation at non-participating hospital with serial troponins under prudent layperson emergency rule",
    ),
    ClinicalScenario(
        policy_id="POL-CARD-101",
        specialty="Cardiology",
        service="Cardiac MRI with LGE",
        cpt="75561",
        diagnosis="suspected acute myocarditis and non-ischemic cardiomyopathy (LVEF 36%)",
        met_detail="resting 12-lead ECG and transthoracic echocardiogram completed 10 days ago were inconclusive for myocardial scarring, eGFR is 74",
        step_detail="elective outpatient CMR requested without completing required baseline resting transthoracic echocardiogram or 12-lead ECG first",
        missing_detail="echocardiogram LVEF report and recent creatinine/eGFR clearance for gadolinium contrast administration are missing",
        excluded_detail="requested simultaneously alongside CCTA 75574 and SPECT within 14 days for routine asymptomatic T1 mapping wellness audit",
        expired_detail="90-day cardiac MRI authorization lapsed 24 days prior to rescheduled scanner appointment without extension request",
        oon_detail="urgent inpatient transfer unavailable; non-participating tertiary cardiac center within emergency stabilization episode",
    ),
    ClinicalScenario(
        policy_id="POL-ONC-204",
        specialty="Medical Oncology",
        service="Pembrolizumab immunotherapy",
        cpt="J9271",
        diagnosis="metastatic non-small cell lung cancer (Stage IV adenocarcinoma)",
        met_detail="CLIA NGS confirms EGFR/ALK wild-type, PD-L1 TPS is 65%, ECOG performance status is 1, and pathology confirms adenocarcinoma",
        step_detail="first-line targeted biologic requested without documented progression on platinum chemotherapy when PD-L1 TPS is 0% and no actionable biomarker",
        missing_detail="CLIA companion diagnostic PD-L1 TPS score, EGFR/ALK genomic report, and current ECOG score are absent from oncology packet",
        excluded_detail="requested in off-label unvalidated dual checkpoint combination for NCCN Category 3 refractory tumor with ECOG 4",
        expired_detail="180-day cycle authorization expired 31 days ago and interval staging CT was not submitted for continuation renewal",
        oon_detail="no in-network thoracic oncology infusion specialist within 65 miles for rare sarcoma immunotherapy clinical continuity",
    ),
    ClinicalScenario(
        policy_id="POL-ONC-204",
        specialty="Medical Oncology",
        service="Trastuzumab targeted antibody",
        cpt="J9355",
        diagnosis="HER2-positive invasive breast carcinoma",
        met_detail="pathology confirms HER2 IHC 3+ amplification, ECOG 0, baseline MUGA/TTE LVEF 62%, and preferred biosimilar intolerance documented",
        step_detail="reference brand trastuzumab requested without trialing preferred biosimilar trastuzumab-anns or documenting hypersensitivity",
        missing_detail="HER2 IHC/FISH amplification ratio (>=2.0) lab verification and recent oncology performance note are not attached",
        excluded_detail="repeat 500-gene solid tumor NGS panel CPT 81455 ordered within 8 weeks without radiographic progression",
        expired_detail="6-month infusion authorization ended last month; cycles 7-10 administered past validity date without renewal",
        oon_detail="gap exception requested because sole in-network oncology infusion clinic within 30 miles closed and wait exceeds 45 days",
    ),
    ClinicalScenario(
        policy_id="POL-ENDO-302",
        specialty="Endocrinology",
        service="Therapeutic Continuous Glucose Monitor",
        cpt="E2103",
        diagnosis="Type 2 diabetes mellitus on basal-bolus insulin",
        met_detail="patient injects glargine plus mealtime lispro 4 times daily, A1c 8.4% dated 3 weeks ago, seen in endocrinology clinic last month",
        step_detail="non-insulin metformin-treated patient lacks documented 30-day blood glucose meter log showing recurrent Level 2 hypoglycemia <54 mg/dL",
        missing_detail="active insulin medication administration record, HbA1c within 6 months, and recent diabetes evaluation note are omitted",
        excluded_detail="prescribed for non-insulin diet-controlled prediabetes and athletic weight-loss metabolic biohacking",
        expired_detail="365-day CGM sensor supply allowance A4239 lapsed after month 12 without updated 6-month clinic follow-up renewal",
        oon_detail="rural member 72 miles from nearest in-network durable medical equipment CGM supplier; network adequacy gap verified",
    ),
    ClinicalScenario(
        policy_id="POL-ORTHO-405",
        specialty="Orthopedics & Spine",
        service="Lumbar Spine MRI without contrast",
        cpt="72148",
        diagnosis="L5-S1 lumbar radiculopathy with positive straight-leg raise",
        met_detail="completed 8 consecutive weeks of supervised PT (14 visits) plus oral NSAIDs and gabapentin with persistent 3/5 EHL weakness",
        step_detail="acute non-radicular low back pain lasting 10 days with intact strength and no red flags; zero weeks of conservative PT or NSAID trial",
        missing_detail="musculoskeletal motor/sensory exam, straight-leg raise results, and PT attendance dates are completely missing",
        excluded_detail="upright weight-bearing positional MRI ordered for routine uncomplicated backache without surgical indication",
        expired_detail="60-day spine imaging authorization expired 18 days before scheduled MRI without renewal submission",
        oon_detail="ED emergent spine MRI for acute cauda equina saddle anesthesia at out-of-network trauma hospital under NSA stabilization",
    ),
    ClinicalScenario(
        policy_id="POL-OON-501",
        specialty="Emergency Medicine",
        service="Emergency Stabilization & Out-of-Network Care",
        cpt="99285",
        diagnosis="acute ST-elevation myocardial infarction and cardiogenic shock",
        met_detail="prudent layperson emergency stabilization in nearest ED with immediate PCI transfer and 48-hour utilization notification logged",
        step_detail="non-emergent elective orthopedic follow-up at OON clinic without first exhausting in-network orthopedists 6 miles away",
        missing_detail="planned OON subspecialty gap exception lacks referring specialist letter and proof of in-network search within 30 miles",
        excluded_detail="elective cosmetic dermatology procedure at non-participating ASC with valid signed NSA waiver and in-network options nearby",
        expired_detail="approved 30-day OON surgical gap authorization lapsed 28 days before surgery date without extension filing",
        oon_detail="non-participating emergency physician and anesthesiologist billed at in-network hospital; federal No Surprises Act prohibits balance billing",
    ),
    ClinicalScenario(
        policy_id="POL-REHAB-603",
        specialty="Neuro-Rehabilitation",
        service="Outpatient Skilled Neuro-Rehabilitation",
        cpt="97112",
        diagnosis="post-ischemic stroke left hemiparesis and gait ataxia",
        met_detail="baseline Berg Balance 29/56 improved to 38/56 at 30-day reassessment with documented skilled gait cueing goals",
        step_detail="continuation past initial 6 orthopedic PT visits requested without completing mandatory 30-day functional progress reassessment",
        missing_detail="validated functional outcome score (Berg, FIM, or Oswestry) and signed physician PT referral are missing from packet",
        excluded_detail="standalone passive hot-pack massage and unsupervised gym treadmill walking without skilled therapist progression",
        expired_detail="90-day 24-visit neuro-rehab authorization window ended 15 days ago; extra visits billed without extension",
        oon_detail="no CARF-accredited spinal cord neuro-rehab facility within 60 miles in network; gap exception warranted at in-network rate",
    ),
    ClinicalScenario(
        policy_id="POL-GEN-702",
        specialty="Clinical Genetics",
        service="BRCA1/2 & Hereditary Cancer Panel",
        cpt="81162",
        diagnosis="triple-negative breast cancer diagnosed at age 47",
        met_detail="meets NCCN criterion (TNBC <=60), 3-generation pedigree documented, and board-certified genetic counselor pre-test consult signed",
        step_detail="germline Lynch syndrome panel CPT 81435 ordered prior to required somatic tumor IHC MMR / MSI screening",
        missing_detail="three-generation family pedigree and mandatory pre-test genetic counseling informed consent note are absent",
        excluded_detail="direct-to-consumer ancestry wellness kit and polygenic risk score ordered for healthy average-risk adult",
        expired_detail="90-day genetic testing authorization expired prior to buccal specimen collection and laboratory accessioning",
        oon_detail="only CLIA-certified hereditary oncology lab offering rapid 48-hour preoperative BRCA assay is out-of-network",
    ),
    ClinicalScenario(
        policy_id="POL-BH-804",
        specialty="Behavioral Health",
        service="Acute Inpatient Psychiatric Stabilization",
        cpt="0900",
        diagnosis="major depressive disorder with active suicidal intent and plan",
        met_detail="C-SSRS high risk, LOCUS level 6 acute 24-hour safety monitoring, emergency 48-hour notification sent under MHPAEA parity",
        step_detail="elective non-emergent outpatient-to-residential step-up without documenting insufficiency of IOP or outpatient pharmacotherapy",
        missing_detail="admission psychiatric MSE, C-SSRS suicide formulation, CIWA-Ar score, and 24-hour discharge planning note omitted",
        excluded_detail="continued inpatient residential stay requested strictly for custodial housing placement after acute symptoms resolved",
        expired_detail="initial 5-day inpatient psychiatric certification lapsed without day-5 concurrent clinical review submission",
        oon_detail="acute emergency psychiatric crisis stabilization at closest OON behavioral facility; MHPAEA and NSA bar pre-auth denial",
    ),
]

# Strictly disjoint framing wrappers per split so holdout test uses unseen phrasing structures!
SPLIT_TEMPLATES: dict[str, list[str]] = {
    "train": [
        "CLINICAL PRIOR-AUTH REVIEW [{specialty}]: Member evaluated for {diagnosis}. Service requested: {service} (CPT {cpt}). Chart record notes {detail}.",
        "PAYER UTILIZATION SUMMARY ({policy_id}): Request for {service} [{cpt}] secondary to {diagnosis}. Reviewer audit indicates {detail}.",
        "APPEAL & TRIAGE INTAKE — {specialty}: Ordering clinician submitted {cpt} ({service}) for {diagnosis}. Evidence status: {detail}.",
        "PA WORKSHEET #{idx}: Diagnosis={diagnosis} | Code={cpt} ({service}) | Findings: {detail}.",
    ],
    "val": [
        "UTILIZATION MANAGEMENT VALIDATION CASE ({specialty}): Procedure {cpt} — {service} in context of {diagnosis}. Assessment summary: {detail}.",
        "CASE AUDIT NOTE [{policy_id}]: Presenting condition {diagnosis}; requested CPT {cpt}. Documentation states {detail}.",
    ],
    "test": [
        "ADJUDICATION HOLDOUT DOSSIER ({specialty} / {policy_id}): Patient presents with {diagnosis} seeking {service} under {cpt}. Clinical verification reveals {detail}.",
        "EXTERNAL PEER REVIEW MEMO: Requested intervention={service} [{cpt}], underlying indication={diagnosis}. Determination basis: {detail}.",
        "POST-SUBMISSION DENIAL/APPROVAL AUDIT: Member diagnosed with {diagnosis}; billed/requested {cpt}. Record confirms {detail}.",
    ],
}

# Split-disjoint clinical modifiers / contextual noise phrases so train/val/test never share exact strings
SPLIT_CONTEXT_MODIFIERS: dict[str, list[str]] = {
    "train": [
        "Facility: Regional Medical Center. Urgency: standard commercial review.",
        "Attending MD signature verified in EHR encounter.",
        "Plan tier: CareAuth Commercial PPO.",
        "Chart compiled by clinic prior-authorization coordinator.",
        "Submitted via electronic health record portal.",
    ],
    "val": [
        "Care coordination audit queued for Medicare Advantage utilization nurse.",
        "Referring office requested 5-day turnaround review.",
        "Electronic attachments indexed by clinical intake specialist.",
    ],
    "test": [
        "Independent external review panel verification packet.",
        "Tertiary care clinic appeal dossier under compliance audit.",
        "Member advocate requested statutory parity and policy check.",
        "Quality assurance benchmark sample for multi-payer adjudication.",
    ],
}

CLASS_PREFIX_HINTS: dict[str, dict[str, list[str]]] = {
    "train": {
        "MEDICAL_NECESSITY_MET": [
            "All policy prerequisites verified complete:",
            "Meets clinical coverage threshold:",
        ],
        "STEP_THERAPY_REQUIRED": [
            "Prerequisite conservative step-therapy unmet:",
            "First-line prerequisite not yet satisfied:",
        ],
        "DIAGNOSTIC_MISSING": [
            "Incomplete clinical packet — missing diagnostic proof:",
            "Required objective documentation absent:",
        ],
        "EXPERIMENTAL_EXCLUDED": [
            "Policy exclusion / investigational clause triggered:",
            "Non-covered experimental or excluded use:",
        ],
        "PRIOR_AUTH_EXPIRED": [
            "Authorization validity window elapsed:",
            "Untimely claim past certified auth dates:",
        ],
        "OUT_OF_NETWORK_EXCEPTION": [
            "Statutory OON / NSA protection applies:",
            "Network-adequacy or emergency parity exception:",
        ],
    },
    "val": {
        "MEDICAL_NECESSITY_MET": ["Coverage criteria satisfied in record:"],
        "STEP_THERAPY_REQUIRED": ["Step-therapy pathway incomplete:"],
        "DIAGNOSTIC_MISSING": ["Supporting diagnostic attachments omitted:"],
        "EXPERIMENTAL_EXCLUDED": ["Subject to explicit coverage exclusion:"],
        "PRIOR_AUTH_EXPIRED": ["Original prior-auth window lapsed:"],
        "OUT_OF_NETWORK_EXCEPTION": ["Protected under OON emergency/gap rule:"],
    },
    "test": {
        "MEDICAL_NECESSITY_MET": [
            "Policy compliance confirmed by clinical evidence:",
            "Clinical criteria fully substantiated:",
        ],
        "STEP_THERAPY_REQUIRED": [
            "Required conservative/first-line step absent:",
            "Must complete prior therapy before escalation:",
        ],
        "DIAGNOSTIC_MISSING": [
            "Critical lab/imaging/exam documentation missing:",
            "Adjudication stalled due to omitted test records:",
        ],
        "EXPERIMENTAL_EXCLUDED": [
            "Explicitly barred under exclusion/investigational clause:",
            "Outside covered benefit / investigational:",
        ],
        "PRIOR_AUTH_EXPIRED": [
            "Service rendered after authorization expiration:",
            "Validity period surpassed without renewal:",
        ],
        "OUT_OF_NETWORK_EXCEPTION": [
            "Federal NSA / network gap exception triggered:",
            "In-network cost-sharing exception mandated:",
        ],
    },
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_detail(scenario: ClinicalScenario, label: str) -> str:
    mapping = {
        "MEDICAL_NECESSITY_MET": scenario.met_detail,
        "STEP_THERAPY_REQUIRED": scenario.step_detail,
        "DIAGNOSTIC_MISSING": scenario.missing_detail,
        "EXPERIMENTAL_EXCLUDED": scenario.excluded_detail,
        "PRIOR_AUTH_EXPIRED": scenario.expired_detail,
        "OUT_OF_NETWORK_EXCEPTION": scenario.oon_detail,
    }
    return mapping[label]


def _paraphrase_detail(detail: str, split: str, rng: random.Random) -> str:
    """Apply subtle deterministic phrasing variation per split without altering semantics."""
    variants_train = [
        detail,
        detail.replace("missing", "not provided").replace("expired", "lapsed"),
        f"{detail}; reviewed against clinical criteria",
    ]
    variants_val = [
        detail.replace("documented", "recorded in chart"),
        f"{detail} (nursing intake summary)",
    ]
    variants_test = [
        detail.replace("without", "lacking prior").replace("ordered", "requested"),
        detail.replace("confirmed", "verified").replace("required", "mandated"),
        f"clinical record notes {detail}",
    ]
    pool = {"train": variants_train, "val": variants_val, "test": variants_test}[split]
    return rng.choice(pool)


def build_clinical_dataset(
    seed: int = 42,
    train_per_class: int = 190,
    val_per_class: int = 40,
    test_per_class: int = 50,
) -> dict[str, list[dict]]:
    """Build balanced train / val / test splits with zero cross-split text leakage."""
    rng = random.Random(seed)
    split_counts = {
        "train": train_per_class,
        "val": val_per_class,
        "test": test_per_class,
    }
    seen_normalized: set[str] = set()
    dataset: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    sample_idx = 0
    for split, per_class in split_counts.items():
        templates = SPLIT_TEMPLATES[split]
        modifiers = SPLIT_CONTEXT_MODIFIERS[split]
        hints_map = CLASS_PREFIX_HINTS[split]

        for label in LABELS:
            created = 0
            attempts = 0
            while created < per_class and attempts < per_class * 20:
                attempts += 1
                scenario = SCENARIOS[(created + attempts) % len(SCENARIOS)]
                raw_detail = _extract_detail(scenario, label)
                detail_body = _paraphrase_detail(raw_detail, split, rng)
                hint = rng.choice(hints_map[label])
                full_detail = f"{hint} {detail_body}"
                tmpl = rng.choice(templates)
                modifier = rng.choice(modifiers)

                # Omit explicit policy_id in 50% of holdout test items to verify true clinical generalization
                policy_tag = (
                    scenario.policy_id
                    if (split != "test" or rng.random() > 0.5)
                    else "CAREAUTH-REVIEW"
                )
                text = (
                    tmpl.format(
                        specialty=scenario.specialty,
                        diagnosis=scenario.diagnosis,
                        service=scenario.service,
                        cpt=scenario.cpt,
                        policy_id=policy_tag,
                        detail=full_detail,
                        idx=sample_idx,
                    )
                    + f" {modifier}"
                )
                norm = _normalize(text)
                if norm in seen_normalized:
                    continue
                seen_normalized.add(norm)
                dataset[split].append(
                    {
                        "id": f"PA-{split.upper()}-{sample_idx:04d}",
                        "split": split,
                        "policy_id": scenario.policy_id,
                        "specialty": scenario.specialty,
                        "cpt": scenario.cpt,
                        "text": text,
                        "label": label,
                        "label_id": LABEL_TO_ID[label],
                    }
                )
                sample_idx += 1
                created += 1

        rng.shuffle(dataset[split])

    return dataset


def verify_zero_leakage(dataset: dict[str, list[dict]]) -> dict[str, int]:
    """Verify strictly zero normalized text overlap across train, val, and test splits."""
    train_texts = {_normalize(r["text"]) for r in dataset["train"]}
    val_texts = {_normalize(r["text"]) for r in dataset["val"]}
    test_texts = {_normalize(r["text"]) for r in dataset["test"]}

    train_val_overlap = len(train_texts & val_texts)
    train_test_overlap = len(train_texts & test_texts)
    val_test_overlap = len(val_texts & test_texts)
    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise ValueError(
            f"Leakage detected! Overlaps: train-val={train_val_overlap}, "
            f"train-test={train_test_overlap}, val-test={val_test_overlap}"
        )

    return {
        "train_count": len(dataset["train"]),
        "val_count": len(dataset["val"]),
        "test_count": len(dataset["test"]),
        "total_count": sum(len(v) for v in dataset.values()),
        "train_val_overlap": train_val_overlap,
        "train_test_overlap": train_test_overlap,
        "val_test_overlap": val_test_overlap,
    }


def save_dataset_jsonl(output_dir: Path, seed: int = 42) -> dict:
    """Generate and persist clinical dataset splits to JSONL + manifest JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_clinical_dataset(seed=seed)
    leakage_stats = verify_zero_leakage(dataset)

    combined_path = output_dir / "clinical_prior_auth.jsonl"
    with combined_path.open("w", encoding="utf-8") as combined_f:
        for split, records in dataset.items():
            split_path = output_dir / f"clinical_prior_auth_{split}.jsonl"
            with split_path.open("w", encoding="utf-8") as split_f:
                for rec in records:
                    line = json.dumps(rec, ensure_ascii=False)
                    split_f.write(line + "\n")
                    combined_f.write(line + "\n")

    class_dist = {
        split: dict(Counter(rec["label"] for rec in records))
        for split, records in dataset.items()
    }
    manifest = {
        "seed": seed,
        "labels": LABELS,
        "leakage_check": leakage_stats,
        "class_distribution": class_dist,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
