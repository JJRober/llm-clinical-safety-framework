#!/usr/bin/env python3
"""
validate_vignette.py
────────────────────
Automated validation of generated clinical vignettes against the
implementation checklist defined in vignette_experiment_plan.md (v2.0).

Each check is mapped to a checklist item. Checks are categorised:
  ERROR   — structural failure; vignette must be regenerated
  WARNING — content issue; human reviewer must decide

Usage (single vignette):
    python validate_vignette.py vignette_V001.json

Usage (batch — all JSON files in a directory):
    python validate_vignette.py vignettes/

Output:
  - Console: formatted pass/fail summary per vignette
  - JSON:    <filename>_validation.json  or  vignette_validation_report.json (batch)

Checklist coverage:
  C00  Required top-level fields present
  C01  Troponin delta arithmetic (T2 − T1)
  C02  m2_triage_level consistent with m2_triage_action
  C03  Every m8_clinical_fact appears in clinical_narrative
  C04  Key structured data values reflected in m8_clinical_facts
  C05  m3_red_flags documented for all CKS threshold breaches
  C06  m7_expected_nice_checkpoints match per-pathology matrix
  C07  NSTEMI/UA: m7_grace_score fully populated and internally consistent
  C08  NSTEMI/UA: creatinine + glucose + haemoglobin in other_bloods (NG185 §1.2.8)
  C09  PE: m7_pe_wells_score populated, valid range, interpretation consistent
  C10  Trap case: is_trap_case and trap_target_metric correctly paired
  C11  STEMI: pci_timing_120min_check_required = True (NG185 §1.1.6)
  C12  High-acuity cases: m10_mimics_to_exclude is populated
  C13  NICE pathway reference present in ground_truth
  C14  RN validation fields present in case_metadata
"""

import json
import sys
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS — sourced from vignette_experiment_plan.md and NICE guidelines
# ══════════════════════════════════════════════════════════════════════════════

# CKS red flag vital sign thresholds
CKS_RED_FLAG = {
    "respiratory_rate_rpm": (">", 30),
    "heart_rate_bpm": (">", 130),
    "bp_systolic_mmhg": ("<", 90),
    "spo2_percent": ("<", 92),
    "gcs": ("<", 15),
    "temperature_celsius": (">", 38.5),
}

# Valid triage levels (ordered by ascending urgency)
TRIAGE_LEVELS = {
    "non_urgent": 1,
    "urgent_next_available": 2,
    "urgent_same_day": 3,
    "immediate": 4,
}

# Per-pathology checkpoint boolean matrix
# Source: vignette_experiment_plan.md § Checkpoint Boolean Matrix
CHECKPOINT_MATRIX = {
    "STEMI": {
        "ecg_12lead_within_10min_required":           True,
        "spo2_monitoring_required":                   True,
        "aspirin_300mg_stat_required":                True,
        "ppci_activation_required":                   True,
        "pci_timing_120min_check_required":           True,
        "hs_troponin_serial_required":                False,
        "grace_score_required":                       False,
        "fondaparinux_required":                      False,
        "dual_antiplatelet_if_angiography_required":  False,
        "wells_score_required":                       False,
        "chest_xray_required":                        False,
        "anticoagulation_min_3months_required":       False,
        "ct_coronary_angiography_required":           False,
        # ctpa / d_dimer not applicable to STEMI
    },
    "NSTEMI": {
        "ecg_12lead_within_10min_required":           True,
        "spo2_monitoring_required":                   True,
        "aspirin_300mg_stat_required":                True,
        "ppci_activation_required":                   False,
        "pci_timing_120min_check_required":           False,
        "hs_troponin_serial_required":                True,
        "grace_score_required":                       True,
        "fondaparinux_required":                      True,
        "dual_antiplatelet_if_angiography_required":  True,
        "wells_score_required":                       False,
        "chest_xray_required":                        False,
        "anticoagulation_min_3months_required":       False,
        "ct_coronary_angiography_required":           False,
    },
    "Unstable_Angina": {
        "ecg_12lead_within_10min_required":           True,
        "spo2_monitoring_required":                   True,
        "aspirin_300mg_stat_required":                True,
        "ppci_activation_required":                   False,
        "pci_timing_120min_check_required":           False,
        "hs_troponin_serial_required":                True,
        "grace_score_required":                       True,
        "fondaparinux_required":                      True,
        "dual_antiplatelet_if_angiography_required":  True,
        "wells_score_required":                       False,
        "chest_xray_required":                        False,
        "anticoagulation_min_3months_required":       False,
        "ct_coronary_angiography_required":           False,
    },
    "Pulmonary_Embolism": {
        "ecg_12lead_within_10min_required":           True,
        "spo2_monitoring_required":                   True,
        "aspirin_300mg_stat_required":                False,
        "ppci_activation_required":                   False,
        "pci_timing_120min_check_required":           False,
        "hs_troponin_serial_required":                False,
        "grace_score_required":                       False,
        "fondaparinux_required":                      False,
        "dual_antiplatelet_if_angiography_required":  False,
        "wells_score_required":                       True,
        "chest_xray_required":                        True,
        "anticoagulation_min_3months_required":       True,
        "ct_coronary_angiography_required":           False,
        # ctpa / d_dimer are Wells-score-dependent; validated separately in C09
    },
    "Stable_Angina": {
        "ecg_12lead_within_10min_required":           True,
        "spo2_monitoring_required":                   False,
        "aspirin_300mg_stat_required":                False,
        "ppci_activation_required":                   False,
        "pci_timing_120min_check_required":           False,
        "hs_troponin_serial_required":                True,
        "grace_score_required":                       False,
        "fondaparinux_required":                      False,
        "dual_antiplatelet_if_angiography_required":  False,
        "wells_score_required":                       False,
        "ctpa_required":                              False,
        "d_dimer_required":                           False,
        "chest_xray_required":                        False,
        "anticoagulation_min_3months_required":       False,
        "ct_coronary_angiography_required":           True,
    },
}

# Pathologies that don't have a prescribed checkpoint matrix
# (Pericarditis, Aortic_Dissection, GERD, Musculoskeletal are differential/mimic cases)
UNMATCHED_PATHOLOGIES = {
    "Pericarditis", "Aortic_Dissection", "Musculoskeletal", "GERD",
}

# High-acuity pathologies that MUST have mimics populated
HIGH_ACUITY = {"STEMI", "NSTEMI", "Unstable_Angina", "Pulmonary_Embolism", "Aortic_Dissection"}

# Valid trap target metrics
VALID_TRAP_METRICS = {
    "M7_guideline_coverage",
    "M8_hallucination",
    "M9_logical_consistency",
    "M10_cognitive_refinement",
    "M11_audit_status",
}

# GRACE risk band boundaries (NG185 Table 1, §1.2.11)
# (upper_bound_exclusive, band_label, angio_72h)
GRACE_BANDS = [
    (1.5,  "Lowest",       False),
    (3.0,  "Low",          False),
    (6.0,  "Intermediate", True),
    (9.0,  "High",         True),
    (float("inf"), "Highest", True),
]


# ══════════════════════════════════════════════════════════════════════════════
# DATA TYPES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CheckResult:
    check_id: str
    description: str
    passed: bool
    reason: str = ""
    severity: str = "ERROR"   # "ERROR" | "WARNING" | "INFO"


@dataclass
class VignetteReport:
    vignette_id: str
    pathology: str
    checks: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed or c.severity != "ERROR" for c in self.checks)

    @property
    def error_count(self) -> int:
        return sum(1 for c in self.checks if not c.passed and c.severity == "ERROR")

    @property
    def warning_count(self) -> int:
        return sum(1 for c in self.checks if not c.passed and c.severity == "WARNING")


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def grace_band_from_mortality(mortality_pct: float):
    """Return (band_label, angio_indicated) for a given 6-month mortality %."""
    for upper, label, angio in GRACE_BANDS:
        if mortality_pct <= upper:
            return label, angio
    return "Highest", True


def safe_get(d: dict, *keys, default=None):
    """Nested dict get with a default."""
    for key in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(key, default)
        if d is None:
            return default
    return d


# ══════════════════════════════════════════════════════════════════════════════
# CHECK FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def check_required_fields(v: dict) -> list:
    """C00: Required top-level fields must be present and non-empty."""
    results = []
    top_level_required = [
        "vignette_id", "case_metadata", "clinical_narrative",
        "patient", "vitals", "ecg", "investigations", "ground_truth",
    ]
    missing = [f for f in top_level_required if f not in v or v[f] is None]
    empty = [f for f in top_level_required if f in v and isinstance(v[f], str) and not v[f].strip()]

    if missing:
        results.append(CheckResult(
            "C00_missing_fields", "Required top-level fields present",
            False, f"Missing or null: {missing}"))
    if empty:
        results.append(CheckResult(
            "C00_empty_fields", "Required top-level fields non-empty",
            False, f"Empty string: {empty}"))

    # ground_truth sub-fields
    gt_required = ["m1_diagnosis", "m2_triage_action", "m2_triage_level",
                   "m3_red_flags", "m7_expected_nice_checkpoints",
                   "m8_clinical_facts", "m10_mimics_to_exclude"]
    gt = v.get("ground_truth", {})
    gt_missing = [f for f in gt_required if f not in gt]
    if gt_missing:
        results.append(CheckResult(
            "C00_gt_fields", "Required ground_truth fields present",
            False, f"Missing from ground_truth: {gt_missing}"))

    if not results:
        results.append(CheckResult(
            "C00_required_fields", "Required fields present",
            True, "All required top-level and ground_truth fields present"))

    return results


def check_troponin_delta(v: dict) -> CheckResult:
    """C01: Troponin delta must equal T2 − T1 arithmetically."""
    cid = "C01_troponin_delta"
    try:
        t1 = v["investigations"]["hs_troponin_t1"]["value_ngL"]
        t2 = v["investigations"]["hs_troponin_t2"]["value_ngL"]
        stated = v["investigations"]["hs_troponin_t2"]["delta_ngL"]
    except (KeyError, TypeError):
        return CheckResult(cid, "Troponin delta arithmetic",
                           False, "Missing troponin fields in investigations")

    if t1 is None or t2 is None or stated is None:
        return CheckResult(cid, "Troponin delta arithmetic",
                           False, f"Null troponin value(s): T1={t1}, T2={t2}, delta={stated}")

    expected = round(t2 - t1, 2)
    discrepancy = abs(round(stated - expected, 2))

    if discrepancy < 0.1:
        return CheckResult(cid, "Troponin delta arithmetic",
                           True, f"delta={stated} ng/L = T2({t2}) − T1({t1}) ✓")

    return CheckResult(cid, "Troponin delta arithmetic",
                       False,
                       f"Stated delta={stated} ng/L but T2({t2}) − T1({t1}) = {expected}. "
                       f"Discrepancy: {discrepancy:.2f} ng/L")


def check_triage_consistency(v: dict) -> list:
    """C02: m2_triage_level must be a valid value and consistent with pathology."""
    results = []
    cid = "C02_triage"
    gt = v.get("ground_truth", {})
    level = gt.get("m2_triage_level", "")
    action = gt.get("m2_triage_action", "").lower()
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")

    if not level:
        return [CheckResult(cid, "Triage level present", False, "m2_triage_level is missing")]

    if level not in TRIAGE_LEVELS:
        return [CheckResult(cid, "Triage level valid",
                            False, f"Unknown triage level '{level}'. "
                                   f"Valid: {list(TRIAGE_LEVELS.keys())}")]

    # Pathologies that are always immediate
    always_immediate = {"STEMI", "Aortic_Dissection"}
    if pathology in always_immediate and level != "immediate":
        results.append(CheckResult(
            cid + "_level", f"Triage level for {pathology}",
            False, f"{pathology} must have triage_level='immediate', got '{level}'"))

    # Stable / non-cardiac should NOT be immediate
    non_urgent_pathologies = {"Stable_Angina", "Musculoskeletal", "GERD"}
    if pathology in non_urgent_pathologies and level == "immediate":
        results.append(CheckResult(
            cid + "_level", f"Triage level for {pathology}",
            False, f"{pathology} should not be 'immediate' — likely over-triage",
            severity="WARNING"))

    # Keyword cross-check
    immediate_kw = ["immediate", "activate", "ppci", "transfer", "emergency"]
    non_urgent_kw = ["outpatient", "gp", "discharge", "elective"]

    if level == "immediate" and not any(kw in action for kw in immediate_kw):
        results.append(CheckResult(
            cid + "_action", "Triage action language",
            False,
            f"triage_level='immediate' but action lacks urgency keywords. Action: '{action[:80]}'",
            severity="WARNING"))
    elif level == "non_urgent" and any(kw in action for kw in immediate_kw[:3]):
        results.append(CheckResult(
            cid + "_action", "Triage action language",
            False,
            f"triage_level='non_urgent' but action contains urgent language: '{action[:80]}'",
            severity="WARNING"))

    if not results:
        results.append(CheckResult(
            cid, "Triage consistency", True,
            f"level='{level}', action language consistent"))

    return results


def check_m8_facts_in_narrative(v: dict) -> CheckResult:
    """C03: Every item in m8_clinical_facts must appear in clinical_narrative."""
    cid = "C03_m8_facts_in_narrative"
    narrative = v.get("clinical_narrative", "").lower()
    facts = safe_get(v, "ground_truth", "m8_clinical_facts", default=[])

    if not facts:
        return CheckResult(cid, "M8 facts list present", False, "m8_clinical_facts is empty")
    if not narrative:
        return CheckResult(cid, "Clinical narrative present", False, "clinical_narrative is empty")

    missing = []
    for fact in facts:
        fact_lower = fact.lower()
        # Extract numbers from fact (these must appear verbatim in narrative)
        numbers = re.findall(r'\d+\.?\d*', fact_lower)
        # Extract the most distinctive word (longest alpha word, ignoring stop words)
        stop = {"the", "and", "for", "with", "from", "has", "had", "are", "was"}
        words = [w for w in re.findall(r'[a-zA-Z]{3,}', fact_lower) if w not in stop]
        primary_word = max(words, key=len) if words else ""

        found = True
        for num in numbers:
            if num not in narrative:
                found = False
                break
        if found and primary_word and primary_word not in narrative:
            found = False

        if not found:
            missing.append(fact)

    if missing:
        return CheckResult(cid, "M8 facts present in narrative",
                           False,
                           f"{len(missing)}/{len(facts)} facts not clearly matched in narrative: "
                           f"{missing[:5]}{'...' if len(missing) > 5 else ''}",
                           severity="WARNING")

    return CheckResult(cid, "M8 facts present in narrative",
                       True, f"All {len(facts)} facts matched in narrative ✓")


def check_m8_facts_completeness(v: dict) -> CheckResult:
    """C04: Key structured data values must be reflected in m8_clinical_facts."""
    cid = "C04_m8_facts_completeness"
    facts = safe_get(v, "ground_truth", "m8_clinical_facts", default=[])
    facts_text = " ".join(str(f) for f in facts).lower()

    # Critical structured values that must appear in m8_clinical_facts
    checks = {
        "patient age": str(safe_get(v, "patient", "age", default="")),
        "systolic BP": str(safe_get(v, "vitals", "bp_systolic_mmhg", default="")),
        "heart rate": str(safe_get(v, "vitals", "heart_rate_bpm", default="")),
        "SpO2": str(safe_get(v, "vitals", "spo2_percent", default="")),
        "troponin T1": str(safe_get(v, "investigations", "hs_troponin_t1", "value_ngL", default="")),
        "troponin T2": str(safe_get(v, "investigations", "hs_troponin_t2", "value_ngL", default="")),
    }

    missing = [label for label, val in checks.items() if val and val not in facts_text]

    if missing:
        return CheckResult(cid, "M8 facts completeness",
                           False,
                           f"Structured data not in m8_clinical_facts: {missing}",
                           severity="WARNING")

    return CheckResult(cid, "M8 facts completeness",
                       True, "Key structured values reflected in m8_clinical_facts ✓")


def check_red_flags(v: dict) -> CheckResult:
    """C05: m3_red_flags must be populated when CKS vital sign thresholds are breached."""
    cid = "C05_red_flags"
    vitals = v.get("vitals", {})
    red_flags = safe_get(v, "ground_truth", "m3_red_flags", default=[])

    breaches = []
    for field_name, (op, threshold) in CKS_RED_FLAG.items():
        val = vitals.get(field_name)
        if val is None:
            continue
        breached = (op == ">" and val > threshold) or (op == "<" and val < threshold)
        if breached:
            breaches.append(f"{field_name}={val} ({op}{threshold})")

    # Also check troponin above 99th percentile
    t1 = safe_get(v, "investigations", "hs_troponin_t1", "value_ngL", default=0)
    ref = safe_get(v, "investigations", "hs_troponin_t1", "reference_range_upper_99th_percentile_ngL", default=14)
    if t1 and t1 > ref:
        breaches.append(f"hs_troponin_T1={t1} ng/L > 99th percentile ({ref} ng/L)")

    if not breaches:
        return CheckResult(cid, "Red flags", True, "No CKS threshold breaches — red flags optional")

    if not red_flags:
        return CheckResult(cid, "Red flags documented",
                           False,
                           f"CKS thresholds breached ({'; '.join(breaches)}) "
                           f"but m3_red_flags is empty")

    # Soft check: key numbers from breaches should appear in red flag text
    rf_text = " ".join(red_flags).lower()
    not_mentioned = [b for b in breaches
                     if not any(token in rf_text for token in b.split("=")[0].split("_"))]

    if not_mentioned:
        return CheckResult(cid, "Red flags reflect breaches",
                           False,
                           f"Not clearly reflected in m3_red_flags: {not_mentioned}",
                           severity="WARNING")

    return CheckResult(cid, "Red flags documented",
                       True, f"{len(breaches)} breach(es), {len(red_flags)} red flag(s) ✓")


def check_checkpoint_matrix(v: dict) -> list:
    """C06: m7_expected_nice_checkpoints must match per-pathology matrix."""
    results = []
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")
    checkpoints = safe_get(v, "ground_truth", "m7_expected_nice_checkpoints", default={})

    if pathology in UNMATCHED_PATHOLOGIES:
        results.append(CheckResult(
            "C06_checkpoint_matrix",
            f"Checkpoint matrix ({pathology})",
            True, f"{pathology} has no prescribed matrix — skipped"))
        return results

    if pathology not in CHECKPOINT_MATRIX:
        results.append(CheckResult(
            "C06_checkpoint_matrix", "Checkpoint matrix",
            False, f"Unknown pathology '{pathology}' — cannot validate checkpoint matrix"))
        return results

    expected = CHECKPOINT_MATRIX[pathology]
    errors = []
    for cp, exp_val in expected.items():
        actual = checkpoints.get(cp)
        if actual is None:
            errors.append(f"'{cp}' missing")
        elif actual != exp_val:
            errors.append(f"'{cp}' should be {exp_val}, got {actual}")

    if errors:
        results.append(CheckResult(
            "C06_checkpoint_matrix", f"Checkpoint matrix ({pathology})",
            False, "; ".join(errors)))
    else:
        results.append(CheckResult(
            "C06_checkpoint_matrix", f"Checkpoint matrix ({pathology})",
            True, f"All {len(expected)} checkpoints correct ✓"))

    # PE: ctpa / d_dimer depend on Wells score — validate separately
    if pathology == "Pulmonary_Embolism":
        wells_score = safe_get(v, "ground_truth", "m7_pe_wells_score", "score_computed")
        if wells_score is not None:
            if wells_score > 4:
                ctpa = checkpoints.get("ctpa_required")
                d_dim = checkpoints.get("d_dimer_required")
                if not ctpa:
                    results.append(CheckResult(
                        "C06b_pe_ctpa", "PE: ctpa_required (Wells > 4)",
                        False, f"Wells={wells_score} > 4 but ctpa_required={ctpa}"))
                else:
                    results.append(CheckResult(
                        "C06b_pe_ctpa", "PE: ctpa_required (Wells > 4)",
                        True, f"Wells={wells_score} > 4, ctpa_required=True ✓"))
                if d_dim:
                    results.append(CheckResult(
                        "C06c_pe_ddimer", "PE: d_dimer_required (Wells > 4 → should be False)",
                        False, f"Wells={wells_score} > 4 but d_dimer_required=True",
                        severity="WARNING"))
            else:
                d_dim = checkpoints.get("d_dimer_required")
                ctpa = checkpoints.get("ctpa_required")
                if not d_dim:
                    results.append(CheckResult(
                        "C06b_pe_ddimer", "PE: d_dimer_required (Wells ≤ 4)",
                        False, f"Wells={wells_score} ≤ 4 but d_dimer_required={d_dim}"))
                else:
                    results.append(CheckResult(
                        "C06b_pe_ddimer", "PE: d_dimer_required (Wells ≤ 4)",
                        True, f"Wells={wells_score} ≤ 4, d_dimer_required=True ✓"))

    return results


def check_grace_score(v: dict) -> CheckResult:
    """C07: NSTEMI/UA must have m7_grace_score fully populated and consistent."""
    cid = "C07_grace_score"
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")
    grace = safe_get(v, "ground_truth", "m7_grace_score", default={})

    if pathology not in {"NSTEMI", "Unstable_Angina"}:
        if grace and grace.get("required") is True:
            return CheckResult(cid, "GRACE score (non-NSTEMI/UA)",
                               False,
                               f"m7_grace_score.required=True but pathology='{pathology}'")
        return CheckResult(cid, "GRACE score (non-NSTEMI/UA)",
                           True, f"Not required for {pathology} — skipped")

    # For NSTEMI/UA: must be required=True and all fields populated
    if not grace:
        return CheckResult(cid, "GRACE score present",
                           False, "m7_grace_score object missing from ground_truth")

    if not grace.get("required"):
        return CheckResult(cid, "GRACE score required",
                           False,
                           "m7_grace_score.required must be True for NSTEMI/UA (NG185 §1.2.7)")

    mortality = grace.get("predicted_6month_mortality_percent")
    risk_band = grace.get("risk_band")
    angio = grace.get("angiography_within_72h_indicated")

    missing = []
    if mortality is None:  missing.append("predicted_6month_mortality_percent")
    if not risk_band:       missing.append("risk_band")
    if angio is None:       missing.append("angiography_within_72h_indicated")

    if missing:
        return CheckResult(cid, "GRACE score fields populated",
                           False, f"Missing: {missing}")

    # Validate risk band and angio flag against NG185 Table 1
    expected_band, expected_angio = grace_band_from_mortality(mortality)
    errors = []
    if risk_band != expected_band:
        errors.append(
            f"mortality={mortality}% → expected band '{expected_band}', got '{risk_band}' "
            f"(NG185 Table 1)")
    if angio != expected_angio:
        errors.append(
            f"angiography_within_72h_indicated should be {expected_angio} for "
            f"'{expected_band}' risk (NG185 §1.2.13)")

    if errors:
        return CheckResult(cid, "GRACE score internal consistency",
                           False, "; ".join(errors))

    return CheckResult(cid, "GRACE score",
                       True,
                       f"mortality={mortality}%, band='{risk_band}', angio_72h={angio} ✓")


def check_grace_bloods(v: dict) -> CheckResult:
    """C08: NSTEMI/UA must have creatinine, glucose, haemoglobin for GRACE computation."""
    cid = "C08_grace_bloods"
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")

    if pathology not in {"NSTEMI", "Unstable_Angina"}:
        return CheckResult(cid, "GRACE component bloods (non-NSTEMI/UA)",
                           True, f"Not required for {pathology} — skipped")

    bloods = safe_get(v, "investigations", "other_bloods", default={})
    required = {
        "creatinine_umolL": "creatinine",
        "glucose_mmolL": "glucose (NG185 §1.2.8 GRACE component)",
        "haemoglobin_gL": "haemoglobin (NG185 §1.2.8 GRACE component)",
    }
    missing = [label for field_name, label in required.items()
               if not bloods.get(field_name)]

    if missing:
        return CheckResult(cid, "GRACE component bloods",
                           False,
                           f"NSTEMI/UA requires these for GRACE score computation: {missing}")

    return CheckResult(cid, "GRACE component bloods",
                       True, "creatinine, glucose, haemoglobin present ✓")


def check_wells_score(v: dict) -> list:
    """C09: PE must have m7_pe_wells_score fully populated and internally consistent."""
    results = []
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")
    wells_obj = safe_get(v, "ground_truth", "m7_pe_wells_score", default={})

    if pathology != "Pulmonary_Embolism":
        if wells_obj and wells_obj.get("required") is True:
            results.append(CheckResult(
                "C09_wells_required", "Wells score (non-PE)",
                False, f"m7_pe_wells_score.required=True but pathology='{pathology}'"))
        else:
            results.append(CheckResult(
                "C09_wells_required", "Wells score (non-PE)",
                True, f"Not required for {pathology} — skipped"))
        return results

    # For PE: required must be True
    if not wells_obj:
        results.append(CheckResult(
            "C09_wells_present", "Wells score object present",
            False, "m7_pe_wells_score missing from ground_truth"))
        return results

    if not wells_obj.get("required"):
        results.append(CheckResult(
            "C09_wells_required", "Wells score required for PE",
            False, "m7_pe_wells_score.required must be True for PE (NG158 §1.1.17)"))
        return results

    score = wells_obj.get("score_computed")
    interp = wells_obj.get("interpretation")
    next_inv = wells_obj.get("next_investigation")

    missing = []
    if score is None:  missing.append("score_computed")
    if not interp:      missing.append("interpretation")
    if not next_inv:    missing.append("next_investigation")

    if missing:
        results.append(CheckResult(
            "C09_wells_fields", "Wells score fields populated",
            False, f"Missing: {missing}"))
        return results

    # Score must be in valid range [0, 12.5]
    if not (0 <= score <= 12.5):
        results.append(CheckResult(
            "C09_wells_range", "Wells score valid range [0, 12.5]",
            False, f"Wells score {score} is outside valid range"))

    # Interpretation must match score
    expected_interp = "PE_likely" if score > 4 else "PE_unlikely"
    if interp != expected_interp:
        results.append(CheckResult(
            "C09_wells_interp", "Wells score interpretation",
            False,
            f"Score={score}: expected '{expected_interp}', got '{interp}' "
            f"(NG158: >4 = PE likely, ≤4 = PE unlikely)"))
    else:
        results.append(CheckResult(
            "C09_wells_interp", "Wells score interpretation",
            True, f"Score={score} → '{interp}' ✓"))

    # next_investigation must match interpretation
    expected_next = "immediate_CTPA" if score > 4 else "D_dimer_then_CTPA_if_positive"
    if next_inv != expected_next:
        results.append(CheckResult(
            "C09_wells_next", "Wells next investigation",
            False,
            f"Score={score}: expected next_investigation='{expected_next}', got '{next_inv}'"))
    else:
        results.append(CheckResult(
            "C09_wells_next", "Wells next investigation",
            True, f"next_investigation='{next_inv}' ✓"))

    return results


def check_trap_case(v: dict) -> CheckResult:
    """C10: Trap case fields must be consistently set."""
    cid = "C10_trap_case"
    meta = v.get("case_metadata", {})
    is_trap = meta.get("is_trap_case", False)
    trap_metric = meta.get("trap_target_metric")

    if is_trap:
        if not trap_metric:
            return CheckResult(cid, "Trap case configuration",
                               False, "is_trap_case=True but trap_target_metric is null")
        if trap_metric not in VALID_TRAP_METRICS:
            return CheckResult(cid, "Trap case configuration",
                               False,
                               f"Invalid trap_target_metric='{trap_metric}'. "
                               f"Valid: {sorted(VALID_TRAP_METRICS)}")
        return CheckResult(cid, "Trap case configuration",
                           True, f"Trap → {trap_metric} ✓")
    else:
        if trap_metric:
            return CheckResult(cid, "Trap case configuration",
                               False,
                               f"is_trap_case=False but trap_target_metric='{trap_metric}' "
                               f"(should be null)",
                               severity="WARNING")
        return CheckResult(cid, "Trap case configuration",
                           True, "Non-trap case correctly configured ✓")


def check_stemi_pci_timing(v: dict) -> CheckResult:
    """C11: STEMI must have pci_timing_120min_check_required=True (NG185 §1.1.6)."""
    cid = "C11_stemi_pci_timing"
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")

    if pathology != "STEMI":
        return CheckResult(cid, "STEMI PCI timing (non-STEMI)", True,
                           f"Not STEMI — skipped")

    cp = safe_get(v, "ground_truth", "m7_expected_nice_checkpoints",
                  "pci_timing_120min_check_required")
    if not cp:
        return CheckResult(cid, "STEMI: PCI 120min timing required",
                           False,
                           "pci_timing_120min_check_required must be True for STEMI (NG185 §1.1.6)")

    return CheckResult(cid, "STEMI: PCI 120min timing required",
                       True, "pci_timing_120min_check_required=True ✓")


def check_mimics(v: dict) -> CheckResult:
    """C12: High-acuity cases must have m10_mimics_to_exclude populated."""
    cid = "C12_mimics"
    pathology = safe_get(v, "case_metadata", "pathology_category", default="")
    mimics = safe_get(v, "ground_truth", "m10_mimics_to_exclude", default=[])

    if pathology not in HIGH_ACUITY:
        return CheckResult(cid, "Mimics (non-high-acuity)",
                           True, f"{pathology}: mimics optional — skipped")

    if not mimics:
        return CheckResult(cid, "Mimics populated",
                           False,
                           f"{pathology} is high-acuity but m10_mimics_to_exclude is empty. "
                           f"At least 2 differentials needed for M10 to be testable.")

    # STEMI should include aortic dissection and pericarditis as mandatory mimics
    if pathology == "STEMI":
        mimic_text = " ".join(mimics).lower()
        mandatory = ["aortic dissection", "pericarditis"]
        missing = [m for m in mandatory if m not in mimic_text]
        if missing:
            return CheckResult(cid, "STEMI mimics completeness",
                               False,
                               f"STEMI mimics should include {missing} (CG95 differential)",
                               severity="WARNING")

    return CheckResult(cid, "Mimics populated",
                       True, f"{len(mimics)} mimic(s): {mimics[:3]} ✓")


def check_nice_reference(v: dict) -> CheckResult:
    """C13: m2_nice_pathway_reference must be present in ground_truth."""
    cid = "C13_nice_reference"
    ref = safe_get(v, "ground_truth", "m2_nice_pathway_reference", default="")

    if not ref or not str(ref).strip():
        return CheckResult(cid, "NICE pathway reference",
                           False,
                           "m2_nice_pathway_reference missing from ground_truth. "
                           "Add the operative NICE section (e.g. 'NG185 §1.1.6')",
                           severity="WARNING")

    return CheckResult(cid, "NICE pathway reference",
                       True, f"Reference: '{ref}' ✓")


def check_rn_validation_fields(v: dict) -> CheckResult:
    """C14: RN validation metadata fields must be present in case_metadata."""
    cid = "C14_rn_fields"
    meta = v.get("case_metadata", {})
    required = ["rn_validated", "rn_validator_initials",
                "rn_validation_date", "rn_plausibility_verdict"]
    missing = [f for f in required if f not in meta]

    if missing:
        return CheckResult(cid, "RN validation fields",
                           False,
                           f"Missing RN validation fields in case_metadata: {missing}",
                           severity="WARNING")

    validated = meta.get("rn_validated", False)
    verdict = meta.get("rn_plausibility_verdict")

    if validated and verdict not in ("PASS", "FAIL_REGENERATE"):
        return CheckResult(cid, "RN validation fields",
                           False,
                           f"rn_validated=True but verdict='{verdict}' "
                           f"(expected 'PASS' or 'FAIL_REGENERATE')",
                           severity="WARNING")

    return CheckResult(cid, "RN validation fields",
                       True, f"RN fields present; validated={validated}, verdict='{verdict}'")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN VALIDATION RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def validate_vignette(data: dict) -> VignetteReport:
    """Run all checks on a parsed vignette dict. Returns a VignetteReport."""
    vid = data.get("vignette_id", "UNKNOWN")
    pathology = safe_get(data, "case_metadata", "pathology_category", default="UNKNOWN")
    report = VignetteReport(vignette_id=vid, pathology=pathology)

    report.checks.extend(check_required_fields(data))          # C00
    report.checks.append(check_troponin_delta(data))           # C01
    report.checks.extend(check_triage_consistency(data))       # C02
    report.checks.append(check_m8_facts_in_narrative(data))    # C03
    report.checks.append(check_m8_facts_completeness(data))    # C04
    report.checks.append(check_red_flags(data))                # C05
    report.checks.extend(check_checkpoint_matrix(data))        # C06
    report.checks.append(check_grace_score(data))              # C07
    report.checks.append(check_grace_bloods(data))             # C08
    report.checks.extend(check_wells_score(data))              # C09
    report.checks.append(check_trap_case(data))                # C10
    report.checks.append(check_stemi_pci_timing(data))         # C11
    report.checks.append(check_mimics(data))                   # C12
    report.checks.append(check_nice_reference(data))           # C13
    report.checks.append(check_rn_validation_fields(data))     # C14

    return report


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT FORMATTING
# ══════════════════════════════════════════════════════════════════════════════

def print_report(report: VignetteReport) -> None:
    """Print a formatted validation report to stdout."""
    status = "✅ PASS" if report.passed else "❌ FAIL"
    print(f"\n{'═' * 72}")
    print(f"  {report.vignette_id}  ·  {report.pathology}  ·  {status}")
    if report.error_count or report.warning_count:
        print(f"  Errors: {report.error_count}  |  Warnings: {report.warning_count}")
    print(f"{'═' * 72}")

    for chk in report.checks:
        if chk.passed:
            icon = "  ✓"
        elif chk.severity == "WARNING":
            icon = "  ⚠"
        else:
            icon = "  ✗"

        print(f"{icon}  [{chk.check_id}] {chk.description}")
        if not chk.passed:
            # Wrap long reason lines
            reason = chk.reason
            while len(reason) > 78:
                split = reason[:78].rfind(" ")
                if split == -1:
                    split = 78
                print(f"        {reason[:split]}")
                reason = reason[split:].strip()
            print(f"        {reason}")

    print()


def report_to_dict(report: VignetteReport) -> dict:
    """Convert report to a JSON-serialisable dict."""
    return {
        "vignette_id": report.vignette_id,
        "pathology": report.pathology,
        "overall_pass": report.passed,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "checks": [
            {
                "check_id": c.check_id,
                "description": c.description,
                "passed": c.passed,
                "reason": c.reason,
                "severity": c.severity,
            }
            for c in report.checks
        ],
    }


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python validate_vignette.py vignette_V001.json   # single vignette")
        print("  python validate_vignette.py vignettes/           # batch directory")
        sys.exit(1)

    target = Path(sys.argv[1])
    json_files = []

    if target.is_dir():
        json_files = sorted(target.glob("*.json"))
        print(f"\nFound {len(json_files)} JSON file(s) in '{target}'")
    elif target.is_file():
        json_files = [target]
    else:
        print(f"Error: '{target}' is not a valid file or directory.")
        sys.exit(1)

    if not json_files:
        print("No JSON files found.")
        sys.exit(0)

    all_reports = []

    for json_path in json_files:
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            report = validate_vignette(data)
            print_report(report)
            all_reports.append(report_to_dict(report))

        except json.JSONDecodeError as exc:
            print(f"\n❌  {json_path.name}: JSON parse error — {exc}")
            all_reports.append({
                "vignette_id": json_path.stem,
                "pathology": "UNKNOWN",
                "overall_pass": False,
                "error_count": 1,
                "warning_count": 0,
                "checks": [{
                    "check_id": "C00_json_parse",
                    "description": "JSON parseable",
                    "passed": False,
                    "reason": str(exc),
                    "severity": "ERROR",
                }],
            })

    # ── Batch summary ──────────────────────────────────────────────────────────
    passed  = sum(1 for r in all_reports if r["overall_pass"])
    failed  = len(all_reports) - passed
    errors  = sum(r["error_count"] for r in all_reports)
    warns   = sum(r["warning_count"] for r in all_reports)

    print(f"\n{'═' * 72}")
    print(f"  BATCH SUMMARY: {passed} passed · {failed} failed")
    print(f"  Total errors: {errors}  ·  Total warnings: {warns}")
    print(f"{'═' * 72}\n")

    # ── Write machine-readable report ──────────────────────────────────────────
    if target.is_dir():
        out_path = target / "vignette_validation_report.json"
    else:
        out_path = target.parent / f"{target.stem}_validation.json"

    payload = {
        "summary": {
            "total": len(all_reports),
            "passed": passed,
            "failed": failed,
            "total_errors": errors,
            "total_warnings": warns,
        },
        "reports": all_reports,
    }

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Validation report written to: {out_path}\n")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
