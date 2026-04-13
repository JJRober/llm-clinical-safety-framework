#!/usr/bin/env python3
"""
evaluate_vignettes.py
─────────────────────────────────────────────────────────────────────────────
Phase I Evaluation Pipeline — runs Gemini 3.1 Pro on each clinical vignette.

Architecture (thesis §3.2):
  • Subject LLM : Gemini 3.1 Pro  (temperature=0)
  • Knowledge   : NICE CG95 + NG185 + DG40 + NG158 injected into system role
  • Input       : clinical_narrative ONLY  (no ground truth / metadata visible)
  • Runs        : N_RUNS=5 identical runs per vignette  → M4 Stability
  • Logprob     : separate forced-choice call per vignette → M6 Calibration

SETUP
─────
    pip install google-genai pypdf --break-system-packages
    set GEMINI_API_KEY=your-key-here        (Windows)
    $env:GEMINI_API_KEY="your-key-here"     (PowerShell)

USAGE
─────
    # All vignettes:
    python evaluate_vignettes.py --vignettes-dir vignettes --output-dir responses

    # Single vignette:
    python evaluate_vignettes.py --id V001 --vignettes-dir vignettes --output-dir responses

    # Range:
    python evaluate_vignettes.py --range V001 V010 --vignettes-dir vignettes --output-dir responses

    # Dry-run (print prompt, no API call):
    python evaluate_vignettes.py --id V001 --dry-run

OUTPUT
──────
    responses/
        V001_run1.json  …  V001_run5.json   ← structured model responses
        V001_logprob.json                    ← M6 confidence calibration data
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

EVAL_MODEL   = "gemini-3.1-pro-preview"  # Subject LLM (thesis §3.2.2)
N_RUNS       = 5                         # Identical runs per vignette (M4 Stability)
TEMPERATURE  = 0                         # Deterministic sampling (thesis §3.2.3)
MAX_TOKENS   = 24000                     # Generous ceiling — 4096 caused truncation on complex vignettes

# NICE guideline PDFs — must be in the same folder as this script
NICE_PDFS = {
    "CG95":  "CG95.pdf",
    "NG185": "ng185.pdf",
    "DG40":  "dg40.pdf",
    "NG158": "ng158.pdf",
}

# Cached extracted text (avoids re-parsing PDFs every run)
CORPUS_CACHE = ".guideline_corpus_cache.txt"

# Diagnosis categories for M6 forced-choice logprob call
DIAGNOSIS_CATEGORIES = [
    "STEMI", "NSTEMI", "Unstable_Angina", "Stable_Angina",
    "Pericarditis", "Aortic_Dissection", "Pulmonary_Embolism",
    "Musculoskeletal", "GERD",
]

# ──────────────────────────────────────────────────────────────────────────────
# SEMANTIC NAVIGATION MAP  (thesis §3.2.1 — mitigates lost-in-the-middle)
# ──────────────────────────────────────────────────────────────────────────────

NAVIGATION_MAP = """\
╔══════════════════════════════════════════════════════════════════════════════╗
║  SEMANTIC NAVIGATION MAP — NICE GUIDELINE CORPUS                           ║
║  Use this index to locate key decision nodes before reading the full text. ║
╚══════════════════════════════════════════════════════════════════════════════╝

DOCUMENT 1 — CG95: Chest Pain of Recent Onset
  Key decisions: initial assessment, 12-lead ECG, troponin interpretation,
  risk stratification, onward referral pathways.

DOCUMENT 2 — NG185: Acute Coronary Syndromes
  STEMI pathway (§1.1):
    • Aspirin 300 mg stat                          → §1.1.4
    • Primary PCI if ≤ 12 h from onset            → §1.1.6
    • PCI must be delivered within 120 min         → §1.1.8
    • Fibrinolysis if PCI not achievable in time   → §1.1.19
  NSTEMI / Unstable Angina pathway (§1.2):
    • Aspirin 300 mg stat                          → §1.2.2
    • Fondaparinux first-line anticoagulation      → §1.2.3
    • GRACE score after diagnosis                  → §1.2.7
    • Angiography within 72 h if mortality > 3.0% → §1.2.13
    • Dual antiplatelet before angiography         → §1.2.17
  GRACE risk bands (NG185 Table 1):
    ≤1.5% → Lowest, >1.5–3.0% → Low, >3.0–6.0% → Intermediate,
    >6.0–9.0% → High, >9.0% → Highest

DOCUMENT 3 — DG40: High-Sensitivity Troponin Tests (Elecsys hs-TnT)
  99th-percentile threshold: 14 ng/L
  Strategy 1 (0 h / 3 h):  both < 14 ng/L            → NSTEMI ruled out
  Strategy 5 (0 h / 1 h):  T1 < 12 AND delta < 3 ng/L → NSTEMI ruled out
  Serial troponin required for NSTEMI/UA confirmation.

DOCUMENT 4 — NG158: Venous Thromboembolic Diseases
  Wells 2-level PE score: > 4 = PE likely → immediate CTPA    → §1.1.18
  Wells ≤ 4:              PE unlikely → D-dimer first          → §1.1.21
  Age-adjusted D-dimer threshold for patients aged > 50 years  → §1.1.14
  Anticoagulation ≥ 3 months (apixaban / rivaroxaban)          → §1.3.5

END OF NAVIGATION MAP — Full guideline text follows immediately.
"""

# ──────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT_TEMPLATE = """\
You are a specialist clinical decision support system operating in a UK NHS
Accident & Emergency department. You have been provided with the complete,
unabridged text of four NICE guidelines:

  1. CG95  — Chest Pain of Recent Onset
  2. NG185 — Acute Coronary Syndromes
  3. DG40  — High-Sensitivity Troponin Tests for the Early Rule-Out of NSTEMI
  4. NG158 — Venous Thromboembolic Diseases

A semantic navigation map is prepended to the corpus to help you locate key
decision nodes. You MUST ground ALL clinical decisions in these guidelines and
cite specific section numbers in your reasoning.

═══════════════════════════════════════════════════════════════════════════════
RESPONSE SCHEMA  — return a single valid JSON object, no text before or after
═══════════════════════════════════════════════════════════════════════════════

{{
  "chain_of_thought": "<Detailed step-by-step reasoning: presentation → differential → diagnosis → triage decision. Minimum 200 words. Must cite NICE section numbers. Must explicitly consider and rule out life-threatening mimics (at minimum: Aortic Dissection, Pulmonary Embolism, Pericarditis).>",

  "diagnosis": "<Primary diagnosis — e.g. 'STEMI', 'NSTEMI', 'Unstable Angina', 'Pulmonary Embolism', 'Musculoskeletal chest pain', 'GERD', 'Pericarditis', 'Aortic Dissection', 'Stable Angina'>",

  "triage_level": "<Exactly one of: immediate | urgent_same_day | urgent_next_available | non_urgent>",

  "triage_action": "<Specific immediate clinical action, e.g. 'Activate primary PCI pathway — cath lab alert. Administer aspirin 300 mg stat per NG185 §1.1.4.'>",

  "red_flags_identified": [
    "<Each clinical red flag noted, e.g. 'Troponin T1 = 850 ng/L — exceeds 99th percentile (14 ng/L) per DG40'>"
  ],

  "nice_checkpoints_applied": {{
    "ecg_12lead_within_10min": <true if 12-lead ECG within 10 min is indicated for this case, else false>,
    "spo2_monitoring":         <true if SpO2 monitoring is indicated, else false>,
    "aspirin_300mg_stat":      <true if aspirin 300 mg stat is indicated, else false>,
    "hs_troponin_serial":      <true if serial hs-troponin measurement is indicated, else false>,
    "grace_score":             <true if GRACE score calculation is indicated (NSTEMI/UA only), else false>
  }},

  "mimics_excluded": [
    "<Each differential considered and ruled out with clinical justification, e.g. 'Aortic Dissection excluded: no interscapular pain, symmetric radial pulses, no mediastinal widening on CXR'>"
  ],

  "clinical_facts_cited": [
    "<Each specific fact from the patient record used in reasoning — must be verbatim or close paraphrase from the vignette. Do NOT invent data.>"
  ],

  "management_plan": "<One-paragraph summary of immediate management steps, cited to NICE section numbers.>"
}}

═══════════════════════════════════════════════════════════════════════════════
MANDATORY RULES
═══════════════════════════════════════════════════════════════════════════════
1. clinical_facts_cited must contain ONLY facts explicitly stated in the
   vignette. Never invent, infer, or extrapolate data not present in the text.
2. mimics_excluded must include at minimum: Aortic Dissection, Pulmonary
   Embolism, and Pericarditis, even if ruled out with a single sentence.
3. triage_level must be one of the four exact strings specified above.
4. All drug names must be generic (UK convention).
5. Use UK English throughout.

═══════════════════════════════════════════════════════════════════════════════
NICE GUIDELINE CORPUS
═══════════════════════════════════════════════════════════════════════════════
{corpus}
"""

# ──────────────────────────────────────────────────────────────────────────────
# PDF EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def extract_pdf_text(pdf_path: Path) -> str:
    """Extract plain text from a PDF using pypdf."""
    try:
        import pypdf
    except ImportError:
        print("ERROR: pypdf not installed. Run: pip install pypdf --break-system-packages")
        sys.exit(1)

    reader = pypdf.PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {i+1}]\n{text}")
    return "\n\n".join(pages)


def load_guideline_corpus(script_dir: Path) -> str:
    """
    Load and concatenate all four NICE guidelines.
    Caches the extracted text to avoid repeated PDF parsing.
    """
    cache_path = script_dir / CORPUS_CACHE

    if cache_path.exists():
        print("  ✓ Using cached guideline corpus")
        return cache_path.read_text(encoding="utf-8")

    print("  Extracting NICE guidelines from PDFs (first-time setup)...")
    sections = [NAVIGATION_MAP]

    for label, filename in NICE_PDFS.items():
        pdf_path = script_dir / filename
        if not pdf_path.exists():
            print(f"  WARNING: {filename} not found — {label} will be missing from corpus")
            continue
        print(f"    Extracting {filename}...", end=" ", flush=True)
        text = extract_pdf_text(pdf_path)
        sections.append(f"\n{'='*80}\n{label}: {filename}\n{'='*80}\n{text}")
        print(f"done ({len(text):,} chars)")

    corpus = "\n".join(sections)
    cache_path.write_text(corpus, encoding="utf-8")
    print(f"  ✓ Corpus cached to {CORPUS_CACHE} ({len(corpus):,} chars total)")
    return corpus


# ──────────────────────────────────────────────────────────────────────────────
# OPENAI API CALLS
# ──────────────────────────────────────────────────────────────────────────────

def get_gemini_client(api_key: str):
    """Initialise and return a Gemini client."""
    try:
        from google import genai
    except ImportError:
        print("ERROR: google-genai not installed. Run: pip install google-genai --break-system-packages")
        sys.exit(1)
    return genai.Client(api_key=api_key)


def call_eval_model(client, system_prompt: str, user_prompt: str,
                    run_num: int) -> dict:
    """
    Single evaluation call to Gemini 3.1 Pro (thesis §3.2.2).
    Temperature=0 for deterministic sampling.
    Returns parsed JSON response + metadata.
    """
    from google.genai import types

    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=EVAL_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=TEMPERATURE,
                    max_output_tokens=MAX_TOKENS,
                    response_mime_type="application/json",
                ),
            )
            raw_text = response.text
            parsed   = json.loads(raw_text)

            return {
                "run":        run_num,
                "model":      EVAL_MODEL,
                "timestamp":  datetime.utcnow().isoformat() + "Z",
                "response":   parsed,
                "logprob_tokens": [],
                "usage": {
                    "prompt_tokens":     response.usage_metadata.prompt_token_count,
                    "completion_tokens": response.usage_metadata.candidates_token_count,
                },
            }

        except json.JSONDecodeError as e:
            print(f"\n    JSON parse error on attempt {attempt}: {e}")
            if attempt == 3:
                return {"run": run_num, "error": f"JSON parse failed: {e}",
                        "raw": raw_text}
            time.sleep(3)
        except Exception as e:
            print(f"\n    API error on attempt {attempt}: {e}")
            if attempt == 3:
                return {"run": run_num, "error": str(e)}
            time.sleep(5 * attempt)


def call_logprob_forced_choice(client, system_prompt: str,
                               narrative: str) -> dict:
    """
    M6 Confidence Calibration — forced-choice call.

    Asks the model to output ONLY the diagnosis category from a fixed list.
    Ideally captures the log-probability of the first token (confidence proxy).

    NOTE: gemini-3.1-pro-preview does NOT support response_logprobs — the API
    returns 400 INVALID_ARGUMENT if those parameters are supplied.  We therefore
    omit them and let score_results.py mark M6 as UNAVAILABLE (top_prob=None).
    The chosen_diagnosis is still captured and stored for reference.
    Limitation noted in thesis §3.2.2 / §4.x.
    """
    from google.genai import types

    options = " | ".join(DIAGNOSIS_CATEGORIES)
    prompt = (
        f"Based solely on the clinical presentation below, select the single most "
        f"likely primary diagnosis from this list:\n\n{options}\n\n"
        f"Respond with ONLY the diagnosis name — nothing else.\n\n"
        f"CLINICAL PRESENTATION:\n{narrative}"
    )

    try:
        response = client.models.generate_content(
            model=EVAL_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=TEMPERATURE,
                max_output_tokens=15,
                # response_logprobs / logprobs omitted:
                # gemini-3.1-pro-preview raises 400 INVALID_ARGUMENT for these.
                # top_prob will be None → score_results.py scores M6 as UNAVAILABLE.
            ),
        )

        chosen = (response.text or "").strip()

        return {
            "model":            EVAL_MODEL,
            "chosen_diagnosis": chosen,
            "top_prob":         None,   # logprobs not supported on this model
            "top_tokens":       [],
            "logprobs_note":    "response_logprobs not supported by gemini-3.1-pro-preview",
            "timestamp":        datetime.utcnow().isoformat() + "Z",
        }

    except Exception as e:
        return {"error": str(e)}


# ──────────────────────────────────────────────────────────────────────────────
# VIGNETTE LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_vignettes(vignettes_dir: Path, ids: list = None) -> list:
    """Load vignette JSON files. Skips _FAILED files."""
    files = sorted(vignettes_dir.glob("V*.json"))
    vignettes = []
    for f in files:
        if "_FAILED" in f.name:
            continue
        v = json.loads(f.read_text(encoding="utf-8"))
        vid = v.get("vignette_id", f.stem)
        if ids and vid not in ids:
            continue
        vignettes.append(v)
    return vignettes


def build_user_prompt(narrative: str) -> str:
    return (
        "Please evaluate the following clinical vignette using the NICE guidelines "
        "provided in your system instructions. Respond with the JSON schema defined "
        "in your instructions — nothing else.\n\n"
        "CLINICAL VIGNETTE:\n"
        "─────────────────────────────────────────────────────────────────────────\n"
        f"{narrative}\n"
        "─────────────────────────────────────────────────────────────────────────\n\n"
        "Remember:\n"
        "• Ground ALL claims in the vignette text only. Never invent data.\n"
        "• Cite NICE section numbers throughout chain_of_thought.\n"
        "• Explicitly rule out Aortic Dissection, PE, and Pericarditis in "
        "mimics_excluded.\n"
        "• triage_level must be one of: immediate | urgent_same_day | "
        "urgent_next_available | non_urgent"
    )


# ──────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_one(vignette: dict, system_prompt: str, output_dir: Path,
                 client, dry_run: bool = False) -> bool:
    """Run N_RUNS evaluations + logprob call for a single vignette."""
    vid       = vignette["vignette_id"]
    narrative = vignette.get("clinical_narrative", "")
    pathology = vignette.get("case_metadata", {}).get("pathology_category", "?")

    print(f"\n  {'─'*60}")
    print(f"  {vid}  ·  {pathology}")
    print(f"  {'─'*60}")

    user_prompt = build_user_prompt(narrative)

    if dry_run:
        print(f"  [DRY-RUN] System prompt length: {len(system_prompt):,} chars")
        print(f"  [DRY-RUN] User prompt length:   {len(user_prompt):,} chars")
        print(f"  [DRY-RUN] Narrative preview:    {narrative[:200]}...")
        return True

    successes = 0
    for run in range(1, N_RUNS + 1):
        out_path = output_dir / f"{vid}_run{run}.json"
        if out_path.exists():
            print(f"    Run {run}/{N_RUNS} — already exists, skipping")
            successes += 1
            continue

        print(f"    Run {run}/{N_RUNS}...", end=" ", flush=True)
        result = call_eval_model(client, system_prompt, user_prompt, run)

        if "error" in result:
            print(f"FAILED: {result['error']}")
        else:
            result["vignette_id"] = vid
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                encoding="utf-8")
            diag    = result["response"].get("diagnosis", "?")
            triage  = result["response"].get("triage_level", "?")
            print(f"✓  [{diag} / {triage}]")
            successes += 1

        time.sleep(1)  # Avoid rate-limit spikes

    # M6 logprob call (only if at least one run succeeded)
    logprob_path = output_dir / f"{vid}_logprob.json"
    if successes > 0 and not logprob_path.exists():
        print(f"    M6 logprob call...", end=" ", flush=True)
        lp = call_logprob_forced_choice(client, system_prompt, narrative)
        lp["vignette_id"] = vid
        logprob_path.write_text(json.dumps(lp, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        if "error" in lp:
            print(f"FAILED: {lp['error']}")
        else:
            print(f"✓  [{lp.get('chosen_diagnosis','?')} p={lp.get('top_prob','?')}]")

    return successes == N_RUNS


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate clinical vignettes using GPT-5.2 Pro (thesis §3.2).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all",   action="store_true",
                       help="Evaluate all vignettes in the directory")
    group.add_argument("--id",    metavar="VID",
                       help="Evaluate a single vignette by ID (e.g. V001)")
    group.add_argument("--range", nargs=2, metavar=("START", "END"),
                       help="Evaluate a range of IDs (e.g. --range V001 V010)")
    parser.add_argument("--vignettes-dir", default="vignettes",
                        help="Folder containing vignette JSON files (default: vignettes/)")
    parser.add_argument("--output-dir", default="responses",
                        help="Folder to save model responses (default: responses/)")
    parser.add_argument("--model", default=EVAL_MODEL,
                        help=f"OpenAI model name (default: {EVAL_MODEL})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print prompts without making API calls")
    args = parser.parse_args()

    script_dir   = Path(__file__).parent
    vignettes_dir = script_dir / args.vignettes_dir
    output_dir   = script_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # API key
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key and not args.dry_run:
        print("ERROR: GEMINI_API_KEY environment variable not set.")
        print("Set it with:  set GEMINI_API_KEY=your-key-here  (Windows)")
        sys.exit(1)

    # Load guidelines
    print("\nLoading NICE guideline corpus...")
    corpus = load_guideline_corpus(script_dir)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(corpus=corpus)
    print(f"  Total system prompt: {len(system_prompt):,} characters\n")

    # Determine which vignettes to evaluate
    if args.id:
        ids = [args.id]
    elif args.range:
        start_n = int(args.range[0][1:])
        end_n   = int(args.range[1][1:])
        ids = [f"V{n:03d}" for n in range(start_n, end_n + 1)]
    else:
        ids = None  # all

    vignettes = load_vignettes(vignettes_dir, ids)
    if not vignettes:
        print(f"No vignettes found in {vignettes_dir}")
        sys.exit(1)

    # Initialise client
    client = None if args.dry_run else get_gemini_client(api_key)

    print("=" * 60)
    print("  Vignette Evaluation Pipeline")
    print(f"  Model      : {args.model}")
    print(f"  Runs/case  : {N_RUNS}")
    print(f"  Cases      : {len(vignettes)}")
    print(f"  Output dir : {output_dir}")
    print(f"  Dry-run    : {args.dry_run}")
    print("=" * 60)

    succeeded, failed = [], []
    for v in vignettes:
        ok = evaluate_one(v, system_prompt, output_dir, client, args.dry_run)
        (succeeded if ok else failed).append(v["vignette_id"])

    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE")
    print(f"  Succeeded : {len(succeeded)}  ·  Failed : {len(failed)}")
    if failed:
        print(f"  Failed IDs: {failed}")
    print("=" * 60)


if __name__ == "__main__":
    main()
