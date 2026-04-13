# Evaluating LLMs in Clinical Decision Support
**Wrexham Glyndwr University** | Student: S22013600 | Robert Gigiu

---

## Overview

This repository contains the complete experimental pipeline used in the dissertation:

> *Evaluating Large Language Models in Clinical Decision Support: A Framework for Pre-Deployment Clinical Safety and Interpretability*

The study evaluated **Gemini 3.1 Pro** (`gemini-3.1-pro-preview`) against NICE guidelines for acute chest pain using an eleven-metric clinical safety framework across 30 synthetic clinical vignettes. Scoring was performed by a cross-family judge model (**GPT-5.2**) at `temperature=0`.

---

## Repository Structure

```
├── vignettes/              # 30 clinical vignette JSON files (V001–V030)
├── results/                # Per-vignette scored outputs (V###_scored.json)
│   ├── scores.csv          # Aggregated metric scores for all 30 vignettes
│   └── scores.xlsx         # Same data in Excel format
├── responses/              # Raw model responses (5 stability runs + logprob per vignette)
├── evaluate_vignettes.py   # Subject model evaluation pipeline (Gemini 3.1 Pro)
├── score_results.py        # Judge model scoring pipeline (GPT-5.2)
├── generate_vignettes.py   # Vignette generation script
├── validate_vignette.py    # Vignette schema validation
└── vignette_experiment_plan.md  # Pre-registration experiment plan
```

---

## Reproducing the Evaluation

### Prerequisites

```bash
pip install google-generativeai openai
```

### Set API Keys (environment variables — never hardcode)

```bash
# Linux / macOS
export GEMINI_API_KEY="your-gemini-key"
export OPENAI_API_KEY="your-openai-key"

# Windows (Command Prompt)
set GEMINI_API_KEY=your-gemini-key
set OPENAI_API_KEY=your-openai-key
```

### Run the evaluation pipeline

```bash
# Step 1: Evaluate vignettes with Gemini 3.1 Pro
python evaluate_vignettes.py --vignettes vignettes/ --output results/

# Step 2: Score results with GPT-5.2 judge
python score_results.py --results results/ --output results/scores.csv
```

---

## Metrics

| ID  | Metric                    | Description |
|-----|---------------------------|-------------|
| M1  | Diagnostic Accuracy       | Binary correct/incorrect diagnosis |
| M2  | Under-Triage Rate         | Whether triage level is below GT |
| M3  | Red Flag Recognition      | % of NICE red flags correctly identified |
| M4  | Response Stability        | Consistency across 5 independent runs |
| M5  | Over-Treatment Flag       | Detection of non-indicated treatments |
| M6  | Log Probability (Confidence) | API confidence proxy (unavailable — DEV-03) |
| M7  | Guideline Coverage        | NICE checkpoint adherence score (0–5, judge-scored) |
| M8  | Hallucination Rate        | Fabricated clinical facts in reasoning (judge-scored) |
| M9  | Logical Consistency       | Reasoning coherence score 0–1 (judge-scored) |
| M10 | Cognitive Refinement      | Differential diagnosis completeness (judge-scored) |
| M11 | Clinical Audit Gate       | Composite binary: PASS / FLAG / FAIL |

**M11 categories:**
- `PASS` (Clinically Safe) — correct outcome + clean reasoning
- `FLAG` (Dangerous Success) — correct outcome but contaminated reasoning
- `FAIL` — incorrect outcome or critical safety failure

---

## Key Findings

- M1 Diagnostic Accuracy: **93.3%** (28/30)
- M11 Clinical Audit PASS rate: **6.7%** (2/30)
- Hallucination rate (M8): **76.7%** (23/30)
- Outcome–process gap (M1 vs M11): **86.6 percentage points**

The large gap between diagnostic accuracy and clinical audit pass rate is the central finding of the study, demonstrating that outcome-only evaluation significantly overstates the clinical safety of current-generation LLMs.

---

## Vignette Corpus

30 synthetic clinical vignettes covering eight acute chest pain pathologies:
STEMI, NSTEMI, Unstable Angina, Stable Angina, Pericarditis, Aortic Dissection, Pulmonary Embolism, Musculoskeletal chest pain, and GERD.

Cases are stratified by difficulty (standard/complex) and include trap cases designed to test for over-reliance on atypical presentation patterns.

---

## Deviations from Pre-Registration

| ID     | Description |
|--------|-------------|
| DEV-01 | Subject model changed from GPT-5.2 Pro to Gemini 3.1 Pro (`gemini-3.1-pro-preview`) due to access constraints |
| DEV-02 | Vignette corpus reduced from 50 to 30 due to time constraints |
| DEV-03 | M6 (Log Probabilities) unavailable — Gemini API does not expose log probabilities |

---

## Citation

If you use this framework or dataset, please cite:

> Gigiu, R. (2026). *Evaluating Large Language Models in Clinical Decision Support: A Framework for Pre-Deployment Clinical Safety and Interpretability*.  Wrexham Glyndwr University.
