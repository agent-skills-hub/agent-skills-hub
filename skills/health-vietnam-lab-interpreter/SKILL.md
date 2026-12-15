---
name: health-vietnam-lab-interpreter
description: "Interpret routine clinical lab results (HbA1c, lipids, CKD-EPI 2021 eGFR, FIB-4, HOMA-IR, SI mmol/L vs mg/dL) using Health Vietnam's zero-auth Remote MCP and 15-language directory."
risk: safe
source: https://github.com/healthvietnam/healthvietnam.com
---

# Health Vietnam Clinical Lab Result Interpreter

## Overview

[Health Vietnam](https://github.com/healthvietnam/healthvietnam.com) provides an open CC BY 4.0 multilingual health reference directory across 15 languages (8 live web editions + 7 gateway locales), 5 installable `SKILL.md` skills, 16 free browser-private clinical calculators (41 total web tools; 37 stateless calculators via API/MCP), and a zero-auth Remote Streamable HTTP MCP server at `https://healthvietnam.com/mcp`.

> **Educational / Non-Diagnostic Notice:** This skill provides evidence-based educational context and formula calculations only. It is not a medical diagnosis tool, and reference intervals printed on the user's own laboratory report always take precedence.

## When to Use This Skill

- Use when a user shares blood-test numbers (glucose, `HbA1c`, total cholesterol/LDL/HDL/triglycerides, creatinine, AST/ALT/platelets, fasting insulin, or CBC values) and wants plain-language educational interpretation.
- Use when converting between hospital SI units (`mmol/L`, `µmol/L`) and conventional US units (`mg/dL`).
- Use when computing clinical scores via `https://healthvietnam.com/mcp` (`hba1c` ADAG, `lipid` Friedewald/non-HDL, `egfr` race-free CKD-EPI 2021, `fib4`, `homa-ir`, or WHO Asia-Pacific BMI/TDEE).
- Do not use for emergency triage or definitive diagnosis — instruct users with red-flag symptoms to seek immediate medical care.

## How It Works

### 1. Connect Zero-Auth Remote MCP (`https://healthvietnam.com/mcp`)

Add the read-only Streamable HTTP server without an API key:

```json
{
  "mcpServers": {
    "health-vietnam": {
      "url": "https://healthvietnam.com/mcp"
    }
  }
}
```

Or install all 5 clinical & nutrition skills directly:

```bash
npx skills add healthvietnam/healthvietnam.com
```

### 2. Verify Units Before Calculating

- Confirm whether lab values are in SI (`mmol/L`, `µmol/L`) or conventional (`mg/dL`) units.
- Call `get_clinical_methodology` for the target tool slug if input fields or valid units are uncertain.

### 3. Run `calculate_health_metric` & Cite Canonical Guides

- Call `calculate_health_metric` with `tool`, `inputs`, and `lang` (`vi`, `en`, `zh`, `th`, `id`, `lo`, `km`, `my`).
- Call `search_medical_guides` to attach 2–3 canonical educational guides (`https://healthvietnam.com/...`).
- State applicable clinical limitations (e.g., Friedewald LDL is invalid if triglycerides ≥ 400 mg/dL / 4.52 mmol/L; CKD requires persistent abnormalities ≥ 3 months; HbA1c can be unreliable in anemia or pregnancy; FIB-4 does not replace elastography).

## Examples

### Example 1: Interpreting HbA1c and Kidney eGFR

```text
User: "My HbA1c is 6.2% and serum creatinine is 1.0 mg/dL (age 45, male). What do these mean?"
Agent actions:
1. calculate_health_metric(tool="hba1c", inputs={"hba1c": 6.2}, lang="en")
2. calculate_health_metric(tool="egfr", inputs={"creatinine": 1.0, "age": 45, "sex": "male"}, lang="en")
3. search_medical_guides(query="HbA1c prediabetes", lang="en")
Output: Summary table with estimated average glucose (ADAG), CKD-EPI 2021 eGFR & KDIGO stage, key limitations, canonical links, and physician follow-up questions.
```

### Example 2: SI to mg/dL Conversion (`mmol/L` Lipid Panel)

```text
User: "Total cholesterol 5.6 mmol/L, HDL 1.3 mmol/L, triglycerides 1.8 mmol/L."
Agent actions:
1. calculate_health_metric(tool="lipid", inputs={"totalCholesterol": 5.6, "hdl": 1.3, "triglycerides": 1.8, "unit": "mmol/L"}, lang="en")
Output: Friedewald LDL, non-HDL cholesterol, TC/HDL ratio, and educational dietary/follow-up links.
```

## Limitations

- **Not for clinical diagnosis or emergencies:** Educational reference and stateless formula calculations only; escalate red-flag symptoms immediately and defer to licensed clinicians.
- **Laboratory ranges vary:** Reference intervals printed on the user's lab report take precedence over population thresholds.
- **Formula exclusions:** Friedewald LDL is invalid when triglycerides ≥ 400 mg/dL (4.52 mmol/L); HbA1c loses reliability in anemia, hemoglobinopathies, or pregnancy; CKD staging requires persistence ≥ 3 months.
- **Stateless Remote MCP:** `https://healthvietnam.com/mcp` requires internet access and does not store patient records or execute server-side emergency triage.
