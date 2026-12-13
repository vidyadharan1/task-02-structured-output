# Task 02: Structured Output with Validation & Repair Loop

**Domain:** Artificial Intelligence & Generative AI  
**Intern ID:** UIN-DEC26-0872  

## Overview
This script extracts structured, strongly-typed customer support ticket data (`SupportTicket`) from unstructured customer messages using Google's `gemini-2.5-flash` model and `Pydantic`.

It guarantees reliable JSON output through three layers:
1. **Strict Schema (`SupportTicket`)**: Uses Pydantic (`Literal`, `Optional`, field length constraints, and `bool`) and injects the generated JSON Schema directly into the prompt alongside `response_mime_type="application/json"`.
2. **Validation Gate (`model_validate_json`)**: Rejects malformed JSON, missing required fields, invalid enum literals (e.g., invalid priority codes), or strings outside length bounds.
3. **Retry & Repair Path**: When validation fails, the script catches the `ValidationError` and constructs a targeted repair prompt containing the broken JSON and exact error trace so the model fixes its mistake on the next attempt.

## Design Decisions
- **Pydantic over manual `json.loads` checks:** `json.loads` only verifies syntax, not field types or allowed enum values. `SupportTicket.model_validate_json()` enforces both JSON syntax and strict Python data types in one step.
- **Simulated failure test (`simulate_bad_first_output=True`):** Modern models with JSON mode rarely fail on simple prompts, so the script includes a built-in test case that injects an invalid JSON payload on Attempt 1 to prove the validator rejects bad data and the repair prompt recovers cleanly on Attempt 2.
- **Low temperature (`0.1`):** Reduces randomness during extraction and schema adherence.

## How to Run

1. **Clone the repository and install dependencies:**
   ```bash
   git clone <your-repo-url>
   cd task-02-structured-output
   pip install -r requirements.txt
