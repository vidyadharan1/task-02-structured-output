import json
import os
from typing import Literal, Optional
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError


# 1. SCHEMA: Strict typed structure the model output must match
class SupportTicket(BaseModel):
    category: Literal["Billing", "Technical Bug", "Churn Risk", "General Inquiry"] = Field(
        description="Primary category of the customer message."
    )
    priority: Literal["P1", "P2", "P3"] = Field(
        description="P1 = urgent/financial/churn, P2 = reproducible bug, P3 = general."
    )
    customer_email: Optional[str] = Field(
        default=None,
        description="Extracted email address if present in the message, otherwise null."
    )
    summary: str = Field(
        min_length=10,
        max_length=150,
        description="Concise one-sentence summary of the issue."
    )
    requires_refund: bool = Field(
        description="True if the customer explicitly asks for a refund or reports a duplicate charge."
    )


def extract_structured_ticket(
    raw_message: str,
    max_retries: int = 3,
    simulate_bad_first_output: bool = False,
) -> SupportTicket:
    """
    Calls the LLM, validates JSON against the Pydantic schema, and runs a
    repair loop feeding exact validation errors back to the model on failure.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    schema_json = json.dumps(SupportTicket.model_json_schema(), indent=2)

    prompt = (
        "Extract structured ticket data from the customer message below.\n"
        "Return ONLY raw JSON matching this exact JSON Schema:\n"
        f"{schema_json}\n\n"
        f"Customer Message:\n{raw_message}"
    )

    last_error = ""

    for attempt in range(1, max_retries + 1):
        print(f"--- Attempt {attempt} of {max_retries} ---")

        if attempt == 1 and simulate_bad_first_output:
            # Simulates a malformed/invalid model response to demonstrate validation + repair
            raw_output = '{"category": "UnknownDept", "priority": "URGENT", "summary": "Short"}'
            print(f"[Simulated Bad Output]: {raw_output}")
        else:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw_output = response.text.strip()
            print(f"[Raw Model Output]: {raw_output}")

        # 2. VALIDATION: Parse JSON and enforce strict Pydantic types & constraints
        try:
            validated_ticket = SupportTicket.model_validate_json(raw_output)
            print("[Validation]: PASSED\n")
            return validated_ticket

        except (ValidationError, json.JSONDecodeError) as err:
            last_error = str(err)
            print(f"[Validation]: FAILED -> {last_error}\n")

            # 3. RETRY / REPAIR PATH: Feed the broken output + exact error back to the model
            prompt = (
                "Your previous JSON output failed schema validation.\n"
                f"Previous Output:\n{raw_output}\n\n"
                f"Validation Errors:\n{last_error}\n\n"
                "Fix the errors and return ONLY valid JSON matching this schema:\n"
                f"{schema_json}\n\n"
                f"Original Customer Message:\n{raw_message}"
            )

    raise RuntimeError(f"Failed to produce valid structured output after {max_retries} attempts. Last error: {last_error}")


if __name__ == "__main__":
    sample_inputs = [
        "Hi, I was charged twice ($49.99 each) yesterday for my Pro plan. My email is alex.m@example.com. Please refund me!",
        "The analytics export freezes at 80% on Chrome every time I click download.",
    ]

    print("=== TEST 1: Normal Extraction ===")
    ticket_1 = extract_structured_ticket(sample_inputs[0])
    print("Typed Object:", repr(ticket_1))
    print("Dict Output:", ticket_1.model_dump())

    print("\n=== TEST 2: Validation Failure + Automatic Repair Loop ===")
    ticket_2 = extract_structured_ticket(sample_inputs[1], simulate_bad_first_output=True)
    print("Typed Object:", repr(ticket_2))
    print("Dict Output:", ticket_2.model_dump())
