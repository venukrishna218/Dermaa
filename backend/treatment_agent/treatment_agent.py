import os
import sys
import json
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "treatment_agent" else CURRENT_DIR
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from reasoning_agent.rag_retriever import ClinicalRAGRetriever

try:
    from treatment_agent.safety_rules import ClinicalSafetyEngine
except ImportError:
    from safety_rules import ClinicalSafetyEngine


class TreatmentAgent:
    def __init__(self, model_id: str = "openai/gpt-oss-120b"):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in .env! Add GROQ_API_KEY=gsk_... to proceed.")

        self.model_id = model_id
        self.client = Groq(api_key=self.api_key)
        self.retriever = ClinicalRAGRetriever()

    def generate_treatment_plan(
        self,
        reasoning_output: Dict[str, Any],
        patient_profile: Dict[str, Any],
        anatomical_site: str = "Trunk/Extremities"
    ) -> Dict[str, Any]:
        clinical_decision = reasoning_output.get("clinical_decision", {})
        confirmed = clinical_decision.get("confirmed_diagnosis", "Dermatitis")
        severity = clinical_decision.get("severity_stage", "Moderate")

        rag_query = f"{confirmed} first line treatment protocol medications contraindications {severity}"
        retrieved_evidence = self.retriever.retrieve_clinical_evidence(rag_query, top_k=2)

        system_instruction = (
            "You are an expert Clinical Dermatologist and Pharmacologist AI. "
            "Generate an evidence-based treatment protocol in STRICT JSON matching this schema:\n"
            "{\n"
            '  "therapeutic_goal": "string",\n'
            '  "first_line_medications": [{"medication_name": "string", "application_instructions": "string", "treatment_duration": "string", "clinical_mechanism": "string"}],\n'
            '  "adjunctive_medications": [{"medication_name": "string", "application_instructions": "string", "treatment_duration": "string"}],\n'
            '  "skin_barrier_protocol": ["string"],\n'
            '  "lifestyle_and_trigger_mitigation": ["string"],\n'
            '  "emergency_escalation_criteria": ["string"]\n'
            "}"
        )

        user_content = f"""[DIAGNOSTIC CASE]
Confirmed Diagnosis: {confirmed}
Severity: {severity}
Site: {anatomical_site}
Patient Age: {patient_profile.get('age', 'Adult')}
Is Pregnant: {patient_profile.get('is_pregnant', False)}
Allergies: {patient_profile.get('allergies', 'None')}

Guidelines:
{retrieved_evidence}"""

        completion = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )

        treatment_plan = json.loads(completion.choices[0].message.content)

        # Enforce deterministic safety audit
        first_line = treatment_plan.get("first_line_medications", [])
        adjunctive = treatment_plan.get("adjunctive_medications", [])
        proposed = first_line + adjunctive

        safety_audit = ClinicalSafetyEngine.audit_treatment_plan(
            diagnosis=confirmed,
            anatomical_site=anatomical_site,
            patient_profile=patient_profile,
            proposed_meds=proposed
        )

        if not safety_audit["passed_audit"]:
            safe_names = {m.get("medication_name", "").lower() for m in safety_audit["safe_medications"]}
            treatment_plan["first_line_medications"] = [
                m for m in first_line if m.get("medication_name", "").lower() in safe_names
            ]
            treatment_plan["adjunctive_medications"] = [
                m for m in adjunctive if m.get("medication_name", "").lower() in safe_names
            ]

        return {
            "agent_name": f"Treatment Agent (Groq: {self.model_id})",
            "status": "Success",
            "confirmed_diagnosis": confirmed,
            "anatomical_site": anatomical_site,
            "safety_audit": safety_audit,
            "treatment_protocol": treatment_plan
        }