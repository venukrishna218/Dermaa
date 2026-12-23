import os
import sys
import json
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "reasoning_agent" else CURRENT_DIR
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

try:
    from reasoning_agent.rag_retriever import ClinicalRAGRetriever
except ImportError:
    from rag_retriever import ClinicalRAGRetriever


class MedicalReasoningAgent:
    def __init__(self, model_id: str = "openai/gpt-oss-120b"):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in .env! Add GROQ_API_KEY=gsk_... to proceed.")

        self.model_id = model_id
        self.client = Groq(api_key=self.api_key)
        self.retriever = ClinicalRAGRetriever()

    def evaluate_case(self, vision_output: Dict[str, Any], patient_anamnesis: Dict[str, Any]) -> Dict[str, Any]:
        primary_candidate = vision_output.get("primary_visual_candidate", "Unknown Lesion")
        top_candidates = vision_output.get("top_candidates", [])
        triggers = patient_anamnesis.get("triggers", "")
        candidates_str = " ".join([c.get("disease_name", "") for c in top_candidates])

        rag_query = f"{primary_candidate} {candidates_str} {triggers} differential management"
        retrieved_evidence = self.retriever.retrieve_clinical_evidence(rag_query, top_k=2)

        system_instruction = (
            "You are a Board-Certified Consultant Dermatologist AI. "
            "Synthesize visual biomarkers with patient anamnesis and clinical guidelines.\n"
            "CLINICAL RULES:\n"
            "1. Do not blindly accept visual predictions; evaluate lookalikes.\n"
            "2. If the Vision Agent says 'Psoriasis' but patient presents with acute onset, severe pruritus (8-10/10), "
            "and detergent/chemical exposure, diagnose 'Allergic Contact Dermatitis' or 'Irritant Contact Dermatitis'.\n"
            "3. You must respond in STRICT JSON matching this schema:\n"
            "{\n"
            '  "confirmed_diagnosis": "string",\n'
            '  "confidence_score": float,\n'
            '  "differential_diagnosis": [{"condition": "string", "likelihood": "Low/Med/High", "ruling_out_rationale": "string"}],\n'
            '  "vision_overruled": boolean,\n'
            '  "clinical_rationale": "string",\n'
            '  "severity_stage": "Mild" | "Moderate" | "Severe" | "Critical",\n'
            '  "clarification_questions": ["string"]\n'
            "}"
        )

        user_content = f"""[PATIENT CASE]
Visual Diagnosis: {primary_candidate} (Confidence: {vision_output.get('primary_confidence')})
Top Visual Predictions: {json.dumps(top_candidates)}
Surface Area: {vision_output.get('lesion_area_cm2')} cm²
Erythema Index: {vision_output.get('erythema_index')}
Margin: {vision_output.get('margin_irregularity')}

Patient History:
- Duration: {patient_anamnesis.get('duration')}
- Itch Severity: {patient_anamnesis.get('itching_severity')}
- Pain: {patient_anamnesis.get('pain_level')}
- Triggers: {patient_anamnesis.get('triggers')}
- Family History: {patient_anamnesis.get('family_history')}
- Medications Tried: {patient_anamnesis.get('previous_medications')}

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

        decision = json.loads(completion.choices[0].message.content)

        return {
            "agent_name": f"Medical Reasoning Agent (Groq: {self.model_id})",
            "status": "Success",
            "evidence_retrieved": retrieved_evidence,
            "clinical_decision": decision
        }