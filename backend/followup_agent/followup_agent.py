import os
import sys
import json
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "followup_agent" else CURRENT_DIR
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

try:
    from followup_agent.metrics_engine import LesionMetricsEngine
except ImportError:
    from metrics_engine import LesionMetricsEngine


class FollowUpAgent:
    def __init__(self, model_id: str = "openai/gpt-oss-120b"):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in .env! Add GROQ_API_KEY=gsk_... to proceed.")

        self.model_id = model_id
        self.client = Groq(api_key=self.api_key)

    def evaluate_progression(
        self,
        baseline_case: Dict[str, Any],
        followup_vision: Dict[str, Any],
        followup_symptoms: Dict[str, Any],
        active_treatment: Dict[str, Any],
        days_elapsed: int = 7
    ) -> Dict[str, Any]:
        delta_metrics = LesionMetricsEngine.compute_progression_metrics(
            baseline_metrics=baseline_case.get("vision_biomarkers", {}),
            followup_metrics=followup_vision,
            days_elapsed=days_elapsed
        )

        diagnosis = baseline_case.get("clinical_diagnosis", {}).get("confirmed_diagnosis", "Dermatosis")

        system_instruction = (
            "You are an expert Dermatologist evaluating patient progression. "
            "Analyze longitudinal recovery deltas and output STRICT JSON matching this schema:\n"
            "{\n"
            '  "clinical_assessment": "string",\n'
            '  "protocol_action": "TAPER" | "MAINTAIN" | "ESCALATE" | "SWITCH",\n'
            '  "adjusted_regimen": ["string"],\n'
            '  "next_followup_interval": "string",\n'
            '  "escalate_to_physician": boolean,\n'
            '  "physician_escalation_reason": "string or null"\n'
            "}"
        )

        user_content = f"""[BASELINE T=0]
Diagnosis: {diagnosis}
Initial Area: {delta_metrics['baseline_area_cm2']} cm²
Initial Erythema: {delta_metrics['baseline_erythema']}

[FOLLOW-UP T={days_elapsed} Days]
Current Area: {delta_metrics['followup_area_cm2']} cm² (Change: {delta_metrics['area_reduction_pct']}%)
Current Erythema: {delta_metrics['followup_erythema']} (Change: {delta_metrics['erythema_reduction_pct']}%)
Calculated Trajectory: {delta_metrics['trajectory']}

[PATIENT FEEDBACK]
Itching Change: {followup_symptoms.get('pruritus_change')}
Compliance: {followup_symptoms.get('compliance_status')}
Adverse Effects: {followup_symptoms.get('adverse_effects')}

[ACTIVE MEDICATIONS]
{json.dumps(active_treatment.get('treatment_protocol', {}).get('first_line_medications', []))}"""

        completion = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )

        adaptive_plan = json.loads(completion.choices[0].message.content)

        return {
            "agent_name": f"Follow-up Agent (Groq: {self.model_id})",
            "status": "Success",
            "confirmed_diagnosis": diagnosis,
            "quantitative_deltas": delta_metrics,
            "adaptive_plan": adaptive_plan
        }