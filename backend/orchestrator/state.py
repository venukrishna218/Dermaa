from typing import TypedDict, Optional, Dict, Any, List

class ClinicalCaseState(TypedDict):
    # Patient Input Context
    image_path: str
    patient_anamnesis: Dict[str, Any]
    patient_profile: Dict[str, Any]
    anatomical_site: str

    # Agent 1: Vision Outputs
    vision_output: Optional[Dict[str, Any]]

    # Agent 2: Reasoning Outputs
    reasoning_output: Optional[Dict[str, Any]]

    # Agent 3: Treatment Outputs
    treatment_output: Optional[Dict[str, Any]]

    # Agent 4: Follow-up & Progression Outputs (For T_t visits)
    is_followup_visit: bool
    days_elapsed: int
    followup_image_path: Optional[str]
    followup_symptoms: Optional[Dict[str, Any]]
    followup_output: Optional[Dict[str, Any]]

    # Execution Metadata & Audit Trail
    audit_trail: List[str]