import os
from typing import Dict, Any
from langgraph.graph import StateGraph, END

from .state import ClinicalCaseState

# Import the four specialized agents
from vision_agent.vision_agent import VisionAgent
from reasoning_agent.reasoning_agent import MedicalReasoningAgent
from treatment_agent.treatment_agent import TreatmentAgent
from followup_agent.followup_agent import FollowUpAgent

# -------------------------------------------------------------
# 1. Initialize Singletons for High-Performance Execution
# -------------------------------------------------------------
vision_agent = VisionAgent(weights_path="checkpoints/best_optimized_vit.pth", num_classes=198)
reasoning_agent = MedicalReasoningAgent()
treatment_agent = TreatmentAgent()
followup_agent = FollowUpAgent()

# -------------------------------------------------------------
# 2. Node Functions
# -------------------------------------------------------------
def vision_node(state: ClinicalCaseState) -> Dict[str, Any]:
    """Runs the Optimized ViT for lesion segmentation and disease probabilities."""
    print(">> [Node: Vision Agent] Processing dermatological image...")
    v_out = vision_agent.process_image(state["image_path"], top_k=3)
    
    trail = state.get("audit_trail", [])
    trail.append(f"Vision Agent executed. Primary visual finding: {v_out['primary_visual_candidate']}")
    return {"vision_output": v_out, "audit_trail": trail}

def reasoning_node(state: ClinicalCaseState) -> Dict[str, Any]:
    """Performs RAG retrieval and Multimodal CoT reasoning."""
    print(">> [Node: Medical Reasoning Agent] Synthesizing biomarkers with ChromaDB RAG...")
    r_out = reasoning_agent.evaluate_case(
        vision_output=state["vision_output"],
        patient_anamnesis=state["patient_anamnesis"]
    )
    
    confirmed = r_out["clinical_decision"].get("confirmed_diagnosis", "Unknown")
    trail = state.get("audit_trail", [])
    trail.append(f"Reasoning Agent executed. Confirmed diagnosis: {confirmed}")
    return {"reasoning_output": r_out, "audit_trail": trail}

def treatment_node(state: ClinicalCaseState) -> Dict[str, Any]:
    """Generates prescription protocol and runs safety firewall."""
    print(">> [Node: Treatment Agent] Formulating regimen and running safety checks...")
    t_out = treatment_agent.generate_treatment_plan(
        reasoning_output=state["reasoning_output"],
        patient_profile=state["patient_profile"],
        anatomical_site=state.get("anatomical_site", "Trunk/Extremities")
    )
    
    status = "Passed" if t_out["safety_audit"]["passed_audit"] else "Violations Mitigated"
    trail = state.get("audit_trail", [])
    trail.append(f"Treatment Agent executed. Safety firewall status: {status}")
    return {"treatment_output": t_out, "audit_trail": trail}

def followup_node(state: ClinicalCaseState) -> Dict[str, Any]:
    """Processes longitudinal visit, compares lesion delta, and adapts protocol."""
    print(">> [Node: Follow-up Agent] Computing longitudinal deltas and tapering plan...")
    
    # Process the new follow-up image
    followup_vision = vision_agent.process_image(state["followup_image_path"], top_k=3)
    
    baseline_case = {
        "vision_biomarkers": state["vision_output"],
        "clinical_diagnosis": state["reasoning_output"]["clinical_decision"]
    }
    
    f_out = followup_agent.evaluate_progression(
        baseline_case=baseline_case,
        followup_vision=followup_vision,
        followup_symptoms=state["followup_symptoms"],
        active_treatment=state["treatment_output"],
        days_elapsed=state.get("days_elapsed", 7)
    )
    
    trajectory = f_out["quantitative_deltas"]["trajectory"]
    trail = state.get("audit_trail", [])
    trail.append(f"Follow-up Agent executed. Trajectory: {trajectory}")
    return {"followup_output": f_out, "audit_trail": trail}

# -------------------------------------------------------------
# 3. Routing Condition
# -------------------------------------------------------------
def route_next_step(state: ClinicalCaseState) -> str:
    """Routes to Follow-up Agent if this execution is a longitudinal check-in."""
    if state.get("is_followup_visit", False):
        return "followup"
    return END

# -------------------------------------------------------------
# 4. Graph Construction
# -------------------------------------------------------------
workflow = StateGraph(ClinicalCaseState)

# Add Nodes
workflow.add_node("vision", vision_node)
workflow.add_node("reasoning", reasoning_node)
workflow.add_node("treatment", treatment_node)
workflow.add_node("followup", followup_node)

# Set Flow
workflow.set_entry_point("vision")
workflow.add_edge("vision", "reasoning")
workflow.add_edge("reasoning", "treatment")

# Conditional edge after treatment
workflow.add_conditional_edges(
    "treatment",
    route_next_step,
    {
        "followup": "followup",
        END: END
    }
)
workflow.add_edge("followup", END)

# Compile Graph
clinical_app = workflow.compile()