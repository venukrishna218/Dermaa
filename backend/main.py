import os
import json
import uuid
import shutil
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

# Import the compiled LangGraph workflow from orchestrator
from orchestrator.clinical_graph import clinical_app

app = FastAPI(
    title="Agentic AI Dermatology Hospital Assistant",
    description="Multi-Agent Clinical Pipeline: ViT Vision + ChromaDB RAG Reasoning + Safety Treatment + Progression Tracking",
    version="2.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage directories
BASE_STORAGE = Path("storage")
UPLOAD_DIR = BASE_STORAGE / "uploads"
CASES_DIR = BASE_STORAGE / "patient_cases"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CASES_DIR.mkdir(parents=True, exist_ok=True)

# Static file mount for dermoscopy images
app.mount("/storage", StaticFiles(directory=str(BASE_STORAGE)), name="storage")

# -------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "online",
        "graph_initialized": clinical_app is not None,
        "environment_configured": bool(os.getenv("HF_TOKEN"))
    }

@app.post("/api/v1/cases/initial", tags=["Clinical Intake"], status_code=status.HTTP_201_CREATED)
async def process_initial_case(
    image: UploadFile = File(...),
    anatomical_site: str = Form("Palms and Dorsal Hands"),
    patient_age: int = Form(32),
    is_pregnant: bool = Form(False),
    allergies: str = Form("None"),
    duration: str = Form("4 days (acute onset)"),
    itching_severity: str = Form("Severe (8/10)"),
    pain_level: str = Form("Mild burning"),
    triggers: str = Form("Industrial concentrated detergent contact"),
    family_history: str = Form("None reported"),
    previous_medications: str = Form("None")
):
    """
    Initial Visit Intake:
    Runs Vision Agent (ViT) -> Reasoning Agent (RAG) -> Treatment Agent (Safety Checks).
    """
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image format.")

    case_id = f"case_{uuid.uuid4().hex[:10]}"
    image_ext = Path(image.filename).suffix or ".jpg"
    saved_img_path = UPLOAD_DIR / f"{case_id}_t0{image_ext}"

    with open(saved_img_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # Assemble initial LangGraph state
    graph_input = {
        "image_path": str(saved_img_path),
        "anatomical_site": anatomical_site,
        "patient_profile": {
            "age": patient_age,
            "is_pregnant": is_pregnant,
            "allergies": allergies
        },
        "patient_anamnesis": {
            "duration": duration,
            "itching_severity": itching_severity,
            "pain_level": pain_level,
            "triggers": triggers,
            "family_history": family_history,
            "previous_medications": previous_medications
        },
        "is_followup_visit": False,
        "days_elapsed": 0,
        "followup_image_path": None,
        "followup_symptoms": None,
        "followup_output": None,
        "audit_trail": []
    }

    try:
        # Execute LangGraph Pipeline
        result = clinical_app.invoke(graph_input)

        # Build response payload
        case_record = {
            "case_id": case_id,
            "status": "Baseline Complete",
            "image_path": str(saved_img_path),
            "vision_biomarkers": result["vision_output"],
            "clinical_diagnosis": result["reasoning_output"]["clinical_decision"],
            "treatment_regimen": result["treatment_output"],
            "audit_trail": result["audit_trail"]
        }

        # Persist session state to file for follow-up retrieval
        with open(CASES_DIR / f"{case_id}.json", "w") as f:
            json.dump(case_record, f, indent=4)

        return case_record

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clinical Pipeline Error: {str(e)}")


@app.post("/api/v1/cases/{case_id}/followup", tags=["Clinical Follow-up"])
async def process_followup_case(
    case_id: str,
    followup_image: UploadFile = File(...),
    days_elapsed: int = Form(7),
    pruritus_change: str = Form("Itching dropped from 8/10 down to 2/10"),
    compliance_status: str = Form("Applied prescribed cream BID as directed"),
    adverse_effects: str = Form("No burning or skin irritation noted")
):
    """
    Longitudinal Follow-up Intake:
    Ingests follow-up image (Tt), retrieves baseline (T0), and runs Follow-up Agent.
    """
    case_file = CASES_DIR / f"{case_id}.json"
    if not case_file.exists():
        raise HTTPException(status_code=404, detail=f"Patient Case '{case_id}' not found.")

    with open(case_file, "r") as f:
        baseline_record = json.load(f)

    if not followup_image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Follow-up file must be an image.")

    image_ext = Path(followup_image.filename).suffix or ".jpg"
    saved_followup_path = UPLOAD_DIR / f"{case_id}_t{days_elapsed}{image_ext}"

    with open(saved_followup_path, "wb") as buffer:
        shutil.copyfileobj(followup_image.file, buffer)

    # Reconstruct state for the follow-up branch
    graph_input = {
        "image_path": baseline_record["image_path"],
        "anatomical_site": baseline_record["treatment_regimen"]["anatomical_site"],
        "patient_profile": {},
        "patient_anamnesis": {},
        "vision_output": baseline_record["vision_biomarkers"],
        "reasoning_output": {"clinical_decision": baseline_record["clinical_diagnosis"]},
        "treatment_output": baseline_record["treatment_regimen"],
        "is_followup_visit": True,
        "days_elapsed": days_elapsed,
        "followup_image_path": str(saved_followup_path),
        "followup_symptoms": {
            "pruritus_change": pruritus_change,
            "compliance_status": compliance_status,
            "adverse_effects": adverse_effects
        },
        "audit_trail": baseline_record.get("audit_trail", [])
    }

    try:
        result = clinical_app.invoke(graph_input)
        followup_data = result["followup_output"]

        # Append longitudinal review to case history
        baseline_record["status"] = "Longitudinal Review Complete"
        baseline_record["followup_assessment"] = followup_data
        baseline_record["audit_trail"] = result["audit_trail"]

        with open(case_file, "w") as f:
            json.dump(baseline_record, f, indent=4)

        return {
            "case_id": case_id,
            "status": "Follow-Up Evaluated",
            "quantitative_deltas": followup_data["quantitative_deltas"],
            "adaptive_plan": followup_data["adaptive_plan"],
            "audit_trail": result["audit_trail"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Follow-up Pipeline Error: {str(e)}")


@app.get("/api/v1/cases/{case_id}", tags=["Clinical Records"])
def get_case_record(case_id: str):
    """Retrieves full clinical case history and persistent audit trail."""
    case_file = CASES_DIR / f"{case_id}.json"
    if not case_file.exists():
        raise HTTPException(status_code=404, detail="Case record not found.")
    
    with open(case_file, "r") as f:
        return json.load(f)