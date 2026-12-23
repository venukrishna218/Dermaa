import os
import requests
import streamlit as st
import plotly.graph_objects as go
from PIL import Image

# -------------------------------------------------------------
# Configuration & Theming
# -------------------------------------------------------------
st.set_page_config(
    page_title="DermaAgent AI | Clinical Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.markdown("""
    <style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-passed {
        background-color: #dcfce7;
        color: #166534;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-warn {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Sidebar: System Status & Session State
# -------------------------------------------------------------
st.sidebar.title("🔬 DermaAgent Clinical Portal")
st.sidebar.caption("Multi-Agent ViT + RAG + Tapering Assistant")

try:
    health = requests.get(f"{API_BASE_URL}/health", timeout=2).json()
    if health.get("status") == "healthy":
        st.sidebar.success("● FastAPI Gateway Online")
except Exception:
    st.sidebar.error("● Backend Offline (Check Uvicorn)")

active_mode = st.sidebar.radio(
    "Workflow Mode",
    ["New Patient Intake (T0)", "Follow-Up & Progression (Tt)", "Patient Case Lookup"]
)

# -------------------------------------------------------------
# Screen 1: New Patient Intake (T0)
# -------------------------------------------------------------
if active_mode == "New Patient Intake (T0)":
    st.header("Initial Patient Intake & Diagnostic Synthesis")
    st.caption("Upload lesion dermoscopy and clinical anamnesis to initiate multi-agent analysis.")

    col_img, col_form = st.columns([1, 1.2], gap="large")

    with col_img:
        st.subheader("1. Clinical Imaging")
        uploaded_file = st.file_uploader("Upload Lesion Photo", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            preview_img = Image.open(uploaded_file)
            st.image(preview_img, caption="Intake Lesion", use_container_width=True)

    with col_form:
        st.subheader("2. Patient Anamnesis")
        site = st.text_input("Anatomical Site", value="Palms and Dorsal Hands")
        
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=1, max_value=110, value=34)
            itching = st.selectbox("Pruritus (Itching) Severity", ["None", "Mild (1-3)", "Moderate (4-6)", "Severe (7-10)"], index=3)
            duration = st.text_input("Onset & Duration", value="4 days (acute onset)")
        with c2:
            pregnant = st.checkbox("Pregnant Patient", value=False)
            pain = st.selectbox("Pain / Burning", ["None", "Mild burning", "Moderate stinging", "Severe throbbing"], index=1)
            allergies = st.text_input("Known Drug Allergies", value="None")

        triggers = st.text_area("Suspected Exposure / Triggers", value="Contact with industrial solvent detergent 5 days ago")
        family_history = st.text_input("Family Dermatological History", value="No family history of psoriasis")
        prev_meds = st.text_input("Previous Treatments Attempted", value="None")

        submit_btn = st.button("Run Multi-Agent Clinical Analysis", type="primary", use_container_width=True)

    if submit_btn:
        if not uploaded_file:
            st.error("Please upload an image first.")
        else:
            with st.spinner("Executing ViT segmentation, ChromaDB RAG, and Safety Firewall..."):
                files = {"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                data = {
                    "anatomical_site": site,
                    "patient_age": age,
                    "is_pregnant": str(pregnant).lower(),
                    "allergies": allergies,
                    "duration": duration,
                    "itching_severity": itching,
                    "pain_level": pain,
                    "triggers": triggers,
                    "family_history": family_history,
                    "previous_medications": prev_meds
                }

                try:
                    res = requests.post(f"{API_BASE_URL}/api/v1/cases/initial", files=files, data=data)
                    if res.status_code == 201:
                        result = res.json()
                        st.session_state["last_case"] = result
                        st.success(f"Analysis Complete! Case ID: {result['case_id']}")
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

    # Render results dashboard if available
    if "last_case" in st.session_state:
        res = st.session_state["last_case"]
        v = res["vision_biomarkers"]
        d = res["clinical_diagnosis"]
        t = res["treatment_regimen"]

        st.divider()
        st.subheader(f"Diagnostic Report: Case #{res['case_id']}")

        # Top Metric Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Confirmed Diagnosis", d.get("confirmed_diagnosis", "N/A"))
        m2.metric("Visual Surface Area", f"{v.get('lesion_area_cm2')} cm²")
        m3.metric("Erythema Index", v.get("erythema_index"))
        m4.metric("Confidence Score", f"{int(d.get('confidence_score', 0) * 100)}%")

        # Diagnostics & Safety
        col_diag, col_tx = st.columns(2, gap="large")

        with col_diag:
            st.markdown("### Clinical Differential & RAG Findings")
            if d.get("vision_overruled"):
                st.warning(f"**Vision Model Overruled**: Predicted `{v.get('primary_visual_candidate')}`, but clinical anamnesis confirmed `{d.get('confirmed_diagnosis')}`.")
            st.write(d.get("clinical_rationale"))

            st.markdown("**Differential Considerations:**")
            for diff in d.get("differential_diagnosis", []):
                st.write(f"- **{diff.get('condition')}** ({diff.get('likelihood')} likelihood): {diff.get('ruling_out_rationale')}")

        with col_tx:
            st.markdown("### Prescribed Regimen & Safety Clearance")
            safety = t.get("safety_audit", {})
            if safety.get("passed_audit"):
                st.markdown('<span class="badge-passed">Safety Firewall: PASSED</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-warn">Safety Firewall: VIOLATIONS MITIGATED</span>', unsafe_allow_html=True)

            plan = t.get("treatment_protocol", {})
            st.markdown(f"**Therapeutic Goal:** {plan.get('therapeutic_goal')}")
            
            st.markdown("**Prescriptions:**")
            for med in plan.get("first_line_medications", []):
                st.markdown(f"- **{med.get('medication_name')}** | *{med.get('application_instructions')}* ({med.get('treatment_duration')})")
            
            st.markdown("**Barrier Protocol:**")
            for bar in plan.get("skin_barrier_protocol", []):
                st.markdown(f"- {bar}")

# -------------------------------------------------------------
# Screen 2: Follow-Up & Progression (Tt)
# -------------------------------------------------------------
elif active_mode == "Follow-Up & Progression (Tt)":
    st.header("Longitudinal Follow-up & Steroid Tapering")
    st.caption("Upload follow-up imagery to calculate quantitative recovery deltas.")

    case_id_input = st.text_input("Enter Active Patient Case ID", value=st.session_state.get("last_case", {}).get("case_id", ""))

    c_fimg, c_fform = st.columns([1, 1.2], gap="large")

    with c_fimg:
        f_upload = st.file_uploader("Upload Follow-up Image", type=["jpg", "jpeg", "png"], key="followup_file")
        if f_upload:
            st.image(Image.open(f_upload), caption="Follow-up Lesion", use_container_width=True)

    with c_fform:
        days = st.slider("Days Since Baseline (Tt)", min_value=1, max_value=30, value=7)
        itch_delta = st.selectbox("Pruritus Resolution", ["Itch completely resolved (0/10)", "Significant reduction (1-3/10)", "Moderate residual itch (4-6/10)", "No change / Worsened"])
        compliance = st.selectbox("Patient Adherence", ["100% compliant with prescribed protocol", "Missed several doses", "Discontinued due to irritation"])
        side_effects = st.text_input("Adverse Reactions Observed", value="None")

        eval_btn = st.button("Analyze Recovery Trajectory", type="primary", use_container_width=True)

    if eval_btn:
        if not case_id_input or not f_upload:
            st.error("Please supply both Case ID and a follow-up image.")
        else:
            with st.spinner("Calculating surface contraction, erythema delta, and tapering plan..."):
                files = {"followup_image": (f_upload.name, f_upload.getvalue(), f_upload.type)}
                data = {
                    "days_elapsed": days,
                    "pruritus_change": itch_delta,
                    "compliance_status": compliance,
                    "adverse_effects": side_effects
                }
                res = requests.post(f"{API_BASE_URL}/api/v1/cases/{case_id_input}/followup", files=files, data=data)
                if res.status_code == 200:
                    st.session_state["last_followup"] = res.json()
                    st.success("Follow-up evaluated successfully!")
                else:
                    st.error(f"Error {res.status_code}: {res.text}")

    if "last_followup" in st.session_state:
        f_data = st.session_state["last_followup"]
        q = f_data["quantitative_deltas"]
        p = f_data["adaptive_plan"]

        st.divider()
        st.subheader(f"Longitudinal Trajectory: {q.get('trajectory')}")

        g1, g2, g3 = st.columns(3)
        g1.metric("Area Clearance", f"{q.get('area_reduction_pct')}%", delta=f"{q.get('area_reduction_pct')}%")
        g2.metric("Redness Reduction", f"{q.get('erythema_reduction_pct')}%", delta=f"{q.get('erythema_reduction_pct')}%")
        g3.metric("Healing Velocity", f"{q.get('healing_rate_cm2_day')} cm²/day")

        # Gauge / Progress Visualizer
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=q.get("area_reduction_pct"),
            title={'text': "Lesion Clearance (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#16a34a"},
                'steps': [
                    {'range': [0, 25], 'color': "#fee2e2"},
                    {'range': [25, 50], 'color': "#fef3c7"},
                    {'range': [50, 100], 'color': "#dcfce7"}
                ]
            }
        ))
        fig.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"### Adaptive Decision: **{p.get('protocol_action')}**")
        st.info(p.get("clinical_assessment"))

        st.markdown("**Adapted / Tapering Regimen:**")
        for step in p.get("adjusted_regimen", []):
            st.markdown(f"- ➜ {step}")

# -------------------------------------------------------------
# Screen 3: Patient Case Lookup
# -------------------------------------------------------------
elif active_mode == "Patient Case Lookup":
    st.header("Case History Lookup")
    cid = st.text_input("Enter Case ID to pull records from disk")
    if st.button("Fetch Case"):
        r = requests.get(f"{API_BASE_URL}/api/v1/cases/{cid}")
        if r.status_code == 200:
            st.json(r.json())
        else:
            st.error("Case not found.")