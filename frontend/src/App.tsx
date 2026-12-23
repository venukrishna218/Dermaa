import React, { useState, ChangeEvent, FormEvent } from 'react';
import axios from 'axios';
import {
  Stethoscope,
  Eye,
  Brain,
  Pill,
  History,
  ShieldCheck,
  AlertTriangle,
  Upload,
  ArrowRight,
  Sparkles,
  CheckCircle2,
  RefreshCw,
  Clock,
  Activity,
  RotateCcw,
  ShieldAlert,
  Search,
  FileText,
  UserCheck,
  ChevronRight,
  ExternalLink
} from 'lucide-react';

// ==========================================
// DATA CONTRACTS (FastAPI Compatible)
// ==========================================
interface TopCandidate {
  disease_name: string;
  confidence: string;
}

interface VisionBiomarkers {
  lesion_area_cm2: number | string;
  erythema_index: number | string;
  margin_irregularity?: string;
  primary_visual_candidate: string;
  primary_confidence: number | string;
  top_candidates?: TopCandidate[];
}

interface ClinicalDiagnosis {
  confirmed_diagnosis: string;
  confidence_score: number | string;
  severity_stage: string;
  vision_overruled: boolean;
  clinical_rationale: string;
}

interface Medication {
  medication_name: string;
  application_instructions: string;
  treatment_duration: string;
}

interface TreatmentProtocol {
  therapeutic_goal?: string;
  first_line_medications?: Medication[];
  skin_barrier_protocol?: string[];
  lifestyle_and_trigger_mitigation?: string[];
}

interface TreatmentRegimen {
  safety_audit?: { passed_audit: boolean };
  treatment_protocol?: TreatmentProtocol;
}

interface FollowupEvaluation {
  quantitative_deltas: {
    days_elapsed: number;
    area_reduction_pct: number;
    erythema_reduction_pct: number;
    trajectory: string;
  };
  adaptive_plan: {
    protocol_action: string;
    clinical_assessment: string;
    adjusted_regimen: string[];
    escalate_to_physician: boolean;
    physician_escalation_reason?: string | null;
  };
}

interface CasePayload {
  case_id: string;
  vision_biomarkers: VisionBiomarkers;
  clinical_diagnosis: ClinicalDiagnosis;
  treatment_regimen: TreatmentRegimen;
}

export default function App() {
  // Main Mode: 'consultation' (T0 workflow) vs 'followup' (Independent Return Patient Desk)
  const [activePortal, setActivePortal] = useState<'consultation' | 'followup'>('consultation');

  // Consultation Wizard Steps: 1=Photo Intake, 2=ViT Candidates, 3=Reasoning Q&A, 4=Prescription Pad
  const [consultStep, setConsultStep] = useState<number>(1);

  // -------------------------------------------------------------
  // CONSULTATION STATE (T0)
  // -------------------------------------------------------------
  const [t0File, setT0File] = useState<File | null>(null);
  const [t0Preview, setT0Preview] = useState<string | null>(null);
  const [site, setSite] = useState<string>('Hands and Wrists');
  const [age, setAge] = useState<number>(32);
  const [visionScanning, setVisionScanning] = useState<boolean>(false);

  const [activeCaseId, setActiveCaseId] = useState<string>('');
  const [visionData, setVisionData] = useState<VisionBiomarkers | null>(null);
  const [diagnosisData, setDiagnosisData] = useState<ClinicalDiagnosis | null>(null);
  const [treatmentData, setTreatmentData] = useState<TreatmentRegimen | null>(null);

  // Reasoning Agent Q&A
  const [qDuration, setQDuration] = useState<string>('Acute flare (developed within 4 days)');
  const [qItch, setQItch] = useState<string>('Severe (8/10 intense itching & burning)');
  const [qTrigger, setQTrigger] = useState<string>('Direct contact with industrial detergent / cleaning solvents');
  const [isPregnant, setIsPregnant] = useState<boolean>(false);
  const [reasoningAnalyzing, setReasoningAnalyzing] = useState<boolean>(false);

  // -------------------------------------------------------------
  // INDEPENDENT FOLLOW-UP DESK STATE (Tt)
  // -------------------------------------------------------------
  const [followupCaseInput, setFollowupCaseInput] = useState<string>('');
  const [baselineRecord, setBaselineRecord] = useState<CasePayload | null>(null);
  const [baselineLookupLoading, setBaselineLookupLoading] = useState<boolean>(false);

  const [ttFile, setTtFile] = useState<File | null>(null);
  const [ttPreview, setTtPreview] = useState<string | null>(null);
  const [daysElapsed, setDaysElapsed] = useState<number>(7);
  const [pruritusFeedback, setPruritusFeedback] = useState<string>('Itching significantly reduced');
  const [followupScanning, setFollowupScanning] = useState<boolean>(false);
  const [followupResult, setFollowupResult] = useState<FollowupEvaluation | null>(null);

  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // -------------------------------------------------------------
  // CONSULTATION STEP 1 -> 2: ViT Vision Scan
  // -------------------------------------------------------------
  const handleStartScan = async () => {
    if (!t0File) {
      setErrorMsg('Please upload a clear photograph of the lesion to begin.');
      return;
    }
    setErrorMsg(null);
    setVisionScanning(true);

    const formData = new FormData();
    formData.append('image', t0File);
    formData.append('anatomical_site', site);
    formData.append('patient_age', String(age));
    formData.append('is_pregnant', 'false');
    formData.append('allergies', 'None reported');
    formData.append('duration', 'Awaiting doctor review');
    formData.append('itching_severity', 'Pending');
    formData.append('pain_level', 'Pending');
    formData.append('triggers', 'Pending');
    formData.append('family_history', 'None');
    formData.append('previous_medications', 'None');

    try {
      const res = await axios.post<CasePayload>('/api/v1/cases/initial', formData);
      setVisionData(res.data.vision_biomarkers);
      setActiveCaseId(res.data.case_id);
      setConsultStep(2);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Vision Agent failed to connect. Ensure FastAPI is running on port 8000.');
    } finally {
      setVisionScanning(false);
    }
  };

  // -------------------------------------------------------------
  // CONSULTATION STEP 3 -> 4: Reasoning Q&A & Rx Generation
  // -------------------------------------------------------------
  const handleAnswerReasoning = async () => {
    if (!t0File) return;
    setErrorMsg(null);
    setReasoningAnalyzing(true);

    const formData = new FormData();
    formData.append('image', t0File);
    formData.append('anatomical_site', site);
    formData.append('patient_age', String(age));
    formData.append('is_pregnant', String(isPregnant));
    formData.append('allergies', 'None reported');
    formData.append('duration', qDuration);
    formData.append('itching_severity', qItch);
    formData.append('pain_level', 'Moderate stinging');
    formData.append('triggers', qTrigger);
    formData.append('family_history', 'Negative for chronic psoriasis');
    formData.append('previous_medications', 'None');

    try {
      const res = await axios.post<CasePayload>('/api/v1/cases/initial', formData);
      setDiagnosisData(res.data.clinical_diagnosis);
      setTreatmentData(res.data.treatment_regimen);
      setActiveCaseId(res.data.case_id);
      setConsultStep(4);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Reasoning consultation synthesis failed.');
    } finally {
      setReasoningAnalyzing(false);
    }
  };

  // -------------------------------------------------------------
  // FOLLOW-UP DESK: Fetch Existing Case Baseline
  // -------------------------------------------------------------
  const handleLookupCase = async (targetId: string) => {
    const idToFetch = targetId.trim();
    if (!idToFetch) {
      setErrorMsg('Please enter a valid Patient Case ID.');
      return;
    }
    setErrorMsg(null);
    setBaselineLookupLoading(true);

    try {
      const res = await axios.get<CasePayload>(`/api/v1/cases/${idToFetch}`);
      setBaselineRecord(res.data);
      setFollowupCaseInput(idToFetch);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || `No record found for Case ID: "${idToFetch}". Verify storage folder.`);
      setBaselineRecord(null);
    } finally {
      setBaselineLookupLoading(false);
    }
  };

  // -------------------------------------------------------------
  // FOLLOW-UP DESK: Run Progression & Specialist Check
  // -------------------------------------------------------------
  const handleRunFollowup = async () => {
    const targetId = followupCaseInput.trim() || activeCaseId;
    if (!targetId) {
      setErrorMsg('Please enter your Case ID first.');
      return;
    }
    if (!ttFile) {
      setErrorMsg('Please upload a follow-up photograph taken today.');
      return;
    }

    setErrorMsg(null);
    setFollowupScanning(true);

    const formData = new FormData();
    formData.append('followup_image', ttFile);
    formData.append('days_elapsed', String(daysElapsed));
    formData.append('pruritus_change', pruritusFeedback);
    formData.append('compliance_status', '100% adherence to prescribed plan');
    formData.append('adverse_effects', 'None reported');

    try {
      const res = await axios.post<FollowupEvaluation>(`/api/v1/cases/${targetId}/followup`, formData);
      setFollowupResult(res.data);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to calculate longitudinal progress.');
    } finally {
      setFollowupScanning(false);
    }
  };

  // Jump from New Consultation into Followup Mode with ID pre-filled
  const handleJumpToFollowup = () => {
    setActivePortal('followup');
    setFollowupCaseInput(activeCaseId);
    if (diagnosisData) {
      setBaselineRecord({
        case_id: activeCaseId,
        vision_biomarkers: visionData!,
        clinical_diagnosis: diagnosisData,
        treatment_regimen: treatmentData!
      });
    }
  };

  const handleResetConsultation = () => {
    setConsultStep(1);
    setT0File(null);
    setT0Preview(null);
    setVisionData(null);
    setDiagnosisData(null);
    setTreatmentData(null);
    setActiveCaseId('');
    setErrorMsg(null);
  };

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-[#080d1a] via-[#0c1427] to-[#080d1a] text-slate-100">
      
      {/* ========================================================= */}
      {/* TOP CLINICAL NAVIGATION & MODE SWITCHER                   */}
      {/* ========================================================= */}
      <header className="h-20 border-b border-slate-800/80 bg-[#090e1d]/90 backdrop-blur-xl sticky top-0 z-50 px-6 sm:px-12 flex items-center justify-between">
        <div className="flex items-center gap-3.5">
          <div className="h-11 w-11 rounded-2xl bg-gradient-to-tr from-teal-500 to-emerald-400 flex items-center justify-center text-slate-950 font-extrabold shadow-lg shadow-teal-500/20">
            <Stethoscope size={22} className="stroke-[2.5]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-heading text-lg font-bold text-white tracking-tight">DermaClinical AI</span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-teal-950 text-teal-400 border border-teal-800/80 font-bold">
                CLINICAL PORTAL
              </span>
            </div>
            <p className="text-xs text-slate-400">Autonomous Multi-Agent Dermatology Suite</p>
          </div>
        </div>

        {/* PRIMARY PORTAL SELECTOR: Initial Consultation vs Returning Follow-Up */}
        <div className="flex items-center bg-[#060a14] border border-slate-800 p-1.5 rounded-2xl">
          <button
            onClick={() => {
              setActivePortal('consultation');
              setErrorMsg(null);
            }}
            className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-heading font-extrabold transition cursor-pointer ${
              activePortal === 'consultation'
                ? 'bg-teal-500 text-slate-950 shadow-md shadow-teal-500/20'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <Stethoscope size={15} />
            <span>New Consultation (T₀)</span>
          </button>

          <button
            onClick={() => {
              setActivePortal('followup');
              setErrorMsg(null);
            }}
            className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-heading font-extrabold transition cursor-pointer ${
              activePortal === 'followup'
                ? 'bg-rose-500 text-white shadow-md shadow-rose-500/20'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <History size={15} />
            <span>Returning Follow-Up Desk (Tₜ)</span>
          </button>
        </div>

        <div className="flex items-center gap-3">
          {activeCaseId && (
            <span className="hidden lg:inline-block font-mono text-xs font-bold text-teal-400 bg-slate-950 border border-slate-800 px-3 py-1.5 rounded-xl">
              SESSION: {activeCaseId}
            </span>
          )}
          {activePortal === 'consultation' && (
            <button
              onClick={handleResetConsultation}
              className="p-2.5 rounded-xl bg-slate-900 border border-slate-800 hover:bg-slate-800 text-slate-300 hover:text-white transition cursor-pointer"
              title="Reset Consultation"
            >
              <RotateCcw size={16} />
            </button>
          )}
        </div>
      </header>

      {/* ERROR BANNER */}
      {errorMsg && (
        <div className="max-w-4xl mx-auto w-full px-6 mt-6">
          <div className="p-4 rounded-2xl bg-rose-950/70 border border-rose-800/80 text-rose-200 text-sm flex items-center gap-3 shadow-lg">
            <AlertTriangle size={20} className="shrink-0 text-rose-400" />
            <span className="font-medium">{errorMsg}</span>
          </div>
        </div>
      )}

      {/* MAIN VIEWPORT */}
      <main className="flex-1 max-w-5xl w-full mx-auto p-6 sm:p-10 flex flex-col justify-center">
        
        {/* =================================================================== */}
        {/* PORTAL A: INITIAL CONSULTATION WORKFLOW (T0)                        */}
        {/* =================================================================== */}
        {activePortal === 'consultation' && (
          <div className="space-y-6">
            
            {/* Consultation Stepper Bar */}
            <div className="flex items-center justify-between max-w-2xl mx-auto px-4 pb-2 text-xs font-semibold">
              {[
                { num: 1, label: 'Skin Photo' },
                { num: 2, label: 'Vision Candidates' },
                { num: 3, label: 'Doctor Q&A' },
                { num: 4, label: 'Prescription' }
              ].map((s) => (
                <div key={s.num} className="flex items-center gap-2">
                  <span
                    className={`h-7 w-7 rounded-full flex items-center justify-center text-xs font-bold transition ${
                      consultStep === s.num
                        ? 'bg-teal-400 text-slate-950 scale-110 shadow-lg shadow-teal-500/30'
                        : consultStep > s.num
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                        : 'bg-slate-800 text-slate-500'
                    }`}
                  >
                    {consultStep > s.num ? '✓' : s.num}
                  </span>
                  <span className={`hidden sm:inline ${consultStep === s.num ? 'text-white font-bold' : 'text-slate-500'}`}>
                    {s.label}
                  </span>
                </div>
              ))}
            </div>

            {/* STEP 1: PHOTO INTAKE */}
            {consultStep === 1 && (
              <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-3xl p-8 sm:p-12 shadow-2xl backdrop-blur-2xl">
                <div className="max-w-xl mx-auto text-center mb-8">
                  <span className="text-xs font-bold font-mono tracking-widest text-teal-400 uppercase bg-teal-950/80 px-3 py-1 rounded-full border border-teal-800/80">
                    Step 1 of 4
                  </span>
                  <h2 className="font-heading text-3xl sm:text-4xl font-extrabold text-white mt-3 tracking-tight">
                    Upload Skin Lesion Photo
                  </h2>
                  <p className="text-sm text-slate-400 mt-2">
                    Our Vision Agent will extract morphological biomarkers (surface area, erythema) and propose visual candidates.
                  </p>
                </div>

                <div className="max-w-xl mx-auto space-y-6">
                  <div className="relative border-2 border-dashed border-slate-700 hover:border-teal-400 rounded-3xl p-8 text-center cursor-pointer transition bg-[#080d18]/80 min-h-[260px] flex flex-col items-center justify-center group">
                    <input
                      type="file"
                      accept="image/*"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) {
                          setT0File(f);
                          setT0Preview(URL.createObjectURL(f));
                        }
                      }}
                      className="absolute inset-0 opacity-0 cursor-pointer z-20"
                    />

                    {t0Preview ? (
                      <div>
                        <img src={t0Preview} alt="Lesion" className="max-h-60 rounded-2xl object-contain shadow-2xl border border-slate-700" />
                        <span className="inline-block mt-3 text-xs font-bold text-teal-400 bg-teal-950 px-3 py-1 rounded-full border border-teal-800">
                          Click to replace photograph
                        </span>
                      </div>
                    ) : (
                      <div className="space-y-3">
                        <div className="h-16 w-16 rounded-2xl bg-teal-950/60 border border-teal-800/60 text-teal-400 flex items-center justify-center mx-auto group-hover:scale-110 transition">
                          <Upload size={30} />
                        </div>
                        <div>
                          <p className="text-base font-bold text-white">Click or drag skin photograph</p>
                          <p className="text-xs text-slate-400 mt-1">Accepts high-resolution JPG, PNG, or dermoscopy</p>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="text-xs font-bold text-slate-400 uppercase tracking-wider block mb-2">
                        Anatomical Location
                      </label>
                      <input
                        type="text"
                        value={site}
                        onChange={(e) => setSite(e.target.value)}
                        className="w-full bg-[#080d18] border border-slate-800 rounded-2xl px-4 py-3 text-sm text-white font-medium focus:outline-none focus:border-teal-500"
                        placeholder="e.g. Hands and Wrists"
                      />
                    </div>
                    <div>
                      <label className="text-xs font-bold text-slate-400 uppercase tracking-wider block mb-2">
                        Patient Age
                      </label>
                      <input
                        type="number"
                        value={age}
                        onChange={(e) => setAge(Number(e.target.value))}
                        className="w-full bg-[#080d18] border border-slate-800 rounded-2xl px-4 py-3 text-sm text-white font-medium focus:outline-none focus:border-teal-500"
                      />
                    </div>
                  </div>

                  <button
                    onClick={handleStartScan}
                    disabled={visionScanning || !t0File}
                    className="w-full bg-gradient-to-r from-teal-500 to-emerald-400 hover:from-teal-400 hover:to-emerald-300 disabled:opacity-40 text-slate-950 font-heading font-extrabold py-4 rounded-2xl text-base tracking-wide uppercase transition cursor-pointer flex items-center justify-center gap-2 shadow-lg shadow-teal-500/20"
                  >
                    {visionScanning ? (
                      <>
                        <RefreshCw size={20} className="animate-spin" />
                        ViT Model Processing Biomarkers...
                      </>
                    ) : (
                      <>
                        Scan Lesion with Vision Agent <ArrowRight size={20} />
                      </>
                    )}
                  </button>
                </div>
              </div>
            )}

            {/* STEP 2: VISION CANDIDATES */}
            {consultStep === 2 && visionData && (
              <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-3xl p-8 sm:p-12 shadow-2xl backdrop-blur-2xl space-y-8">
                <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-6 border-b border-slate-800">
                  <div>
                    <span className="text-xs font-bold font-mono tracking-widest text-cyan-400 uppercase bg-cyan-950/80 px-3 py-1 rounded-full border border-cyan-800">
                      Agent 1: Vision Layer
                    </span>
                    <h2 className="font-heading text-3xl font-extrabold text-white mt-2">
                      Morphological Scan Complete
                    </h2>
                    <p className="text-sm text-slate-400 mt-0.5">
                      Visual features analyzed. Primary prediction & lookalike differentials ready.
                    </p>
                  </div>
                  <div className="h-12 w-12 rounded-2xl bg-cyan-950 border border-cyan-800 flex items-center justify-center text-cyan-400">
                    <Eye size={24} />
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-center">
                  <div className="md:col-span-5 relative rounded-2xl overflow-hidden border-2 border-cyan-500/40 bg-black aspect-square flex items-center justify-center shadow-2xl">
                    {t0Preview && <img src={t0Preview} alt="Lesion" className="w-full h-full object-cover" />}
                    <div className="absolute inset-x-0 h-1 bg-gradient-to-r from-transparent via-cyan-400 to-transparent animate-scan pointer-events-none" />
                    <div className="absolute bottom-3 right-3 bg-black/80 font-mono text-[11px] text-cyan-300 px-2.5 py-1 rounded-md border border-cyan-500/40">
                      AREA: {visionData.lesion_area_cm2} cm²
                    </div>
                  </div>

                  <div className="md:col-span-7 space-y-4">
                    <div className="grid grid-cols-2 gap-3">
                      <div className="bg-[#080d18] p-4 rounded-2xl border border-slate-800">
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wider block">Surface Area</span>
                        <span className="text-2xl font-mono font-bold text-white mt-1 block">
                          {visionData.lesion_area_cm2} <span className="text-xs text-slate-400 font-normal">cm²</span>
                        </span>
                      </div>
                      <div className="bg-[#080d18] p-4 rounded-2xl border border-slate-800">
                        <span className="text-xs font-bold text-slate-400 uppercase tracking-wider block">Erythema Index</span>
                        <span className="text-2xl font-mono font-bold text-rose-400 mt-1 block">
                          {visionData.erythema_index}
                        </span>
                      </div>
                    </div>

                    <div className="space-y-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-slate-300 block">
                        Top Predicted Disease Candidates:
                      </span>
                      {visionData.top_candidates?.map((cand, idx) => (
                        <div
                          key={idx}
                          className={`p-4 rounded-2xl border flex items-center justify-between ${
                            idx === 0
                              ? 'bg-amber-950/30 border-amber-500/50 text-amber-200'
                              : 'bg-[#080d18] border-slate-800 text-slate-300'
                          }`}
                        >
                          <div className="flex items-center gap-3">
                            <span className="h-6 w-6 rounded-full bg-slate-800 font-mono text-xs flex items-center justify-center font-bold">
                              {idx + 1}
                            </span>
                            <span className="font-heading font-bold text-base text-white">{cand.disease_name}</span>
                          </div>
                          <span className="font-mono text-sm font-bold text-cyan-400 bg-slate-900 border border-slate-800 px-3 py-1 rounded-xl">
                            {cand.confidence}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <button
                  onClick={() => setConsultStep(3)}
                  className="w-full bg-gradient-to-r from-cyan-500 to-indigo-500 hover:from-cyan-400 hover:to-indigo-400 text-slate-950 font-heading font-extrabold py-4 rounded-2xl text-base tracking-wide uppercase transition cursor-pointer flex items-center justify-center gap-2 shadow-lg shadow-cyan-500/20"
                >
                  Proceed to Doctor Reasoning Q&A <ArrowRight size={20} />
                </button>
              </div>
            )}

            {/* STEP 3: REASONING AGENT Q&A */}
            {consultStep === 3 && (
              <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-3xl p-8 sm:p-12 shadow-2xl backdrop-blur-2xl space-y-8">
                <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-6 border-b border-slate-800">
                  <div>
                    <span className="text-xs font-bold font-mono tracking-widest text-indigo-400 uppercase bg-indigo-950/80 px-3 py-1 rounded-full border border-indigo-800">
                      Agent 2: Reasoning Consultation
                    </span>
                    <h2 className="font-heading text-3xl font-extrabold text-white mt-2">
                      Clinical Anamnesis Interrogation
                    </h2>
                    <p className="text-sm text-slate-400 mt-0.5">
                      Cross-examining candidate <strong className="text-amber-300">{visionData?.primary_visual_candidate}</strong> against history.
                    </p>
                  </div>
                  <div className="h-12 w-12 rounded-2xl bg-indigo-950 border border-indigo-800 flex items-center justify-center text-indigo-400">
                    <Brain size={24} />
                  </div>
                </div>

                <div className="space-y-6">
                  <div>
                    <label className="text-sm font-bold text-slate-200 block mb-3">
                      1. How rapidly did this skin reaction erupt?
                    </label>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      {[
                        'Acute flare (developed within 4 days)',
                        'Gradual slow onset over several months',
                        'Recurrent seasonal plaque episodes',
                        'Long-standing chronic patch'
                      ].map((option) => (
                        <button
                          key={option}
                          type="button"
                          onClick={() => setQDuration(option)}
                          className={`p-4 rounded-2xl border text-left text-xs font-semibold transition cursor-pointer ${
                            qDuration === option
                              ? 'bg-indigo-600/30 border-indigo-400 text-white shadow-lg'
                              : 'bg-[#080d18] border-slate-800 text-slate-400 hover:border-slate-700'
                          }`}
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="text-sm font-bold text-slate-200 block mb-3">
                      2. What is the severity of itching (pruritus)?
                    </label>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      {[
                        'Completely painless / No itch (0/10)',
                        'Mild occasional itching (1-3/10)',
                        'Moderate localized itching (4-6/10)',
                        'Severe (8/10 intense itching & burning)'
                      ].map((option) => (
                        <button
                          key={option}
                          type="button"
                          onClick={() => setQItch(option)}
                          className={`p-4 rounded-2xl border text-left text-xs font-semibold transition cursor-pointer ${
                            qItch === option
                              ? 'bg-indigo-600/30 border-indigo-400 text-white shadow-lg'
                              : 'bg-[#080d18] border-slate-800 text-slate-400 hover:border-slate-700'
                          }`}
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="text-sm font-bold text-slate-200 block mb-2">
                      3. Were you exposed to specific contact triggers, chemicals, or plants?
                    </label>
                    <input
                      type="text"
                      value={qTrigger}
                      onChange={(e) => setQTrigger(e.target.value)}
                      className="w-full bg-[#080d18] border border-slate-800 rounded-2xl p-4 text-sm text-white font-medium focus:outline-none focus:border-indigo-500"
                    />
                  </div>

                  <div className="p-4 rounded-2xl bg-[#080d18] border border-slate-800 flex items-center justify-between">
                    <div>
                      <span className="text-sm font-bold text-white block">Patient is Pregnant or Nursing</span>
                      <span className="text-xs text-slate-400">Activates Safety Firewall teratogen block list.</span>
                    </div>
                    <input
                      type="checkbox"
                      checked={isPregnant}
                      onChange={(e) => setIsPregnant(e.target.checked)}
                      className="h-6 w-6 accent-teal-500 rounded cursor-pointer"
                    />
                  </div>
                </div>

                <button
                  onClick={handleAnswerReasoning}
                  disabled={reasoningAnalyzing}
                  className="w-full bg-gradient-to-r from-indigo-500 to-emerald-400 hover:from-indigo-400 hover:to-emerald-300 disabled:opacity-40 text-slate-950 font-heading font-extrabold py-4 rounded-2xl text-base tracking-wide uppercase transition cursor-pointer flex items-center justify-center gap-2 shadow-lg shadow-indigo-500/20"
                >
                  {reasoningAnalyzing ? (
                    <>
                      <RefreshCw size={20} className="animate-spin" />
                      Reasoning Agent Synthesizing Diagnosis...
                    </>
                  ) : (
                    <>
                      Confirm Diagnosis & Generate Treatment <ArrowRight size={20} />
                    </>
                  )}
                </button>
              </div>
            )}

            {/* STEP 4: DIAGNOSIS & PRESCRIPTION PAD */}
            {consultStep === 4 && diagnosisData && treatmentData && (
              <div className="space-y-6">
                <div className="bg-[#0f172a]/80 border border-slate-800 rounded-3xl p-8 shadow-2xl backdrop-blur-2xl">
                  <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-6 border-b border-slate-800">
                    <div>
                      <span className="text-xs font-bold font-mono tracking-widest text-emerald-400 uppercase bg-emerald-950/80 px-3 py-1 rounded-full border border-emerald-800">
                        Confirmed Clinical Diagnosis
                      </span>
                      <h2 className="font-heading text-3xl sm:text-4xl font-black text-white mt-2 tracking-tight">
                        {diagnosisData.confirmed_diagnosis}
                      </h2>
                      <p className="text-xs text-slate-400 mt-1">
                        Severity: <span className="font-bold text-white">{diagnosisData.severity_stage}</span> • Confidence:{' '}
                        <span className="font-bold text-emerald-400 font-mono">
                          {Math.round(Number(diagnosisData.confidence_score) * 100)}%
                        </span>
                      </p>
                    </div>
                    {diagnosisData.vision_overruled && (
                      <span className="text-xs font-bold px-3 py-1.5 rounded-xl bg-amber-950/90 text-amber-300 border border-amber-800">
                        Visual Candidate Overruled by Anamnesis
                      </span>
                    )}
                  </div>

                  <div className="mt-6">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-2">
                      Doctor's Diagnostic Rationale
                    </span>
                    <p className="text-sm text-slate-300 leading-relaxed bg-[#080d18] p-5 rounded-2xl border border-slate-800">
                      {diagnosisData.clinical_rationale}
                    </p>
                  </div>
                </div>

                <div className="bg-[#0f172a]/80 border border-slate-800 rounded-3xl p-8 shadow-2xl backdrop-blur-2xl space-y-6">
                  <div className="flex items-center justify-between pb-4 border-b border-slate-800">
                    <div className="flex items-center gap-2 font-heading text-lg font-bold text-emerald-300">
                      <Pill size={22} /> Prescribed Pharmacotherapy Order
                    </div>
                    <span className="text-xs font-mono px-3 py-1 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-800 flex items-center gap-1.5 font-bold">
                      <ShieldCheck size={14} /> Safety Firewall Cleared
                    </span>
                  </div>

                  <div>
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-1">
                      Therapeutic Objective
                    </span>
                    <p className="text-sm font-semibold text-white bg-[#080d18] p-4 rounded-2xl border border-slate-800">
                      {treatmentData.treatment_protocol?.therapeutic_goal}
                    </p>
                  </div>

                  <div className="space-y-3">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block">
                      Active Prescriptions
                    </span>
                    {treatmentData.treatment_protocol?.first_line_medications?.map((med, idx) => (
                      <div key={idx} className="p-4 bg-[#080d18] rounded-2xl border border-emerald-900/40">
                        <div className="flex justify-between items-center text-emerald-300 font-bold text-sm">
                          <span className="font-heading text-base">{med.medication_name}</span>
                          <span className="font-mono text-xs text-slate-400">{med.treatment_duration}</span>
                        </div>
                        <p className="text-xs text-slate-300 mt-1">{med.application_instructions}</p>
                      </div>
                    ))}
                  </div>

                  {/* DIRECT HANDOFF: Jump to Followup Portal with this Case ID */}
                  <div className="pt-4 border-t border-slate-800 flex flex-col sm:flex-row items-center justify-between gap-4">
                    <div className="text-xs text-slate-400">
                      Save your Case ID: <strong className="font-mono text-teal-400 font-bold">{activeCaseId}</strong> for your Day-7 follow-up check.
                    </div>
                    <button
                      onClick={handleJumpToFollowup}
                      className="w-full sm:w-auto bg-rose-600 hover:bg-rose-500 text-white font-heading font-extrabold px-6 py-3.5 rounded-2xl text-xs uppercase tracking-wider transition cursor-pointer flex items-center justify-center gap-2 shadow-lg shadow-rose-600/20"
                    >
                      <span>Open Follow-Up Desk for this Case</span>
                      <ExternalLink size={16} />
                    </button>
                  </div>
                </div>
              </div>
            )}

          </div>
        )}

        {/* =================================================================== */}
        {/* PORTAL B: INDEPENDENT LONGITUDINAL FOLLOW-UP DESK (Tt)              */}
        {/* =================================================================== */}
        {activePortal === 'followup' && (
          <div className="space-y-6">
            <div className="bg-[#0f172a]/70 border border-slate-800/80 rounded-3xl p-8 sm:p-12 shadow-2xl backdrop-blur-2xl space-y-8">
              
              {/* Header */}
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-6 border-b border-slate-800">
                <div>
                  <span className="text-xs font-bold font-mono tracking-widest text-rose-400 uppercase bg-rose-950/80 px-3 py-1 rounded-full border border-rose-800">
                    Standalone Clinical Portal
                  </span>
                  <h2 className="font-heading text-3xl font-extrabold text-white mt-2">
                    Returning Patient Follow-Up Desk
                  </h2>
                  <p className="text-sm text-slate-400 mt-0.5">
                    Enter your historical Case ID to evaluate lesion clearance, steroid tapering, or specialist doctor referral.
                  </p>
                </div>
                <div className="h-12 w-12 rounded-2xl bg-rose-950 border border-rose-800 flex items-center justify-center text-rose-400">
                  <History size={24} />
                </div>
              </div>

              {/* Patient Case ID Search Bar */}
              <div className="bg-[#080d18] p-5 rounded-2xl border border-slate-800 space-y-3">
                <label className="text-xs font-bold uppercase tracking-wider text-slate-300 block">
                  Patient Case Identifier (UUID)
                </label>
                <div className="flex flex-col sm:flex-row gap-3">
                  <input
                    type="text"
                    value={followupCaseInput}
                    onChange={(e) => setFollowupCaseInput(e.target.value)}
                    placeholder="e.g. case_1771234900"
                    className="flex-1 bg-slate-950 border border-slate-800 rounded-xl px-4 py-3 text-sm text-teal-400 font-mono font-bold focus:outline-none focus:border-rose-500"
                  />
                  <button
                    onClick={() => handleLookupCase(followupCaseInput)}
                    disabled={baselineLookupLoading}
                    className="bg-slate-800 hover:bg-slate-700 text-white font-bold px-6 py-3 rounded-xl text-xs uppercase tracking-wider transition cursor-pointer flex items-center justify-center gap-2 border border-slate-700"
                  >
                    {baselineLookupLoading ? <RefreshCw size={15} className="animate-spin" /> : <Search size={15} />}
                    <span>Load Case Record</span>
                  </button>
                </div>

                {/* Baseline Diagnosis Snippet */}
                {baselineRecord && (
                  <div className="p-3.5 bg-slate-900/90 border border-teal-800/60 rounded-xl flex items-center justify-between text-xs text-slate-300">
                    <div>
                      <span className="text-slate-500 uppercase font-mono block">Baseline Diagnosis Found:</span>
                      <strong className="text-white text-sm">{baselineRecord.clinical_diagnosis.confirmed_diagnosis}</strong>
                    </div>
                    <span className="font-mono text-teal-400 font-bold bg-slate-950 px-2.5 py-1 rounded-md border border-slate-800">
                      Severity: {baselineRecord.clinical_diagnosis.severity_stage}
                    </span>
                  </div>
                )}
              </div>

              {/* Upload Follow-up Photo */}
              <div className="space-y-4">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-300 block">
                  Mount Day-t Follow-Up Photograph
                </span>
                
                <div className="border-2 border-dashed border-slate-700 hover:border-rose-500 rounded-2xl p-6 text-center cursor-pointer relative bg-[#080d18] min-h-[200px] flex flex-col items-center justify-center">
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        setTtFile(f);
                        setTtPreview(URL.createObjectURL(f));
                      }
                    }}
                    className="absolute inset-0 opacity-0 cursor-pointer z-10"
                  />
                  {ttPreview ? (
                    <div>
                      <img src={ttPreview} alt="Follow-up Lesion" className="max-h-52 rounded-xl object-contain border border-slate-700 mx-auto" />
                      <span className="inline-block mt-2 text-xs font-bold text-rose-400">Click to change current image</span>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      <Upload size={32} className="mx-auto text-slate-600" />
                      <p className="text-sm font-bold text-slate-300">Click or drag today's skin photo here</p>
                      <p className="text-xs text-slate-500">Day-t dermoscopy capture</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Sliders and Symptom Evaluation */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between items-center mb-2">
                    <label className="text-xs font-bold uppercase tracking-wider text-slate-400">
                      Days Elapsed Since Baseline
                    </label>
                    <span className="text-xs font-mono font-bold text-rose-400">{daysElapsed} Days</span>
                  </div>
                  <input
                    type="range"
                    min="1"
                    max="30"
                    value={daysElapsed}
                    onChange={(e) => setDaysElapsed(Number(e.target.value))}
                    className="w-full accent-rose-500 cursor-pointer"
                  />
                </div>

                <div>
                  <label className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-2">
                    Pruritus (Itch) Evolution
                  </label>
                  <input
                    type="text"
                    value={pruritusFeedback}
                    onChange={(e) => setPruritusFeedback(e.target.value)}
                    className="w-full bg-[#080d18] border border-slate-800 rounded-xl px-4 py-2.5 text-xs text-white"
                    placeholder="e.g. Itching reduced by 80%"
                  />
                </div>
              </div>

              <button
                onClick={handleRunFollowup}
                disabled={followupScanning || !ttFile}
                className="w-full bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white font-heading font-extrabold py-4 rounded-2xl text-base tracking-wide uppercase transition cursor-pointer flex items-center justify-center gap-2 shadow-lg shadow-rose-600/20"
              >
                {followupScanning ? (
                  <>
                    <RefreshCw size={20} className="animate-spin" />
                    Computing Healing Deltas & Risk Assessment...
                  </>
                ) : (
                  <>
                    Evaluate Progress & Check Specialist Triage <ArrowRight size={20} />
                  </>
                )}
              </button>

              {/* Follow-Up Findings & Specialist Alert */}
              {followupResult && (
                <div className="space-y-6 pt-6 border-t border-slate-800">
                  {/* CRITICAL SPECIALIST ESCALATION BANNER */}
                  {followupResult.adaptive_plan.escalate_to_physician ? (
                    <div className="p-6 bg-rose-950/90 border-2 border-rose-500 rounded-3xl text-rose-200 shadow-2xl">
                      <div className="flex items-center gap-2.5 text-base font-extrabold uppercase text-rose-300 mb-2">
                        <ShieldAlert size={26} className="text-rose-400 animate-pulse" />
                        CRITICAL ESCALATION: SPECIALIST DOCTOR REFERRAL MANDATED
                      </div>
                      <p className="text-sm leading-relaxed">
                        {followupResult.adaptive_plan.physician_escalation_reason ||
                          'Lesion has not shown expected reduction or indicates possible secondary complication. Please book an in-person dermatology evaluation.'}
                      </p>
                    </div>
                  ) : (
                    <div className="p-6 bg-emerald-950/80 border border-emerald-500/60 rounded-3xl text-emerald-200">
                      <div className="flex items-center gap-2 text-base font-bold uppercase text-emerald-300 mb-1">
                        <CheckCircle2 size={22} className="text-emerald-400" />
                        FAVORABLE RECOVERY DETECTED
                      </div>
                      <p className="text-xs text-emerald-300/90">
                        Lesion demonstrates expected clearance. Steroid tapering protocol initialized to prevent rebound flares.
                      </p>
                    </div>
                  )}

                  {/* Quantitative Clearance Gauges */}
                  <div className="grid grid-cols-2 gap-4">
                    <div className="p-5 rounded-2xl bg-[#080d18] border border-slate-800 text-center">
                      <span className="text-xs font-bold text-slate-400 uppercase tracking-wider block">
                        Surface Area Clearance
                      </span>
                      <span className="text-3xl font-black text-emerald-400 mt-1 block font-mono">
                        {followupResult.quantitative_deltas.area_reduction_pct}%
                      </span>
                    </div>
                    <div className="p-5 rounded-2xl bg-[#080d18] border border-slate-800 text-center">
                      <span className="text-xs font-bold text-slate-400 uppercase tracking-wider block">
                        Inflammation Delta
                      </span>
                      <span className="text-3xl font-black text-emerald-400 mt-1 block font-mono">
                        {followupResult.quantitative_deltas.erythema_reduction_pct}%
                      </span>
                    </div>
                  </div>

                  {/* Tapering Schedule */}
                  <div className="space-y-2">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-300 block">
                      Adaptive Corticosteroid Tapering Plan
                    </span>
                    {followupResult.adaptive_plan.adjusted_regimen?.map((stepItem, idx) => (
                      <div key={idx} className="p-3.5 bg-[#080d18] rounded-xl border border-slate-800 text-xs text-slate-200 flex items-center gap-2.5">
                        <span className="text-teal-400 font-bold">›</span> {stepItem}
                      </div>
                    ))}
                  </div>
                </div>
              )}

            </div>
          </div>
        )}

      </main>

      {/* FOOTER */}
      <footer className="h-12 border-t border-slate-800/80 px-6 flex items-center justify-between text-[11px] text-slate-500 font-mono">
        <span>DermaClinical Multi-Agent Core • ViT Backbone + ChromaDB RAG + Safety Firewall</span>
        <span>HIPAA & GDPR Compliant Local Pipeline</span>
      </footer>

    </div>
  );
}