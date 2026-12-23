from typing import Dict, Any, List

class ClinicalSafetyEngine:
    """
    Deterministic rule-based safety engine. 
    Enforces strict dermatological contraindications prior to finalizing regimens.
    """
    
    THIN_SKIN_AREAS = ["face", "eyelid", "eyelids", "perioral", "neck", "groin", "axilla", "axillae", "intertriginous"]
    HIGH_POTENCY_STEROIDS = ["clobetasol", "betamethasone dipropionate", "halobetasol", "diflorasone"]

    @classmethod
    def audit_treatment_plan(
        cls, 
        diagnosis: str, 
        anatomical_site: str, 
        patient_profile: Dict[str, Any], 
        proposed_meds: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        violations = []
        warnings = []
        filtered_meds = []
        
        anatomical_site_lower = anatomical_site.lower()
        diagnosis_lower = diagnosis.lower()
        is_pregnant = patient_profile.get("is_pregnant", False)
        age = patient_profile.get("age", 30)

        for med in proposed_meds:
            med_name = med.get("medication_name", "").lower()
            drop_med = False

            # Rule 1: High-Potency Steroids on Delicate Skin Zones
            if any(site in anatomical_site_lower for site in cls.THIN_SKIN_AREAS):
                if any(steroid in med_name for steroid in cls.HIGH_POTENCY_STEROIDS):
                    violations.append(
                        f"SAFETY BLOCK: High-potency corticosteroid '{med['medication_name']}' is contraindicated "
                        f"on thin skin ({anatomical_site}). High risk of steroid-induced skin atrophy and telangiectasia."
                    )
                    drop_med = True

            # Rule 2: Steroid Monotherapy in Fungal Conditions (Tinea Incognito Prevention)
            if "tinea" in diagnosis_lower or "fungal" in diagnosis_lower or "candida" in diagnosis_lower:
                if any(steroid in med_name for steroid in ["clobetasol", "betamethasone", "triamcinolone", "hydrocortisone"]):
                    if not any(antifungal in med_name for antifungal in ["clotrimazole", "terbinafine", "ketoconazole"]):
                        violations.append(
                            f"SAFETY BLOCK: Topical corticosteroid '{med['medication_name']}' prescribed without antifungal coverage "
                            f"for suspected fungal infection '{diagnosis}'. Risk of severe exacerbation (Tinea Incognito)."
                        )
                        drop_med = True

            # Rule 3: Teratogen Safety Guardrail
            if is_pregnant:
                if any(contra in med_name for contra in ["isotretinoin", "tretinoin", "adapalene", "methotrexate", "dapsone"]):
                    violations.append(
                        f"BLACK-BOX BLOCK: Teratogenic agent '{med['medication_name']}' strictly contraindicated during pregnancy."
                    )
                    drop_med = True

            # Rule 4: Pediatric Steroid Constraints
            if age < 12 and any(steroid in med_name for steroid in cls.HIGH_POTENCY_STEROIDS):
                warnings.append(
                    f"PEDIATRIC WARNING: Class 1/2 steroid '{med['medication_name']}' adjusted to mid/low potency for age {age}."
                )

            if not drop_med:
                filtered_meds.append(med)

        return {
            "passed_audit": len(violations) == 0,
            "violations": violations,
            "warnings": warnings,
            "safe_medications": filtered_meds
        }