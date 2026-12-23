from typing import Dict, Any

class LesionMetricsEngine:
    """
    Computes mathematical biomarkers and recovery trajectories
    between baseline (T0) and follow-up (Tt) clinical assessments.
    """

    @staticmethod
    def compute_progression_metrics(
        baseline_metrics: Dict[str, Any],
        followup_metrics: Dict[str, Any],
        days_elapsed: int
    ) -> Dict[str, Any]:
        t0_area = float(baseline_metrics.get("lesion_area_cm2", 1.0))
        tt_area = float(followup_metrics.get("lesion_area_cm2", 1.0))

        t0_erythema = float(baseline_metrics.get("erythema_index", 30.0))
        tt_erythema = float(followup_metrics.get("erythema_index", 30.0))

        # 1. Compute Percentage Reductions
        area_reduction_pct = round(((t0_area - tt_area) / max(t0_area, 0.01)) * 100.0, 2)
        erythema_reduction_pct = round(((t0_erythema - tt_erythema) / max(t0_erythema, 0.01)) * 100.0, 2)

        # 2. Daily Healing Velocity (cm² reduced per day)
        healing_rate_cm2_day = round((t0_area - tt_area) / max(days_elapsed, 1), 3)

        # 3. Trajectory Classification
        if area_reduction_pct >= 40.0 and erythema_reduction_pct >= 25.0:
            trajectory = "RESOLVING"
            summary = "Significant clinical improvement. Lesion area and inflammatory erythema are regressing as expected."
        elif area_reduction_pct >= 15.0 or erythema_reduction_pct >= 15.0:
            trajectory = "PARTIAL_RESPONSE"
            summary = "Moderate clinical response. Inflammation is down, but active residual lesion remains."
        elif area_reduction_pct > -10.0:
            trajectory = "STATIC_RECALCITRANT"
            summary = "Minimal clinical change. Condition is refractory to initial first-line protocol."
        else:
            trajectory = "EXACERBATING"
            summary = "Clinical worsening detected. Lesion surface area or erythema has expanded. Immediate escalation required."

        return {
            "days_elapsed": days_elapsed,
            "baseline_area_cm2": t0_area,
            "followup_area_cm2": tt_area,
            "area_reduction_pct": area_reduction_pct,
            "baseline_erythema": t0_erythema,
            "followup_erythema": tt_erythema,
            "erythema_reduction_pct": erythema_reduction_pct,
            "healing_rate_cm2_day": healing_rate_cm2_day,
            "trajectory": trajectory,
            "quantitative_summary": summary
        }