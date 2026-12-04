
import json
import math

from pathlib import Path
from datetime import datetime, timezone

from config import Settings, get_settings


class ValidationAgent:

    def __init__(self, thresholds=None, report_path=None, settings: Settings | None = None):

        cfg = settings or get_settings()

        # Seuils de validation configurables
        self.thresholds = thresholds or dict(cfg.validation_thresholds)

        resolved_report = Path(report_path) if report_path else cfg.validation_report_path
        self.reports_dir = resolved_report.parent
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.report_path = resolved_report

        self.validation_result = None

    # ==========================================
    # 1. VALIDATION DES METRIQUES
    # ==========================================

    def validate(self, metrics):

        print("\n========== MODEL VALIDATION ==========")

        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Les métriques sont absentes ou invalides.")

        results = {}
        errors = []

        # Vérifier chaque métrique attendue
        for metric_name, threshold in self.thresholds.items():

            if metric_name not in metrics:
                errors.append(
                    f"Métrique manquante : {metric_name}"
                )
                continue

            value = metrics[metric_name]

            # Vérifier le type et la validité numérique
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                errors.append(
                    f"Métrique invalide : {metric_name}"
                )
                continue

            if not 0 <= threshold <= 1:
                errors.append(
                    f"Seuil invalide : {metric_name}"
                )
                continue

            passed = value >= threshold

            results[metric_name] = {
                "value": float(value),
                "threshold": float(threshold),
                "passed": passed
            }

            status = "PASS" if passed else "FAIL"

            print(
                f"{metric_name}: {value:.4f} "
                f"(minimum: {threshold:.4f}) [{status}]"
            )

        # Décision finale
        all_metrics_checked = (
            len(results) == len(self.thresholds)
        )

        accepted = (
            all_metrics_checked
            and not errors
            and all(
                result["passed"]
                for result in results.values()
            )
        )

        self.validation_result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "ACCEPTED" if accepted else "REJECTED",
            "accepted": accepted,
            "thresholds": self.thresholds,
            "metrics": results,
            "errors": errors
        }

        print("\nValidation result:",
              self.validation_result["status"])

        return accepted

    # ==========================================
    # 2. SAUVEGARDE DU RAPPORT
    # ==========================================

    def save_report(self):

        if self.validation_result is None:
            raise RuntimeError(
                "Aucune validation à enregistrer."
            )

        with self.report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.validation_result,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Validation report saved:",
              self.report_path)

        return True
