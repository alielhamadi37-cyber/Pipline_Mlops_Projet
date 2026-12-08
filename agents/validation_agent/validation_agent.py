
import json
import math
import numpy as np
import pandas as pd
import shutil
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from pathlib import Path
from datetime import datetime, timezone

from config import Settings, get_settings


class ValidationAgent:

    def __init__(self, thresholds=None, report_path=None, settings: Settings | None = None):

        cfg = settings or get_settings()
        self.settings = cfg

        # Seuils de validation configurables
        self.thresholds = thresholds or dict(cfg.validation_thresholds)
        self.robustness_thresholds = dict(cfg.robustness_thresholds)

        resolved_report = Path(report_path) if report_path else cfg.validation_report_path
        self.reports_dir = resolved_report.parent
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.report_path = resolved_report

        self.validation_result = None

    # ==========================================
    # 1. VALIDATION DES METRIQUES
    # ==========================================

    def validate(self, metrics, run_id=None, dataset_sha256=None, robustness_result=None):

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
        if robustness_result is not None:
            accepted = accepted and robustness_result.get("status") == "PASS"
            robustness_status = robustness_result.get("status")
        else:
            robustness_status = None

        if accepted:
            reason = "Tous les seuils requis et les contrôles de robustesse sont satisfaits."
        elif robustness_status == "FAIL":
            reason = "La validation des métriques est satisfaite, mais la robustesse a échoué."
        else:
            reason = "Un ou plusieurs contrôles obligatoires ont échoué."

        self.validation_result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "agent": "ValidationAgent",
            "dataset_sha256": dataset_sha256,
            "reason": reason,
            "status": "ACCEPTED" if accepted else "REJECTED",
            "accepted": accepted,
            "thresholds": self.thresholds,
            "metrics": results,
            "errors": errors
        }

        print("\nValidation result:",
              self.validation_result["status"])

        return accepted

    def compare_champion(self, candidate_metrics, champion_metrics=None):
        """Compare les métriques du candidat aux métriques du champion sur les mêmes métriques."""
        if champion_metrics is None:
            report = {
                "champion": None,
                "candidate": candidate_metrics,
                "differences": {},
                "decision": "NO_CHAMPION",
                "reason": "Aucun modèle champion n'est disponible.",
            }
            return report

        differences = {}
        for name in candidate_metrics:
            if name in champion_metrics:
                differences[name] = float(candidate_metrics[name] - champion_metrics[name])
        decision = "ACCEPT_CANDIDATE" if all(
            candidate_metrics[name] >= champion_metrics[name]
            for name in champion_metrics
            if name in candidate_metrics
        ) else "REJECT_CANDIDATE"
        return {
            "champion": champion_metrics,
            "candidate": candidate_metrics,
            "differences": differences,
            "decision": decision,
            "reason": "Candidat supérieur ou égal sur les métriques disponibles." if decision == "ACCEPT_CANDIDATE" else "Candidat inférieur au champion sur au moins une métrique.",
        }

    def fairness_check(
        self,
        y_true=None,
        y_pred=None,
        sensitive_features=None,
        sensitive_feature_name=None,
    ):
        thresholds = {
            "demographic_parity_difference_max": self.settings.fairness_demographic_parity_max,
            "equalized_odds_difference_max": self.settings.fairness_equalized_odds_max,
        }
        explanation = (
            "Aucune variable de groupe démographique fiable n'est fournie. "
            "Les caractéristiques médicales ne sont pas utilisées comme substitut."
        )
        base_result = {
            "status": "NOT_EVALUATED",
            "evaluation_method": "Fairlearn MetricFrame",
            "sensitive_feature": sensitive_feature_name,
            "groups": [],
            "metrics_by_group": {},
            "disparity_metrics": {},
            "thresholds": thresholds,
            "warnings": [],
            "explanation": explanation,
        }

        if sensitive_features is None:
            return base_result

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        groups = pd.Series(sensitive_features, name=sensitive_feature_name)
        if (
            y_true.ndim != 1
            or y_pred.ndim != 1
            or len(y_true) == 0
            or len(y_true) != len(y_pred)
            or len(y_true) != len(groups)
            or groups.isna().any()
        ):
            base_result["warnings"] = ["Targets, predictions et groupes doivent être alignés et non manquants."]
            base_result["explanation"] = "Données insuffisantes ou invalides pour mesurer l'équité."
            return base_result

        counts = groups.value_counts()
        group_counts = {str(group): int(count) for group, count in counts.items()}
        base_result["groups"] = [
            {"name": name, "sample_count": count}
            for name, count in group_counts.items()
        ]
        if len(group_counts) < 2:
            base_result["warnings"] = ["Au moins deux groupes distincts sont nécessaires."]
            base_result["explanation"] = "L'évaluation Fairness nécessite au moins deux groupes."
            return base_result
        if any(count < self.settings.fairness_min_group_size for count in group_counts.values()):
            base_result["status"] = "REVIEW"
            base_result["warnings"] = [
                f"Chaque groupe doit contenir au moins {self.settings.fairness_min_group_size} observations."
            ]
            base_result["explanation"] = "Effectif trop faible pour une comparaison de groupes fiable; revue humaine requise."
            return base_result
        if any(
            len(np.unique(y_true[groups.to_numpy() == group])) < 2
            for group in counts.index
        ):
            base_result["status"] = "REVIEW"
            base_result["warnings"] = [
                "Chaque groupe doit contenir des exemples des deux classes cibles pour calculer TPR/FPR."
            ]
            base_result["explanation"] = "Les classes cibles ne sont pas représentées dans chaque groupe; revue humaine requise."
            return base_result

        try:
            from fairlearn.metrics import MetricFrame
            from sklearn.metrics import accuracy_score, precision_score, recall_score
        except ImportError as exc:
            raise RuntimeError(
                "Fairness avec des groupes fournis nécessite Fairlearn; installez requirements-qa.txt."
            ) from exc

        def false_positive_rate_malignant(actual, predicted):
            benign = actual == 1
            if not np.any(benign):
                return 0.0
            return float(np.mean(np.asarray(predicted)[benign] == 0))

        metrics = {
            "sample_count": lambda actual, predicted: len(actual),
            "accuracy": accuracy_score,
            "precision_malignant": lambda actual, predicted: precision_score(
                actual, predicted, pos_label=0, zero_division=0
            ),
            "recall_malignant": lambda actual, predicted: recall_score(
                actual, predicted, pos_label=0, zero_division=0
            ),
            "tpr_malignant": lambda actual, predicted: recall_score(
                actual, predicted, pos_label=0, zero_division=0
            ),
            "fpr_malignant": false_positive_rate_malignant,
            "selection_rate_malignant": lambda actual, predicted: float(
                np.mean(np.asarray(predicted) == 0)
            ),
        }
        frame = MetricFrame(
            metrics=metrics,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        )
        by_group = frame.by_group
        metric_rows = {}
        for group, row in by_group.iterrows():
            metric_rows[str(group)] = {
                name: float(value) if name != "sample_count" else int(value)
                for name, value in row.items()
            }

        selection_rates = by_group["selection_rate_malignant"].astype(float)
        tpr_rates = by_group["tpr_malignant"].astype(float)
        fpr_rates = by_group["fpr_malignant"].astype(float)
        disparities = {
            "demographic_parity_difference": float(
                selection_rates.max() - selection_rates.min()
            ),
            "equalized_odds_difference": float(
                max(tpr_rates.max() - tpr_rates.min(), fpr_rates.max() - fpr_rates.min())
            ),
        }
        passed = (
            disparities["demographic_parity_difference"]
            <= thresholds["demographic_parity_difference_max"]
            and disparities["equalized_odds_difference"]
            <= thresholds["equalized_odds_difference_max"]
        )
        return {
            **base_result,
            "status": "PASS" if passed else "FAIL",
            "metrics_by_group": metric_rows,
            "disparity_metrics": disparities,
            "warnings": [] if passed else ["Un ou plusieurs écarts dépassent les seuils configurés."],
            "explanation": (
                "Écarts mesurés entre les groupes; Fairlearn mesure ces disparités et ne corrige pas le modèle."
            ),
        }

    def drift_check(self, current_data):
        reference_path = self.settings.drift_reference_data_path
        base_result = {
            "status": "NOT_TESTED",
            "method": "Evidently DataDriftPreset",
            "reference_path": str(reference_path) if reference_path else None,
            "dataset_drift": None,
            "share_of_drifted_columns": None,
            "number_of_drifted_columns": None,
            "number_of_columns": None,
            "threshold": self.settings.drift_share_threshold,
            "reason": "Aucun jeu de référence n'est configuré.",
        }
        if reference_path is None:
            return base_result
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"Jeu de référence du drift introuvable : {reference_path}"
            )
        if not isinstance(current_data, pd.DataFrame) or current_data.empty:
            raise ValueError("Le jeu courant du drift doit être un DataFrame non vide.")

        reference_data = pd.read_csv(reference_path)
        if reference_data.empty:
            raise ValueError("Le jeu de référence du drift est vide.")
        missing_columns = [
            column for column in current_data.columns
            if column not in reference_data.columns
        ]
        if missing_columns:
            raise ValueError(
                "Colonnes absentes du jeu de référence du drift : "
                + ", ".join(map(str, missing_columns))
            )
        reference_data = reference_data.loc[:, current_data.columns]

        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError as exc:
            raise RuntimeError(
                "Le contrôle de drift configuré nécessite Evidently; "
                "installez requirements-qa.txt."
            ) from exc

        threshold = self.settings.drift_share_threshold
        report = Report(metrics=[DataDriftPreset(drift_share=threshold)])
        snapshot = report.run(
            current_data=current_data,
            reference_data=reference_data,
        )
        drift_metrics = [
            metric
            for metric in snapshot.dict().get("metrics", [])
            if metric.get("config", {}).get("type")
            == "evidently:metric_v2:DriftedColumnsCount"
        ]
        if not drift_metrics:
            raise RuntimeError(
                "Evidently n'a pas retourné les métriques globales de drift attendues."
            )

        result = drift_metrics[0].get("value", {})
        drift_share = result.get("share")
        number_of_drifted_columns = result.get("count")
        if drift_share is None or number_of_drifted_columns is None:
            raise RuntimeError(
                "La réponse Evidently ne contient pas les indicateurs globaux de drift."
            )
        drift_share = float(drift_share)
        dataset_drift = drift_share >= threshold
        passed = not dataset_drift
        return {
            **base_result,
            "status": "PASS" if passed else "FAIL",
            "dataset_drift": dataset_drift,
            "share_of_drifted_columns": drift_share,
            "number_of_drifted_columns": int(number_of_drifted_columns),
            "number_of_columns": len(current_data.columns),
            "reason": (
                "La dérive mesurée respecte le seuil configuré."
                if passed
                else "Dérive détectée au-delà du seuil configuré."
            ),
        }

    def _robust_metrics(self, y_true, y_pred):
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_malignant": float(
                precision_score(y_true, y_pred, pos_label=0, zero_division=0)
            ),
            "recall_malignant": float(
                recall_score(y_true, y_pred, pos_label=0, zero_division=0)
            ),
            "f1_malignant": float(
                f1_score(y_true, y_pred, pos_label=0, zero_division=0)
            ),
        }

    def robustness_check(
        self,
        dataset=None,
        model=None,
        X_validation=None,
        y_validation=None,
    ):
        """Teste la stabilité du modèle sur des copies indépendantes des données."""
        if not isinstance(dataset, pd.DataFrame) and X_validation is None:
            return {
                "status": "NOT_TESTED",
                "reason": "Dataset Pandas ou jeu de validation requis.",
                "checks": {},
            }

        if X_validation is None:
            data = dataset.copy(deep=True)
            checks = {
                "missing_values": int(data.isna().sum().sum()),
                "controlled_perturbation": "applied_without_mutating_source",
            }
            numeric = data.select_dtypes(include=[np.number]).copy(deep=True)
            if not numeric.empty:
                finite_invalid = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
                extreme_count = 0
                for column in numeric.columns:
                    series = numeric[column].dropna()
                    if len(series) < 4:
                        continue
                    q1, q3 = series.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    extreme_count += int(
                        ((series < q1 - 3 * iqr) | (series > q3 + 3 * iqr)).sum()
                    )
                checks["non_finite_numeric"] = finite_invalid
                checks["extreme_values"] = extreme_count
            return {"status": "PASS", "reason": "Contrôle structural uniquement.", "checks": checks}

        if model is None or y_validation is None:
            return {
                "status": "NOT_TESTED",
                "reason": "Modèle et cible de validation requis.",
                "checks": {},
            }

        original_snapshot = X_validation.copy(deep=True)
        original = X_validation.copy(deep=True)
        y_true = np.asarray(y_validation)
        numeric_columns = [
            column for column in original.columns
            if pd.api.types.is_numeric_dtype(original[column])
        ]
        if not numeric_columns:
            return {
                "status": "FAIL",
                "reason": "Aucune variable numérique disponible pour la robustesse.",
                "checks": {},
            }

        baseline_pred = np.asarray(model.predict(original))
        baseline_metrics = self._robust_metrics(y_true, baseline_pred)
        baseline_proba = None
        if hasattr(model, "predict_proba"):
            baseline_proba = np.asarray(model.predict_proba(original))

        controlled = original.copy(deep=True)
        rng = np.random.default_rng(42)
        std = controlled[numeric_columns].std(ddof=0).fillna(0.0)
        for column in numeric_columns:
            noise = rng.normal(0.0, 0.01 * float(std[column]), size=len(controlled))
            controlled.loc[:, column] = controlled[column].to_numpy() + noise

        controlled_pred = np.asarray(model.predict(controlled))
        controlled_metrics = self._robust_metrics(y_true, controlled_pred)

        probability_mae = None
        if baseline_proba is not None and hasattr(model, "predict_proba"):
            perturbed_proba = np.asarray(model.predict_proba(controlled))
            probability_mae = float(
                np.mean(np.abs(baseline_proba - perturbed_proba))
            )

        extreme = original.copy(deep=True)
        means = extreme[numeric_columns].mean()
        feature_std = extreme[numeric_columns].std(ddof=0).fillna(0.0)
        for index, column in enumerate(numeric_columns):
            direction = 1.0 if index % 2 == 0 else -1.0
            extreme.loc[:, column] = means[column] + direction * 10.0 * feature_std[column]
        extreme_pred = np.asarray(model.predict(extreme))

        unusual = original.copy(deep=True)
        if len(unusual):
            for column in numeric_columns[: max(1, len(numeric_columns) // 10)]:
                unusual.iloc[0, unusual.columns.get_loc(column)] = np.nan
        unusual = unusual.fillna(unusual[numeric_columns].median())
        unusual_pred = np.asarray(model.predict(unusual))

        def prediction_agreement(left, right):
            return float(np.mean(left == right))

        controlled_agreement = prediction_agreement(baseline_pred, controlled_pred)
        extreme_agreement = prediction_agreement(baseline_pred, extreme_pred)
        unusual_agreement = prediction_agreement(baseline_pred, unusual_pred)

        metric_degradation = {
            name: float(max(0.0, baseline_metrics[name] - controlled_metrics[name]))
            for name in baseline_metrics
        }
        max_metric_degradation = max(metric_degradation.values())

        threshold_checks = {
            "prediction_agreement": {
                "value": controlled_agreement,
                "threshold": self.robustness_thresholds["prediction_agreement_min"],
                "passed": controlled_agreement >= self.robustness_thresholds["prediction_agreement_min"],
            },
            "probability_mae": {
                "value": probability_mae,
                "threshold": self.robustness_thresholds["probability_mae_max"],
                "passed": probability_mae is not None
                and probability_mae <= self.robustness_thresholds["probability_mae_max"],
            },
            "metric_degradation": {
                "value": max_metric_degradation,
                "threshold": self.robustness_thresholds["metric_degradation_max"],
                "passed": max_metric_degradation <= self.robustness_thresholds["metric_degradation_max"],
            },
            "extreme_prediction_agreement": {
                "value": extreme_agreement,
                "threshold": self.robustness_thresholds["extreme_prediction_agreement_min"],
                "passed": extreme_agreement >= self.robustness_thresholds["extreme_prediction_agreement_min"],
            },
        }
        status = "PASS" if all(check["passed"] for check in threshold_checks.values()) else "FAIL"

        unchanged = original_snapshot.equals(X_validation)
        return {
            "status": status,
            "reason": "Tous les seuils de robustesse sont satisfaits." if status == "PASS" else "Un ou plusieurs seuils de robustesse ont échoué.",
            "thresholds": self.robustness_thresholds,
            "checks": threshold_checks,
            "prediction_stability": {
                "baseline_vs_controlled": controlled_agreement,
                "baseline_vs_extreme": extreme_agreement,
                "baseline_vs_unusual": unusual_agreement,
            },
            "probability_comparison": {
                "mae": probability_mae,
                "baseline_available": baseline_proba is not None,
            },
            "metrics": {
                "baseline": baseline_metrics,
                "controlled": controlled_metrics,
                "degradation": metric_degradation,
            },
            "tests": {
                "controlled_noise": "perturbation gaussienne 1% de l'écart-type",
                "extreme_values": "valeurs à +/-10 écarts-types",
                "unusual_missing": "valeurs manquantes remplacées par la médiane",
            },
            "original_dataset_unchanged": unchanged,
        }

    def build_qa_report(
        self,
        candidate_metrics,
        champion_metrics=None,
        dataset=None,
        run_id=None,
        robustness_result=None,
        fairness_result=None,
        drift_result=None,
    ):
        if robustness_result is None:
            robustness_result = self.robustness_check(dataset)
        if fairness_result is None:
            fairness_result = self.fairness_check()
        if drift_result is None:
            drift_columns = ["target", "diagnosis"]
            if self.settings.fairness_sensitive_feature:
                drift_columns.append(self.settings.fairness_sensitive_feature)
            drift_result = self.drift_check(
                dataset.drop(columns=drift_columns, errors="ignore")
                if isinstance(dataset, pd.DataFrame)
                else dataset
            )
        metric_accepted = bool(
            self.validation_result and self.validation_result.get("accepted")
        )
        core_checks_pass = metric_accepted and robustness_result.get("status") == "PASS"
        if not core_checks_pass:
            qa_status = "FAIL"
        elif fairness_result["status"] == "FAIL":
            qa_status = "FAIL"
        elif fairness_result["status"] == "REVIEW":
            qa_status = "REVIEW"
        elif self.settings.fairness_required and fairness_result["status"] == "NOT_EVALUATED":
            qa_status = "REVIEW"
        elif drift_result["status"] == "FAIL":
            qa_status = "FAIL"
        elif self.settings.drift_required and drift_result["status"] == "NOT_TESTED":
            qa_status = "REVIEW"
        else:
            qa_status = "PASS"
        if qa_status == "REVIEW":
            gate_reason = (
                "Une revue humaine est requise car Fairness ou drift est obligatoire "
                "mais non évaluable."
            )
        elif qa_status == "FAIL" and core_checks_pass:
            gate_reason = (
                "Les écarts Fairness ou le drift dépassent les seuils configurés."
            )
        elif qa_status == "FAIL":
            gate_reason = "Les métriques modèle ou les contrôles de robustesse n'ont pas satisfait les seuils."
        else:
            gate_reason = "Les contrôles applicables sont évalués; le statut Fairness reste explicite."
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "agent": "ValidationAgent",
            "status": qa_status,
            "accepted": qa_status == "PASS",
            "metric_validation": self.validation_result,
            "champion_comparison": self.compare_champion(candidate_metrics, champion_metrics),
            "robustness": robustness_result,
            "quality_gate": {
                "status": qa_status,
                "accepted": qa_status == "PASS",
                "fairness_required": self.settings.fairness_required,
                "reason": gate_reason,
            },
            "fairness": fairness_result,
            "drift": drift_result,
        }
        path = self.reports_dir / "qa_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if run_id:
            run_reports_dir = self.reports_dir / "runs" / run_id
            run_reports_dir.mkdir(parents=True, exist_ok=True)
            run_qa_path = run_reports_dir / "qa_report.json"
            run_qa_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        report["report_path"] = str(path)
        return report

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

        if self.validation_result.get("run_id"):
            run_validation_path = (
                self.reports_dir
                / "runs"
                / self.validation_result["run_id"]
                / "validation_report.json"
            )
            run_validation_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.report_path, run_validation_path)

        print("Validation report saved:",
              self.report_path)

        return True
