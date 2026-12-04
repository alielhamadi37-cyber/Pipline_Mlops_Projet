
import pandas as pd
import numpy as np
import json
import great_expectations as gx

from pathlib import Path


class DataQuality:

    def __init__(self, file_path, target_columns=None, output_dir=None):

        self.file_path = Path(file_path)

        self.df = pd.read_csv(self.file_path)

        # Colonnes cibles à protéger pendant le nettoyage
        self.target_columns = target_columns or [
            "target",
            "diagnosis"
        ]

        self.output_dir = Path(output_dir) if output_dir else Path("data/processed")

        self.gx_validation_success = False

        self.report = {
            "source": str(self.file_path),
            "initial_shape": list(self.df.shape),
            "problems": {},
            "actions": {}
        }

    # --------------------------------------------------
    # 1. ANALYSE INITIALE
    # --------------------------------------------------

    def profile_data(self):

        print("\n========== DATA PROFILING ==========")

        print("Dimensions :", self.df.shape)

        print("\nTypes de données :")
        print(self.df.dtypes)

        print("\nValeurs manquantes :")
        print(self.df.isnull().sum())

        print("\nDoublons :", self.df.duplicated().sum())

        print("\nStatistiques descriptives :")
        print(self.df.describe(include="all").T)

        self.report["problems"]["missing_values"] = (
            self.df.isnull().sum().to_dict()
        )

        self.report["problems"]["duplicates"] = int(
            self.df.duplicated().sum()
        )

    # --------------------------------------------------
    # 2. NETTOYAGE DES VALEURS INFINIES
    # --------------------------------------------------

    def clean_infinite_values(self):

        print("\n========== INFINITE VALUES ==========")

        numeric_columns = self.df.select_dtypes(
            include=np.number
        ).columns

        count = 0

        for col in numeric_columns:

            mask = ~np.isfinite(self.df[col])

            count += int(mask.sum())

            self.df.loc[mask, col] = np.nan

        self.report["actions"]["infinite_values"] = count

        print(f"Valeurs infinies converties : {count}")

    # --------------------------------------------------
    # 3. SUPPRESSION DES COLONNES VIDES
    # --------------------------------------------------

    def remove_empty_columns(self):

        empty_columns = self.df.columns[
            self.df.isnull().all()
        ].tolist()

        self.df = self.df.drop(columns=empty_columns)

        self.report["actions"]["empty_columns_removed"] = (
            empty_columns
        )

        print(
            "\nColonnes entièrement vides supprimées :",
            empty_columns
        )

    # --------------------------------------------------
    # 4. NETTOYAGE DES TEXTES
    # --------------------------------------------------

    def clean_text_values(self):

        count = 0

        text_columns = self.df.select_dtypes(
            include=["object", "string"]
        ).columns

        for col in text_columns:

            before = self.df[col].copy()

            self.df[col] = self.df[col].map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

            count += int((before != self.df[col]).sum())

            self.df[col] = self.df[col].replace(
                ["", "NA", "N/A", "null", "None"],
                np.nan
            )

        self.report["actions"]["text_values_cleaned"] = count

        print("\nValeurs textuelles normalisées :", count)

    # --------------------------------------------------
    # 5. SUPPRESSION DES DOUBLONS
    # --------------------------------------------------

    def remove_duplicates(self):

        before = len(self.df)

        self.df = self.df.drop_duplicates()

        removed = before - len(self.df)

        self.report["actions"]["duplicates_removed"] = removed

        print("\nDoublons supprimés :", removed)

    # --------------------------------------------------
    # 6. GESTION DES VALEURS MANQUANTES
    # --------------------------------------------------

    def handle_missing_values(self):

        print("\n========== MISSING VALUES ==========")

        # Une valeur cible manquante ne doit pas être inventée
        valid_targets = [
            col for col in self.target_columns
            if col in self.df.columns
        ]

        for col in valid_targets:

            before = len(self.df)

            self.df = self.df.dropna(subset=[col])

            removed = before - len(self.df)

            if removed:
                print(f"{col} : {removed} lignes supprimées")

        actions = {}

        for col in self.df.columns:

            missing = int(self.df[col].isnull().sum())

            if missing == 0:
                continue

            if col in self.target_columns:
                continue

            if pd.api.types.is_numeric_dtype(self.df[col]):

                median = self.df[col].median()

                if pd.isna(median):
                    continue

                self.df[col] = self.df[col].fillna(median)

                actions[col] = {
                    "method": "median",
                    "replaced": missing
                }

            else:

                mode = self.df[col].mode(dropna=True)

                if not mode.empty:

                    self.df[col] = self.df[col].fillna(
                        mode.iloc[0]
                    )

                    actions[col] = {
                        "method": "mode",
                        "replaced": missing
                    }

        self.report["actions"]["missing_values"] = actions

        print("Traitement des valeurs manquantes terminé.")

    # --------------------------------------------------
    # 7. DETECTION DES VALEURS ABERRANTES
    # --------------------------------------------------

    def detect_outliers(self):

        print("\n========== OUTLIERS DETECTION ==========")

        outlier_report = {}

        numeric_columns = self.df.select_dtypes(
            include=np.number
        ).columns

        for col in numeric_columns:

            if col in self.target_columns:
                continue

            series = self.df[col].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            if iqr == 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (self.df[col] < lower) |
                (self.df[col] > upper)
            )

            count = int(mask.sum())

            if count > 0:

                outlier_report[col] = {
                    "count": count,
                    "lower_bound": float(lower),
                    "upper_bound": float(upper)
                }

                print(f"{col} : {count} valeurs aberrantes")

        self.report["problems"]["outliers"] = outlier_report

        print("Détection des valeurs aberrantes terminée.")

    # --------------------------------------------------
    # 8. TRAITEMENT OPTIONNEL DES OUTLIERS
    # --------------------------------------------------

    def treat_outliers(self, method="none"):

        """
        none : conserver les valeurs et les signaler.
        cap  : limiter les valeurs aux bornes IQR.
        """

        if method not in ["none", "cap"]:
            raise ValueError("Méthode inconnue : none ou cap")

        treated = {}

        if method == "none":

            print("\nOutliers conservés : aucune modification.")

            self.report["actions"]["outliers_capped"] = treated

            return

        numeric_columns = self.df.select_dtypes(
            include=np.number
        ).columns

        for col in numeric_columns:

            if col in self.target_columns:
                continue

            series = self.df[col].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            if iqr == 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (self.df[col] < lower) |
                (self.df[col] > upper)
            )

            count = int(mask.sum())

            if count:

                self.df[col] = self.df[col].clip(
                    lower=lower,
                    upper=upper
                )

                treated[col] = count

        self.report["actions"]["outliers_capped"] = treated

        print("\nOutliers limités par la méthode IQR :", treated)

    # --------------------------------------------------
    # 9. SUPPRESSION DES COLONNES CONSTANTES
    # --------------------------------------------------

    def remove_constant_columns(self):

        constant_columns = []

        for col in self.df.columns:

            if col in self.target_columns:
                continue

            if self.df[col].nunique(dropna=False) <= 1:

                constant_columns.append(col)

        self.df = self.df.drop(columns=constant_columns)

        self.report["actions"]["constant_columns_removed"] = (
            constant_columns
        )

        print("\nColonnes constantes supprimées :", constant_columns)

    # --------------------------------------------------
    # 10. VALIDATION AVEC GREAT EXPECTATIONS
    # --------------------------------------------------

    def validate_with_great_expectations(self):

        print("\n========== GREAT EXPECTATIONS VALIDATION ==========")

        try:

            # Créer le Data Context
            context = gx.get_context()

            # Créer ou récupérer la source Pandas
            source_name = "breast_cancer_source"

            try:
                data_source = context.data_sources.get(source_name)

            except Exception:
                data_source = context.data_sources.add_pandas(
                    name=source_name
                )

            # Créer ou récupérer le Data Asset
            asset_name = "breast_cancer_dataset"

            try:
                data_asset = data_source.get_asset(asset_name)

            except Exception:
                data_asset = data_source.add_dataframe_asset(
                    name=asset_name
                )

            # Créer ou récupérer le Batch Definition
            batch_name = "breast_cancer_batch"

            try:
                batch_definition = (
                    data_asset.get_batch_definition(batch_name)
                )

            except Exception:
                batch_definition = (
                    data_asset.add_batch_definition_whole_dataframe(
                        batch_name
                    )
                )

            # Envoyer le DataFrame à Great Expectations
            batch = batch_definition.get_batch(
                batch_parameters={
                    "dataframe": self.df
                }
            )

            # Définir les règles de validation
            expectations = [

                # Le dataset doit contenir au moins une ligne
                gx.expectations.ExpectTableRowCountToBeBetween(
                    min_value=1
                ),

                # Les colonnes cibles doivent exister
                gx.expectations.ExpectTableColumnsToMatchSet(
                    column_set=["target", "diagnosis"],
                    exact_match=False
                )
            ]

            # Vérifier la colonne target
            if "target" in self.df.columns:

                expectations.extend([

                    gx.expectations.ExpectColumnValuesToNotBeNull(
                        column="target"
                    ),

                    gx.expectations.ExpectColumnValuesToBeInSet(
                        column="target",
                        value_set=[0, 1]
                    )
                ])

            # Vérifier la colonne diagnosis
            if "diagnosis" in self.df.columns:

                expectations.extend([

                    gx.expectations.ExpectColumnValuesToNotBeNull(
                        column="diagnosis"
                    ),

                    gx.expectations.ExpectColumnValuesToBeInSet(
                        column="diagnosis",
                        value_set=["malignant", "benign"]
                    )
                ])

            # Exécuter toutes les validations
            results = []

            for expectation in expectations:

                result = batch.validate(expectation)

                success = bool(result.success)

                results.append({
                    "expectation": type(expectation).__name__,
                    "success": success
                })

                status = "SUCCESS" if success else "FAILED"

                print(
                    f"{type(expectation).__name__} : {status}"
                )

            # Résultat global
            validation_success = all(
                item["success"] for item in results
            )

            self.gx_validation_success = validation_success

            # Ajouter les résultats au rapport JSON
            self.report["great_expectations"] = {
                "version": gx.__version__,
                "success": validation_success,
                "results": results
            }

            print(
                "\nRésultat global Great Expectations :",
                validation_success
            )

            return validation_success

        except Exception as error:

            self.gx_validation_success = False

            self.report["great_expectations"] = {
                "version": gx.__version__,
                "success": False,
                "error": str(error)
            }

            print(
                "\nErreur Great Expectations :",
                repr(error)
            )

            return False

    # --------------------------------------------------
    # 11. VALIDATION FINALE
    # --------------------------------------------------

    def validate_data(self):

        print("\n========== FINAL VALIDATION ==========")

        missing = int(self.df.isnull().sum().sum())

        duplicates = int(self.df.duplicated().sum())

        self.report["final_shape"] = list(self.df.shape)

        valid = (
            missing == 0
            and duplicates == 0
            and self.gx_validation_success
        )

        self.report["validation"] = {
            "missing_values": missing,
            "duplicates": duplicates,
            "great_expectations": self.gx_validation_success,
            "valid": valid
        }

        print("Dimensions finales :", self.df.shape)

        print("Valeurs manquantes restantes :", missing)

        print("Doublons restants :", duplicates)

        print(
            "Great Expectations :",
            self.gx_validation_success
        )

        if valid:

            print("\nValidation globale réussie !")

        else:

            print("\nAttention : certaines validations ont échoué.")

        return valid

    # --------------------------------------------------
    # 12. SAUVEGARDE DES RESULTATS
    # --------------------------------------------------

    def save_results(self, output_dir=None):

        output_dir = Path(output_dir) if output_dir else self.output_dir

        output_dir.mkdir(parents=True, exist_ok=True)

        cleaned_file = (
            output_dir / "breast_cancer_cleaned.csv"
        )

        self.df.to_csv(cleaned_file, index=False)

        report_file = output_dir / "quality_report.json"

        with open(report_file, "w", encoding="utf-8") as file:

            json.dump(
                self.report,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        print("\nDataset nettoyé :", cleaned_file)

        print("Rapport qualité :", report_file)

    # --------------------------------------------------
    # 13. PIPELINE COMPLET
    # --------------------------------------------------

    def run(self, outlier_method="none"):

        self.profile_data()

        self.clean_infinite_values()

        self.clean_text_values()

        self.remove_empty_columns()

        self.remove_duplicates()

        self.handle_missing_values()

        self.detect_outliers()

        self.treat_outliers(method=outlier_method)

        self.remove_constant_columns()

        # Nouvelle validation Great Expectations
        self.validate_with_great_expectations()

        # Validation finale combinée
        self.validate_data()

        # Sauvegarder le dataset et le rapport
        self.save_results()


# --------------------------------------------------
# EXECUTION DIRECTE
# --------------------------------------------------

if __name__ == "__main__":

    quality = DataQuality(
        file_path="data/raw/breast_cancer_downloaded.csv",
        target_columns=["target", "diagnosis"]
    )

    quality.run(outlier_method="none")
