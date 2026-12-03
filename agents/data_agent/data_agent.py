
import boto3
import hashlib
import hmac

from botocore.config import Config
from pathlib import Path


class DataAgent:

    def __init__(self):
        """Initialise la connexion à SeaweedFS."""

        self.s3 = boto3.client(
            "s3",
            endpoint_url="http://localhost:8333",
            aws_access_key_id="admin",
            aws_secret_access_key="secret",
            region_name="us-east-1",
            config=Config(signature_version="s3v4")
        )

        self.bucket_name = "mlops-datasets"

    # ==========================================
    # TEST DE CONNEXION
    # ==========================================

    def test_connection(self):
        """Vérifie la connexion au stockage."""

        try:
            response = self.s3.list_buckets()

            buckets = [
                bucket["Name"]
                for bucket in response["Buckets"]
            ]

            if self.bucket_name in buckets:
                print("Connexion SeaweedFS réussie !")
                print(f"Bucket disponible : {self.bucket_name}")
                return True

            print("Bucket introuvable.")
            return False

        except Exception as error:
            print("Erreur de connexion :", error)
            return False

    # ==========================================
    # CALCUL SHA-256
    # ==========================================

    def calculate_sha256(self, file_path):
        """
        Calcule l'empreinte SHA-256 d'un fichier.

        La lecture par blocs permet de traiter les fichiers
        volumineux sans les charger entièrement en mémoire.
        """

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {file_path}"
            )

        sha256_hash = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(4096), b""):
                sha256_hash.update(chunk)

        return sha256_hash.hexdigest()

    # ==========================================
    # UPLOAD VERS SEAWEEDFS
    # ==========================================

    def upload_file(self, file_path, object_name=None):
        """
        Envoie un fichier vers SeaweedFS.

        Calcule son empreinte SHA-256 et l'enregistre
        dans les métadonnées de l'objet.
        """

        file_path = Path(file_path)

        if not file_path.exists():
            print(f"Fichier introuvable : {file_path}")
            return False

        try:
            s3_key = object_name or file_path.name

            # Calcul de l'empreinte SHA-256
            file_hash = self.calculate_sha256(file_path)

            print("\nEmpreinte SHA-256 calculée :")
            print(file_hash)

            # Upload avec les métadonnées
            self.s3.upload_file(
                str(file_path),
                self.bucket_name,
                s3_key,
                ExtraArgs={
                    "Metadata": {
                        "sha256": file_hash
                    }
                }
            )

            print("\nFichier envoyé avec succès !")
            print(f"Bucket : {self.bucket_name}")
            print(f"Fichier : {s3_key}")
            print(f"SHA-256 : {file_hash}")

            return True

        except Exception as error:
            print("Erreur pendant l'envoi :", error)
            return False

    # ==========================================
    # DOWNLOAD DEPUIS SEAWEEDFS
    # ==========================================

    def download_file(self, file_name, destination):
        """Télécharge un fichier depuis SeaweedFS."""

        destination = Path(destination)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        try:
            self.s3.download_file(
                self.bucket_name,
                file_name,
                str(destination)
            )

            print("Téléchargement réussi !")
            print(f"Fichier : {destination}")

            return True

        except Exception as error:
            print("Erreur pendant le téléchargement :", error)
            return False

    # ==========================================
    # VERIFICATION DE L'INTEGRITE
    # ==========================================

    def verify_file_integrity(self, object_name, downloaded_file):
        """
        Vérifie l'intégrité d'un fichier téléchargé.

        Compare le SHA-256 local avec celui enregistré
        dans les métadonnées de SeaweedFS.
        """

        try:
            downloaded_file = Path(downloaded_file)

            if not downloaded_file.exists():
                print("Fichier téléchargé introuvable.")
                return False

            # Récupérer les métadonnées distantes
            response = self.s3.head_object(
                Bucket=self.bucket_name,
                Key=object_name
            )

            expected_hash = (
                response.get("Metadata", {}).get("sha256")
            )

            if not expected_hash:
                print(
                    "Hash SHA-256 absent des métadonnées distantes."
                )
                return False

            # Calculer le hash du fichier téléchargé
            actual_hash = self.calculate_sha256(downloaded_file)

            print("\n========== INTEGRITY CHECK ==========")
            print(f"Hash distant : {expected_hash}")
            print(f"Hash local   : {actual_hash}")

            # Comparer les empreintes
            if hmac.compare_digest(expected_hash, actual_hash):
                print("\nIntégrité vérifiée : fichier identique !")
                return True

            print("\nERREUR : le fichier téléchargé est différent !")
            return False

        except Exception as error:
            print("Erreur pendant la vérification :", error)
            return False

    # ==========================================
    # DOWNLOAD + VERIFICATION
    # ==========================================

    def download_and_verify_file(self, object_name, destination):
        """
        Télécharge un fichier puis vérifie son intégrité.
        """

        print("\nTéléchargement du fichier pour vérification...")

        if not self.download_file(object_name, destination):
            return False

        print("\nVérification de l'intégrité du fichier...")

        return self.verify_file_integrity(
            object_name,
            destination
        )


# ==========================================
# TEST DU DATA AGENT
# ==========================================

if __name__ == "__main__":

    agent = DataAgent()

    if agent.test_connection():

        agent.download_file(
            "breast_cancer.csv",
            "data/raw/breast_cancer_downloaded.csv"
        )
