"""Authenticated CSV intake API for the Data Agent."""

import csv
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import tempfile
from threading import Lock, Thread
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, File, Header, HTTPException, UploadFile

from agents.data_agent.data_agent import DataAgent
from config import get_settings
from orchestration.orchestrator import Orchestrator
from orchestration.pipeline_state import PipelineState
from serving.schemas import FEATURE_NAMES


logger = logging.getLogger(__name__)
app = FastAPI(title="MLOps Dataset Intake", version="1.0.0")

MAX_UPLOAD_BYTES = int(os.getenv("DATA_UPLOAD_MAX_BYTES", str(50 * 1024 * 1024)))
REQUIRED_COLUMNS = set(FEATURE_NAMES) | {"target", "diagnosis"}
_RUN_LOCK = Lock()
_ACTIVE_RUN_ID: str | None = None


def _execute_pipeline(object_key: str, run_id: str) -> None:
    global _ACTIVE_RUN_ID
    try:
        Orchestrator(raw_dataset_name=object_key, run_id=run_id).run()
    except Exception:
        logger.exception("Pipeline execution unexpectedly stopped (run_id=%s)", run_id)
        try:
            state = PipelineState.load(run_id, get_settings().reports_dir)
            state.mark_failed(state.current_agent or "Orchestrator", "Arrêt inattendu du worker pipeline.")
            state.save(get_settings().reports_dir)
        except Exception:
            logger.exception("Unable to persist unexpected pipeline failure (run_id=%s)", run_id)
    finally:
        _ACTIVE_RUN_ID = None
        _RUN_LOCK.release()


def _safe_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    if not stem.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Le fichier doit être un CSV.")
    return stem[:120] or "dataset.csv"


def _canonical_column_name(name: str) -> str:
    cleaned = name.strip().lstrip("\ufeff")
    match = re.fullmatch(r"(.+)_(mean|se|worst)", cleaned, flags=re.IGNORECASE)
    if not match:
        return cleaned
    feature, statistic = match.groups()
    feature = feature.replace("_", " ").strip().lower()
    statistic = statistic.lower()
    if statistic == "mean":
        return f"mean {feature}"
    if statistic == "se":
        return f"{feature} error"
    return f"worst {feature}"


def _normalize_csv(path: Path) -> list[str]:
    """Normalize the UCI/Kaggle WDBC header and derive its binary target."""
    normalized_path = path.with_name(path.name + ".normalized")
    changes: list[str] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            headers = next(reader, None)
            if not headers:
                raise HTTPException(status_code=422, detail="Le CSV est vide ou sans en-tête.")

            renamed = [_canonical_column_name(name) for name in headers]
            if renamed != headers:
                changes.append("noms de colonnes UCI convertis au format du modèle")

            dropped_indexes = {
                index for index, name in enumerate(renamed)
                if not name or name.lower().startswith("unnamed:") or name.lower() == "id"
            }
            minimum_row_width = len(headers)
            while minimum_row_width - 1 in dropped_indexes:
                minimum_row_width -= 1
            if dropped_indexes:
                removed = [headers[index] or "colonne sans nom" for index in sorted(dropped_indexes)]
                changes.append("colonnes d'index retirées : " + ", ".join(removed))

            kept_headers = [name for index, name in enumerate(renamed) if index not in dropped_indexes]
            if len(kept_headers) != len(set(kept_headers)):
                raise HTTPException(status_code=422, detail="Le CSV contient des colonnes dupliquées après normalisation.")

            header_indexes = {name: index for index, name in enumerate(renamed) if index not in dropped_indexes}
            missing_features = set(FEATURE_NAMES) - set(kept_headers)
            derive_target = "target" not in kept_headers
            missing = set(missing_features)
            if "diagnosis" not in kept_headers:
                missing.add("diagnosis")
            if "target" not in kept_headers and not (derive_target and "diagnosis" in kept_headers):
                missing.add("target")
            allowed = set(FEATURE_NAMES) | {"target", "diagnosis"}
            extra = set(kept_headers) - allowed
            if missing or extra:
                details = []
                if missing:
                    details.append("colonnes manquantes: " + ", ".join(sorted(missing)))
                if extra:
                    details.append("colonnes inattendues: " + ", ".join(sorted(extra)))
                raise HTTPException(status_code=422, detail="Le schéma CSV ne correspond pas au modèle (" + "; ".join(details) + ").")
            if derive_target:
                changes.append("colonne target créée depuis diagnosis (M=0, B=1)")

            output_headers = [*FEATURE_NAMES, "target", "diagnosis"]
            with normalized_path.open("w", encoding="utf-8", newline="") as destination:
                writer = csv.writer(destination)
                writer.writerow(output_headers)
                row_count = 0
                for row_number, row in enumerate(reader, start=2):
                    if len(row) < minimum_row_width or len(row) > len(headers):
                        raise HTTPException(
                            status_code=422,
                            detail=f"La ligne {row_number} contient {len(row)} champs; largeur attendue entre {minimum_row_width} et {len(headers)}.",
                        )
                    values = {
                        name: row[index].strip()
                        for name, index in header_indexes.items()
                    }
                    diagnosis = values.get("diagnosis", "").strip()
                    diagnosis_code = diagnosis.upper()
                    if diagnosis_code == "M":
                        diagnosis = "malignant"
                    elif diagnosis_code == "B":
                        diagnosis = "benign"
                    values["diagnosis"] = diagnosis

                    if derive_target:
                        if diagnosis_code not in {"M", "B"}:
                            diagnosis_label = diagnosis.lower()
                            if diagnosis_label not in {"malignant", "benign"}:
                                raise HTTPException(
                                    status_code=422,
                                    detail=f"Diagnostic non reconnu à la ligne {row_number}; impossible de créer target.",
                                )
                            values["target"] = "0" if diagnosis_label == "malignant" else "1"
                        else:
                            values["target"] = "0" if diagnosis_code == "M" else "1"

                    writer.writerow([values.get(name, "") for name in output_headers])
                    row_count += 1
                if row_count == 0:
                    raise HTTPException(status_code=422, detail="Le CSV ne contient aucune observation.")
        normalized_path.replace(path)
        return changes
    finally:
        normalized_path.unlink(missing_ok=True)


def _validate_csv(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            columns = next(reader, None)
            if not columns:
                raise HTTPException(status_code=422, detail="Le CSV est vide ou sans en-tête.")
            if len(columns) != len(set(columns)):
                raise HTTPException(status_code=422, detail="Le CSV contient des noms de colonnes dupliqués.")
            missing = REQUIRED_COLUMNS - set(columns)
            extra = set(columns) - REQUIRED_COLUMNS
            if missing or extra:
                details = []
                if missing:
                    details.append("colonnes manquantes: " + ", ".join(sorted(missing)))
                if extra:
                    details.append("colonnes inattendues: " + ", ".join(sorted(extra)))
                raise HTTPException(
                    status_code=422,
                    detail="Le schéma CSV ne correspond pas au modèle (" + "; ".join(details) + ").",
                )

            row_count = 0
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(columns):
                    raise HTTPException(
                        status_code=422,
                        detail=f"La ligne {row_number} contient {len(row)} champs au lieu de {len(columns)}.",
                    )
                row_count += 1
            if row_count == 0:
                raise HTTPException(status_code=422, detail="Le CSV ne contient aucune observation.")
            return row_count
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=415, detail="Le CSV doit être encodé en UTF-8.") from exc
    except csv.Error as exc:
        raise HTTPException(status_code=422, detail=f"CSV invalide: {exc}") from exc


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "upload_token_configured": bool(os.getenv("DATA_UPLOAD_API_TOKEN")),
        "pipeline_busy": _RUN_LOCK.locked(),
    }


@app.post("/datasets")
async def upload_dataset(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
) -> dict:
    global _ACTIVE_RUN_ID
    configured_token = os.getenv("DATA_UPLOAD_API_TOKEN", "")
    if not configured_token:
        raise HTTPException(status_code=503, detail="L'upload de données n'est pas configuré.")
    expected = f"Bearer {configured_token}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Jeton d'upload invalide.")

    if not _RUN_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail=f"Un pipeline est déjà en cours (run_id={_ACTIVE_RUN_ID or 'en initialisation'}). Réessaie après sa fin.",
        )

    started = False
    try:
        filename = _safe_filename(file.filename or "")
        total_bytes = 0
        with tempfile.TemporaryDirectory(prefix="mlops-upload-") as directory:
            local_path = Path(directory) / filename
            try:
                with local_path.open("wb") as destination:
                    while chunk := await file.read(64 * 1024):
                        total_bytes += len(chunk)
                        if total_bytes > MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Le fichier dépasse la limite de {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo.",
                            )
                        destination.write(chunk)
            finally:
                await file.close()

            if total_bytes == 0:
                raise HTTPException(status_code=422, detail="Le fichier est vide.")

            normalizations = _normalize_csv(local_path)
            row_count = _validate_csv(local_path)
            digest_builder = hashlib.sha256()
            with local_path.open("rb") as source:
                for chunk in iter(lambda: source.read(64 * 1024), b""):
                    digest_builder.update(chunk)
            digest = digest_builder.hexdigest()
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            object_key = f"incoming/{timestamp}_{uuid4().hex}_{filename}"

            try:
                data_agent = DataAgent()
                if not data_agent.test_connection():
                    raise HTTPException(status_code=503, detail="SeaweedFS est indisponible.")
                if not data_agent.upload_file(local_path, object_key):
                    raise HTTPException(status_code=502, detail="SeaweedFS a refusé le dépôt du CSV.")
            except HTTPException:
                raise
            except Exception as exc:
                logger.exception("Échec du dépôt d'un dataset dans SeaweedFS")
                raise HTTPException(status_code=503, detail="Impossible de déposer le CSV dans SeaweedFS.") from exc

        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        _ACTIVE_RUN_ID = run_id
        initial_state = PipelineState(
            run_id=run_id,
            dataset_id=filename,
            dataset_sha256=digest,
            storage_key=object_key,
        )
        initial_state.transition("RUNNING")
        initial_state.save(get_settings().reports_dir)
        worker = Thread(target=_execute_pipeline, args=(object_key, run_id), daemon=True)
        started = True
        try:
            worker.start()
        except Exception:
            started = False
            raise

        return {
            "uploaded": True,
            "run_started": True,
            "run_id": run_id,
            "status": "RUNNING",
            "object_key": object_key,
            "filename": filename,
            "size_bytes": total_bytes,
            "row_count": row_count,
            "sha256": digest,
            "storage": "SeaweedFS",
            "normalizations": normalizations,
        }
    finally:
        if not started:
            _ACTIVE_RUN_ID = None
            _RUN_LOCK.release()
