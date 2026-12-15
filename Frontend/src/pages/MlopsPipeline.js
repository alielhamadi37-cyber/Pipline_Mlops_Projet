import React, { useEffect, useMemo, useState } from 'react'
import { Badge, Select } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRun, getRuns, uploadDataset } from '../services/api'

/**
 * Parse les erreurs de schéma CSV retournées par pipeline_api.py :
 * "Le schéma CSV ne correspond pas au modèle (colonnes manquantes: ...; colonnes inattendues: ...)."
 */
function parseSchemaError(rawMessage) {
  if (!rawMessage) return null

  const missingMatch = rawMessage.match(/(?:colonnes manquantes|missing)\s*:\s*([^;)]+)/i)
  const extraMatch = rawMessage.match(/(?:colonnes inattendues|unexpected)\s*:\s*([^;)]+)/i)

  const splitCols = (segment) =>
    segment
      ? segment
          .split(',')
          .map((col) => col.trim().replace(/\.$/, ''))
          .filter(Boolean)
      : []

  const missing = splitCols(missingMatch && missingMatch[1])
  const unexpected = splitCols(extraMatch && extraMatch[1])

  if (!missing.length && !unexpected.length) {
    return { isSchemaMismatch: false, message: rawMessage, missing: [], unexpected: [] }
  }

  return {
    isSchemaMismatch: true,
    message: rawMessage,
    missing,
    unexpected,
  }
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 o'
  if (bytes < 1024) return `${bytes} o`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Ko`
  return `${(bytes / (1024 * 1024)).toFixed(2)} Mo`
}

function CsvSchemaErrorAlert({ errorText }) {
  const parsed = useMemo(() => parseSchemaError(errorText), [errorText])
  if (!parsed) return null

  if (!parsed.isSchemaMismatch) {
    return (
      <div role="alert" className="schema-alert">
        <p className="schema-alert-title">Échec du dépôt ou de la validation CSV</p>
        <p className="mt-1 text-sm">{parsed.message}</p>
      </div>
    )
  }

  return (
    <div role="alert" className="schema-alert">
      <div className="schema-alert-header">
        <h3 className="schema-alert-title">Schéma CSV incompatible avec le modèle attendu</h3>
        <div className="schema-alert-counts">
          {parsed.missing.length > 0 && (
            <span className="schema-count-badge schema-count-badge--missing font-mono-code">
              {parsed.missing.length} {parsed.missing.length > 1 ? 'manquantes' : 'manquante'}
            </span>
          )}
          {parsed.unexpected.length > 0 && (
            <span className="schema-count-badge schema-count-badge--unexpected font-mono-code">
              {parsed.unexpected.length} {parsed.unexpected.length > 1 ? 'inattendues' : 'inattendue'}
            </span>
          )}
        </div>
      </div>

      <div className="schema-alert-groups">
        {parsed.missing.length > 0 && (
          <div>
            <p className="schema-group-title">Colonnes manquantes ({parsed.missing.length})</p>
            <div className="schema-chip-list">
              {parsed.missing.map((col) => (
                <code key={`missing-${col}`} className="schema-chip schema-chip--missing">
                  {col}
                </code>
              ))}
            </div>
          </div>
        )}

        {parsed.unexpected.length > 0 && (
          <div>
            <p className="schema-group-title">Colonnes inattendues ({parsed.unexpected.length})</p>
            <div className="schema-chip-list">
              {parsed.unexpected.map((col) => (
                <code key={`unexpected-${col}`} className="schema-chip schema-chip--unexpected">
                  {col}
                </code>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function MlopsPipeline() {
  const [runs, setRuns] = useState([])
  const [runId, setRunId] = useState('')
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState('')
  const [uploadToken, setUploadToken] = useState('')
  const [showToken, setShowToken] = useState(false)
  const [selectedFile, setSelectedFile] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [uploadResult, setUploadResult] = useState(null)

  useEffect(() => {
    getRuns()
      .then(({ runs: items }) => {
        setRuns(items)
        if (items.length) setRunId(items[0].run_id)
      })
      .catch((err) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!runId) return undefined
    let active = true
    let timer

    const refresh = () =>
      getRun(runId)
        .then((next) => {
          if (!active) return
          setDetail(next)
          if (
            ['CREATED', 'RUNNING', 'VALIDATING'].includes(next.state?.status) ||
            next.state?.agent_statuses?.ReleaseAgent === 'DISPATCHED'
          ) {
            timer = setTimeout(
              refresh,
              next.state?.agent_statuses?.ReleaseAgent === 'DISPATCHED' ? 5000 : 2000
            )
          }
        })
        .catch((err) => {
          if (active) {
            setError(err.message)
            timer = setTimeout(refresh, 5000)
          }
        })

    refresh()
    return () => {
      active = false
      if (timer) clearTimeout(timer)
    }
  }, [runId])

  const state = detail?.state
  const agentStatus = (agent) => state?.agent_statuses?.[agent] || 'PENDING'
  const stages = [
    { name: 'DataAgent — ingestion & intégrité', result: agentStatus('DataAgent') },
    { name: 'Data Quality — validation dataset', result: agentStatus('DataQuality') },
    { name: 'TrainingAgent — entraînement', result: agentStatus('TrainingAgent') },
    { name: 'ValidationAgent — métriques & robustesse', result: agentStatus('ValidationAgent') },
    { name: 'MLflow — suivi & registre', result: agentStatus('MLflowAgent') },
    { name: 'Quality Gate', result: state?.quality_gate_status || 'PENDING' },
    { name: 'Human Approval', result: state?.approval_status || agentStatus('HumanApproval') },
    { name: 'ReleaseAgent', result: agentStatus('ReleaseAgent') },
  ].map((stage) => ({
    ...stage,
    done: ['COMPLETED', 'ACCEPTED', 'APPROVED', 'NOT_REQUIRED'].includes(stage.result),
    failed: ['FAILED', 'REJECTED', 'BLOCKED'].includes(stage.result),
    attention: ['IN_PROGRESS', 'WAITING_APPROVAL', 'DISPATCHED', 'BLOCKED_BY_APPROVAL', 'REVIEW'].includes(
      stage.result
    ),
  }))

  const completedStages = stages.filter((s) => s.done).length

  const submitDataset = (event) => {
    event.preventDefault()
    setUploadError('')
    setUploadResult(null)

    if (!selectedFile) {
      setUploadError('Sélectionne un fichier CSV.')
      return
    }
    if (!selectedFile.name.toLowerCase().endsWith('.csv')) {
      setUploadError('Le fichier doit avoir l’extension .csv.')
      return
    }

    setUploading(true)
    uploadDataset(selectedFile, uploadToken.trim())
      .then((result) => {
        setUploadResult(result)
        setRunId(result.run_id)
        setRuns((current) => [
          { run_id: result.run_id, status: result.status },
          ...current.filter((item) => item.run_id !== result.run_id),
        ])
        setDetail(null)
        setError('')
      })
      .catch((err) => setUploadError(err.message))
      .finally(() => setUploading(false))
  }

  return (
    <div className="app-page pipeline-page">
      <PageTitle>Pipeline — étapes et preuves</PageTitle>
      {error && (
        <p role="alert" className="notice notice-error">
          {error}
        </p>
      )}

      <section className="surface-card pipeline-card mb-6">
        <div className="section-heading">
          <div>
            <span className="eyebrow">UPLOAD ET ORCHESTRATION</span>
            <h2>Lancer un pipeline depuis un CSV</h2>
          </div>
          <span className="schema-pill schema-pill-storage">SeaweedFS S3</span>
        </div>

        <div className="pipeline-schema-bar">
          <span>Schéma requis pour l’entraînement et l’évaluation dans SeaweedFS :</span>
          <div className="pipeline-schema-pills">
            <code className="schema-pill">30 features scikit-learn</code>
            <code className="schema-pill">target</code>
            <code className="schema-pill">diagnosis</code>
          </div>
        </div>

        <form onSubmit={submitDataset} className="pipeline-form-grid">
          <div>
            <span className="pipeline-field-label">Fichier CSV</span>
            <label className={`csv-dropzone ${selectedFile ? 'has-file' : ''}`}>
              <input
                className="csv-dropzone-input"
                type="file"
                accept=".csv,text/csv"
                aria-label="Choisir un fichier CSV"
                onChange={(event) => {
                  setSelectedFile(event.target.files?.[0] || null)
                  setUploadError('')
                }}
              />
              <span className="csv-dropzone-meta">
                <span className="csv-dropzone-btn">Choisir un fichier</span>
                {selectedFile ? (
                  <span className="csv-dropzone-filename">{selectedFile.name}</span>
                ) : (
                  <span className="csv-dropzone-placeholder">Aucun fichier (.csv)</span>
                )}
              </span>
              {selectedFile && (
                <span className="csv-dropzone-size">{formatBytes(selectedFile.size)}</span>
              )}
            </label>
          </div>

          <div>
            <label className="pipeline-field-label" htmlFor="upload-token-input">
              Jeton de dépôt
            </label>
            <div className="token-input-wrap">
              <input
                id="upload-token-input"
                className="token-input"
                type={showToken ? 'text' : 'password'}
                autoComplete="off"
                aria-label="Jeton de dépôt CSV"
                placeholder="Valeur DATA_UPLOAD_API_TOKEN de .env"
                value={uploadToken}
                onChange={(event) => setUploadToken(event.target.value)}
              />
              <button
                type="button"
                className="token-toggle-btn"
                onClick={() => setShowToken((prev) => !prev)}
                aria-label={showToken ? 'Masquer le jeton' : 'Afficher le jeton'}
              >
                {showToken ? 'Masquer' : 'Afficher'}
              </button>
            </div>
          </div>

          <div className="md:col-span-2 flex flex-wrap items-center gap-4 pt-1">
            <button
              type="submit"
              className="btn-primary-atlas"
              disabled={uploading || !selectedFile || !uploadToken.trim()}
            >
              {uploading ? 'Envoi et démarrage…' : 'Envoyer et lancer le pipeline'}
            </button>
            <span className="text-xs text-gray-500">
              Validation du schéma avant écriture vers <code className="font-mono-code">SeaweedFS</code>
            </span>
          </div>
        </form>

        <CsvSchemaErrorAlert errorText={uploadError} />

        {uploadResult && (
          <div role="status" className="pipeline-success-box">
            <p className="font-semibold text-sm">Dataset déposé dans SeaweedFS ; pipeline démarré.</p>
            <div className="pipeline-success-grid">
              <div>
                <span className="pipeline-kv-label">Run ID</span>
                <span className="pipeline-kv-value">{uploadResult.run_id}</span>
              </div>
              <div>
                <span className="pipeline-kv-label">Volume</span>
                <span className="pipeline-kv-value">
                  {uploadResult.row_count} lignes · {formatBytes(uploadResult.size_bytes)}
                </span>
              </div>
              <div>
                <span className="pipeline-kv-label">Clé SeaweedFS</span>
                <span className="pipeline-kv-value">{uploadResult.object_key}</span>
              </div>
              <div>
                <span className="pipeline-kv-label">Empreinte SHA-256</span>
                <span className="pipeline-kv-value">{uploadResult.sha256}</span>
              </div>
            </div>
            {uploadResult.normalizations?.length > 0 && (
              <div className="mt-3 text-xs">
                <p className="font-semibold">Normalisations appliquées :</p>
                <ul className="list-disc ml-5 mt-1">
                  {uploadResult.normalizations.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="page-toolbar pipeline-toolbar">
        <div className="flex flex-wrap items-center gap-3">
          <span className="eyebrow">EXÉCUTION SUIVIE</span>
          <Select
            aria-label="Sélectionner un run"
            value={runId}
            onChange={(event) => setRunId(event.target.value)}
          >
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id}
              </option>
            ))}
          </Select>
        </div>
        {state && (
          <span className="font-mono-code text-xs text-gray-500">
            {completedStages}/{stages.length} étapes validées
          </span>
        )}
      </div>

      {state ? (
        <div className="surface-card pipeline-card">
          <div className="pipeline-summary">
            <span>
              État du run <b className="font-mono-code">{state.status}</b>
            </span>
            <span>
              Agent courant <b className="font-mono-code">{state.current_agent || 'aucun enregistré'}</b>
            </span>
          </div>

          <ol className="pipeline-stages">
            {stages.map((stage, index) => (
              <li
                key={stage.name}
                className={`pipeline-stage ${
                  stage.failed
                    ? 'is-failed'
                    : stage.done
                    ? 'is-complete'
                    : stage.attention
                    ? 'is-attention'
                    : ''
                }`}
              >
                <span className="pipeline-step-number">
                  {String(index + 1).padStart(2, '0')}
                </span>
                <div className="flex-1">
                  <p className="font-medium">{stage.name}</p>
                </div>
                <Badge
                  type={
                    stage.failed
                      ? 'danger'
                      : stage.done
                      ? 'success'
                      : stage.attention
                      ? 'warning'
                      : 'neutral'
                  }
                >
                  <span className="font-mono-code">{stage.result}</span>
                </Badge>
              </li>
            ))}
          </ol>

          {state.errors?.length > 0 && (
            <div className="schema-alert mt-6">
              <h3 className="schema-alert-title">Erreurs d’exécution</h3>
              {state.errors.map((item, index) => (
                <p key={index} className="mt-1 text-sm font-mono-code">
                  {item}
                </p>
              ))}
            </div>
          )}
        </div>
      ) : (
        <p className="text-sm text-gray-500">
          {runs.length ? 'Chargement du pipeline…' : 'Aucune exécution enregistrée.'}
        </p>
      )}
    </div>
  )
}

export default MlopsPipeline
