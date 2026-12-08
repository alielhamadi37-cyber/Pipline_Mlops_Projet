import React, { useEffect, useState } from 'react'
import { Badge, Select } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRun, getRuns } from '../services/api'

function MlopsPipeline() {
  const [runs, setRuns] = useState([])
  const [runId, setRunId] = useState('')
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    getRuns().then(({ runs: items }) => {
      setRuns(items)
      if (items.length) setRunId(items[0].run_id)
    }).catch((err) => setError(err.message))
  }, [])

  useEffect(() => {
    if (runId) getRun(runId).then(setDetail).catch((err) => setError(err.message))
  }, [runId])

  const state = detail?.state
  const events = detail?.audit || []
  const hasEvent = (agent, action) => events.some((event) => event.agent === agent && (!action || event.action === action) && ['SUCCESS', 'COMPLETED', 'ACCEPTED'].includes(event.status))
  const stages = [
    { name: 'DataAgent — ingestion & intégrité', done: hasEvent('DataAgent', 'sha256_verify') },
    { name: 'Data Quality — validation dataset', done: hasEvent('DataQuality'), untracked: !hasEvent('DataQuality') },
    { name: 'TrainingAgent — entraînement', done: Boolean(state?.completed_agents?.includes('TrainingAgent')) },
    { name: 'ValidationAgent — métriques & robustesse', done: ['ACCEPTED', 'REJECTED', 'REVIEW'].includes(state?.quality_gate_status) },
    { name: 'Quality Gate', done: ['ACCEPTED', 'REJECTED', 'REVIEW'].includes(state?.quality_gate_status), result: state?.quality_gate_status },
    { name: 'Human Approval', done: ['APPROVED', 'REJECTED'].includes(state?.approval_status), result: state?.approval_status === 'WAITING_APPROVAL' ? 'WAITING_APPROVAL' : state?.approval_status },
    { name: 'ReleaseAgent', done: hasEvent('ReleaseAgent'), result: hasEvent('ReleaseAgent') ? 'RECORDED' : 'NOT_EXECUTED' },
  ]

  return (
    <div className="app-page pipeline-page">
      <PageTitle>Pipeline — étapes et preuves</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      <div className="page-toolbar pipeline-toolbar">
        <Select aria-label="Sélectionner un run" value={runId} onChange={(event) => setRunId(event.target.value)}>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id}</option>)}
        </Select>
      </div>
      {state ? (
        <div className="surface-card pipeline-card">
          <div className="pipeline-summary">
            <span>État du run <b>{state.status}</b></span>
            <span>Agent courant <b>{state.current_agent || 'aucun enregistré'}</b></span>
          </div>
          <ol className="pipeline-stages">
            {stages.map((stage, index) => (
              <li key={stage.name} className={`pipeline-stage ${stage.done ? 'is-complete' : ''}`}>
                <span className="pipeline-step-number">{String(index + 1).padStart(2, '0')}</span>
                <div className="flex-1">
                  <p className="font-medium">{stage.name}</p>
                  {stage.untracked && <p className="text-xs text-gray-500">Aucune preuve dédiée n’est persistée pour cette étape.</p>}
                </div>
                <Badge type={stage.done ? (['REJECTED', 'FAIL'].includes(stage.result) ? 'danger' : 'success') : 'neutral'}>
                  {stage.result || (stage.done ? 'CONFIRMÉ' : 'NON CONFIRMÉ')}
                </Badge>
              </li>
            ))}
          </ol>
          {state.errors?.length > 0 && <div className="notice notice-error mt-6"><h2 className="font-semibold">Erreurs</h2>{state.errors.map((item, index) => <p key={index} className="mt-1 text-sm">{item}</p>)}</div>}
        </div>
      ) : <p className="text-sm text-gray-500">{runs.length ? 'Chargement du pipeline…' : 'Aucune exécution enregistrée.'}</p>}
    </div>
  )
}

export default MlopsPipeline
