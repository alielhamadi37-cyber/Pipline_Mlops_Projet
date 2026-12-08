import React, { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRun } from '../services/api'

function MlopsRunDetail({ match }) {
  const runId = match.params.runId
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState('')

  const load = useCallback(
    () => getRun(runId).then(setDetail).catch((err) => setError(err.message)),
    [runId]
  )
  useEffect(() => { load() }, [load])

  if (!detail) {
    return (
      <div className="app-page run-detail-page">
        <PageTitle>Exécution {runId}</PageTitle>
        {error ? <p role="alert" className="notice notice-error">{error}</p> : <p className="empty-copy">Chargement des détails…</p>}
      </div>
    )
  }

  const state = detail.state
  const qa = detail.qa || {}
  const robustness = qa.robustness || {}
  const checks = robustness.checks || {}
  const metrics = qa.metric_validation?.metrics || {}
  const approval = detail.approval

  return (
    <div className="app-page run-detail-page">
      <PageTitle>Exécution {runId}</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}

      <div className="grid gap-6 mb-8 md:grid-cols-4">
        {[
          ['Statut', state.status],
          ['Quality Gate', state.quality_gate_status],
          ['Approbation', state.approval_status],
          ['Version', state.model_version || '-'],
        ].map(([title, value]) => (
          <div key={title} className="p-4 bg-white rounded-lg shadow-xs dark:bg-gray-800">
            <p className="text-sm text-gray-500 dark:text-gray-400">{title}</p>
            <p className="mt-2 text-lg font-semibold">{value}</p>
          </div>
        ))}
      </div>

      <div className="grid gap-6 mb-8 lg:grid-cols-2">
        <div className="p-5 bg-white rounded-lg shadow-xs dark:bg-gray-800">
          <h2 className="mb-4 font-semibold">Agent Data</h2>
          <p className="text-sm">Dataset : <b>{state.dataset_id || '-'}</b></p>
          <p className="mt-2 text-xs break-all">SHA-256 : {state.dataset_sha256 || '-'}</p>
          <p className="mt-2 text-xs break-all">Stockage : {state.storage_key || '-'}</p>
        </div>

        <div className="p-5 bg-white rounded-lg shadow-xs dark:bg-gray-800">
          <h2 className="mb-4 font-semibold">Agent Training</h2>
          {Object.entries(state.metrics || {}).map(([name, value]) => (
            <p key={name} className="flex justify-between text-sm border-b py-1">
              <span>{name}</span><b>{(value * 100).toFixed(2)}%</b>
            </p>
          ))}
        </div>
      </div>

      <div className="p-5 mb-8 bg-white rounded-lg shadow-xs dark:bg-gray-800">
        <h2 className="mb-4 font-semibold">Quality Gate & Robustesse</h2>
        <Badge type={qa.status === 'PASS' ? 'success' : 'danger'}>{qa.status || 'NON TESTÉ'}</Badge>
        <TableContainer className="data-table mt-4">
          <Table>
            <TableHeader><tr><TableCell>Métrique / Contrôle</TableCell><TableCell>Valeur</TableCell><TableCell>Seuil</TableCell><TableCell>Résultat</TableCell></tr></TableHeader>
            <TableBody>
              {Object.entries(metrics).map(([name, result]) => (
                <TableRow key={name}><TableCell>{name}</TableCell><TableCell>{result.value}</TableCell><TableCell>{result.threshold}</TableCell><TableCell><Badge type={result.passed ? 'success' : 'danger'}>{result.passed ? 'PASS' : 'FAIL'}</Badge></TableCell></TableRow>
              ))}
              {Object.entries(checks).map(([name, result]) => (
                <TableRow key={name}><TableCell>{name}</TableCell><TableCell>{typeof result === 'object' ? result.value : '-'}</TableCell><TableCell>{typeof result === 'object' ? result.threshold : '-'}</TableCell><TableCell><Badge type={result.passed ? 'success' : 'danger'}>{result.passed ? 'PASS' : 'FAIL'}</Badge></TableCell></TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
        <div className="mt-4 grid gap-2 text-sm md:grid-cols-2">
          <p><b>Équité :</b> {qa.fairness?.status || 'Non disponible'} — {qa.fairness?.reason}</p>
          <p><b>Dérive :</b> {qa.drift?.status || 'Non disponible'} — {qa.drift?.reason}</p>
        </div>
      </div>

      <div className="surface-card mb-8">
        <h2 className="mb-4 font-semibold">Approbation humaine</h2>
        {approval && (
          <div className="mb-4">
            <Badge type={approval.status === 'APPROVED' ? 'success' : 'danger'}>{approval.status}</Badge>
            <p className="mt-2 text-sm">Par {approval.approver} : {approval.reason || 'Sans motif'}</p>
          </div>
        )}
        <p className="text-sm text-gray-500">Les décisions sont contrôlées par le backend et nécessitent une demande en attente ainsi qu’un jeton approbateur.</p>
        <Link className="inline-block mt-3 text-purple-600 font-semibold" to="/app/approvals">Ouvrir les approbations</Link>
      </div>

      <div className="surface-card mb-8">
        <h2 className="mb-4 font-semibold">Journal d'audit</h2>
        {(detail.audit || []).map((entry, index) => (
          <p key={index} className="py-1 text-sm border-b">
            <b>{entry.agent}</b> — {entry.action} — {entry.status}
          </p>
        ))}
        {!detail.audit?.length && <p className="text-sm text-gray-500">Aucun événement enregistré.</p>}
      </div>
    </div>
  )
}

export default MlopsRunDetail
