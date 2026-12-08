import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRuns } from '../services/api'

const badgeType = (status) => {
  if (['COMPLETED', 'APPROVED', 'DEPLOYED', 'PASS'].includes(status)) return 'success'
  if (['REJECTED', 'FAILED', 'FAIL'].includes(status)) return 'danger'
  if (['RUNNING', 'VALIDATING', 'PENDING_APPROVAL', 'WAITING_APPROVAL'].includes(status)) return 'warning'
  return 'neutral'
}

function MlopsRuns() {
  const [runs, setRuns] = useState([])
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('')
  const [date, setDate] = useState('')

  useEffect(() => {
    getRuns().then((data) => setRuns(data.runs)).catch((err) => setError(err.message))
  }, [])

  const filteredRuns = runs.filter((run) => (
    (!query || run.run_id.toLowerCase().includes(query.toLowerCase()))
    && (!status || run.status === status)
    && (!date || (run.updated_at || '').slice(0, 10) === date)
  ))

  return (
    <div className="app-page runs-page">
      <PageTitle>Exécutions du pipeline</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      <div className="page-toolbar grid gap-4 mb-6 md:grid-cols-3">
        <input className="px-3 py-2 border rounded dark:bg-gray-800 dark:border-gray-700" aria-label="Rechercher un run" placeholder="Rechercher par run_id" value={query} onChange={(event) => setQuery(event.target.value)} />
        <select className="px-3 py-2 border rounded dark:bg-gray-800 dark:border-gray-700" aria-label="Filtrer par statut" value={status} onChange={(event) => setStatus(event.target.value)}>
          <option value="">Tous les statuts</option>
          {[...new Set(runs.map((run) => run.status))].sort().map((value) => <option key={value} value={value}>{value}</option>)}
        </select>
        <input className="px-3 py-2 border rounded dark:bg-gray-800 dark:border-gray-700" type="date" aria-label="Filtrer par date" value={date} onChange={(event) => setDate(event.target.value)} />
      </div>
      <TableContainer className="data-table">
        <Table>
          <TableHeader>
            <tr>
              <TableCell>Run</TableCell>
              <TableCell>Statut</TableCell>
              <TableCell>Quality Gate</TableCell>
              <TableCell>Modèle</TableCell>
              <TableCell>Mis à jour</TableCell>
              <TableCell>Action</TableCell>
            </tr>
          </TableHeader>
          <TableBody>
            {filteredRuns.map((run) => (
              <TableRow key={run.run_id}>
                <TableCell><span className="font-semibold">{run.run_id}</span></TableCell>
                <TableCell><Badge type={badgeType(run.status)}>{run.status}</Badge></TableCell>
                <TableCell><Badge type={badgeType(run.quality_gate_status === 'ACCEPTED' ? 'PASS' : run.quality_gate_status)}>{run.quality_gate_status}</Badge></TableCell>
                <TableCell>{run.model_version ? `Version ${run.model_version}` : '-'}</TableCell>
                <TableCell>{new Date(run.updated_at).toLocaleString()}</TableCell>
                <TableCell>
                  <Link className="text-purple-600 font-semibold" to={`/app/runs/${run.run_id}`}>Voir le détail</Link>
                </TableCell>
              </TableRow>
            ))}
            {!filteredRuns.length && <TableRow><TableCell colSpan="6">Aucune exécution ne correspond aux filtres.</TableCell></TableRow>}
          </TableBody>
        </Table>
      </TableContainer>
    </div>
  )
}

export default MlopsRuns
