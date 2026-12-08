import React, { useEffect, useState } from 'react'
import { Select, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRunAudit, getRuns } from '../services/api'

function MlopsAudit() {
  const [runs, setRuns] = useState([])
  const [runId, setRunId] = useState('')
  const [events, setEvents] = useState([])
  const [filter, setFilter] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    getRuns().then(({ runs: items }) => {
      setRuns(items)
      if (items.length) setRunId(items[0].run_id)
    }).catch((err) => setError(err.message))
  }, [])
  useEffect(() => {
    if (runId) getRunAudit(runId).then((data) => setEvents(data.events)).catch((err) => setError(err.message))
  }, [runId])

  const visible = events.filter((event) => !filter || [event.agent, event.action, event.status, event.reason].join(' ').toLowerCase().includes(filter.toLowerCase()))

  return (
    <div className="app-page audit-page">
      <PageTitle>Journal d’audit</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      <div className="page-toolbar grid gap-3 mb-5 md:grid-cols-2">
        <Select aria-label="Run pour le journal" value={runId} onChange={(event) => setRunId(event.target.value)}>{runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id}</option>)}</Select>
        <input className="px-3 py-2 border rounded dark:bg-gray-800 dark:border-gray-700" aria-label="Filtrer le journal" placeholder="Filtrer par agent, action ou statut" value={filter} onChange={(event) => setFilter(event.target.value)} />
      </div>
      <TableContainer className="data-table"><Table><TableHeader><tr><TableCell>Date</TableCell><TableCell>Agent</TableCell><TableCell>Événement</TableCell><TableCell>Statut</TableCell><TableCell>Motif / métadonnées</TableCell></tr></TableHeader><TableBody>
        {visible.map((event) => <TableRow key={event.event_id}><TableCell>{event.timestamp ? new Date(event.timestamp).toLocaleString() : '—'}</TableCell><TableCell>{event.agent}</TableCell><TableCell>{event.event_type} / {event.action}</TableCell><TableCell>{event.status}</TableCell><TableCell><span>{event.reason || ''}</span><pre className="json-preview">{JSON.stringify(event.metadata || {})}</pre></TableCell></TableRow>)}
        {!visible.length && <TableRow><TableCell colSpan="5">Aucun événement correspondant n’est persisté pour ce run.</TableCell></TableRow>}
      </TableBody></Table></TableContainer>
    </div>
  )
}

export default MlopsAudit
