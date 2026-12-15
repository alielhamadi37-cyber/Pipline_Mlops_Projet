import React, { useEffect, useState } from 'react'
import { Badge, Button, Input, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { decideApproval, getApprovals } from '../services/api'

function MlopsApprovals() {
  const [data, setData] = useState({ pending: [], history: [] })
  const [token, setToken] = useState('')
  const [approver, setApprover] = useState('')
  const [reason, setReason] = useState('')
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const load = () => getApprovals().then(setData).catch((err) => setError(err.message))
  useEffect(() => { load() }, [])

  const decide = (runId, decision) => {
    setError('')
    setMessage('')
    decideApproval(runId, { approver, decision, reason }, token)
      .then((result) => {
        const deployment = result.deployment
        setMessage(
          deployment?.dispatched
            ? `Décision ${decision} enregistrée : le déploiement du modèle v${deployment.model_version} est transmis à GitHub Actions (statut ${deployment.status}).`
            : `Décision ${decision} enregistrée côté serveur.`
        )
        load()
      })
      .catch((err) => setError(err.message))
  }

  return (
    <div className="app-page approvals-page">
      <PageTitle>Approbations humaines</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      {message && <p role="status" className="notice notice-success">{message}</p>}
      <section className="surface-card approvals-panel mb-6">
        <span className="eyebrow">SÉCURITÉ</span>
        <h2>Accès approbateur</h2>
        <p className="mb-3 text-sm text-gray-500">Les décisions nécessitent un jeton configuré côté serveur. Le nom saisi est une étiquette d’audit; il ne prouve pas l’identité de l’utilisateur.</p>
        <div className="grid gap-3 md:grid-cols-3">
          <Input type="password" aria-label="Jeton d’approbation" placeholder="Jeton d’approbation" value={token} onChange={(event) => setToken(event.target.value)} />
          <Input aria-label="Nom de l’approbateur" placeholder="Nom / identifiant d’audit" value={approver} onChange={(event) => setApprover(event.target.value)} />
          <Input aria-label="Motif de la décision" placeholder="Motif" value={reason} onChange={(event) => setReason(event.target.value)} />
        </div>
      </section>
      <section className="surface-card approvals-panel mb-6">
        <div className="section-heading"><div><span className="eyebrow">À TRAITER</span><h2>Demandes en attente</h2></div><span className="count-pill">{data.pending.length}</span></div>
        {data.pending.length ? data.pending.map((item) => (
          <div key={item.run_id} className="approval-request">
            <div><p className="table-run-id">{item.run_id}</p><p className="approval-request-meta">Quality Gate: {item.quality_gate_status} · Modèle: {item.model_version || 'N/D'}</p></div>
            <div className="approval-actions"><Button disabled={!token || !approver.trim()} onClick={() => decide(item.run_id, 'APPROVED')}>Approuver</Button><Button layout="outline" disabled={!token || !approver.trim()} onClick={() => decide(item.run_id, 'REJECTED')}>Rejeter</Button></div>
          </div>
        )) : <p className="text-sm text-gray-500">Aucune demande en attente persistée.</p>}
      </section>
      <section className="surface-card approvals-panel">
        <div className="section-heading"><div><span className="eyebrow">TRAÇABILITÉ</span><h2>Historique des décisions</h2></div></div>
        <TableContainer className="data-table"><Table><TableHeader><tr><TableCell>Run</TableCell><TableCell>Décision</TableCell><TableCell>Approbateur</TableCell><TableCell>Motif</TableCell><TableCell>Date</TableCell></tr></TableHeader><TableBody>
          {data.history.map((item, index) => <TableRow key={`${item.run_id}-${item.timestamp}-${index}`}><TableCell>{item.run_id}</TableCell><TableCell><Badge type={item.status === 'APPROVED' ? 'success' : 'danger'}>{item.status}</Badge></TableCell><TableCell>{item.approver}</TableCell><TableCell>{item.reason || '—'}</TableCell><TableCell>{item.timestamp ? new Date(item.timestamp).toLocaleString() : '—'}</TableCell></TableRow>)}
          {!data.history.length && <TableRow><TableCell colSpan="5">Aucune décision enregistrée.</TableCell></TableRow>}
        </TableBody></Table></TableContainer>
      </section>
    </div>
  )
}

export default MlopsApprovals
