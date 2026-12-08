import React, { useEffect, useState } from 'react'
import { Badge, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getModelInfo, getRegistry } from '../services/api'

function MlopsRegistry() {
  const [model, setModel] = useState(null)
  const [registry, setRegistry] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    getModelInfo().then(setModel).catch((err) => setError(err.message))
    getRegistry().then(setRegistry).catch((err) => setError(err.message))
  }, [])

  return (
    <div className="app-page registry-page">
      <PageTitle>Registry — Modèles, Datasets & Rapports</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      {model && (
        <div className="surface-card registry-model-card mb-6">
          <span className="eyebrow">MODÈLE ACTIF</span>
          <h2>{model.model_name}</h2>
          <p className="mt-2 text-sm">Alias : <b>{model.model_alias}</b> — Version : <b>{model.model_version || '-'}</b> — Source : {model.model_source || '-'}</p>
          <p className="mt-2 text-sm">Run MLflow : {model.run_id || '-'}</p>
        </div>
      )}
      <TableContainer className="data-table">
        <Table>
          <TableHeader><tr><TableCell>Modèle / Version</TableCell><TableCell>Alias</TableCell><TableCell>Run MLflow</TableCell><TableCell>Métriques</TableCell><TableCell>Création</TableCell></tr></TableHeader>
          <TableBody>
            {(registry?.versions || []).map((version) => (
              <TableRow key={`${version.name}-${version.version}`}>
                <TableCell>{version.name} · v{version.version}</TableCell>
                <TableCell>{version.champion ? <Badge type="success">champion</Badge> : (version.aliases || []).join(', ') || '—'}</TableCell>
                <TableCell><span className="text-xs break-all">{version.run_id}</span></TableCell>
                <TableCell><pre className="json-preview">{JSON.stringify(version.metrics || {}, null, 1)}</pre></TableCell>
                <TableCell>{version.created_at ? new Date(version.created_at).toLocaleString() : '—'}</TableCell>
              </TableRow>
            ))}
            {registry && !registry.versions.length && <TableRow><TableCell colSpan="5">Aucune version de modèle dans MLflow Registry.</TableCell></TableRow>}
          </TableBody>
        </Table>
      </TableContainer>
    </div>
  )
}

export default MlopsRegistry
