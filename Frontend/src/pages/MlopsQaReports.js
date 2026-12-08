import React, { useEffect, useState } from 'react'
import { Badge, Select, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import PageTitle from '../components/Typography/PageTitle'
import { getRunQa, getRuns } from '../services/api'

const badgeType = (status) => status === 'PASS' ? 'success' : status === 'FAIL' ? 'danger' : 'warning'

function MlopsQaReports() {
  const [runs, setRuns] = useState([])
  const [runId, setRunId] = useState('')
  const [report, setReport] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    getRuns().then(({ runs: items }) => {
      setRuns(items)
      if (items.length) setRunId(items[0].run_id)
    }).catch((err) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!runId) return
    setReport(null)
    getRunQa(runId).then(setReport).catch((err) => setError(err.message))
  }, [runId])

  const robustnessChecks = report?.robustness?.checks || {}
  const validationMetrics = report?.metric_validation?.metrics || {}
  const fairness = report?.fairness
  const comparison = report?.champion_comparison

  return (
    <div className="app-page qa-page">
      <PageTitle>QA Reports</PageTitle>
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      <div className="page-toolbar qa-toolbar">
        <Select aria-label="Sélectionner l’exécution QA" value={runId} onChange={(event) => setRunId(event.target.value)}>
          {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id}</option>)}
        </Select>
      </div>
      {report?.status === 'NOT_AVAILABLE' ? (
        <p className="surface-card">{report.reason}</p>
      ) : report ? (
        <>
          <div className="grid gap-4 mb-6 md:grid-cols-3">
            <div className="surface-card qa-summary-card"><span className="eyebrow">GATE</span><p className="qa-summary-title">Quality Gate</p><Badge type={badgeType(report.quality_gate?.status || report.status)}>{report.quality_gate?.status || report.status}</Badge><p className="qa-summary-reason">{report.quality_gate?.reason}</p></div>
            <div className="surface-card qa-summary-card"><span className="eyebrow">STABILITÉ</span><p className="qa-summary-title">Robustesse</p><Badge type={badgeType(report.robustness?.status)}>{report.robustness?.status || 'NOT_EVALUATED'}</Badge><p className="qa-summary-reason">{report.robustness?.reason}</p></div>
            <div className="surface-card qa-summary-card"><span className="eyebrow">ÉQUITÉ</span><p className="qa-summary-title">Fairness</p><Badge type={badgeType(fairness?.status)}>{fairness?.status || 'NOT_EVALUATED'}</Badge><p className="qa-summary-reason">{fairness?.explanation || 'Aucun résultat Fairness.'}</p></div>
          </div>
          <div className="grid gap-6 mb-6 lg:grid-cols-2">
            <section className="surface-card qa-section">
              <h2>Validation des métriques</h2>
              <TableContainer className="data-table"><Table><TableHeader><tr><TableCell>Métrique</TableCell><TableCell>Valeur</TableCell><TableCell>Seuil</TableCell><TableCell>Résultat</TableCell></tr></TableHeader><TableBody>
                {Object.entries(validationMetrics).map(([name, item]) => <TableRow key={name}><TableCell>{name}</TableCell><TableCell>{item.value}</TableCell><TableCell>{item.threshold}</TableCell><TableCell><Badge type={item.passed ? 'success' : 'danger'}>{item.passed ? 'PASS' : 'FAIL'}</Badge></TableCell></TableRow>)}
                {!Object.keys(validationMetrics).length && <TableRow><TableCell colSpan="4">Aucune métrique de validation persistée.</TableCell></TableRow>}
              </TableBody></Table></TableContainer>
            </section>
            <section className="surface-card qa-section">
              <h2>Robustesse & non-régression</h2>
              <TableContainer className="data-table"><Table><TableHeader><tr><TableCell>Contrôle</TableCell><TableCell>Valeur</TableCell><TableCell>Seuil</TableCell><TableCell>Résultat</TableCell></tr></TableHeader><TableBody>
                {Object.entries(robustnessChecks).map(([name, item]) => <TableRow key={name}><TableCell>{name}</TableCell><TableCell>{item.value ?? 'N/D'}</TableCell><TableCell>{item.threshold ?? 'N/D'}</TableCell><TableCell><Badge type={item.passed ? 'success' : 'danger'}>{item.passed ? 'PASS' : 'FAIL'}</Badge></TableCell></TableRow>)}
                {!Object.keys(robustnessChecks).length && <TableRow><TableCell colSpan="4">Aucun contrôle de robustesse disponible.</TableCell></TableRow>}
              </TableBody></Table></TableContainer>
            </section>
          </div>
          <section className="surface-card qa-section mb-6">
            <h2>Comparaison champion</h2>
            {comparison?.decision === 'NO_CHAMPION' ? <p className="text-sm">Non évaluée : aucun modèle champion de référence n’a été comparé pour ce run.</p> : comparison ? <pre className="json-preview overflow-auto">{JSON.stringify(comparison, null, 2)}</pre> : <p className="text-sm">Comparaison indisponible.</p>}
          </section>
          <section className="surface-card qa-section">
            <h2>Fairness par groupe</h2>
            {fairness?.explanation && <p className="mb-3 text-sm">{fairness.explanation}</p>}
            {fairness?.warnings?.map((warning) => <p key={warning} className="text-sm text-yellow-700">{warning}</p>)}
            {fairness?.groups?.length ? <TableContainer className="data-table"><Table><TableHeader><tr><TableCell>Groupe</TableCell><TableCell>Échantillons</TableCell><TableCell>Métriques</TableCell></tr></TableHeader><TableBody>
              {fairness.groups.map((group) => <TableRow key={group.name}><TableCell>{group.name}</TableCell><TableCell>{group.sample_count}</TableCell><TableCell><pre className="json-preview">{JSON.stringify(fairness.metrics_by_group?.[group.name] || {}, null, 1)}</pre></TableCell></TableRow>)}
            </TableBody></Table></TableContainer> : <p className="text-sm text-gray-500">Aucune métrique de groupe n’est inventée ou affichée sans données fiables.</p>}
            {fairness?.disparity_metrics && Object.entries(fairness.disparity_metrics).map(([name, value]) => <p key={name} className="mt-2 text-sm">{name}: {value} (seuil {fairness.thresholds?.[`${name}_max`] ?? 'N/D'})</p>)}
          </section>
        </>
      ) : <p className="empty-copy">{runs.length ? 'Chargement du rapport…' : 'Aucun run à évaluer.'}</p>}
    </div>
  )
}

export default MlopsQaReports
