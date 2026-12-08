import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Badge, Table, TableBody, TableCell, TableContainer, TableHeader, TableRow } from '@windmill/react-ui'
import { Line } from 'react-chartjs-2'
import InfoCard from '../components/Cards/InfoCard'
import ChartCard from '../components/Chart/ChartCard'
import { getRuns, getModelInfo, getServices } from '../services/api'

const metrics = [
  { key: 'accuracy', label: 'Exactitude', tone: 'mint' },
  { key: 'precision_malignant', label: 'Précision maligne', tone: 'blue' },
  { key: 'recall_malignant', label: 'Rappel malin', tone: 'violet' },
  { key: 'f1_malignant', label: 'Score F1 malin', tone: 'amber' },
]

function Dashboard() {
  const [runs, setRuns] = useState([])
  const [model, setModel] = useState(null)
  const [services, setServices] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([
      getRuns().then((data) => setRuns(data.runs)).catch((err) => setError(err.message)),
      getModelInfo().then(setModel).catch((err) => setError(err.message)),
      getServices().then((data) => setServices(data.services)).catch((err) => setError(err.message)),
    ])
      .finally(() => setLoading(false))
  }, [])

  const completed = runs.filter((run) => run.status === 'COMPLETED')
  const failed = runs.filter((run) => ['FAILED', 'REJECTED', 'BLOCKED'].includes(run.status))
  const latest = runs[0]
  const latestMetrics = latest?.metrics || {}
  const chartRuns = runs.filter((run) => metrics.some(({ key }) => Number.isFinite(run.metrics?.[key]))).slice(0, 8).reverse()
  const chartData = {
    labels: chartRuns.map((run) => run.run_id.replace('run_', '').slice(0, 15)),
    datasets: metrics.map(({ key, label, tone }) => ({
      label,
      data: chartRuns.map((run) => run.metrics?.[key] ?? null),
      borderColor: {
        mint: '#46c7a6',
        blue: '#5d8ee8',
        violet: '#8b7cf6',
        amber: '#e8a64d',
      }[tone],
      backgroundColor: 'rgba(70, 199, 166, 0.06)',
      spanGaps: true,
      lineTension: 0.35,
      pointRadius: 3,
      pointHoverRadius: 5,
      borderWidth: 2,
    })),
  }
  const serviceRows = services ? Object.entries(services) : []

  return (
    <div className="mlops-dashboard">
      <section className="dashboard-hero page-enter">
        <div>
          <span className="eyebrow">VOTRE ESPACE DE PILOTAGE</span>
          <h1>Supervision MLOps</h1>
          <p>Un aperçu clair de vos exécutions, de la qualité et des modèles en production.</p>
        </div>
        <div className="hero-status">
          <span className={`status-pulse ${model?.model_loaded ? 'is-healthy' : 'is-muted'}`} />
          <span>{model?.model_loaded ? 'Service de prédiction actif' : 'État du modèle à vérifier'}</span>
        </div>
      </section>

      {error && <p role="alert" className="notice notice-error">Chargement incomplet : {error}</p>}
      {loading && (
        <div className="loading-line" role="status">
          <span className="loading-line-fill" />
          <span>Chargement des données réelles…</span>
        </div>
      )}

      <div className="grid gap-5 mb-7 md:grid-cols-2 xl:grid-cols-4 dashboard-stats">
        <InfoCard title="Runs total" value={runs.length}>01</InfoCard>
        <InfoCard title="Runs terminés" value={completed.length}>02</InfoCard>
        <InfoCard title="Échecs / blocages" value={failed.length}>03</InfoCard>
        <InfoCard title="Quality Gate accepté" value={runs.filter((run) => run.quality_gate_status === 'ACCEPTED').length}>04</InfoCard>
      </div>

      <div className="grid gap-5 mb-7 lg:grid-cols-2">
        <section className="surface-card model-card">
          <div className="section-heading">
            <div>
              <span className="eyebrow">REGISTRY</span>
              <h2>Modèle servi</h2>
            </div>
            {model && <Badge type={model.model_loaded ? 'success' : 'danger'}>{model.model_loaded ? 'ACTIF' : 'INDISPONIBLE'}</Badge>}
          </div>
          {model ? (
            <div className="model-details">
              <p className="model-name">{model.model_name || 'Modèle de prédiction'}</p>
              <p>Alias <strong>{model.model_alias || '—'}</strong><span className="detail-separator">·</span> Version <strong>{model.model_version || 'non disponible'}</strong></p>
              <p className="model-run">Run MLflow <span>{model.run_id || 'non disponible'}</span></p>
            </div>
          ) : <p className="empty-copy">Informations modèle non disponibles.</p>}
        </section>

        <section className="surface-card latest-card">
          <div className="section-heading">
            <div>
              <span className="eyebrow">DERNIÈRE ACTIVITÉ</span>
              <h2>Exécution récente</h2>
            </div>
            {latest && <Badge type={latest.status === 'COMPLETED' ? 'success' : ['FAILED', 'BLOCKED'].includes(latest.status) ? 'danger' : 'warning'}>{latest.status}</Badge>}
          </div>
          {latest ? (
            <>
              <p className="latest-run-id">{latest.run_id}</p>
              <p className="latest-meta">Quality Gate : <strong>{latest.quality_gate_status || '—'}</strong><span className="detail-separator">·</span> QA : <strong>{latest.qa_status || 'NOT_AVAILABLE'}</strong></p>
              <div className="latest-footer">
                <span>{latest.updated_at ? new Date(latest.updated_at).toLocaleString() : 'Date indisponible'}</span>
                <Link to={`/app/runs/${latest.run_id}`}>Voir les détails <span aria-hidden="true">→</span></Link>
              </div>
            </>
          ) : <p className="empty-copy">Aucune exécution enregistrée.</p>}
        </section>
      </div>

      <div className="grid gap-5 mb-7 lg:grid-cols-5">
        <ChartCard title="Évolution des métriques">
          {chartRuns.length ? (
            <div className="chart-area">
              <Line
                data={chartData}
                options={{
                  responsive: true,
                  maintainAspectRatio: false,
                  animation: { duration: 1100, easing: 'easeOutQuart' },
                  legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 7, padding: 18 } },
                  tooltips: { mode: 'index', intersect: false },
                  hover: { mode: 'nearest', intersect: true },
                  scales: {
                    yAxes: [{ ticks: { min: 0, max: 1, stepSize: 0.25, fontColor: '#87939f', padding: 8 }, gridLines: { color: 'rgba(140, 153, 165, 0.13)', zeroLineColor: 'rgba(140, 153, 165, 0.2)' } }],
                    xAxes: [{ ticks: { fontColor: '#87939f', maxRotation: 0 }, gridLines: { display: false } }],
                  },
                }}
              />
            </div>
          ) : <p className="empty-copy chart-empty">Pas assez de métriques persistées pour tracer un historique.</p>}
        </ChartCard>
        <section className="surface-card service-card">
          <div className="section-heading">
            <div>
              <span className="eyebrow">INFRASTRUCTURE</span>
              <h2>État des services</h2>
            </div>
          </div>
          {serviceRows.length ? serviceRows.map(([name, service]) => (
            <div key={name} className="service-row">
              <span className="service-name">{name.replace(/_/g, ' ')}</span>
              <span className={`service-status ${service.status === 'healthy' ? 'is-healthy' : 'is-unhealthy'}`}>
                <span className="status-dot" />{service.status}
              </span>
            </div>
          )) : <p className="empty-copy">État des services indisponible.</p>}
        </section>
      </div>

      <section className="surface-card performance-card mb-7">
        <div className="section-heading">
          <div>
            <span className="eyebrow">QUALITÉ DU MODÈLE</span>
            <h2>Dernières performances</h2>
          </div>
          <span className="performance-caption">Mesures sur le dernier run</span>
        </div>
        <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4">
          {metrics.map(({ key, label, tone }, index) => {
            const value = latestMetrics[key]
            const percentage = Number.isFinite(value) ? Math.max(0, Math.min(100, value * 100)) : 0
            return (
              <div className={`performance-metric tone-${tone}`} key={key} style={{ animationDelay: `${index * 90}ms` }}>
                <div className="performance-metric-heading">
                  <span>{label}</span>
                  <strong>{Number.isFinite(value) ? `${percentage.toFixed(2)}%` : 'N/D'}</strong>
                </div>
                <div className="progress-track" role="progressbar" aria-label={label} aria-valuemin="0" aria-valuemax="100" aria-valuenow={percentage}>
                  <span className="progress-fill" style={{ width: `${percentage}%` }} />
                </div>
              </div>
            )
          })}
        </div>
      </section>

      <section className="surface-card runs-card mb-8">
        <div className="section-heading runs-heading">
          <div>
            <span className="eyebrow">HISTORIQUE</span>
            <h2>Exécutions récentes</h2>
          </div>
          <Link to="/app/runs">Toutes les exécutions <span aria-hidden="true">→</span></Link>
        </div>
        <TableContainer>
        <Table>
          <TableHeader><tr><TableCell>Exécution</TableCell><TableCell>Statut</TableCell><TableCell>Quality Gate</TableCell><TableCell>QA</TableCell><TableCell>Modèle</TableCell><TableCell>Détails</TableCell></tr></TableHeader>
          <TableBody>
            {runs.slice(0, 8).map((run) => (
              <TableRow key={run.run_id}>
                <TableCell><span className="table-run-id">{run.run_id}</span></TableCell>
                <TableCell><Badge type={run.status === 'COMPLETED' ? 'success' : ['FAILED', 'BLOCKED'].includes(run.status) ? 'danger' : 'warning'}>{run.status}</Badge></TableCell>
                <TableCell>{run.quality_gate_status}</TableCell>
                <TableCell>{run.qa_status || 'NOT_AVAILABLE'}</TableCell>
                <TableCell>{run.model_version || '—'}</TableCell>
                <TableCell><Link className="table-link" to={`/app/runs/${run.run_id}`}>Ouvrir <span aria-hidden="true">→</span></Link></TableCell>
              </TableRow>
            ))}
            {!loading && !runs.length && <TableRow><TableCell colSpan="6">Aucun run disponible.</TableCell></TableRow>}
          </TableBody>
        </Table>
        </TableContainer>
      </section>
    </div>
  )
}

export default Dashboard
