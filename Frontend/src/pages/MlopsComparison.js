import React from 'react'
import PageTitle from '../components/Typography/PageTitle'

function MlopsComparison() {
  const rows = [
    ['Orchestration', 'Agents spécialisés et dépendances explicites', 'Script séquentiel unique'],
    ['Traçabilité', 'Run ID, SHA-256, état, audit, MLflow', 'Logs ou métadonnées limitées'],
    ['Gestion des anomalies', 'Blocage du pipeline et rapport d’erreur', 'Gestion centralisée ou dépendante du script'],
    ['Gouvernance', 'Quality Gate, approbation humaine, décisions auditables', 'Validation manuelle hors système'],
    ['Robustesse', 'Bruit, valeurs extrêmes, stabilité des probabilités', 'Tests non intégrés par défaut'],
  ]

  return (
    <div className="app-page comparison-page">
      <PageTitle>Comparaison Agentique vs Classique</PageTitle>
      <div className="surface-card comparison-card">
        <div className="comparison-grid comparison-header">
          <span>Critère</span><span>Approche multi-agents</span><span>Approche classique</span>
        </div>
        {rows.map((row) => (
          <div key={row[0]} className="comparison-grid comparison-row">
            {row.map((value) => <span key={value}>{value}</span>)}
          </div>
        ))}
      </div>
    </div>
  )
}

export default MlopsComparison
