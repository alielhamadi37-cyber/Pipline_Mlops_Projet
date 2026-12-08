import React from 'react'

import { ForbiddenIcon } from '../icons'
import { Link } from 'react-router-dom'

function Page404() {
  return (
    <div className="not-found-page">
      <div className="not-found-card">
        <span className="not-found-code">404</span>
        <ForbiddenIcon className="not-found-icon" aria-hidden="true" />
        <h1>Page introuvable</h1>
        <p>Cette adresse ne correspond à aucune page de l’espace MLOps.</p>
        <Link to="/app/dashboard">Retour au tableau de bord <span aria-hidden="true">→</span></Link>
      </div>
    </div>
  )
}

export default Page404
