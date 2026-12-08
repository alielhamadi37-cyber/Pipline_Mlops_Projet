import React from 'react'

function PageTitle({ children }) {
  return (
    <header className="page-heading">
      <span className="page-heading-kicker">ATLAS · MLOPS</span>
      <h1>{children}</h1>
    </header>
  )
}

export default PageTitle
