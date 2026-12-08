import React from 'react'

function Main({ children }) {
  return (
    <main className="app-main h-full overflow-y-auto">
      <div className="container grid px-6 mx-auto app-main-content">{children}</div>
    </main>
  )
}

export default Main
