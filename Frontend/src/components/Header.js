import React, { useContext } from 'react'
import { SidebarContext } from '../context/SidebarContext'
import { MoonIcon, SunIcon, MenuIcon } from '../icons'
import { WindmillContext } from '@windmill/react-ui'

function Header() {
  const { mode, toggleMode } = useContext(WindmillContext)
  const { toggleSidebar } = useContext(SidebarContext)

  return (
    <header className="app-header z-40 py-4 bg-white shadow-bottom dark:bg-gray-800">
      <div className="container flex items-center justify-between h-full px-6 mx-auto">
        <button
          className="header-menu p-1 mr-5 -ml-1 rounded-md lg:hidden"
          onClick={toggleSidebar}
          aria-label="Menu"
        >
          <MenuIcon className="w-6 h-6" aria-hidden="true" />
        </button>
        <div className="header-context">
          <span className="header-eyebrow">PLATEFORME DE GOUVERNANCE</span>
          <span className="header-caption">Suivi des modèles et des pipelines</span>
        </div>
        <button
          className="theme-toggle rounded-md"
          onClick={toggleMode}
          aria-label={mode === 'dark' ? 'Activer le thème clair' : 'Activer le thème sombre'}
          title={mode === 'dark' ? 'Thème clair' : 'Thème sombre'}
        >
          {mode === 'dark' ? (
            <SunIcon className="w-5 h-5" aria-hidden="true" />
          ) : (
            <MoonIcon className="w-5 h-5" aria-hidden="true" />
          )}
        </button>
      </div>
    </header>
  )
}

export default Header
