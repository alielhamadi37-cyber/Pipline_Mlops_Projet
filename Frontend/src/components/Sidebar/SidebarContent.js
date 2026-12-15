import React from 'react'
import routes from '../../routes/sidebar'
import { Link, NavLink } from 'react-router-dom'
import * as Icons from '../../icons'
import SidebarSubmenu from './SidebarSubmenu'

function Icon({ icon, ...props }) {
  const Icon = Icons[icon]
  return <Icon {...props} />
}

function SidebarContent() {
  return (
    <div className="sidebar-content py-4">
      <Link className="sidebar-brand" to="/app/dashboard">
        <span className="brand-mark" aria-hidden="true">A</span>
        <span className="brand-copy">
          <span className="brand-title">Atlas</span>
          <span className="brand-caption">MLOPS</span>
        </span>
      </Link>
      <ul>
        {routes.map((route) =>
          route.routes ? (
            <SidebarSubmenu route={route} key={route.name} />
          ) : (
            <li className="relative" key={route.name}>
              <NavLink
                exact
                to={route.path}
                className="sidebar-nav-link inline-flex items-center w-full"
                activeClassName="is-active"
              >
                <Icon className="w-5 h-5 flex-shrink-0" aria-hidden="true" icon={route.icon} />
                <span className="ml-3">{route.name}</span>
              </NavLink>
            </li>
          )
        )}
      </ul>
      <div className="sidebar-note">
        <span className="sidebar-note-label">STOCKAGE OBJET</span>
        <span className="sidebar-note-value">
          <span className="status-dot" />
          SeaweedFS S3 (:8333)
        </span>
      </div>
    </div>
  )
}

export default SidebarContent
