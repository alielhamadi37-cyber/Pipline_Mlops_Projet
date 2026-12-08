import { lazy } from 'react'

// use lazy for better code splitting, a.k.a. load faster
const Dashboard = lazy(() => import('../pages/Dashboard'))
const MlopsRuns = lazy(() => import('../pages/MlopsRuns'))
const MlopsRunDetail = lazy(() => import('../pages/MlopsRunDetail'))
const MlopsRegistry = lazy(() => import('../pages/MlopsRegistry'))
const MlopsComparison = lazy(() => import('../pages/MlopsComparison'))
const MlopsPipeline = lazy(() => import('../pages/MlopsPipeline'))
const MlopsQaReports = lazy(() => import('../pages/MlopsQaReports'))
const MlopsApprovals = lazy(() => import('../pages/MlopsApprovals'))
const MlopsAudit = lazy(() => import('../pages/MlopsAudit'))
const Forms = lazy(() => import('../pages/Forms'))
const Cards = lazy(() => import('../pages/Cards'))
const Charts = lazy(() => import('../pages/Charts'))
const Buttons = lazy(() => import('../pages/Buttons'))
const Modals = lazy(() => import('../pages/Modals'))
const Tables = lazy(() => import('../pages/Tables'))
const Page404 = lazy(() => import('../pages/404'))
const Blank = lazy(() => import('../pages/Blank'))

/**
 * ⚠ These are internal routes!
 * They will be rendered inside the app, using the default `containers/Layout`.
 * If you want to add a route to, let's say, a landing page, you should add
 * it to the `App`'s router, exactly like `Login`, `CreateAccount` and other pages
 * are routed.
 *
 * If you're looking for the links rendered in the SidebarContent, go to
 * `routes/sidebar.js`
 */
const routes = [
  {
    path: '/dashboard', // the url
    component: Dashboard, // view rendered
  },
  { path: '/runs', component: MlopsRuns },
  { path: '/runs/:runId', component: MlopsRunDetail },
  { path: '/registry', component: MlopsRegistry },
  { path: '/comparison', component: MlopsComparison },
  { path: '/pipeline', component: MlopsPipeline },
  { path: '/qa', component: MlopsQaReports },
  { path: '/approvals', component: MlopsApprovals },
  { path: '/audit', component: MlopsAudit },
  {
    path: '/forms',
    component: Forms,
  },
  {
    path: '/cards',
    component: Cards,
  },
  {
    path: '/charts',
    component: Charts,
  },
  {
    path: '/buttons',
    component: Buttons,
  },
  {
    path: '/modals',
    component: Modals,
  },
  {
    path: '/tables',
    component: Tables,
  },
  {
    path: '/404',
    component: Page404,
  },
  {
    path: '/blank',
    component: Blank,
  },
]

export default routes
