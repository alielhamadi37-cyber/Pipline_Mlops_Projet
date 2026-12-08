/**
 * ⚠ These are used just to render the Sidebar!
 * You can include any link here, local or external.
 *
 * If you're looking to actual Router routes, go to
 * `routes/index.js`
 */
const routes = [
  {
    path: '/app/dashboard', // the url
    icon: 'HomeIcon', // the component being exported from icons/index.js
    name: 'Dashboard', // name that appear in Sidebar
  },
  {
    path: '/app/runs',
    icon: 'TablesIcon',
    name: 'Exécutions',
  },
  {
    path: '/app/registry',
    icon: 'CardsIcon',
    name: 'Registry',
  },
  {
    path: '/app/comparison',
    icon: 'ChartsIcon',
    name: 'Comparaison',
  },
  { path: '/app/pipeline', icon: 'FormsIcon', name: 'Pipeline' },
  { path: '/app/qa', icon: 'ChartsIcon', name: 'QA Reports' },
  { path: '/app/approvals', icon: 'ModalsIcon', name: 'Approvals' },
  { path: '/app/audit', icon: 'TablesIcon', name: 'Audit Logs' },
  {
    icon: 'PagesIcon',
    name: 'Pages',
    routes: [
      // submenu
      {
        path: '/login',
        name: 'Login',
      },
      {
        path: '/create-account',
        name: 'Create account',
      },
      {
        path: '/forgot-password',
        name: 'Forgot password',
      },
      {
        path: '/app/404',
        name: '404',
      },
      {
        path: '/app/blank',
        name: 'Blank',
      },
    ],
  },
]

export default routes
