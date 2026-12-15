const API_URL = process.env.REACT_APP_API_URL || '/api'
const PIPELINE_API_URL = process.env.REACT_APP_PIPELINE_API_URL || '/pipeline-api'

async function request(path, options = {}) {
  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  })
  if (!response.ok) {
    let message = `Erreur API (${response.status})`
    try {
      const body = await response.json()
      message = body.detail || message
    } catch (error) {}
    throw new Error(message)
  }
  return response.json()
}

export const getRuns = () => request('/dashboard/runs')
export const getRun = (runId) => request(`/dashboard/runs/${runId}`)
export const getRunState = (runId) => request(`/runs/${runId}/state`)
export const getRunQa = (runId) => request(`/runs/${runId}/qa`)
export const getRunAudit = (runId) => request(`/runs/${runId}/audit`)
export const getApprovals = () => request('/approvals')
export const getRegistry = () => request('/registry')
export const getServices = () => request('/dashboard/services')
export const decideApproval = (runId, payload, token) =>
  request(`/dashboard/runs/${runId}/approval`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: JSON.stringify(payload),
  })
export const getModelInfo = () => request('/model/info')

export async function uploadDataset(file, token) {
  const body = new FormData()
  body.append('file', file)
  const response = await fetch(`${PIPELINE_API_URL}/datasets`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body,
  })
  if (!response.ok) {
    let message = `Erreur API (${response.status})`
    try {
      const result = await response.json()
      message = result.detail || message
    } catch (error) {}
    throw new Error(message)
  }
  return response.json()
}
