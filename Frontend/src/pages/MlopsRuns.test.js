import React from 'react'
import { render, waitForElement } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import MlopsRuns from './MlopsRuns'
import { getRuns } from '../services/api'

jest.mock('../services/api', () => ({
  getRuns: jest.fn(),
}))

describe('MLOps runs page', () => {
  afterEach(() => {
    jest.clearAllMocks()
  })

  test('shows persisted runs returned by the API', async () => {
    getRuns.mockResolvedValue({
      runs: [{
        run_id: 'run_demo',
        status: 'COMPLETED',
        quality_gate_status: 'ACCEPTED',
        model_version: '4',
        updated_at: '2026-12-05T17:23:44Z',
      }],
    })

    const page = render(<MemoryRouter><MlopsRuns /></MemoryRouter>)

    await waitForElement(() => page.getByText('run_demo'))
    expect(page.getAllByText('COMPLETED').length).toBeGreaterThan(0)
    expect(page.getByText('Version 4')).toBeTruthy()
  })

  test('shows an explicit empty state', async () => {
    getRuns.mockResolvedValue({ runs: [] })

    const page = render(<MemoryRouter><MlopsRuns /></MemoryRouter>)

    await waitForElement(() => page.getByText('Aucune exécution ne correspond aux filtres.'))
  })

  test('shows backend errors instead of hiding them', async () => {
    getRuns.mockRejectedValue(new Error('API indisponible'))

    const page = render(<MemoryRouter><MlopsRuns /></MemoryRouter>)

    await waitForElement(() => page.getByText('API indisponible'))
  })
})
