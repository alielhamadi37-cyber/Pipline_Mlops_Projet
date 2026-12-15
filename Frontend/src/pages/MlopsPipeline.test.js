import React from 'react'
import { fireEvent, render, waitForElement } from '@testing-library/react'
import MlopsPipeline from './MlopsPipeline'
import { getRun, getRuns, uploadDataset } from '../services/api'

jest.mock('../services/api', () => ({
  getRuns: jest.fn(),
  getRun: jest.fn(),
  uploadDataset: jest.fn(),
}))

describe('MLOps pipeline page', () => {
  beforeEach(() => {
    getRuns.mockResolvedValue({
      runs: [{ run_id: 'run_20261212_150946_ef28efeb', status: 'PENDING_APPROVAL' }],
    })
    getRun.mockResolvedValue({
      state: {
        status: 'PENDING_APPROVAL',
        current_agent: 'HumanApproval',
        quality_gate_status: 'ACCEPTED',
        approval_status: 'WAITING_APPROVAL',
        agent_statuses: {
          DataAgent: 'COMPLETED',
          DataQuality: 'COMPLETED',
          TrainingAgent: 'COMPLETED',
          ValidationAgent: 'COMPLETED',
          MLflowAgent: 'COMPLETED',
          ReleaseAgent: 'PENDING',
        },
      },
    })
  })

  afterEach(() => {
    jest.clearAllMocks()
  })

  test('renders run steps and primary upload button', async () => {
    const page = render(<MlopsPipeline />)

    await waitForElement(() => page.getByText('PENDING_APPROVAL'))
    const submitBtn = page.getByRole('button', { name: /Envoyer et lancer le pipeline/i })
    expect(submitBtn.className).toContain('btn-primary-atlas')
    expect(page.getByText('6/8 étapes validées')).toBeTruthy()
  })

  test('renders structured CSV schema error with missing and unexpected badges', async () => {
    uploadDataset.mockRejectedValue(
      new Error(
        'Le schéma CSV ne correspond pas au modèle (colonnes manquantes: mean radius, target; colonnes inattendues: foo_col).'
      )
    )

    const page = render(<MlopsPipeline />)
    await waitForElement(() => page.getByText('PENDING_APPROVAL'))

    const file = new File(['foo_col\n1'], 'data.csv', { type: 'text/csv' })
    fireEvent.change(page.getByLabelText('Choisir un fichier CSV'), { target: { files: [file] } })
    fireEvent.change(page.getByLabelText('Jeton de dépôt CSV'), { target: { value: 'secret-token' } })
    fireEvent.click(page.getByRole('button', { name: /Envoyer et lancer le pipeline/i }))

    await waitForElement(() => page.getByText('Schéma CSV incompatible avec le modèle attendu'))
    expect(page.getByText('2 manquantes')).toBeTruthy()
    expect(page.getByText('1 inattendue')).toBeTruthy()
    expect(page.getByText('mean radius')).toBeTruthy()
    expect(page.getAllByText('target').length).toBeGreaterThanOrEqual(2)
    expect(page.getByText('foo_col')).toBeTruthy()
  })
})
