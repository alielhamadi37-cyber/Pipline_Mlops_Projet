import React from 'react'
import { Card, CardBody } from '@windmill/react-ui'

function InfoCard({ title, value, children: icon }) {
  return (
    <Card className="metric-card">
      <CardBody className="metric-card-body flex items-center">
        <span className="metric-card-icon" aria-hidden="true">{icon}</span>
        <div>
          <p className="metric-card-label mb-2 text-sm font-medium text-gray-600 dark:text-gray-400">{title}</p>
          <p className="metric-card-value text-lg font-semibold text-gray-700 dark:text-gray-200">{value}</p>
        </div>
      </CardBody>
    </Card>
  )
}

export default InfoCard
