import * as React from 'react'
import { Outlet, createRootRoute } from '@tanstack/react-router'

function NotFoundComponent() {
  return (
    <div style={{ padding: 24, color: 'white' }}>
      <h2 style={{ fontSize: 20 }}>Page not found</h2>
      <p style={{ color: '#bbb' }}>The requested route could not be found (root placeholder).</p>
    </div>
  )
}

function ErrorComponent({ error, reset }: { error: Error; reset?: () => void }) {
  // minimal error boundary for this placeholder root
  console.error(error)
  return (
    <div style={{ padding: 24, color: 'white' }}>
      <h2 style={{ fontSize: 20 }}>Something went wrong</h2>
      <pre style={{ color: '#f88' }}>{String(error?.message ?? error)}</pre>
      <div style={{ marginTop: 12 }}>
        <button onClick={() => reset && reset()} style={{ padding: '6px 10px' }}>
          Try again
        </button>
      </div>
    </div>
  )
}

export const Route = createRootRoute({
  component: RootComponent,
  notFoundComponent: NotFoundComponent,
  errorComponent: ErrorComponent,
})

function RootComponent() {
  return (
    <React.Fragment>
      <div>Hello "__root"!</div>
      <Outlet />
    </React.Fragment>
  )
}
