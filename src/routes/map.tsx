import { createFileRoute, Link } from '@tanstack/react-router'

export const Route = createFileRoute('/map')({
  component: RouteComponent,
})

function RouteComponent() {
  return (
    <main className="relative h-screen w-screen overflow-hidden bg-slate-950">
      <Link
        to="/"
        className="absolute top-3 left-3 z-20 rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-200 backdrop-blur hover:bg-slate-800"
      >
        Home
      </Link>
      <iframe title="Live Map" src="/map.html" className="h-full w-full border-0" />
    </main>
  )
}
