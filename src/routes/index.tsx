import { createFileRoute, Link } from '@tanstack/react-router'

export const Route = createFileRoute('/')({
  component: RouteComponent,
})

function RouteComponent() {
  return (
    <main className="min-h-screen bg-slate-950 text-white">
      <div className="mx-auto flex min-h-screen max-w-5xl flex-col justify-center px-6 py-12">
        <div className="mb-10">
          <p className="text-sm font-medium tracking-[0.18em] text-cyan-400/80 uppercase">Smart City</p>
          <h1 className="mt-2 text-4xl font-semibold tracking-tight">Traffic Intelligence</h1>
          <p className="mt-3 max-w-xl text-sm leading-relaxed text-slate-400">
            Open the control room, live map, or camera analytics from one place.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <Link
            to="/vms"
            className="rounded-2xl border border-slate-700/80 bg-slate-900/70 p-5 transition hover:border-cyan-500/40 hover:bg-slate-900"
          >
            <h2 className="text-lg font-semibold">Control Room</h2>
            <p className="mt-2 text-sm text-slate-400">VMS cameras, AI, alerts, and national map.</p>
          </Link>

          <Link
            to="/map"
            className="rounded-2xl border border-slate-700/80 bg-slate-900/70 p-5 transition hover:border-cyan-500/40 hover:bg-slate-900"
          >
            <h2 className="text-lg font-semibold">Live Map</h2>
            <p className="mt-2 text-sm text-slate-400">Standalone OpenStreetMap view.</p>
          </Link>

          <Link
            to="/traffic"
            className="rounded-2xl border border-slate-700/80 bg-slate-900/70 p-5 transition hover:border-cyan-500/40 hover:bg-slate-900"
          >
            <h2 className="text-lg font-semibold">Live Camera AI</h2>
            <p className="mt-2 text-sm text-slate-400">Single-feed detection overlay panel.</p>
          </Link>
        </div>
      </div>
    </main>
  )
}
