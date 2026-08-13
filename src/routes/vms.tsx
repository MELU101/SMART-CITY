import { createFileRoute, Link } from '@tanstack/react-router'
import { useEffect, useRef, useState } from 'react'

export const Route = createFileRoute('/vms')({
  component: RouteComponent,
})

function RouteComponent() {
  const [hash, setHash] = useState<string>(typeof window !== 'undefined' ? window.location.hash : '')
  const iframeRef = useRef<HTMLIFrameElement | null>(null)

  useEffect(() => {
    const onHash = () => setHash(window.location.hash || '')
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const src = `/traffic.html${hash}`

  useEffect(() => {
    const id = (hash || '').replace(/^#/, '')
    const iframe = iframeRef.current
    if (!iframe || !id) return
    const postScroll = () => {
      try {
        iframe.contentWindow?.postMessage({ type: 'scrollTo', id }, '*')
      } catch {
        /* ignore */
      }
    }
    postScroll()
    const onLoad = () => postScroll()
    iframe.addEventListener('load', onLoad)
    const t = setTimeout(postScroll, 600)
    return () => {
      iframe.removeEventListener('load', onLoad)
      clearTimeout(t)
    }
  }, [hash])

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-slate-950 text-white">
      <div className="absolute top-3 left-3 z-20 flex items-center gap-2">
        <Link
          to="/"
          className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-200 backdrop-blur hover:bg-slate-800"
        >
          Home
        </Link>
        <a
          href={src}
          target="_blank"
          rel="noreferrer"
          className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-200 backdrop-blur hover:bg-slate-800"
        >
          Open full tab
        </a>
      </div>
      <iframe
        ref={iframeRef}
        title="Traffic Intelligence Control Room"
        src={src}
        className="h-full w-full border-0 bg-black"
      />
    </main>
  )
}
