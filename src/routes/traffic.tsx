import { createFileRoute, Link } from '@tanstack/react-router'
import { useEffect, useRef, useState } from 'react'

export const Route = createFileRoute('/traffic')({
  component: RouteComponent,
})

function RouteComponent() {
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const overlayRef = useRef<HTMLCanvasElement | null>(null)
  const [modelLoaded, setModelLoaded] = useState(false)
  const [detections, setDetections] = useState<any[]>([]) // eslint-disable-line
  const [carCount, setCarCount] = useState(0)
  const modelRef = useRef<any | null>(null)

  useEffect(() => {
    let raf = 0
    let running = true

    const startCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment' },
        })
        if (videoRef.current) videoRef.current.srcObject = stream
      } catch (err) {
        console.error('Camera error', err)
      }
    }

    const initModel = async () => {
      try {
        await import('@tensorflow/tfjs')
        const coco = await import('@tensorflow-models/coco-ssd')
        modelRef.current = await coco.load()
        setModelLoaded(true)
      } catch (err) {
        console.error('Model load failed', err)
      }
    }

    const detectLoop = async () => {
      if (!running) return
      const video = videoRef.current
      const overlay = overlayRef.current
      if (video && modelRef.current && overlay) {
        try {
          const preds = await modelRef.current.detect(video)
          setDetections(preds)
          const ctx = overlay.getContext('2d')
          overlay.width = video.videoWidth
          overlay.height = video.videoHeight
          if (ctx) {
            ctx.clearRect(0, 0, overlay.width, overlay.height)
            ctx.strokeStyle = '#00ffcc'
            ctx.lineWidth = 2
            ctx.font = '14px Arial'
            ctx.fillStyle = '#00ffcc'
            for (const p of preds) {
              const [x, y, w, h] = p.bbox
              ctx.strokeRect(x, y, w, h)
              ctx.fillText(`${p.class} ${(p.score * 100).toFixed(0)}%`, x + 4, y + 14)
            }
            const vehiclePreds = preds.filter((p: any) =>
              ['car', 'truck', 'bus', 'motorcycle'].includes(p.class),
            )
            if (vehiclePreds.length > 0) setCarCount((c) => c + vehiclePreds.length)
          }
        } catch (err) {
          console.error('Detect loop error', err)
        }
      }
      raf = requestAnimationFrame(detectLoop)
    }

    startCamera()
    initModel().then(() => {
      raf = requestAnimationFrame(detectLoop)
    })

    return () => {
      running = false
      cancelAnimationFrame(raf)
      if (videoRef.current?.srcObject instanceof MediaStream) {
        videoRef.current.srcObject.getTracks().forEach((t) => t.stop())
      }
    }
  }, [])

  return (
    <main className="min-h-screen bg-slate-950 text-white">
      <div className="mx-auto max-w-6xl px-6 py-8">
        <div className="mb-6 flex items-center justify-between gap-4">
          <div>
            <Link to="/" className="text-xs font-medium text-cyan-400/80 hover:text-cyan-300">
              ← Home
            </Link>
            <h1 className="mt-2 text-2xl font-semibold">Live Camera AI</h1>
          </div>
          <div className="text-sm text-slate-400">{modelLoaded ? 'Model ready' : 'Loading model…'}</div>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <div className="overflow-hidden rounded-2xl border border-slate-700 bg-black md:col-span-2">
            <div className="relative w-full" style={{ paddingTop: '56.25%' }}>
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                className="absolute inset-0 z-10 h-full w-full object-cover"
              />
              <canvas
                ref={overlayRef}
                className="pointer-events-none absolute inset-0 z-20"
                style={{ width: '100%', height: '100%' }}
              />
            </div>
          </div>

          <aside className="rounded-2xl border border-slate-700 bg-slate-900/80 p-4">
            <div className="text-sm text-slate-400">Vehicles (session)</div>
            <div className="mt-2 text-3xl font-bold text-teal-300">{carCount}</div>
            <div className="mt-4 text-sm text-slate-400">Detections: {detections.length}</div>
          </aside>
        </div>
      </div>
    </main>
  )
}
