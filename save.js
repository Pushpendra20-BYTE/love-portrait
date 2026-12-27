// Turns the film into a video file, inside the browser
import { Muxer, ArrayBufferTarget } from './lib/mp4-muxer.mjs'
import { W, H, FPS, SECONDS } from './film.js'

const TOTAL = FPS * SECONDS

/** The ways this device can write video, best first */
async function settings() {
  const good = []
  if (!('VideoEncoder' in self) || !('VideoFrame' in self)) return good
  for (const [width, height, bitrate] of [[W, H, 14e6], [720, 1280, 8e6]])
    for (const hardwareAcceleration of ['prefer-hardware', 'no-preference'])
      for (const codec of ['avc1.640028', 'avc1.64002a', 'avc1.4d0028', 'avc1.42002a']) {
        const c = { codec, width, height, bitrate, framerate: FPS, hardwareAcceleration, avc: { format: 'avc' } }
        try { if ((await VideoEncoder.isConfigSupported(c)).supported) good.push(c) } catch {}
      }
  // The simplest format as second choice: it always comes out in order
  return [good[0], good.find((c) => c.codec === 'avc1.42002a'), good.find((c) => c.width === 720)].filter((c, i, all) => c && all.indexOf(c) === i)
}
let known
export const prepare = () => (known ??= settings())

/** Draws and encodes every frame as fast as the device can. */
async function encode(film, config, progress, cancelled) {
  const target = new ArrayBufferTarget(), { width, height } = config
  const muxer = new Muxer({ target, video: { codec: 'avc', width, height, frameRate: FPS }, fastStart: 'in-memory' })
  let broken, last = -1
  const output = (chunk, meta) => {
    if (broken) return
    try {
      if (chunk.timestamp <= last) throw new Error('pictures out of order')
      last = chunk.timestamp
      muxer.addVideoChunk(chunk, meta)
    } catch (e) { broken = e }
  }
  const encoder = new VideoEncoder({ output, error: (e) => (broken ??= e) })
  encoder.configure(config)
  let source = film.screen, small
  if (width !== W) { source = document.createElement('canvas'); source.width = width; source.height = height; small = source.getContext('2d', { alpha: false }) }
  const turn = new MessageChannel()
  turn.port1.start()
  const breathe = () => new Promise((ok) => { turn.port1.addEventListener('message', ok, { once: true }); turn.port2.postMessage(0) })
  try {
    for (let n = 0; n < TOTAL; n++) {
      if (cancelled()) return null
      film.frame(n)
      small?.drawImage(film.screen, 0, 0, width, height)
      const f = new VideoFrame(source, { timestamp: Math.round((n * 1e6) / FPS), duration: Math.round(1e6 / FPS) })
      encoder.encode(f, { keyFrame: n % 60 === 0 })
      f.close()
      progress(n / TOTAL)
      await breathe()
      while (encoder.encodeQueueSize > 3 && !broken) await new Promise((ok) => setTimeout(ok, 4))
      if (broken) throw broken
    }
    await encoder.flush()
    if (broken) throw broken
  } finally {
    turn.port1.close()
    if (encoder.state !== 'closed') encoder.close()
  }
  muxer.finalize()
  return new Blob([target.buffer], { type: 'video/mp4' })
}

/** For browsers without the fast way: films the screen in real time, 20 seconds */
async function record(film, progress, cancelled) {
  const type = ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((t) => self.MediaRecorder?.isTypeSupported(t))
  if (!type || !film.screen.captureStream) throw new Error('novideo')
  film.frame(0)
  const stream = film.screen.captureStream(FPS), rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 12e6 }), parts = []
  rec.ondataavailable = (e) => e.data.size && parts.push(e.data)
  const done = new Promise((ok) => (rec.onstop = ok))
  rec.start(1000)
  const from = performance.now()
  for (;;) {
    const t = (performance.now() - from) / 1000
    if (t >= SECONDS || cancelled()) break
    film.frame(t * FPS)
    progress(t / SECONDS)
    await new Promise((ok) => requestAnimationFrame(ok))
  }
  rec.stop()
  await done
  stream.getTracks().forEach((t) => t.stop())
  return cancelled() ? null : new Blob(parts, { type: type.split(';')[0] })
}

export async function save(film, progress, cancelled) {
  for (const config of await prepare()) {
    try { return await encode(film, config, progress, cancelled) } catch (e) { console.warn(`${config.codec} at ${config.width} failed:`, e.message) }
  }
  return cancelled() ? null : record(film, progress, cancelled)
}
