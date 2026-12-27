// Finds the people in a photo, evens out its light and decides where every word goes. Runs beside the page, so the page stays smooth.
import * as ort from './lib/ort.wasm.min.mjs'
import { get } from './fetch.js'

const W = 1080, SH = 1380, Q = 2
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const say = (id, percent, text) => postMessage({ id, percent, text })

// ---------------------------------------------------------------- models

let models
const arrived = {}, WHOLE = 4.5e6       // bytes so far, and about how many there will be
const load = () => (models ??= (async () => {
  const bring = (path) => get(path, (size) => (arrived[path] = size))
  const [wasm, face, person] = await Promise.all([
    bring('lib/ort.wasm.gz').then((b) => new Response(b.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()),
    bring('models/face.onnx').then((b) => b.arrayBuffer()),
    bring('models/person.onnx').then((b) => b.arrayBuffer()),
  ])
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = { mjs: new URL('lib/ort-wasm-simd-threaded.mjs', import.meta.url).href }
  ort.env.wasm.wasmBinary = wasm
  ort.env.logLevel = 'error'
  const f = await ort.InferenceSession.create(new Uint8Array(face), { executionProviders: ['wasm'] })
  const p = await ort.InferenceSession.create(new Uint8Array(person), { executionProviders: ['wasm'] })
  return { face: f, person: p }
})().catch((e) => { models = null; throw e }))

const run = async (net, data, side) => {
  const out = await net.run({ [net.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, side, side]) })
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, v.data]))
}

// ---------------------------------------------------------------- photo

/** Cuts a piece out of the photo at a new size. Outside the photo there is black. Returns three planes in a row, 0..255. */
function piece(photo, x0, y0, stepX, stepY, w, h) {
  const { data, width, height } = photo, out = new Float32Array(w * h * 3)
  const nx = Math.ceil(Math.max(1, stepX * 0.75)), ny = Math.ceil(Math.max(1, stepY * 0.75)), n = w * h, share = 1 / (nx * ny)
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    let r = 0, g = 0, b = 0
    for (let v = 0; v < ny; v++) for (let u = 0; u < nx; u++) {
      const x = x0 + (i + (u + 0.5) / nx) * stepX - 0.5, y = y0 + (j + (v + 0.5) / ny) * stepY - 0.5
      if (x < -0.5 || y < -0.5 || x > width - 0.5 || y > height - 0.5) continue
      const cx = clamp(x, 0, width - 1), cy = clamp(y, 0, height - 1)
      const a = Math.min(width - 2, cx | 0), c = Math.min(height - 2, cy | 0), fx = cx - a, fy = cy - c
      const p = (c * width + a) * 4, q = p + width * 4
      const k0 = (1 - fx) * (1 - fy), k1 = fx * (1 - fy), k2 = (1 - fx) * fy, k3 = fx * fy
      r += data[p] * k0 + data[p + 4] * k1 + data[q] * k2 + data[q + 4] * k3
      g += data[p + 1] * k0 + data[p + 5] * k1 + data[q + 1] * k2 + data[q + 5] * k3
      b += data[p + 2] * k0 + data[p + 6] * k1 + data[q + 2] * k2 + data[q + 6] * k3
    }
    const o = j * w + i
    out[o] = r * share; out[o + n] = g * share; out[o + 2 * n] = b * share
  }
  return out
}

/** Faces with eyes and mouth corners, biggest first */
async function findFaces(photo) {
  const { face } = await load(), side = 640, n = side * side, found = []
  const look = async (x0, y0, step) => {
    const rgb = piece(photo, x0, y0, step, step, side, side), bgr = new Float32Array(n * 3)
    bgr.set(rgb.subarray(2 * n), 0); bgr.set(rgb.subarray(n, 2 * n), n); bgr.set(rgb.subarray(0, n), 2 * n)
    const o = await run(face, bgr, side)
    for (const s of [8, 16, 32]) {
      const cols = side / s, cls = o['cls_' + s], obj = o['obj_' + s], box = o['bbox_' + s], kps = o['kps_' + s]
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(clamp(cls[i], 0, 1) * clamp(obj[i], 0, 1))
        if (score < 0.7) continue
        const c = i % cols, r = (i / cols) | 0, w = Math.exp(box[i * 4 + 2]) * s * step, h = Math.exp(box[i * 4 + 3]) * s * step
        const x = x0 + (c + box[i * 4]) * s * step, y = y0 + (r + box[i * 4 + 1]) * s * step
        const points = []
        for (let k = 0; k < 5; k++) points.push([x0 + (kps[i * 10 + k * 2] + c) * s * step, y0 + (kps[i * 10 + k * 2 + 1] + r) * s * step])
        found.push({ x, y, w, h, score, points })
      }
    }
  }
  const long = Math.max(photo.width, photo.height), step = Math.max(long / side, 1)
  await look(0, 0, step)
  if (!found.length && step === 1) await look(0, 0, Math.max(long / side, 0.3))      // a tiny photo: enlarge it
  // Small faces far away: look again from closer by
  if (!found.some((f) => f.w > 36 * step) && step > 1) {
    const near = step / 2, span = side * near
    const starts = (len) => (len <= span ? [0] : len <= span * 1.5 ? [0, len - span] : [0, (len - span) / 2, len - span])
    for (const y of starts(photo.height)) for (const x of starts(photo.width)) await look(x, y, near)
  }
  found.sort((a, b) => b.score - a.score)
  const faces = []
  for (const f of found) if (faces.every((o) => Math.hypot(f.x - o.x, f.y - o.y) > Math.max(o.w, f.w) * 0.5)) faces.push(f)
  return faces.sort((a, b) => b.w * b.h * b.score ** 4 - a.w * a.h * a.score ** 4)       // big and certain first
}

/** How surely each point of a box belongs to a person: a function of photo coordinates */
async function personIn(photo, x0, y0, w, h) {
  const { person } = await load(), side = 256
  const data = piece(photo, x0, y0, w / side, h / side, side, side)
  // Dark photos are lit up first, otherwise the crowd and the person look alike
  const sorted = percentile(picked(data, () => true, 11), 99) || 1
  let mean = 0
  for (let i = 0; i < data.length; i++) mean += data[i] = Math.min(1, data[i] / sorted)
  mean /= data.length
  if (mean < 0.35) { const g = clamp(Math.log(0.4) / Math.log(Math.max(mean, 0.01)), 0.5, 1); for (let i = 0; i < data.length; i++) data[i] **= g }
  const m = Object.values(await run(person, data, side))[0]
  return (x, y) => {
    const u = ((x - x0) / w) * side - 0.5, v = ((y - y0) / h) * side - 0.5
    if (u < -1 || v < -1 || u > side || v > side) return 0
    const cu = clamp(u, 0, side - 1.001), cv = clamp(v, 0, side - 1.001), i = cu | 0, j = cv | 0, fu = cu - i, fv = cv - j, p = j * side + i
    return (m[p] * (1 - fu) + m[p + 1] * fu) * (1 - fv) + (m[p + side] * (1 - fu) + m[p + side + 1] * fu) * fv
  }
}

async function framePhoto(photo, everyone, faces) {
  const w = photo.width, h = photo.height, aspect = W / SH
  let chosen = [], cw, cx, cy, all
  if (faces.length) {
    const main = faces[0]
    chosen = everyone ? faces.filter((f) => f.w * f.h > main.w * main.h * 0.4) : [main]
    const x0 = Math.min(...chosen.map((f) => f.x - f.w / 2)), x1 = Math.max(...chosen.map((f) => f.x + f.w / 2))
    const y0 = Math.min(...chosen.map((f) => f.y - f.h / 2)), y1 = Math.max(...chosen.map((f) => f.y + f.h / 2))
    cw = Math.max(x1 - x0 + main.w * 1.7, (y1 - y0 + main.h * 1.7) * aspect)
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2 + (cw / aspect) * 0.07
  } else {
    // No face: fill the frame with whatever stands out; a wide photo keeps a little more of its width
    all = await personIn(photo, 0, 0, w, h)
    let s = 0, sx = 0, sy = 0
    for (let j = 0.5; j < 64; j++) for (let i = 0.5; i < 64; i++) {
      const v = all((i / 64) * w, (j / 64) * h) + 0.05
      s += v; sx += v * i; sy += v * j
    }
    cx = (sx / s / 64) * w; cy = (sy / s / 64) * h
    cw = Math.min(w, h * aspect * 1.25)
  }
  const ch = cw / aspect, k = cw / W
  const left = cw <= w ? clamp(cx - cw / 2, 0, w - cw) : (w - cw) / 2
  const top = ch <= h ? clamp(cy - ch / 2, 0, h - ch) : (h - ch) * (faces.length ? 1 : 0.5)

  // Inside these shapes there is certainly a person: heads, and the chests below them
  const sure = (x, y) => chosen.some((f) => ((x - f.x) / (f.w * 0.5)) ** 2 + ((y - f.y) / (f.h * 0.55)) ** 2 < 1 || (Math.abs(x - f.x) < f.w * 0.4 && y > f.y + f.h * 0.4 && y < f.y + f.h * 1.7))
  let mask, best = -1
  if (!chosen.length) mask = (x, y) => 0.7 + 0.3 * all(x, y)
  else for (const margin of [0.1, 0.35, 0, 9]) {
    const m = margin * cw, a = Math.max(0, left - m), b = Math.max(0, top - m), c = Math.min(w, left + cw + m), d = Math.min(h, top + ch + m)
    const f = await personIn(photo, a, b, c - a, d - b)
    let n = 0, s = 0
    for (let j = 0; j < SH; j += 12) for (let i = 0; i < W; i += 12) {
      const x = left + i * k, y = top + j * k
      if (x > 0 && y > 0 && x < w && y < h && sure(x, y)) { n++; s += f(x, y) }
    }
    const score = n ? s / n : 1
    if (score > best) { best = score; mask = f }
    if (score > 0.88) break
  }
  if (chosen.length && best <= 0.7) {
    // Still doubtful: a soft shape around head and shoulders. A little background is better than a missing half of the head
    const old = mask, soft = (d, r) => clamp(0.5 - d / r, 0, 1)
    mask = (x, y) => {
      let v = old(x, y)
      for (const f of chosen) {
        const head = Math.hypot((x - f.x) / 1.25, (y - f.y + f.h * 0.1) * (f.w / f.h)) - f.w
        const down = (y - f.y) / f.h, wide = f.w * clamp(0.7 + (down - 0.5) * 1.5, 0.7, 2.2)
        const body = down > 0.4 ? Math.abs(x - f.x) - wide : f.w
        v = Math.max(v, soft(Math.min(head, body), f.w * 0.4))
      }
      return v
    }
  }

  // Someone else standing apart from the chosen people is not part of the picture
  const gw = W / 4, gh = SH / 4, small = new Float32Array(gw * gh)
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) small[j * gw + i] = mask(left + (i * 4 + 2) * k, top + (j * 4 + 2) * k)
  let keep = null
  if (chosen.length) {
    keep = new Float32Array(gw * gh)
    const todo = chosen.map((f) => clamp(((f.y - top) / k / 4) | 0, 0, gh - 1) * gw + clamp(((f.x - left) / k / 4) | 0, 0, gw - 1)).filter((p) => small[p] > 0.4)
    if (todo.length) {
      for (const p of todo) keep[p] = 1
      while (todo.length) {
        const p = todo.pop(), i = p % gw
        for (const q of [i ? p - 1 : -1, i < gw - 1 ? p + 1 : -1, p - gw, p + gw]) if (q >= 0 && q < keep.length && !keep[q] && small[q] > 0.4) { keep[q] = 1; todo.push(q) }
      }
      keep = blur(keep, gw, gh, 1.5).map((v) => Math.min(1, v * 2.5))
    } else keep = null
  }

  // Ground that belongs to a neighbour who was not chosen: nearer to their face than to a chosen one, both measured in face widths
  const others = faces.filter((f) => !chosen.includes(f) && f.w > (chosen[0]?.w ?? 0) * 0.3)
  const theirs = (x, y) => {
    if (!others.length) return 1
    let mine = 1e9, v = 1
    for (const f of chosen) mine = Math.min(mine, Math.abs(x - f.x) / f.w)
    if (mine > 0.9) for (const f of others) if (y > f.y - f.h * 1.2) v = Math.min(v, clamp((Math.abs(x - f.x) / f.w / mine - 1.15) / 0.3, 0, 1))
    return v
  }

  const out = new Float32Array(W * SH)
  // Where the photo ends inside the frame, it fades out instead of stopping at a hard line
  const gaps = [-left / k, (left + cw - w) / k, -top / k, (top + ch - h) / k]
  const fade = (d, gap) => (gap > 2 ? clamp((d - gap) / 70, 0, 1) : 1)
  for (let j = 0; j < SH; j++) {
    const fy = fade(j, gaps[2]) * fade(SH - 1 - j, gaps[3])
    for (let i = 0; i < W; i++) {
      let v = mask(left + (i + 0.5) * k, top + (j + 0.5) * k) * fy * fade(i, gaps[0]) * fade(W - 1 - i, gaps[1])
      if (keep) v *= keep[(j >> 2) * gw + (i >> 2)]
      if (v > 0.05) v *= theirs(left + i * k, top + j * k)
      out[j * W + i] = clamp(v, 0, 1)
    }
  }
  const pic = piece(photo, left, top, k, k, W, SH)
  const at = (x, y) => [(x - left) / k, (y - top) / k]
  let stops, ovals = []
  if (chosen.length) {
    const f = chosen[0], g = chosen[1] ?? f
    const eyes = [at(...f.points[0]), at(...f.points[1])]
    const eye = chosen.length === 1 ? eyes.sort((a, b) => Math.abs(a[0] - W / 2) - Math.abs(b[0] - W / 2))[0] : eyes[0]
    stops = [eye, at((g.points[3][0] + g.points[4][0]) / 2, (g.points[3][1] + g.points[4][1]) / 2), at(f.x, f.y + f.h * 1.25)]
    ovals = chosen.map((q) => [...at(q.x, q.y), q.w / k, q.h / k])
  } else {
    const [mx, my] = at(cx, cy)
    stops = [[mx, my * 0.75], [mx * 1.15, my], [mx, Math.min(SH - 200, my * 1.35)]]
  }
  stops = stops.map(([x, y]) => [clamp(x, 130, W - 130), clamp(y, 170, SH - 170)])
  return { pic, mask: out, stops, ovals }
}

// ---------------------------------------------------------------- light

/** Soft blur: three quick box blurs */
function blur(src, w, h, sigma) {
  let a = Float32Array.from(src), b = new Float32Array(src.length)
  const r = Math.max(1, Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2)), n = 2 * r + 1
  const pass = (from, to, count, len, stride, step) => {
    for (let c = 0; c < count; c++) {
      const o = c * step
      let s = from[o] * (r + 1)
      for (let i = 1; i <= r; i++) s += from[o + Math.min(i, len - 1) * stride]
      for (let i = 0; i < len; i++) {
        to[o + i * stride] = s / n
        s += from[o + Math.min(i + r + 1, len - 1) * stride] - from[o + Math.max(i - r, 0) * stride]
      }
    }
  }
  for (let k = 0; k < 3; k++) {
    pass(a, b, h, w, 1, w)
    pass(b, a, w, h, w, 1)
  }
  return a
}

function percentile(values, p) {
  if (!values.length) return 0
  const s = Float32Array.from(values).sort()
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]
}

const picked = (a, test, step = 7) => {
  const out = []
  for (let i = 0; i < a.length; i += step) if (test(i)) out.push(a[i])
  return out
}

/** Contrast evened out tile by tile, without letting any tone run away */
function localContrast(L) {
  const N = 6, tw = W / N, th = SH / N, curves = []
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const hist = new Float32Array(256), n = tw * th, limit = (1.8 * n) / 256
    for (let y = r * th; y < (r + 1) * th; y++) for (let x = c * tw; x < (c + 1) * tw; x++) hist[(L[y * W + x] * 255) | 0]++
    let extra = 0
    for (let i = 0; i < 256; i++) if (hist[i] > limit) { extra += hist[i] - limit; hist[i] = limit }
    let sum = 0
    curves.push(hist.map((v) => (sum += v + extra / 256) / n))
  }
  const out = new Float32Array(L.length)
  for (let y = 0; y < SH; y++) {
    const v = clamp(y / th - 0.5, 0, N - 1.001), r = v | 0, fv = v - r
    for (let x = 0; x < W; x++) {
      const u = clamp(x / tw - 0.5, 0, N - 1.001), c = u | 0, fu = u - c, i = (L[y * W + x] * 255) | 0, k = r * N + c
      out[y * W + x] = (curves[k][i] * (1 - fu) + curves[k + 1][i] * fu) * (1 - fv) + (curves[k + N][i] * (1 - fu) + curves[k + N + 1][i] * fu) * fv
    }
  }
  return out
}

/** Evens out the light, so that a dark or flat photo still reads as a face made of words */
function develop(pic, mask, ovals) {
  const n = W * SH, Y = new Float32Array(n)
  for (let i = 0; i < n; i++) Y[i] = (0.299 * pic[i] + 0.587 * pic[i + n] + 0.114 * pic[i + 2 * n]) / 255
  const on = picked(Y, (i) => mask[i] > 0.6), use = on.length > 500 ? on : picked(Y, () => true)
  const lo = percentile(use, 1.5), hi = percentile(use, 98.5), mean = (a) => a.reduce((s, v) => s + v, 0) / a.length
  const flat = Math.sqrt(mean(use.map((v) => v * v)) - mean(use) ** 2) < 0.016
  const span = Math.max(hi - lo, 0.15)
  let L = Y.map((v) => clamp((v - lo) / span, 0, 1))
  const inFace = (i) => mask[i] > 0.6 && ovals.some(([x, y, fw, fh]) => (((i % W) - x) / (fw * 0.4)) ** 2 + ((i / W - y) / (fh * 0.42)) ** 2 < 1)
  let tones = ovals.length ? picked(L, inFace) : []
  if (tones.length < 50) tones = picked(L, (i) => mask[i] > 0.6)
  const mid = clamp(percentile(tones, 50), 0.06, 0.94), gamma = clamp(Math.log(0.54) / Math.log(mid), 0.45, 1.5)
  L = L.map((v) => v ** gamma)
  const fine = localContrast(L)
  for (let i = 0; i < n; i++) L[i] = 0.55 * L[i] + 0.45 * fine[i]
  const wide = blur(L, W, SH, 5)
  for (let i = 0; i < n; i++) L[i] = clamp(L[i] + 0.7 * (L[i] - wide[i]), 0, 1)
  const colour = clamp((mean(picked(L, (i) => mask[i] > 0.6)) / Math.max(mean(use), 0.02)) ** 0.8, 1.12, 2.4)
  return { L, Y, colour, flat }
}

const RAMPS = { mono: [[0, 0, 0], [0.5, 0.5, 0.52], [1, 1, 1]], pink: [[0.1, 0, 0.07], [0.93, 0.13, 0.38], [1, 0.9, 0.84]] }

/** The colours the words will take: the photo on the person, a faint warm dusk behind */
function inkOf(pic, mask, light, theme) {
  const n = W * SH, out = new Uint8ClampedArray(n * 4), edge = blur(mask, W, SH, 1.6), gw = 90, gh = 115
  const low = new Float32Array(gw * gh)
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) low[j * gw + i] = mask[(j * 12 + 6) * W + i * 12 + 6]
  const glow = blur(low, gw, gh, 7.5), ramp = RAMPS[theme], floor = [0.085, 0.07, 0.085], dusk = [0.13, 0.06, 0.13], warm = [0.2, 0.05, 0.13]
  for (let j = 0; j < SH; j++) for (let i = 0; i < W; i++) {
    const p = j * W + i, l = light.L[p], m = edge[p]
    const u = clamp(i / 12 - 0.5, 0, gw - 1.001), v = clamp(j / 12 - 0.5, 0, gh - 1.001), a = u | 0, b = v | 0, fu = u - a, fv = v - b, q = b * gw + a
    const g = (glow[q] * (1 - fu) + glow[q + 1] * fu) * (1 - fv) + (glow[q + gw] * (1 - fu) + glow[q + gw + 1] * fu) * fv
    for (let c = 0; c < 3; c++) {
      const own = ramp ? (l < 0.5 ? ramp[0][c] + (ramp[1][c] - ramp[0][c]) * l * 2 : ramp[1][c] + (ramp[2][c] - ramp[1][c]) * (l * 2 - 1)) : l + (pic[p + c * n] / 255 - light.Y[p]) * light.colour
      out[p * 4 + c] = 255 * (Math.max(own, floor[c]) * m + (dusk[c] + g * warm[c]) * (1 - m))
    }
    out[p * 4 + 3] = 255
  }
  return out
}

// ---------------------------------------------------------------- words

const F = 3, FW = W / F, FH = SH / F        // direction and size are worked out on a grid three times coarser

function plan(L, mask, ovals) {
  const n = FW * FH, l = new Float32Array(n), m = new Float32Array(n)
  for (let j = 0; j < FH; j++) for (let i = 0; i < FW; i++) {
    let a = 0, b = 0
    for (let v = 0; v < F; v++) for (let u = 0; u < F; u++) { const p = (j * F + v) * W + i * F + u; a += L[p]; b += mask[p] }
    l[j * FW + i] = a / 9; m[j * FW + i] = b / 9
  }
  // The direction words run at each point: along edges and folds, level where there are none
  const g = blur(l.map((v, i) => v * m[i]), FW, FH, 7 / F), c2 = new Float32Array(n), s2 = new Float32Array(n)
  for (let j = 1; j < FH - 1; j++) for (let i = 1; i < FW - 1; i++) {
    const p = j * FW + i
    const gx = g[p - FW + 1] + 2 * g[p + 1] + g[p + FW + 1] - g[p - FW - 1] - 2 * g[p - 1] - g[p + FW - 1]
    const gy = g[p + FW - 1] + 2 * g[p + FW] + g[p + FW + 1] - g[p - FW - 1] - 2 * g[p - FW] - g[p - FW + 1]
    c2[p] = gy * gy - gx * gx; s2[p] = -2 * gx * gy
  }
  let c = blur(c2, FW, FH, 16 / F), s = blur(s2, FW, FH, 16 / F)
  const mag = c.map((v, i) => Math.hypot(v, s[i])), base = percentile(picked(mag, (i) => m[i] > 0.5), 45) + 1e-9
  c = c.map((v, i) => v / (mag[i] + 1e-9) * (mag[i] / (mag[i] + base)) + 0.38)
  s = s.map((v, i) => v / (mag[i] + 1e-9) * (mag[i] / (mag[i] + base)))
  c = blur(c, FW, FH, 9 / F); s = blur(s, FW, FH, 9 / F)
  const angle = c.map((v, i) => clamp(Math.atan2(s[i], v) / 2, -1.08, 1.08))
  // Small words where there is detail, smallest on faces
  const soft = blur(l, FW, FH, 4 / F), detail = blur(l.map((v, i) => Math.abs(v - soft[i]) * m[i]), FW, FH, 2), top = percentile(detail, 97) + 1e-6
  const size = new Float32Array(n)
  for (let j = 0; j < FH; j++) for (let i = 0; i < FW; i++) {
    const p = j * FW + i
    let v = m[p] > 0.4 ? 10.5 : 13
    for (const [x, y, fw, fh] of ovals) {
      const d = Math.hypot((i * F - x) / (fw * 0.62), (j * F - y) / (fh * 0.66)), small = clamp(fw / 60, 2.8, 4.9)
      v = Math.min(v, small + (10 - small) * clamp((d - 0.85) / 0.5, 0, 1))
    }
    size[p] = v * (1 - 0.2 * clamp((detail[p] / top - 0.3) / 0.7, 0, 1))
  }
  return { angle, size }
}

/** Fills the picture with words that follow the flow and never overlap. `pool` is sorted by width: [width, height, phrase]. */
function layWords({ angle, size }, pool, first, hero, ovals) {
  let seed = 7
  const random = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  const GW = W * Q, GH = SH * Q, taken = new Uint8Array(GW * GH), rows = [], widths = pool.map((p) => p[0])
  const at = (a, x, y) => a[((y / F) | 0) * FW + ((x / F) | 0)]
  const place = (k, x, y, h, a) => {
    const [ww, wh] = pool[k], ca = Math.cos(a), sa = Math.sin(a)
    const hw = ((ww * h) / 2 + h * 0.1) * Q + 0.3, hh = ((Math.min(wh, 1.25) * h) / 2 + h * 0.02) * Q + 0.3, cx = x * Q, cy = y * Q
    const ex = hw * Math.abs(ca) + hh * Math.abs(sa), ey = hw * Math.abs(sa) + hh * Math.abs(ca)
    const y0 = Math.max(0, Math.ceil(cy - ey)), y1 = Math.min(GH - 1, Math.floor(cy + ey))
    if (y1 - y0 < 3 || cx + ex < 3 || cx - ex > GW - 4) return false
    for (let mark = 0; mark < 2; mark++) for (let j = y0; j <= y1; j++) {
      // The stretch of this line that lies inside the word's box
      const dy = j - cy
      let lo = -ex, hi = ex
      if (Math.abs(ca) > 1e-4) { const p = (-hw - dy * sa) / ca, q = (hw - dy * sa) / ca; lo = Math.max(lo, Math.min(p, q)); hi = Math.min(hi, Math.max(p, q)) }
      if (Math.abs(sa) > 1e-4) { const p = (dy * ca - hh) / sa, q = (dy * ca + hh) / sa; lo = Math.max(lo, Math.min(p, q)); hi = Math.min(hi, Math.max(p, q)) }
      const x0 = Math.max(0, Math.ceil(cx + lo)), x1 = Math.min(GW - 1, Math.floor(cx + hi)), o = j * GW
      if (mark) { if (x1 >= x0) taken.fill(1, o + x0, o + x1 + 1) } else for (let i = x0; i <= x1; i++) if (taken[o + i]) return false
    }
    rows.push(pool[k][2], x, y, h, a)
    return true
  }
  const used = new Map(), near = (x, y) => ((y / 35) | 0) * 100 + ((x / 70) | 0) + 101
  const tall = ovals.length ? clamp(ovals[0][2] / 38, 4, 8) : 8
  place(first, hero[0], hero[1], tall, clamp(at(angle, hero[0], hero[1]), -0.24, 0.24))
  for (const [shrink, tries] of [[1, 3], [0.78, 3], [0.6, 4], [0.46, 4]]) for (let y = 2; y < SH; y += Math.max(2, (4 * shrink) | 0)) {
    let reach = -1
    for (let x = 0; x < W; x += 2) {
      if (x < reach || taken[y * Q * GW + x * Q]) continue
      const r = Math.ceil(at(size, x, y) * shrink * 0.5 * Q), up = y * Q - r, down = y * Q + r
      if ((up >= 0 && taken[up * GW + x * Q]) || (down < GH && taken[down * GW + x * Q])) continue
      let cx = x, cy = y
      while (cx >= 0 && cx < W && cy >= 0 && cy < SH) {
        const h = at(size, cx, cy) * shrink * (0.9 + 0.22 * random()), a0 = at(angle, cx, cy)
        // How far a word of this height can run from here before something is in the way
        let free = 14.4, u = cx * Q, v = cy * Q
        const du = Math.cos(a0) * h * 0.3 * Q, dv = Math.sin(a0) * h * 0.3 * Q
        for (let s = 0; s < 48 && u >= 0 && v >= 0 && u < GW && v < GH; s++, u += du, v += dv) if (taken[(v | 0) * GW + (u | 0)]) { free = s * 0.3; break }
        let fits = 0, top = widths.length
        while (fits < top) { const mid = (fits + top) >> 1; if (widths[mid] <= free - 0.2) fits = mid + 1; else top = mid }
        let done = false
        for (let t = 0; t < tries && fits; t++, fits = Math.max(1, fits >> 1)) {
          // A word not just used nearby; longer ones come more often, being harder to place
          const recent = used.get(near(cx, cy))
          let k
          for (let i = 0; i < 6; i++) { k = Math.min(fits - 1, (fits * random() ** 0.55) | 0); if (!recent?.includes(k)) break }
          const half = (widths[k] * h) / 2 + h * 0.12
          let mx = cx + half * Math.cos(a0), my = cy + half * Math.sin(a0)
          if (mx < 0 || my < 0 || mx >= W || my >= SH) continue
          const a = at(angle, mx, my)
          mx = cx + half * Math.cos(a); my = cy + half * Math.sin(a)
          if (!place(k, mx, my, h, a)) continue
          for (const q of [-100, 0, 100]) for (const p of [-1, 0, 1]) {
            const c = near(mx, my) + q + p, list = used.get(c) ?? []
            if (list.push(k) > 14) list.shift()
            used.set(c, list)
          }
          cx += (2 * half + h * 0.12) * Math.cos(a); cy += (2 * half + h * 0.12) * Math.sin(a)
          done = true
          break
        }
        if (!done) break
      }
      reach = x + 4
    }
  }
  return new Float32Array(rows)
}

function write({ L, mask, stops, ovals }, words, mode) {
  // words: [width, height, ink]; the name, if there is one, comes last
  const all = words.map(([w, h], i) => [w, h, i]), last = all.length - 1
  let pool = mode === 'name' ? [all[last]] : all
  if (mode === 'both') pool = [...all, ...Array(Math.round(last / 4) - 1).fill(all[last])]
  pool.sort((a, b) => a[0] - b[0])
  const hero = ovals.length ? [clamp(ovals[0][0], 80, W - 80), clamp(ovals[0][1] - ovals[0][3] * 0.3, 80, SH - 80)] : stops[0]
  const rows = layWords(plan(L, mask, ovals), pool, pool.findIndex((p) => p[2] === (mode === 'name' ? last : 0)), hero, ovals)
  // How much of the person is ink
  let ink = 0, area = 0
  for (let i = 0; i < mask.length; i += 5) if (mask[i] > 0.6) area += 5
  for (let i = 0; i < rows.length; i += 5) {
    const x = rows[i + 1] | 0, y = rows[i + 2] | 0
    if (x >= 0 && y >= 0 && x < W && y < SH && mask[y * W + x] > 0.6) ink += words[rows[i]][2] * rows[i + 3] ** 2
  }
  return { rows, cover: area ? clamp(ink / area, 0.15, 0.6) : 0.35, stops }
}

/** A heart, for the page to show before there is a photo */
function heart() {
  const n = W * SH, mask = new Float32Array(n), L = new Float32Array(n), ink = new Uint8ClampedArray(n * 4)
  for (let j = 0; j < SH; j++) for (let i = 0; i < W; i++) {
    const p = j * W + i, x = (i - 540) / 390, y = -(j - 640) / 390, f = (x * x + y * y - 1) ** 3 - x * x * y ** 3
    const m = (mask[p] = clamp(0.5 - f * 30, 0, 1))
    const l = (L[p] = clamp(0.5 + 0.13 * y - 0.12 * x + 0.34 * Math.exp(-((x + 0.6) ** 2 + (y - 0.62) ** 2) * 16) + 0.05 * Math.sin(9 * Math.hypot(x, y + 0.2)), 0, 1)), g = Math.exp(-(x * x + y * y) * 0.8)
    const own = l < 0.5 ? [0.45 + l, 0.04 + 0.2 * l, 0.16 + 0.42 * l] : [0.95 + 0.05 * l, 0.14 + 1.5 * (l - 0.5), 0.37 + 1.0 * (l - 0.5)]
    const dusk = [0.13 + 0.2 * g, 0.06 + 0.05 * g, 0.13 + 0.13 * g]
    for (let c = 0; c < 3; c++) ink[p * 4 + c] = 255 * (own[c] * m + dusk[c] * (1 - m))
    ink[p * 4 + 3] = 255
  }
  return { L, mask, ink, stops: [[330, 470], [760, 520], [540, 900]], ovals: [] }
}

// ---------------------------------------------------------------- talk with the page

let photo, faces, seen = {}
self.onmessage = async ({ data: q }) => {
  try {
    if (q.type === 'load') return void (await load())
    if (q.type === 'heart') {
      const h = heart(), r = write(h, q.words, 'love')
      return postMessage({ id: q.id, result: { ...r, ink: h.ink } }, [r.rows.buffer, h.ink.buffer])
    }
    if (q.type === 'photo') { photo = q.photo; faces = null; seen = {}; return }
    // make: only what the changed setting touches is worked out again
    if (!photo) return
    const tell = setInterval(() => {
      const part = Math.min(0.99, Object.values(arrived).reduce((s, v) => s + v, 0) / WHOLE)
      say(q.id, 2 + part * 8, `Loading: ${Math.floor(part * 100)}%`)
    }, 250)
    try { await load() } finally { clearInterval(tell) }
    if (!faces) { say(q.id, 10, 'Finding the face'); faces = await findFaces(photo) }
    const who = q.everyone && faces.length > 1 ? 'all' : 'one'
    if (!seen[who]) {
      say(q.id, 35, 'Lighting the portrait')
      const f = await framePhoto(photo, who === 'all', faces), light = develop(f.pic, f.mask, f.ovals)
      if (light.flat) throw new Error('flat')
      seen[who] = { ...f, light, written: {} }
    }
    const s = seen[who], key = q.mode + '|' + (q.mode === 'love' ? '' : q.name)
    if (s.key !== key) { say(q.id, 60, 'Writing the words along the face'); s.written = write({ L: s.light.L, mask: s.mask, stops: s.stops, ovals: s.ovals }, q.words, q.mode); s.key = key }
    say(q.id, 90, 'Colouring the words')
    const ink = inkOf(s.pic, s.mask, s.light, q.theme)
    postMessage({ id: q.id, result: { ...s.written, ink, faces: faces.filter((f) => f.w * f.h > faces[0].w * faces[0].h * 0.4).length } }, [ink.buffer])
  } catch (e) {
    postMessage({ id: q.id, error: e.message === 'flat' || e.message === 'offline' ? e.message : 'failed', detail: String(e?.stack ?? e) })
  }
}
