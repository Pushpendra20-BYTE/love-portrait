import { Film, FPS, SECONDS } from './film.js'
import { prepare, save } from './save.js'

const $ = (id) => document.getElementById(id)
const show = (id, on) => ($(id).hidden = !on)
const fail = (text = '') => { $('error').textContent = text; show('error', !!text) }
const TROUBLE = {
  nogl: 'This browser cannot draw the portrait. Please update it, or open the page in Chrome or Safari.',
  offline: 'The page could not load completely. Please check the connection and try again.',
  flat: 'This picture is almost one single colour, so there is nothing to draw. Please try another photo.',
  failed: 'Something went wrong with this photo. Please try another one.',
  novideo: 'This browser cannot save videos. Please open the page in an up-to-date Chrome or Safari. Saving the picture works here too.',
}

// ---------------------------------------------------------------- start

const brain = new Worker(new URL('brain.js', import.meta.url), { type: 'module' })
let film, ask = 0, photo = null, made = null, stop = 0
const words = () => film.phrases.map((p) => [p.w, p.h, p.ink])

async function start() {
  const get = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error('offline'); return r }
  const [sheet, atlas] = await Promise.all([get('models/words.json').then((r) => r.json()), get('models/words.png').then((r) => r.blob()).then((b) => createImageBitmap(b))]).catch(() => { throw new Error('offline') })
  // The phrases are light on dark: one channel is enough
  const c = document.createElement('canvas')
  c.width = c.height = 4096
  const x = c.getContext('2d', { willReadFrequently: true })
  x.drawImage(atlas, 0, 0)
  const one = new Uint8Array(4096 * 4096)
  for (let y = 0; y < atlas.height; y += 512) {
    const h = Math.min(512, atlas.height - y), d = x.getImageData(0, y, 4096, h).data
    for (let i = 0, o = y * 4096; i < d.length; i += 4) one[o++] = d[i]
  }
  c.width = 0
  film = new Film($('screen'), one, sheet)
  film.canvas.addEventListener('webglcontextlost', () => { pause(); fail('The graphics chip was interrupted. Please reload the page.') })
  brain.postMessage({ type: photo ? 'load' : 'heart', id: ++ask, words: words() })
  brain.postMessage({ type: 'load' })
  if (photo) make()
  setTimeout(prepare, 1500)
}

// ---------------------------------------------------------------- playing

let from = 0, at = 0, playing = false, seen = true, last = -1
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
function tick(now) {
  if (!playing) return
  requestAnimationFrame(tick)
  if (!seen) return void (from = now - at * 1000)
  at = ((now - from) / 1000) % SECONDS
  const n = Math.floor(at * FPS)
  if (n !== last) film.frame((last = n))
}
function play(t = at) {
  at = t; last = -1
  from = performance.now() - t * 1000
  if (!playing) { playing = true; requestAnimationFrame(tick) }
  button()
}
function pause() { playing = false; button() }
function button() {
  $('play').setAttribute('aria-label', playing ? 'Pause' : 'Play')
  $('playIcon').setAttribute('d', playing ? 'M7 5h4v14H7zM13 5h4v14h-4z' : 'M8 5l12 7-12 7z')
}
$('play').onclick = () => film?.words && (playing ? pause() : play())
new IntersectionObserver(([e]) => (seen = e.isIntersecting)).observe($('screen'))

// ---------------------------------------------------------------- making

const chosen = (name) => document.querySelector(`input[name=${name}]:checked`).value
let begin = 0, name = '', mode = 'love'

function make(t = 5.2) {
  if (!film || !photo) return
  stop++                    // a video of the old settings is no longer wanted
  made = null
  for (const id of ['ready', 'tip']) show(id, false)
  fail()
  const next = $('name').value.trim().replace(/\s+/g, ' ')
  if (next !== name) name = next && film.writeName(next) ? next : ''
  mode = name ? chosen('words') : 'love'
  begin = t
  busy(8, 'Loading')
  brain.postMessage({ type: 'make', id: ++ask, words: words().slice(0, name ? undefined : film.sheet.words.length), mode, name, theme: chosen('theme'), everyone: chosen('who') === 'all' })
}

brain.onmessage = ({ data: m }) => {
  if (m.id !== ask) return
  if (m.percent) return busy(m.percent, m.text)
  busy()
  if (m.error) {
    console.warn(m.detail)
    $('rest').disabled = true
    return fail(TROUBLE[m.error])
  }
  film.show(m.result, photo ? name : '', photo ? mode : 'love')
  if (photo) {
    $('rest').disabled = false
    show('whoBox', m.result.faces > 1)
    $('screen').setAttribute('aria-label', 'Your photo, written in words')
  }
  if (calm) { pause(); at = 6; film.frame(at * FPS) } else play(photo ? begin : 0)
}
brain.onerror = () => { busy(); fail(TROUBLE.offline) }

function busy(percent, text) {
  show('busy', percent !== undefined)
  if (percent === undefined) return
  $('bar').value = percent
  if ($('step').textContent !== text) $('step').textContent = text
}

/** The photo as plain pixels, no larger than needed */
async function open(file) {
  let image
  try { image = await createImageBitmap(file) } catch {
    // Some browsers open more kinds of photos in an <img> than here
    image = new Image()
    image.src = URL.createObjectURL(file)
    await image.decode()
  }
  const w = image.width, h = image.height, k = Math.min(1, 2000 / Math.max(w, h))
  if (Math.min(w, h) < 160) throw new Error('small')
  const c = document.createElement('canvas')
  c.width = Math.round(w * k); c.height = Math.round(h * k)
  const x = c.getContext('2d', { willReadFrequently: true })
  x.imageSmoothingQuality = 'high'
  x.drawImage(image, 0, 0, c.width, c.height)
  const { data, width, height } = x.getImageData(0, 0, c.width, c.height)
  c.toBlob((b) => { if (b) { URL.revokeObjectURL($('thumb').src); $('thumb').src = URL.createObjectURL(b); show('thumb', true) } }, 'image/jpeg', 0.7)
  return { data, width, height }
}

async function pick(file) {
  if (!file) return
  fail()
  let p
  try { p = await open(file) } catch (e) {
    return fail(e.message === 'small' ? 'This photo is too small. Please use one that is at least 160 pixels wide.' : /hei[cf]/i.test(file.type + file.name) ? 'This browser cannot open HEIC photos. Take a screenshot of the photo, or save it as JPG, and choose that.' : 'This file could not be opened as a photo. Please use a JPG, PNG or WEBP picture.')
  }
  photo = true
  $('pickText').textContent = 'Choose another photo'
  document.querySelector('input[name=who][value=one]').checked = true
  brain.postMessage({ type: 'photo', photo: p }, [p.data.buffer])
  make(1.2)
  if (matchMedia('(max-width: 720px)').matches) $('screen').scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' })
}
$('photo').onchange = (e) => { pick(e.target.files[0]); e.target.value = '' }
for (const t of ['dragover', 'dragleave', 'drop']) addEventListener(t, (e) => {
  e.preventDefault()
  $('drop').classList.toggle('over', t === 'dragover')
  if (t === 'drop') pick(e.dataTransfer.files[0])
})
$('options').onsubmit = (e) => e.preventDefault()
$('options').onchange = (e) => e.target.type === 'radio' && make()
let wait
$('name').oninput = () => {
  show('wordsBox', !!$('name').value.trim())
  clearTimeout(wait)
  wait = setTimeout(make, 600)
}

// ---------------------------------------------------------------- saving

const file = (blob, end) => new File([blob], `love-portrait${name ? '-' + name.replace(/[^\p{L}\p{M}\p{N}]+/gu, ' ').trim().replace(/ /g, '-') : ''}.${end}`, { type: blob.type })
function hand(f) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(f); a.download = f.name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 60000)
}

$('make').onclick = async () => {
  const mine = ++stop, gone = () => stop !== mine
  fail()
  pause()
  $('make').disabled = $('picture').disabled = true
  for (const id of ['ready', 'tip']) show(id, false)
  busy(0, 'Getting ready')
  let lock
  try { lock = await navigator.wakeLock?.request('screen') } catch {}
  const began = performance.now()
  try {
    const blob = await save(film, (p) => gone() || busy(p * 100, `Making the video: ${Math.floor(p * 100)}%`), gone)
    if (gone()) return
    made = file(blob, blob.type.includes('webm') ? 'webm' : 'mp4')
    console.info(`Video made in ${((performance.now() - began) / 1000).toFixed(1)} s`)
    URL.revokeObjectURL($('download').href)
    $('download').href = URL.createObjectURL(made)
    $('download').download = made.name
    show('share', matchMedia('(pointer: coarse)').matches && !!navigator.canShare?.({ files: [made] }))
    for (const id of ['ready', 'tip']) show(id, true)
    $('ready').scrollIntoView({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' })
  } catch (e) {
    console.warn(e)
    if (!gone()) fail(TROUBLE[e.message] ?? 'The video could not be made on this device. Please close other apps and try again.')
  } finally {
    lock?.release().catch(() => {})
    $('make').disabled = $('picture').disabled = false
    if (!gone()) { busy(); play(0) }
  }
}
$('share').onclick = async () => {
  try { await navigator.share({ files: [made] }) } catch (e) { if (e.name !== 'AbortError') hand(made) }
}
$('picture').onclick = async () => {
  const was = playing
  pause()
  try { hand(file(await film.still(), 'jpg')) } catch (e) { console.warn(e); fail('The picture could not be saved on this device.') }
  was ? play() : film.frame(at * FPS)
}

start().catch((e) => { console.warn(e); fail(TROUBLE[e.message] ?? TROUBLE.nogl) })
