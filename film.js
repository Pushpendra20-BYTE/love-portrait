// Draws the reel: words on the graphics chip, code window and captions on top. One canvas, 1080 x 1920.
export const W = 1080, H = 1920, SH = 1380, FPS = 30, SECONDS = 20
const UNDER = 0.15        // how much of the photo glows between the words
const ATLAS = 4096
const CLOUD = [[255, 122, 162], [255, 160, 190], [255, 198, 214], [255, 226, 232], [255, 176, 150], [246, 140, 200], [255, 240, 240]]
const HOT = [[255, 70, 120], [255, 96, 70], [255, 150, 60], [255, 206, 90]]
const MONO = 'Consolas, ui-monospace, "SF Mono", Menlo, "Roboto Mono", "DejaVu Sans Mono", monospace'
const SANS = '"Segoe UI", system-ui, Roboto, "Noto Sans", sans-serif'

const clamp = (v, a, b) => Math.min(b, Math.max(a, v))
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * t * (t * (6 * t - 15) + 10) }

const CODE = (languages, words) => `import cv2, numpy as np
from words import LOVE        # ${languages}

photo  = cv2.imread("you.jpg")
face   = find_face(photo)
person = remove_background(photo)

light  = even_out(person)
flow   = edge_direction(light)

words = []
for x, y in empty_places(person):
    word  = choice(LOVE)
    angle = flow[y, x]        # follow the face
    size  = 6 if near(face, x, y) else 11
    if fits(word, x, y, size, angle):
        words.append((word, x, y, size, angle))

for word, x, y, size, angle in words:
    colour = photo[y, x]      # the photo's own light
    write(word, x, y, size, angle, colour)

print(len(words), "words")    # ${words}
print("I love you")`.split('\n')
const KEY = new Set(['import', 'from', 'for', 'in', 'if', 'else', 'as', 'print'])
const colours = (line) => [...line.matchAll(/#.*|"[^"]*"|\w+|\s+|./g)].map((m) => {
  const s = m[0]
  return [s, s[0] === '#' ? '#807688' : s[0] === '"' ? '#a6e28c' : KEY.has(s) ? '#ff6ea0' : /\d/.test(s[0]) ? '#ffbe6e' : line[m.index + s.length] === '(' ? '#82c8ff' : '#ece6f0', m.index]
})

const VIEW = `uniform vec2 origin; uniform vec2 size; uniform float zoom;`
const WORD_V = `#version 300 es
precision highp float;
layout(location=0) in vec2 corner; layout(location=1) in vec4 where; layout(location=2) in vec2 body; layout(location=3) in vec4 cell; layout(location=4) in vec3 tint;
${VIEW} uniform float unit; uniform float atlas;
out vec2 uv; out vec2 world; out vec3 own;
void main() {
  vec2 p = corner * (body * 0.5 + 0.09);
  float c = cos(where.w), s = sin(where.w);
  world = where.xy + mat2(c, s, -s, c) * p * where.z;
  uv = (cell.xy + cell.zw * 0.5 + p * unit) / atlas;
  own = tint;
  vec2 v = (world - origin) * zoom / size * 2.0 - 1.0;
  gl_Position = vec4(v.x, -v.y, 0, 1);
}`
const WORD_F = `#version 300 es
precision highp float;
in vec2 uv; in vec2 world; in vec3 own; uniform sampler2D words, ink; uniform float gain, mixed, lit; out vec4 o;
void main() {
  float a = texture(words, uv, -0.6).r;
  vec3 photo = texture(ink, world / vec2(${W}.0, ${SH}.0)).rgb * ${1 - UNDER} * gain * mixed;
  o = vec4(lit > 0.0 ? own * a * lit : (photo + own * (1.0 - mixed)) * a, 1);
}`
const FULL_V = `#version 300 es
precision highp float;
layout(location=0) in vec2 corner; out vec2 at;
void main() { at = corner * 0.5 + 0.5; gl_Position = vec4(corner, 0, 1); }`
const UNDER_F = `#version 300 es
precision highp float;
in vec2 at; ${VIEW} uniform sampler2D ink; uniform float gain, mixed; out vec4 o;
void main() { vec2 w = origin + vec2(at.x, 1.0 - at.y) * size / zoom; o = vec4(texture(ink, w / vec2(${W}.0, ${SH}.0)).rgb * ${UNDER} * gain * mixed, 1); }`
const SHADE_F = `#version 300 es
precision highp float;
in vec2 at; uniform vec2 size, centre, box; uniform float turn, power; out vec4 o;
void main() {
  vec2 p = vec2(at.x, 1.0 - at.y) * size - centre;
  float c = cos(turn), s = sin(turn);
  p = abs(vec2(p.x * c + p.y * s, p.y * c - p.x * s)) - box;
  float d = length(max(p, 0.0)) + min(max(p.x, p.y), 0.0);
  o = vec4(0, 0, 0, 0.93 * power * (1.0 - smoothstep(-12.0, 26.0, d)));
}`
const BLUR_F = `#version 300 es
precision highp float;
in vec2 at; uniform sampler2D pic; uniform vec2 way; uniform float level; out vec4 o;
void main() { vec3 s = vec3(0); float n = 0.0; for (int i = -9; i <= 9; i++) { float k = exp(-float(i * i) / 40.5); s += textureLod(pic, at + way * float(i), level).rgb * k; n += k; } o = vec4(s / n, 1); }`
const LAST_F = `#version 300 es
precision highp float;
in vec2 at; uniform sampler2D pic, glow; uniform float strength; out vec4 o;
void main() {
  vec2 q = at * 2.0 - 1.0;
  vec3 c = (texture(pic, at).rgb + texture(glow, at).rgb * strength) * min(1.0, 1.12 - 0.34 * dot(q, q));
  o = vec4(c + vec3(10, 6, 12) / 255.0, 1);
}`

export class Film {
  constructor(screen, atlas, sheet) {
    this.screen = screen
    screen.width = W; screen.height = H
    this.ctx = screen.getContext('2d', { alpha: false })
    this.canvas = document.createElement('canvas')
    this.canvas.width = W; this.canvas.height = SH
    const gl = (this.gl = this.canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, powerPreference: 'high-performance' }))
    if (!gl) throw new Error('nogl')
    this.sheet = sheet
    this.phrases = sheet.words.map(([language, w, h, x, y, cw, ch, ink]) => ({ language, w, h, cell: [x, y, cw, ch], ink }))
    const program = (v, f) => {
      const p = gl.createProgram()
      for (const [type, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
        const s = gl.createShader(type)
        gl.shaderSource(s, text); gl.compileShader(s)
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s))
        gl.attachShader(p, s)
      }
      gl.linkProgram(p)
      const at = {}
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const u = gl.getActiveUniform(p, i); at[u.name] = [gl.getUniformLocation(p, u.name), u.type] }
      return (values) => {
        gl.useProgram(p)
        for (const [k, v] of Object.entries(values)) {
          if (!at[k]) continue
          const [where, type] = at[k]
          if (type === gl.SAMPLER_2D) gl.uniform1i(where, v)
          else if (type === gl.FLOAT_VEC2) gl.uniform2f(where, v[0], v[1])
          else gl.uniform1f(where, v)
        }
      }
    }
    this.use = { word: program(WORD_V, WORD_F), under: program(FULL_V, UNDER_F), shade: program(FULL_V, SHADE_F), blur: program(FULL_V, BLUR_F), last: program(FULL_V, LAST_F) }
    // Texture places: 0 words, 1 photo colours, 2 scene, 3 and 4 glow
    this.texture = (unit, min) => {
      const t = gl.createTexture()
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, min); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      return t
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
    this.texture(0, gl.LINEAR_MIPMAP_LINEAR)
    gl.texStorage2D(gl.TEXTURE_2D, 8, gl.R8, ATLAS, ATLAS)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ATLAS, ATLAS, gl.RED, gl.UNSIGNED_BYTE, atlas)
    gl.generateMipmap(gl.TEXTURE_2D)
    this.texture(1, gl.LINEAR)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, W, SH)
    const target = (unit, w, h, min, levels) => {
      const t = this.texture(unit, min), f = gl.createFramebuffer()
      gl.texStorage2D(gl.TEXTURE_2D, levels, gl.RGBA8, w, h)
      gl.bindFramebuffer(gl.FRAMEBUFFER, f)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0)
      return { f, w, h, t }
    }
    this.target = target
    this.scene = target(2, W, SH, gl.LINEAR_MIPMAP_LINEAR, 5)
    this.glow = [target(3, 135, 173, gl.LINEAR, 1), target(4, 135, 173, gl.LINEAR, 1)]
    const corners = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, corners)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW)
    const list = () => {
      const vao = gl.createVertexArray(), buffer = gl.createBuffer()
      gl.bindVertexArray(vao)
      gl.bindBuffer(gl.ARRAY_BUFFER, corners); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
      for (const [i, n, o] of [[1, 4, 0], [2, 2, 4], [3, 4, 6], [4, 3, 10]]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 52, o * 4); gl.vertexAttribDivisor(i, 1) }
      return { vao, fill: (data) => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW) } }
    }
    this.all = list(); this.one = list()
    gl.disable(gl.DEPTH_TEST)
  }

  /** Draws a name beside the ready-made phrases and returns its size for the layout */
  writeName(name) {
    const u = this.sheet.unit, top = Math.max(...this.sheet.words.map((w) => w[4] + w[6])) + 8, room = ATLAS - top
    const c = document.createElement('canvas'), x = c.getContext('2d', { willReadFrequently: true })
    let px = u * 1.28               // the same size the phrases were drawn at
    const font = () => { x.font = `700 ${px}px ${SANS}` }
    font()
    let m = x.measureText(name)
    const wide = m.actualBoundingBoxLeft + m.actualBoundingBoxRight
    if (wide > ATLAS - 60) { px *= (ATLAS - 60) / wide; font(); m = x.measureText(name) }
    const w = m.actualBoundingBoxLeft + m.actualBoundingBoxRight, h = m.actualBoundingBoxAscent + m.actualBoundingBoxDescent
    if (!(w > 1 && h > 1)) return false
    c.width = Math.ceil(w) + 40; c.height = Math.min(room, Math.ceil(h) + 40)
    font()
    x.fillStyle = '#000'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#fff'
    x.fillText(name, c.width / 2 - w / 2 + m.actualBoundingBoxLeft, c.height / 2 - h / 2 + m.actualBoundingBoxAscent)
    const px4 = x.getImageData(0, 0, c.width, c.height).data, one = new Uint8Array(ATLAS * room)
    let sum = 0
    for (let j = 0; j < c.height; j++) for (let i = 0; i < c.width; i++) sum += one[j * ATLAS + i] = px4[(j * c.width + i) * 4]
    const gl = this.gl
    gl.activeTexture(gl.TEXTURE0)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, top, ATLAS, room, gl.RED, gl.UNSIGNED_BYTE, one)
    gl.generateMipmap(gl.TEXTURE_2D)
    this.phrases.length = this.sheet.words.length
    this.phrases.push({ language: 'Your name', w: w / u, h: h / u, cell: [0, top, c.width, c.height], ink: sum / 255 / u / u })
    return true
  }

  show({ rows, ink, cover, stops }, name, mode) {
    const gl = this.gl, n = rows.length / 5, data = new Float32Array(n * 13)
    let seed = 3
    const random = (k) => ((seed = (Math.imul(seed, 48271) >>> 0) % 2147483647) % k)
    this.words = []
    for (let i = 0; i < n; i++) {
      const [k, x, y, h, a] = rows.subarray(i * 5, i * 5 + 5), p = this.phrases[k]
      const tint = i ? CLOUD[random(CLOUD.length)] : CLOUD[0]
      const row = [x, y, h, a, p.w, p.h, ...p.cell, ...tint.map((v) => v / 255)]
      data.set(row, i * 13)
      this.words.push({ x, y, h, a, half: (p.w * h) / 2, c: Math.cos(a), s: Math.sin(a), p, hot: HOT[random(HOT.length)].map((v) => v / 255), row })
    }
    this.all.fill(data)
    gl.activeTexture(gl.TEXTURE1)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, SH, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(ink.buffer))
    this.cover = UNDER + (1 - UNDER) * cover
    this.stops = stops
    this.hero = [rows[1], rows[2]]
    this.heroZoom = (W * 0.8) / (this.words[0].half * 2)
    this.name = name
    const count = new Set(this.words.map((w) => w.p.language)).size, many = mode !== 'name'
    this.below = many ? `written in ${this.sheet.words.length} languages` : `${n.toLocaleString('en')} words`
    this.code = CODE(many ? `${this.sheet.words.length} languages` : 'one name', n)
    this.tokens = this.code.map(colours)
    this.length = this.code.reduce((s, l) => s + l.length + 1, 0)
    this.count = count
  }

  draw(size, ox, oy, zoom, gain, mixed, lens, strength, out, scene = this.scene) {
    const gl = this.gl, view = { origin: [ox, oy], size, zoom, gain, mixed, unit: this.sheet.unit, atlas: ATLAS, words: 0, ink: 1, lit: 0 }
    const quad = () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene.f)
    gl.viewport(0, 0, ...size)
    gl.disable(gl.BLEND)
    gl.bindVertexArray(this.all.vao)
    this.use.under(view); quad()
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE)
    this.use.word(view)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.words.length)
    if (lens) {
      const { word: w, power } = lens, tall = Math.min(w.h * zoom * (1 + 1.3 * power), Math.max(w.h * zoom, (W * 0.72) / w.p.w)), turn = w.a * (1 - 0.6 * power)
      gl.blendFunc(gl.ZERO, gl.ONE_MINUS_SRC_ALPHA)
      this.use.shade({ size, centre: [(w.x - ox) * zoom, (w.y - oy) * zoom], box: [(w.p.w / 2 + 0.2) * tall, (w.p.h / 2 + 0.05) * tall], turn, power }); quad()
      gl.blendFunc(gl.ONE, gl.ONE)
      this.one.fill(new Float32Array([w.x, w.y, tall / zoom, turn, ...w.row.slice(4, 10), ...w.hot]))
      gl.bindVertexArray(this.one.vao)
      this.use.word({ ...view, lit: power })
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, 1)
    }
    gl.disable(gl.BLEND)
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, scene.t); gl.generateMipmap(gl.TEXTURE_2D)
    gl.viewport(0, 0, 135, 173)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.glow[0].f)
    this.use.blur({ pic: 2, way: [1 / 135, 0], level: Math.log2(size[0] / 135) }); quad()
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.glow[1].f)
    this.use.blur({ pic: 3, way: [0, 1 / 173], level: 0 }); quad()
    gl.bindFramebuffer(gl.FRAMEBUFFER, out)
    gl.viewport(0, 0, ...size)
    this.use.last({ pic: 2, glow: 4, strength }); quad()
  }

  // The camera's path: time, place, zoom
  camera(t) {
    const z0 = this.heroZoom, [eye, lips, last] = this.stops, mid = [W / 2, SH / 2]
    const keys = [[0, this.hero, z0], [0.7, this.hero, z0 * 0.93], [5, mid, 1], [6.6, mid, 1.03], [8.4, eye, 4.4], [9.9, eye, 4.7], [11.2, lips, 4.4], [12.4, lips, 4.7], [13.6, last, 4.2], [14.6, last, 4.4], [16.6, mid, 1], [18.2, mid, 1.02], [20, this.hero, z0]]
    for (let i = 1; i < keys.length; i++) if (t <= keys[i][0]) {
      const [ta, a, za] = keys[i - 1], [tb, b, zb] = keys[i], u = smooth((t - ta) / (tb - ta)), z = za * (zb / za) ** u
      // Move in step with the zoom, so the target grows from its own place instead of sweeping past
      const v = Math.abs(1 / zb - 1 / za) > 1e-3 ? (1 / z - 1 / za) / (1 / zb - 1 / za) : u
      return [a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v, z]
    }
    return [...this.hero, z0]
  }

  frame(n) {
    const t = (n / FPS) % SECONDS, x = this.ctx
    let [cx, cy, zoom] = this.camera(t)
    if (zoom < 8) { cx = clamp(cx, W / 2 / zoom, W - W / 2 / zoom); cy = clamp(cy, SH / 2 / zoom, SH - SH / 2 / zoom) }
    const mixed = smooth((t - 1.9) / 2.6) * (1 - smooth((t - 18.5) / 1.1)), stay = clamp(Math.min((t - 7.8) / 0.7, (14.9 - t) / 0.5), 0, 1)
    let lens, at, over
    if (stay > 0) {
      const s = this.stops, aims = [[8.2, s[0]], [10, s[0]], [11.1, s[1]], [12.5, s[1]], [13.5, s[2]], [15, s[2]]]
      let p = s[0]
      for (let i = 1; i < aims.length; i++) if (t >= aims[i - 1][0]) { const [ta, a] = aims[i - 1], [tb, b] = aims[i], u = smooth((t - ta) / (tb - ta)); p = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u] }
      at = [p[0] + Math.sin(t * 2.1) * 9, p[1] + Math.sin(t * 1.55 + 1) * 6]
      // The word under the pointer, and how clearly it is the nearest
      let first = 1e9, second = 1e9
      for (const w of this.words) {
        const dx = at[0] - w.x, dy = at[1] - w.y
        if (Math.abs(dx) > w.half + 40 || Math.abs(dy) > w.half + 40) continue
        const d = Math.hypot(Math.max(Math.abs(dx * w.c + dy * w.s) - w.half, 0), dy * w.c - dx * w.s)
        if (d < first) { second = first; first = d; over = w } else if (d < second) second = d
      }
      // Between two words the first sinks back before the next one rises, so they never cover each other
      const power = clamp((second - first) / 1.2, 0, 1) ** 0.6 * smooth(stay)
      if (over && power > 0.03) lens = { word: over, power }
    }
    const gain = 1.12 + (Math.min(2.1, 0.86 / this.cover) - 1.12) * smooth((3.6 - zoom) / 2.4)
    this.draw([W, SH], cx - W / 2 / zoom, cy - SH / 2 / zoom, zoom, gain, mixed, lens, zoom > 3 ? 0.3 : 0.16, null)
    x.globalAlpha = 1
    x.drawImage(this.canvas, 0, 0)
    if (over) this.pointer((at[0] - cx) * zoom + W / 2, (at[1] - cy) * zoom + SH / 2, over.p.language, stay)
    const shown = smooth((t - 16.2) / 0.7) * (1 - smooth((t - 18.4) / 0.5))
    if (shown > 0) this.caption(shown)
    this.window(t)
  }

  pointer(px, py, language, strength) {
    const x = this.ctx
    x.globalAlpha = strength
    x.beginPath()
    for (const [a, b] of [[0, 0], [0, 22], [5.2, 17.2], [8.8, 25.2], [12.4, 23.6], [8.9, 15.8], [15.6, 15.6]]) x.lineTo(px + a * 1.9, py + b * 1.9)
    x.closePath()
    x.fillStyle = '#fff'; x.strokeStyle = '#140810'; x.lineWidth = 3; x.fill(); x.stroke()
    x.font = `600 30px ${SANS}`
    const w = x.measureText(language).width + 36, left = px + 60 + w < W - 20 ? px + 44 : px - w - 20
    x.fillStyle = '#ff3c6e'
    x.beginPath(); x.roundRect(left, py + 58, w, 50, 25); x.fill()
    x.fillStyle = '#fff'; x.textBaseline = 'middle'
    x.fillText(language, left + 18, py + 84)
    x.textBaseline = 'alphabetic'; x.globalAlpha = 1
  }

  caption(shown) {
    const x = this.ctx
    x.globalAlpha = shown; x.textAlign = 'center'; x.lineJoin = 'round'; x.strokeStyle = 'rgba(10,4,10,.85)'; x.lineWidth = 14; x.fillStyle = '#fff'
    for (let [text, size, y] of [[this.name || 'I love you', 74, SH - 117], [this.below, 34, SH - 50]]) {
      const font = () => { x.font = `${size > 50 ? 700 : 600} ${size}px ${SANS}` }
      font()
      const w = x.measureText(text).width
      if (w > W - 120) { size *= (W - 120) / w; font() }
      x.strokeText(text, W / 2, y); x.fillText(text, W / 2, y)
    }
    x.globalAlpha = 1; x.textAlign = 'left'
  }

  /** The program typing itself */
  window(t) {
    const x = this.ctx, left = 40, top = SH + 24
    x.fillStyle = '#0a060c'; x.fillRect(0, SH, W, H - SH)
    x.beginPath(); x.roundRect(left, top, W - 80, 396, 24)
    x.fillStyle = '#16111b'; x.fill(); x.strokeStyle = 'rgba(255,255,255,.13)'; x.lineWidth = 2; x.stroke()
    ;['#ff5f57', '#febc2e', '#28c840'].forEach((c, i) => { x.fillStyle = c; x.beginPath(); x.arc(left + 34 + i * 30, top + 31, 9, 0, 7); x.fill() })
    x.font = `27px ${MONO}`
    const cw = x.measureText('0').width
    x.fillStyle = '#aaa0b2'; x.textAlign = 'center'; x.fillText('love_portrait.py', W / 2, top + 40); x.textAlign = 'left'
    const typed = Math.floor(this.length * clamp((t - 0.4) / 16.2, 0, 1))
    let line = 0, rest = typed
    while (line < this.code.length - 1 && rest > this.code[line].length) rest -= this.code[line++].length + 1
    const first = Math.max(0, line - 8)
    for (let r = first; r <= line; r++) {
      const y = top + 86 + (r - first) * 35.5, upto = r === line ? rest : 1e9
      x.fillStyle = '#685e70'; x.fillText(String(r + 1).padStart(2), left + 24, y)
      for (const [s, c, at] of this.tokens[r]) if (at < upto && s.trim()) { x.fillStyle = c; x.fillText(s.slice(0, upto - at), left + 84 + at * cw, y) }
      if (r === line && (typed < this.length || Math.floor(t * 2) % 2 === 0)) { x.fillStyle = '#ff5a8c'; x.fillRect(left + 86 + Math.min(rest, this.code[r].length) * cw, y - 23, 13, 29) }
    }
  }

  /** The whole portrait as one large picture */
  async still() {
    const gl = this.gl, k = Math.min(2, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) / SH), size = [W * k, SH * k]
    const scene = this.target(2, ...size, gl.LINEAR_MIPMAP_LINEAR, 6)
    this.canvas.width = size[0]; this.canvas.height = size[1]
    this.draw(size, 0, 0, k, Math.min(1.9, 0.82 / this.cover), 1, null, 0.1, null, scene)
    const out = document.createElement('canvas')
    out.width = size[0]; out.height = size[1]
    out.getContext('2d', { alpha: false }).drawImage(this.canvas, 0, 0)
    this.canvas.width = W; this.canvas.height = SH
    gl.deleteFramebuffer(scene.f); gl.deleteTexture(scene.t)
    return new Promise((ok, no) => out.toBlob((b) => (b ? ok(b) : no(new Error('picture'))), 'image/jpeg', 0.94))
  }
}
