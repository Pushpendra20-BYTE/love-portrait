// Brings a file, also over a shaky mobile connection: a download that stands still is started again, and finished ones are kept on the device.
const STORE = 'love-portrait-1'        // change the number when a file in models/ or lib/ changes
const STILL = 5000, TRIES = 6

async function once(url, heard) {
  const stop = new AbortController()
  let timer
  const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), STILL) }
  alive()
  try {
    const r = await fetch(url, { signal: stop.signal })
    if (!r.ok) throw new Error(String(r.status))
    const parts = [], reader = r.body.getReader()
    let size = 0
    for (;;) {
      alive()
      const { done, value } = await reader.read()
      if (done) break
      parts.push(value)
      heard((size += value.length))
    }
    return new Blob(parts)
  } finally { clearTimeout(timer) }
}

export async function get(path, heard = () => {}) {
  const url = new URL(path, import.meta.url).href
  let store
  try {
    for (const old of await caches.keys()) if (old.startsWith('love-portrait-') && old !== STORE) await caches.delete(old)
    store = await caches.open(STORE)
    const kept = await store.match(url)
    if (kept) return await kept.blob()
  } catch {}                            // private windows may not allow keeping files
  for (let i = 0; i < TRIES; i++) {
    try {
      const file = await once(url, heard)
      store?.put(url, new Response(file)).catch(() => {})
      return file
    } catch (e) {
      console.warn(`${path}: ${e.name} ${e.message}, trying again`)
      await new Promise((ok) => setTimeout(ok, 300 * (i + 1)))
    }
  }
  throw new Error('offline')
}
