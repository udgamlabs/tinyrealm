// TinyRealm-45M web player: four worlds, one live at a time, on your own GPU through WebGPU (ONNX Runtime Web).
// The model and the world files come from Hugging Face (udgamlabs/TinyRealm-45M) and are kept in the browser's
// Cache Storage, so they download once. To use your own copy, open the page with ?base=<folder URL>/.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.webgpu.min.mjs'
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/'
ort.env.logLevel = 'error' // hide graph-optimiser notes about float16 nodes

const HF = 'https://huggingface.co/udgamlabs/TinyRealm-45M/resolve/main/'
const BASE = new URLSearchParams(location.search).get('base') || HF
const MODEL_FILE = 'pocketworld_s1_4worlds_256_fp16.onnx'
const KV_SHAPE = [12, 1, 8, 1040, 64]
const RES = 256
const Z_CH = 32
const CACHE = 'tinyrealm-45m-v1'
const WORLDS = [
  { name: 'Red-Rock Canyon', seed: 'seed_s1_b0_kv.f16' },
  { name: 'Neon Skyway', seed: 'seed_s1_b1_kv.f16' },
  { name: 'Aurora Fjord', seed: 'seed_s1_b2_kv.f16' },
  { name: 'Volcanic Trench', seed: 'seed_s1_b3_kv.f16' },
]

// ---- Anonymous counts (model, action, ok or error; never keys, ids or cookies), only on the hosted Space ----
const COUNT_URL = 'https://mcp.udgamlabs.com/count'
const COUNTING = location.hostname.endsWith('.hf.space')
function count(action, ok, from) {
  if (!COUNTING) return
  try {
    const body = { model: 'tinyrealm', lang: 'en', action, outcome: ok ? 'ok' : 'error', channel: 'space-web' }
    if (from) body.from = from
    if (location.search.includes('count=test')) body.test = true
    fetch(COUNT_URL, { method: 'POST', headers: { 'content-type': 'text/plain' }, body: JSON.stringify(body), keepalive: true, credentials: 'omit' }).catch(() => {})
  } catch { /* counting never breaks the player */ }
}

// ---- float16 helpers (raw Uint16 bits, so this works in browsers without Float16Array) ----
const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer)
function toF16(x) {
  _f[0] = x
  const b = _u[0], sign = (b >> 16) & 0x8000, exp = ((b >> 23) & 0xff) - 112, man = (b >> 13) & 0x3ff
  if (exp <= 0) return sign
  if (exp >= 31) return sign | 0x7c00
  return sign | (exp << 10) | man
}
const F16 = new Float32Array(65536)
for (let h = 0; h < 65536; h++) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff
  F16[h] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024)
}
let rng = 1337
function rand() {
  rng = (rng + 0x6d2b79f5) | 0
  let t = Math.imul(rng ^ (rng >>> 15), 1 | rng)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
function fillNoise(u16) {
  for (let i = 0; i < u16.length; i += 2) {
    const r = Math.sqrt(-2 * Math.log(Math.max(1e-7, 1 - rand()))), a = 2 * Math.PI * rand()
    u16[i] = toF16(r * Math.cos(a))
    u16[i + 1] = toF16(r * Math.sin(a))
  }
}

// ---- Files: from Cache Storage when present, else download with progress ----
async function getFile(name, onBytes) {
  const url = BASE + name
  let cache = null
  try {
    cache = await caches.open(CACHE)
    const hit = await cache.match(url)
    if (hit) { const buf = await hit.arrayBuffer(); onBytes(buf.byteLength); return { buf, cached: true } }
  } catch { cache = null }
  const r = await fetch(url, { credentials: 'omit' })
  if (!r.ok || !r.body) throw new Error(`could not download ${name} (${r.status})`)
  const reader = r.body.getReader(), parts = []
  let n = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value); n += value.byteLength; onBytes(n)
  }
  const out = new Uint8Array(n)
  let o = 0
  for (const p of parts) { out.set(p, o); o += p.byteLength }
  try { await cache?.put(url, new Response(out.slice().buffer)) } catch { /* a full cache only means downloading again */ }
  return { buf: out.buffer, cached: false }
}

// ---- Page ----
const $ = (id) => document.getElementById(id)
const status = (html) => { $('status').innerHTML = html }
const progress = (frac) => {
  $('progress').style.display = frac == null ? 'none' : 'block'
  $('progress').firstElementChild.style.width = `${Math.round((frac || 0) * 100)}%`
}
const tiles = WORLDS.map((w, i) => {
  const b = document.createElement('button')
  b.className = 'world'
  b.setAttribute('aria-label', `Fly ${w.name} live`)
  b.innerHTML = `<div class="screen">
      <video src="rec/rec_w${i}.mp4" poster="worlds/start_w${i}.png" autoplay muted loop playsinline></video>
      <canvas width="${RES}" height="${RES}"></canvas>
      <span class="tag">Recording</span>
    </div>
    <div class="cap"><span class="name">${w.name}</span><span class="key">${i + 1}</span></div>`
  b.onclick = () => fly(i)
  $('worlds').appendChild(b)
  return { el: b, canvas: b.querySelector('canvas'), video: b.querySelector('video'), tag: b.querySelector('.tag') }
})

let can = null // null until checked, then true or a reason string
async function check() {
  if (can !== null) return can
  const coarse = matchMedia('(pointer: coarse)').matches && !matchMedia('(pointer: fine)').matches
  if (coarse) can = 'Playing live needs a desktop browser with WebGPU (Chrome or Edge). On this device you can watch the recordings; open this page on a laptop to fly.'
  else if (!navigator.gpu) can = 'This browser has no WebGPU, so it can only show the recordings. Open this page in Chrome or Edge on a desktop to fly.'
  else {
    try { can = (await navigator.gpu.requestAdapter()) ? true : 'WebGPU is switched off or has no graphics adapter here, so only the recordings play. Try Chrome or Edge.' }
    catch { can = 'WebGPU could not start here, so only the recordings play. Try Chrome or Edge.' }
  }
  if (can !== true) {
    $('note').textContent = can
    $('note').style.display = 'block'
    $('controls').style.display = 'none'
    status('Recordings of the model, captured live in Chrome.')
  }
  return can
}

// ---- Model state ----
let sess = null, loading = null, current = -1, k = null, v = null
let playing = false, busy = false, epoch = 0, frame = 0, msAvg = 0, counted = false
const seeds = new Map()
const keys = new Set()
const noise = new Uint16Array(Z_CH * 16 * 16), act = new Uint16Array(5)

async function loadModel() {
  if (sess) return
  if (!loading) loading = (async () => {
    const t0 = performance.now()
    let cfgOk = true
    try { await fetch(BASE + 'config.json', { credentials: 'omit' }) } catch { cfgOk = false }
    progress(0)
    const { buf, cached } = await getFile(MODEL_FILE, (n) => {
      progress(n / 92.4e6)
      status(`Downloading the model: <b>${Math.round(n / 1e6)} of 92 MB</b> (once; kept in your browser)`)
    })
    status('Starting the model on your graphics chip...')
    sess = await ort.InferenceSession.create(new Uint8Array(buf), {
      executionProviders: ['webgpu'],
      graphOptimizationLevel: 'all',
      preferredOutputLocation: { next_k: 'gpu-buffer', next_v: 'gpu-buffer' },
    })
    count('load', cfgOk, cached ? 'cache' : 'download')
    console.info(`[TinyRealm] model ready in ${((performance.now() - t0) / 1000).toFixed(1)} s (${cached ? 'cache' : 'download'})`)
  })()
  try { await loading } catch (e) { loading = null; count('load', false); throw e }
}

async function loadSeed(i) {
  if (seeds.has(i)) return seeds.get(i)
  progress(0)
  const { buf } = await getFile(WORLDS[i].seed, (n) => {
    progress(n / 25.56e6)
    status(`Downloading ${WORLDS[i].name}: <b>${Math.round(n / 1e6)} of 26 MB</b>`)
  })
  const half = buf.byteLength / 2
  const pair = { k: new Uint16Array(buf, 0, half / 2), v: new Uint16Array(buf, half, half / 2) }
  seeds.set(i, pair)
  return pair
}

function drop(t) { if (t && t.location === 'gpu-buffer') t.dispose() }

async function fly(i) {
  if ((await check()) !== true) return
  const my = ++epoch
  playing = false
  tiles.forEach((t, j) => {
    const on = j === i
    t.el.classList.toggle('live', on)
    t.tag.textContent = on ? 'Loading' : 'Recording'
    if (!on && t.video.paused) t.video.play().catch(() => {})
  })
  try {
    await loadModel()
    const pair = await loadSeed(i)
    if (my !== epoch) return
    progress(null)
    if (!busy) { drop(k); drop(v) }
    k = new ort.Tensor('float16', pair.k.slice(), KV_SHAPE)
    v = new ort.Tensor('float16', pair.v.slice(), KV_SHAPE)
    current = i; frame = 0; msAvg = 0; counted = false; rng = 1337 + i * 97
    const t = tiles[i]
    t.video.pause()
    const img = new Image()
    img.onload = () => { if (my === epoch) t.canvas.getContext('2d').drawImage(img, 0, 0, RES, RES) }
    img.src = `worlds/start_w${i}.png`
    t.tag.textContent = 'Live'
    status(`<b>${WORLDS[i].name}</b>, live. Hold <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> or the arrows to steer, <kbd>Space</kbd> to boost.`)
    playing = true
    loop(my)
  } catch (e) {
    progress(null)
    tiles[i].tag.textContent = 'Recording'
    tiles[i].el.classList.remove('live')
    status(`Could not start: ${e.message}`)
    console.error(e)
  }
}

function action() {
  const steer = (keys.has('d') ? 0.9 : 0) - (keys.has('a') ? 0.9 : 0)
  const pitch = (keys.has('w') ? 0.8 : 0) - (keys.has('s') ? 0.8 : 0)
  const strafe = (keys.has('e') ? 0.8 : 0) - (keys.has('q') ? 0.8 : 0)
  return [steer, pitch, 0.85, keys.has('space') ? 1 : 0, strafe]
}

async function step(my) {
  if (!sess || !k || busy) return
  busy = true
  const inK = k, inV = v
  try {
    action().forEach((x, j) => { act[j] = toF16(x) })
    fillNoise(noise)
    const t0 = performance.now()
    const out = await sess.run({
      noise: new ort.Tensor('float16', noise, [1, Z_CH, 16, 16]),
      action: new ort.Tensor('float16', act, [1, 5]),
      k_cache: inK,
      v_cache: inV,
    })
    const rgb = await out.rgb.getData()
    const dt = performance.now() - t0
    drop(inK); drop(inV)
    if (my !== epoch) { drop(out.next_k); drop(out.next_v); return } // the world changed while this frame ran
    k = out.next_k; v = out.next_v
    draw(tiles[current].canvas, rgb)
    frame++
    msAvg = msAvg ? msAvg * 0.85 + dt * 0.15 : dt
    $('meter').textContent = `${(1000 / msAvg).toFixed(1)} fps · frame ${frame}`
    if (!counted) { counted = true; count('run', true) }
  } catch (e) {
    playing = false
    status(`Stopped: ${e.message}`)
    count('run', false)
    console.error(e)
  } finally {
    busy = false
  }
}

const imgData = new ImageData(RES, RES)
function draw(canvas, buf) {
  const px = RES * RES, d = imgData.data, raw = buf instanceof Uint16Array
  for (let i = 0; i < px; i++) {
    for (let c = 0; c < 3; c++) {
      const x = raw ? F16[buf[c * px + i]] : buf[c * px + i]
      d[4 * i + c] = x < 0 ? 0 : x > 255 ? 255 : x | 0
    }
    d[4 * i + 3] = 255
  }
  canvas.getContext('2d').putImageData(imgData, 0, 0)
}

async function loop(my) {
  while (playing && my === epoch) {
    await step(my)
    await new Promise((r) => requestAnimationFrame(r))
  }
}

// ---- Keys and hold buttons ----
const MAP = { arrowleft: 'a', arrowright: 'd', arrowup: 'w', arrowdown: 's', ' ': 'space', shift: 'space' }
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return
  const key = e.key.toLowerCase()
  if (['1', '2', '3', '4'].includes(key)) { fly(+key - 1); return }
  if (key === 'r') { if (current >= 0) fly(current); return }
  const m = MAP[key] || key
  if (['w', 'a', 's', 'd', 'q', 'e', 'space'].includes(m)) { e.preventDefault(); keys.add(m) }
})
addEventListener('keyup', (e) => {
  const m = MAP[e.key.toLowerCase()] || e.key.toLowerCase()
  if (m === 'space') e.preventDefault() // stop Space from also clicking a focused world tile
  keys.delete(m)
})
addEventListener('blur', () => keys.clear())
document.querySelectorAll('[data-hold]').forEach((b) => {
  const key = b.dataset.hold
  const down = (e) => { e.preventDefault(); keys.add(key); b.classList.add('on') }
  const up = () => { keys.delete(key); b.classList.remove('on') }
  b.addEventListener('pointerdown', down)
  ;['pointerup', 'pointerleave', 'pointercancel'].forEach((ev) => b.addEventListener(ev, up))
})
$('restart').onclick = () => { if (current >= 0) fly(current) }

check()
