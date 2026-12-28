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
// Every world rests on a still frame until someone presses Play; nothing moves before that. Once one world flies, the
// others stay still (dimmed) with "Fly this world". Phones and browsers without WebGPU can't fly it, so each still
// offers "Watch it fly", which plays a real recording of the model in that world.
const $ = (id) => document.getElementById(id)
const MB_START = 92.4 + 25.6, MB_SEED = 25.6
const st = {
  can: 'unknown', // 'yes' | 'phone' | 'nogpu'
  phase: 'rec',   // 'rec' (stills) | 'loading' | 'live' | 'error'
  world: 0, watching: -1, fetching: -1, loaded: false, mb: 0, need: MB_START, fps: 0, err: '',
}
const tiles = WORLDS.map((w, i) => {
  const el = document.createElement('div')
  el.className = 'world'
  el.innerHTML = `<img src="worlds/poster_w${i}.jpg" alt="A frame of ${w.name}, made by TinyRealm" />
    <canvas width="${RES}" height="${RES}" hidden></canvas>
    <div class="chip"><span></span></div>
    <div class="overlay" data-go><button class="go" type="button"></button><span class="sub" hidden>About ${Math.round(MB_START)} MB to start · runs on your own GPU</span></div>
    <div class="overlay" data-msg hidden><div class="box" role="status"><span></span><div class="bar"><div></div></div></div></div>
    <div class="holds" hidden>
      <button class="hold" type="button" tabindex="-1" data-hold="a">◀ A</button>
      <button class="hold" type="button" tabindex="-1" data-hold="w">▲ W</button>
      <button class="hold" type="button" tabindex="-1" data-hold="s">▼ S</button>
      <button class="hold" type="button" tabindex="-1" data-hold="d">D ▶</button>
      <button class="hold" type="button" tabindex="-1" data-hold="space">Boost</button>
      <button class="hold" type="button" tabindex="-1" data-again>R · again</button>
    </div>`
  $('worlds').appendChild(el)
  const t = {
    el, img: el.querySelector('img'), canvas: el.querySelector('canvas'), chip: el.querySelector('.chip span'),
    go: el.querySelector('[data-go]'), goBtn: el.querySelector('.go'), sub: el.querySelector('.sub'),
    msg: el.querySelector('[data-msg]'), msgText: el.querySelector('[data-msg] span'), msgBar: el.querySelector('.bar'),
    msgFill: el.querySelector('.bar > div'), holds: el.querySelector('.holds'), video: null,
  }
  t.goBtn.onclick = () => (st.can === 'yes' ? fly(i) : watch(i))
  return t
})

function render() {
  const live = st.phase === 'live'
  tiles.forEach((t, i) => {
    const active = i === st.world && st.phase !== 'rec'
    const isLive = live && i === st.world
    const watching = st.watching === i
    t.el.classList.toggle('live', isLive)
    t.canvas.hidden = !isLive
    t.img.hidden = isLive || watching
    t.img.classList.toggle('dim', live && !isLive)
    if (watching && !t.video) {
      t.video = document.createElement('video')
      Object.assign(t.video, { src: `rec/rec_w${i}.mp4`, poster: `worlds/poster_w${i}.jpg`, autoplay: true, muted: true, loop: true, playsInline: true })
      t.video.setAttribute('aria-label', `A recording of TinyRealm flying through ${WORLDS[i].name}`)
      t.el.insertBefore(t.video, t.canvas)
    }
    if (!watching && t.video) { t.video.remove(); t.video = null }
    t.chip.textContent = isLive
      ? `Live on your GPU · ${WORLDS[i].name} · ${st.fetching === i || !st.fps ? '…' : `${st.fps.toFixed(0)} fps`}`
      : watching ? `${WORLDS[i].name} · recording` : st.can === 'yes' ? `${WORLDS[i].name} · key ${i + 1}` : WORLDS[i].name
    // The big button on each still
    const fallback = st.can === 'phone' || st.can === 'nogpu'
    const showGo = fallback ? !watching : st.can === 'yes' && !active && (st.phase === 'rec' || live || st.phase === 'error')
    t.go.hidden = !showGo
    t.goBtn.textContent = fallback ? '▶ Watch it fly' : live ? '▶ Fly this world' : '▶ Play it live'
    t.sub.hidden = fallback || st.loaded
    // Loading, world download and error messages
    let msg = ''
    if (active && st.phase === 'loading') msg = st.mb < st.need - 0.5 ? `Downloading the model… ${Math.min(st.mb, st.need).toFixed(0)} of ${st.need.toFixed(0)} MB` : 'Starting it on your GPU…'
    else if (isLive && st.fetching === i) msg = `Loading this world… about ${Math.round(MB_SEED)} MB`
    else if (active && st.phase === 'error') msg = `It couldn’t run here (${st.err}). It needs Chrome or Edge with WebGPU on a laptop or desktop.`
    t.msg.hidden = !msg
    t.msgText.textContent = msg
    t.msgBar.hidden = !(active && st.phase === 'loading')
    t.msgFill.style.width = `${Math.min(100, (st.mb / st.need) * 100).toFixed(1)}%`
    t.holds.hidden = !isLive
    t.el.tabIndex = isLive ? 0 : -1
    t.el.setAttribute('aria-label', isLive ? `TinyRealm, live in ${WORLDS[i].name}. W A S D or arrows to steer, Space to boost, R to start again, 1 to 4 to change world.` : WORLDS[i].name)
  })
  $('keys').hidden = st.can === 'phone'
}

function watch(i) {
  st.watching = i
  render()
}

async function check() {
  const fine = matchMedia('(any-pointer: fine)').matches // a mouse or trackpad; phones and tablets have none
  let gpu = false
  if (fine && navigator.gpu) { try { gpu = !!(await navigator.gpu.requestAdapter()) } catch { gpu = false } }
  st.can = !fine ? 'phone' : gpu ? 'yes' : 'nogpu'
  if (st.can !== 'yes') {
    $('note').hidden = false
    $('note').textContent = st.can === 'phone'
      ? 'On a phone you can watch a recording of each world. To fly one yourself, open this page in Chrome or Edge on a laptop or desktop.'
      : 'Here you can watch a recording of each world. Flying one needs WebGPU: open this page in Chrome or Edge on a laptop or desktop.'
  }
  render()
}

// ---- Model state ----
let sess = null, loading = null, k = null, v = null
let busy = false, epoch = 0, frame = 0, msAvg = 0, counted = false
const seeds = new Map()
const keys = new Set()
const noise = new Uint16Array(Z_CH * 16 * 16), act = new Uint16Array(5)

async function loadSeed(i, onBytes) {
  if (seeds.has(i)) return seeds.get(i)
  const { buf } = await getFile(WORLDS[i].seed, onBytes)
  const half = buf.byteLength / 2
  const pair = { k: new Uint16Array(buf, 0, half / 2), v: new Uint16Array(buf, half, half / 2) }
  seeds.set(i, pair)
  return pair
}

function drop(t) { if (t && t.location === 'gpu-buffer') t.dispose() }

// First press: download and start the model, then fly. Later presses (or 1–4, R): switch world or start again.
async function fly(i) {
  if (st.can !== 'yes') return
  const my = ++epoch
  const first = !sess
  st.world = i
  if (first) { st.phase = 'loading'; st.mb = 0; st.need = MB_START } else st.fetching = seeds.has(i) ? -1 : i
  render()
  try {
    if (first) {
      // The model and the first world download together, so the bar counts both.
      let mbModel = 0, mbSeed = 0
      const seedP = loadSeed(i, (n) => { mbSeed = n / 1e6; st.mb = mbModel + mbSeed; render() })
      const modelP = (async () => {
        if (!loading) loading = (async () => {
          let cfgOk = true
          try { await fetch(BASE + 'config.json', { credentials: 'omit' }) } catch { cfgOk = false }
          const { buf, cached } = await getFile(MODEL_FILE, (n) => { mbModel = n / 1e6; st.mb = mbModel + mbSeed; render() })
          st.mb = st.need; render()
          sess = await ort.InferenceSession.create(new Uint8Array(buf), {
            executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 3,
            preferredOutputLocation: { next_k: 'gpu-buffer', next_v: 'gpu-buffer' },
          })
          count('load', cfgOk, cached ? 'cache' : 'download')
        })()
        try { await loading } catch (e) { loading = null; count('load', false); throw e }
      })()
      await Promise.all([seedP, modelP])
    }
    const pair = await loadSeed(i, () => {})
    if (my !== epoch) return
    if (!busy) { drop(k); drop(v) }
    k = new ort.Tensor('float16', pair.k.slice(), KV_SHAPE)
    v = new ort.Tensor('float16', pair.v.slice(), KV_SHAPE)
    frame = 0; msAvg = 0; counted = false; rng = 1337 + i * 97
    st.phase = 'live'; st.fetching = -1; st.loaded = true; st.fps = 0
    render()
    const t = tiles[i]
    t.canvas.getContext('2d').drawImage(t.img, 0, 0, RES, RES) // the still frame until the first new frame arrives
    t.el.focus({ preventScroll: true })
    loop(my)
  } catch (e) {
    if (my !== epoch) return
    st.phase = 'error'; st.err = e.message; st.fetching = -1
    render()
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
  let out, freed = false
  try {
    action().forEach((x, j) => { act[j] = toF16(x) })
    fillNoise(noise)
    const t0 = performance.now()
    out = await sess.run({
      noise: new ort.Tensor('float16', noise, [1, Z_CH, 16, 16]),
      action: new ort.Tensor('float16', act, [1, 5]),
      k_cache: inK,
      v_cache: inV,
    })
    const rgb = await out.rgb.getData()
    const dt = performance.now() - t0
    drop(inK); drop(inV); freed = true
    if (my !== epoch) { drop(out.next_k); drop(out.next_v); return } // the world changed while this frame ran
    k = out.next_k; v = out.next_v
    draw(tiles[st.world].canvas, rgb)
    frame++
    msAvg = msAvg ? msAvg * 0.85 + dt * 0.15 : dt
    if (frame % 10 === 0) { st.fps = 1000 / msAvg; render() }
    window.__TR_LIVE = { world: WORLDS[st.world].name, frame, fps: +(1000 / msAvg).toFixed(1) }
    if (!counted) { counted = true; count('run', true) }
  } catch (e) {
    // inK/inV are GPU-buffer tensors from the previous frame; out.next_k/out.next_v are newly
    // allocated ones. Neither gets freed by the success path when we land here, so free them
    // once (guarded by `freed`, set right after the success-path dispose) and clear k/v so a
    // later retry through fly() doesn't dispose them a second time.
    if (!freed) {
      drop(inK); drop(inV)
      if (out) { drop(out.next_k); drop(out.next_v) }
      k = null; v = null
    }
    st.phase = 'error'; st.err = e.message
    render()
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
  while (st.phase === 'live' && my === epoch) {
    await step(my)
    await new Promise((r) => requestAnimationFrame(r))
  }
}

// ---- Keys (only while a world is flying) and the hold buttons on the live picture ----
const MAP = { arrowleft: 'a', arrowright: 'd', arrowup: 'w', arrowdown: 's', ' ': 'space', shift: 'space' }
addEventListener('keydown', (e) => {
  if (st.phase !== 'live' || e.metaKey || e.ctrlKey || e.altKey) return
  const key = e.key.toLowerCase()
  if (['1', '2', '3', '4'].includes(key)) { fly(+key - 1); return }
  if (key === 'r') { fly(st.world); return }
  const m = MAP[key] || key
  if (['w', 'a', 's', 'd', 'q', 'e', 'space'].includes(m)) { e.preventDefault(); keys.add(m); syncHolds() }
})
addEventListener('keyup', (e) => {
  const m = MAP[e.key.toLowerCase()] || e.key.toLowerCase()
  if (m === 'space' && st.phase === 'live') e.preventDefault() // stop Space from also pressing a focused button
  keys.delete(m); syncHolds()
})
addEventListener('blur', () => { keys.clear(); syncHolds() })
function syncHolds() {
  document.querySelectorAll('[data-hold]').forEach((b) => b.classList.toggle('on', keys.has(b.dataset.hold)))
}
document.querySelectorAll('[data-hold]').forEach((b) => {
  const key = b.dataset.hold
  b.addEventListener('pointerdown', (e) => { e.preventDefault(); keys.add(key); syncHolds() })
  ;['pointerup', 'pointerleave', 'pointercancel'].forEach((ev) => b.addEventListener(ev, () => { keys.delete(key); syncHolds() }))
})
document.querySelectorAll('[data-again]').forEach((b) => { b.onclick = () => fly(st.world) })

render()
check()
