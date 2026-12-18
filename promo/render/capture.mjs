#!/usr/bin/env node
/*
 * Render promo/scene.html to PNG frames over the Chrome DevTools Protocol.
 * No npm dependencies: uses Node's global fetch/WebSocket and the Playwright-cached
 * chrome-headless-shell binary already on this machine.
 *
 *   node promo/render/capture.mjs <outDir> --times 1.5,3,5.5
 *   node promo/render/capture.mjs <outDir> --all [--fps 30]
 *
 * Frames are written as frame-0000.png … (4-digit index, the name gate 3 reads),
 * plus a receipt.json with the times, the browser binary and the wall time.
 */
import { spawn } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const CHROME = '/Users/javitxy/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell'
const ROOT = resolve(import.meta.dirname, '..', '..')
const SCENE = 'file://' + join(ROOT, 'promo', 'scene.html')
const W = 1920, H = 1080
const PORT = 9333

const argv = process.argv.slice(2)
const outDir = resolve(argv[0] || join(ROOT, 'promo', 'frames'))
mkdirSync(outDir, { recursive: true })

let times = []
let fps = 30
let prefix = 'frame-'
for (let i = 1; i < argv.length; i++) {
  if (argv[i] === '--times') times = argv[++i].split(',').map(Number)
  else if (argv[i] === '--all') { const dur = 30; for (let f = 0; f < dur * fps; f++) times.push(f / fps) }
  else if (argv[i] === '--fps') fps = Number(argv[++i])
  else if (argv[i] === '--prefix') prefix = argv[++i]
}
if (!times.length) { console.error('need --times or --all'); process.exit(1) }

const startedAt = new Date().toISOString()
const chrome = spawn(CHROME, [
  `--remote-debugging-port=${PORT}`,
  '--headless', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
  '--force-device-scale-factor=1', '--force-color-profile=srgb',
  '--font-render-hinting=none', `--window-size=${W},${H}`,
  'about:blank'
], { stdio: ['ignore', 'ignore', 'pipe'] })
let chromeErr = ''
chrome.stderr.on('data', d => { chromeErr += d })
process.on('exit', () => { try { chrome.kill('SIGKILL') } catch {} })

async function waitForDevtools() {
  for (let i = 0; i < 120; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/version`)
      if (r.ok) return await r.json()
    } catch {}
    await new Promise(r => setTimeout(r, 150))
  }
  throw new Error('devtools did not start: ' + chromeErr.slice(0, 400))
}

const ver = await waitForDevtools()
const ws = new WebSocket(ver.webSocketDebuggerUrl)
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = e => rej(new Error('ws error')) })

let nextId = 0
const pending = new Map()
const events = []
ws.onmessage = ev => {
  const m = JSON.parse(ev.data)
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id); pending.delete(m.id)
    m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result)
  } else if (m.method) events.push(m)
}
function send(method, params = {}, sessionId) {
  const id = ++nextId
  return new Promise((res, rej) => {
    pending.set(id, { res, rej })
    ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }))
  })
}
const sleep = ms => new Promise(r => setTimeout(r, ms))

const { targetId } = await send('Target.createTarget', { url: 'about:blank' })
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true })
const S = sessionId

await send('Page.enable', {}, S)
await send('Runtime.enable', {}, S)
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false }, S)
await send('Page.navigate', { url: `${SCENE}?capture=0` }, S)

for (let i = 0; i < 200; i++) {
  if (events.some(e => e.method === 'Page.loadEventFired')) break
  await sleep(50)
}
await send('Runtime.evaluate', { expression: 'document.fonts.ready', awaitPromise: true }, S)

let written = 0
for (let i = 0; i < times.length; i++) {
  const t = times[i]
  const expr = `window.__renderAt && window.__renderAt(${t}); new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(1))))`
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }, S)
  if (r.exceptionDetails) { console.error('render error at t=' + t, JSON.stringify(r.exceptionDetails).slice(0, 300)); process.exit(1) }
  const shot = await send('Page.captureScreenshot', {
    format: 'png', captureBeyondViewport: false,
    clip: { x: 0, y: 0, width: W, height: H, scale: 1 }
  }, S)
  const name = `${prefix}${String(i).padStart(4, '0')}.png`
  writeFileSync(join(outDir, name), Buffer.from(shot.data, 'base64'))
  written++
  if (i % 100 === 0 || i === times.length - 1) process.stdout.write(`\r${i + 1}/${times.length} t=${t.toFixed(2)}s`)
}
console.log(`\ncaptured ${written} frames -> ${outDir}`)
const receipt = {
  engine: 'canvas-svg (promo/scene.html) via chrome-headless-shell CDP',
  browser: CHROME,
  browserVersion: ver.Browser,
  scene: 'promo/scene.html',
  width: W, height: H, fps, frames: written,
  prefix, firstTime: times[0], lastTime: times[times.length - 1],
  startedAt, finishedAt: new Date().toISOString(),
  ok: true,
}
writeFileSync(join(outDir, '..', 'capture-receipt.json'), JSON.stringify(receipt, null, 2) + '\n')
try { ws.close() } catch {}
chrome.kill('SIGKILL')
process.exit(0)
