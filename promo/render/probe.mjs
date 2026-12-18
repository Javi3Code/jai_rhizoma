#!/usr/bin/env node
/*
 * Measure the rendered DOM of promo/scene.html at fixed times over CDP and print one
 * JSON object: element boxes per shot, safe-area violations, text overflows and
 * console/page errors. Read-only: writes nothing.
 *
 *   node promo/render/probe.mjs
 *
 * The element manifest below mirrors the shots of promo/storyboard.md and feeds the
 * `box` values of promo/run-<date>-<slug>/video-spec.json.
 */
import { spawn } from 'node:child_process'
import { resolve } from 'node:path'

const CHROME = '/Users/javitxy/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell'
const ROOT = resolve(import.meta.dirname, '..', '..')
const SCENE = 'file://' + resolve(ROOT, 'promo', 'scene.html')
const W = 1920, H = 1080
const PORT = 9334

// shot id, probe time (settled state), elements: [id, selector, px or null]
const SHOTS = [
  { id: 'A-gancho', t: 5.2, elements: [
    ['a-kicker', '#aKicker', 30], ['a-hero', '#aHero', 104], ['a-query', '#aQuery', 36],
    ['a-zero', '#zero', 78], ['a-zero-note', '#zeroNote', 32],
  ] },
  { id: 'B-semantica', t: 12.6, elements: [
    ['b-title', '#bTitle', 88], ['b-sub', '#bSub', 34],
    ['b-node-0', '.node[data-n="0"]', null], ['b-node-1', '.node[data-n="1"]', null],
    ['b-node-2', '.node[data-n="2"]', null], ['b-node-3', '.node[data-n="3"]', null],
    ['b-node-4', '.node[data-n="4"]', null],
    ['b-lbl-0', '.node[data-n="0"] .lbl', 32], ['b-lbl-1', '.node[data-n="1"] .lbl', 32],
    ['b-lbl-2', '.node[data-n="2"] .lbl', 32], ['b-lbl-3', '.node[data-n="3"] .lbl', 32],
    ['b-lbl-4', '.node[data-n="4"] .lbl', 32],
    ['b-tech-0', '.node[data-n="0"] .tech', 29], ['b-tech-1', '.node[data-n="1"] .tech', 29],
    ['b-tech-2', '.node[data-n="2"] .tech', 29], ['b-tech-3', '.node[data-n="3"] .tech', 29],
    ['b-tech-4', '.node[data-n="4"] .tech', 29],
    ['b-fallback', '#bFallback', 30], ['b-tail', '#bTail', 31],
    ['b-chips', '#bChips', 29],
  ] },
  { id: 'C-terminal', t: 21.4, elements: [
    ['c-term', '#term', null], ['c-term-title', '#termTitle', 29],
    ['c-line-1', '.tl:nth-of-type(1) .tx', 29], ['c-line-2', '.tl:nth-of-type(2) .tx', 29],
    ['c-line-3', '.tl:nth-of-type(3) .tx', 29], ['c-line-4', '.tl:nth-of-type(4) .tx', 29],
    ['c-line-5', '.tl:nth-of-type(5) .tx', 29], ['c-line-6', '.tl:nth-of-type(6) .tx', 29],
    ['c-line-9', '.tl:nth-of-type(9) .tx', 29],
    ['c-cursor', '#cursor', null],
  ] },
  { id: 'D-benchmark', t: 27.2, elements: [
    ['d-title', '#dTitle', 60], ['d-sub', '#dSub', 31],
    ['d-tile-0', '.tile[data-t="0"]', null], ['d-tile-1', '.tile[data-t="1"]', null],
    ['d-tile-2', '.tile[data-t="2"]', null], ['d-tile-3', '.tile[data-t="3"]', null],
    ['d-big-0', '.tile[data-t="0"] .big', 76], ['d-big-1', '.tile[data-t="1"] .big', 76],
    ['d-big-2', '.tile[data-t="2"] .big', 76], ['d-big-3', '.tile[data-t="3"] .big', 76],
    ['d-cap-0', '.tile[data-t="0"] .cap', 29], ['d-cap-1', '.tile[data-t="1"] .cap', 29],
    ['d-cap-2', '.tile[data-t="2"] .cap', 29], ['d-cap-3', '.tile[data-t="3"] .cap', 29],
    ['d-inst-0', '.inst[data-i="0"]', null], ['d-inst-1', '.inst[data-i="1"]', null],
    ['d-inst-2', '.inst[data-i="2"]', null], ['d-inst-3', '.inst[data-i="3"]', null],
    ['d-badges', '#badges', 29],
  ] },
  { id: 'E-cierre', t: 29.8, elements: [
    ['e-brand', '#eBrand', 128], ['e-pipe', '#ePipe', 34], ['e-tag', '#eTag', 44],
    ['e-tag2', '#eTag2', 32], ['e-tools', '#eTools', 29],
  ] },
]

const chrome = spawn(CHROME, [
  `--remote-debugging-port=${PORT}`, '--headless', '--disable-gpu', '--no-sandbox',
  '--hide-scrollbars', '--force-device-scale-factor=1', '--force-color-profile=srgb',
  '--font-render-hinting=none', `--window-size=${W},${H}`, 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] })
let chromeErr = ''
chrome.stderr.on('data', d => { chromeErr += d })
process.on('exit', () => { try { chrome.kill('SIGKILL') } catch {} })

async function waitForDevtools() {
  for (let i = 0; i < 120; i++) {
    try { const r = await fetch(`http://127.0.0.1:${PORT}/json/version`); if (r.ok) return await r.json() } catch {}
    await new Promise(r => setTimeout(r, 150))
  }
  throw new Error('devtools did not start: ' + chromeErr.slice(0, 400))
}
const ver = await waitForDevtools()
const ws = new WebSocket(ver.webSocketDebuggerUrl)
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error('ws error')) })
let nextId = 0
const pending = new Map()
const errors = []
ws.onmessage = ev => {
  const m = JSON.parse(ev.data)
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id); pending.delete(m.id)
    m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result)
  } else if (m.method === 'Runtime.exceptionThrown') {
    errors.push(m.params.exceptionDetails.text + ' ' + JSON.stringify(m.params.exceptionDetails.exception || {}).slice(0, 200))
  } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
    errors.push('console.error: ' + m.params.args.map(a => a.value).join(' ').slice(0, 200))
  }
}
function send(method, params = {}, sessionId) {
  const id = ++nextId
  return new Promise((res, rej) => { pending.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) })) })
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
  const r = await send('Runtime.evaluate', { expression: 'document.readyState', returnByValue: true }, S)
  if (r.result && r.result.value === 'complete') break
  await sleep(50)
}
await send('Runtime.evaluate', { expression: 'document.fonts.ready', awaitPromise: true }, S)

const out = { ok: true, errors: [], shots: [] }
const SAFE = 64
for (const shot of SHOTS) {
  await send('Runtime.evaluate', {
    expression: `window.__renderAt(${shot.t}); new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(1))))`,
    awaitPromise: true,
  }, S)
  const expr = `(() => {
    const spec = ${JSON.stringify(shot.elements)};
    const boxes = {}; const overflow = [];
    for (const [id, sel] of spec) {
      const el = document.querySelector(sel);
      if (!el) { boxes[id] = null; continue }
      const r = el.getBoundingClientRect();
      boxes[id] = { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) };
      if (el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1) {
        overflow.push({ id, scrollWidth: el.scrollWidth, clientWidth: el.clientWidth, scrollHeight: el.scrollHeight, clientHeight: el.clientHeight });
      }
    }
    // any visible .node .tech whose text paints past its box
    const clipped = [];
    document.querySelectorAll('.node .tech, .node .lbl, .tile .cap, .inst .cap, .badge, .chip, #eTools, #bTail').forEach(el => {
      const range = document.createRange(); range.selectNodeContents(el);
      const tr = range.getBoundingClientRect(), br = el.getBoundingClientRect();
      if (tr.width > br.width + 1) clipped.push({ text: el.textContent.trim().slice(0, 40), textW: Math.round(tr.width), boxW: Math.round(br.width) });
    });
    // chip/badge rows must stay inside the safe area
    const out = [];
    document.querySelectorAll('#bChips, #badges, #eTools, #eTag2, #dSub').forEach(el => {
      const r = el.getBoundingClientRect();
      out.push({ sel: el.id || el.className, x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) });
    });
    return JSON.stringify({ boxes, overflow, clipped, rows: out });
  })()`
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true }, S)
  if (r.exceptionDetails) { out.ok = false; errors.push('probe error ' + shot.id + ': ' + JSON.stringify(r.exceptionDetails).slice(0, 200)); continue }
  const data = JSON.parse(r.result.value)
  const violations = []
  for (const [id, box] of Object.entries(data.boxes)) {
    if (!box) { violations.push(`${id}: missing`); continue }
    if (box.x < SAFE || box.y < SAFE || box.x + box.w > W - SAFE || box.y + box.h > H - SAFE) {
      violations.push(`${id}: box ${JSON.stringify(box)} outside safe area ${SAFE}px`)
    }
  }
  out.shots.push({ id: shot.id, t: shot.t, boxes: data.boxes, overflow: data.overflow, clipped: data.clipped, rows: data.rows, safeAreaViolations: violations })
}
out.errors = errors
console.log(JSON.stringify(out, null, 2))
try { ws.close() } catch {}
chrome.kill('SIGKILL')
process.exit(out.errors.length ? 1 : 0)
