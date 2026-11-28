// Rasterize the logo SVG (and variants) with headless Chrome: transparent PNGs at 6x.
import { spawn } from 'node:child_process'
import fs from 'node:fs'
const svg = fs.readFileSync('assets/Amazon_logo.svg', 'utf8')
const SCALE = 6, W = 603 * SCALE, H = 182 * SCALE
// Official reversed colourway for dark backgrounds: white wordmark, orange smile.
const reversed = svg.replace('style="fill:#221f1f"', 'style="fill:#ffffff"')
const variants = {
  logo_reversed: reversed,
  wordmark_white: reversed.replace(/style="fill:#ff9900"/g, 'style="fill:none"'),
  smile_orange: reversed.replace('style="fill:#ffffff"', 'style="fill:none"'),
}
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--remote-debugging-port=9338', '--user-data-dir=/tmp/raster-prof', '--hide-scrollbars', 'about:blank'], { stdio: 'ignore' })
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
let t; for (let i = 0; i < 40; i++) { try { t = await (await fetch('http://127.0.0.1:9338/json')).json(); if (t.length) break } catch {} await sleep(250) }
const ws = new WebSocket(t.find((x) => x.type === 'page').webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r))
let id = 0; const w = {}; ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && w[d.id]) { w[d.id](d.result); delete w[d.id] } }
const send = (method, params = {}) => new Promise((r) => { const i = ++id; w[i] = r; ws.send(JSON.stringify({ id: i, method, params })) })
await send('Page.enable')
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false })
await send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } })
for (const [name, src] of Object.entries(variants)) {
  const sized = src.replace('width="603"', `width="${W}"`).replace('height="182"', `height="${H}" viewBox="0 0 603 182"`)
  const html = `<html><body style="margin:0;background:transparent">${sized}</body></html>`
  await send('Page.navigate', { url: 'data:text/html;base64,' + Buffer.from(html).toString('base64') }); await sleep(800)
  const { data } = await send('Page.captureScreenshot', { format: 'png', clip: { x: 0, y: 0, width: W, height: H, scale: 1 } })
  fs.writeFileSync(`assets/${name}.png`, Buffer.from(data, 'base64')); console.log('saved', name)
}
ws.close(); chrome.kill()
