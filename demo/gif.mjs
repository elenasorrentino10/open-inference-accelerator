// Records the frames of the README GIF from demo/diagram.html, plus the still diagram in both themes.
// Adapted from a Chrome DevTools Protocol recorder written for another project: headless Chrome,
// a throw-away profile, no extra npm packages (Node 22+ has fetch and WebSocket built in).
//
// Usage: node demo/gif.mjs build/frames      then: python demo/gif.py build/frames docs/img/demo.gif
// Set CHROME if Chrome is not in the usual place.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const out = process.argv[2];
if (!out) throw new Error('Give the folder for the frames.');
mkdirSync(out, { recursive: true });
const W = 1200, H = 675;
const candidates = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean);
const chromePath = candidates.find(p => existsSync(p));
if (!chromePath) throw new Error('Chrome not found: set CHROME.');

const profile = mkdtempSync(join(tmpdir(), 'oia-gif-'));
const chrome = spawn(chromePath, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  `--window-size=${W},${H}`, '--hide-scrollbars', '--no-first-run', '--allow-file-access-from-files', 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe'] });
const port = await new Promise((ok, no) => {
  let t = ''; chrome.stderr.on('data', d => { const m = (t += d).match(/ws:\/\/[^:]+:(\d+)/); if (m) ok(m[1]); });
  setTimeout(() => no(new Error('Chrome did not start')), 15_000);
});
const tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === 'page');
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => { ws.onopen = r; });
let n = 0; const waiting = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m); };
const cdp = (method, params = {}) => new Promise((ok, no) => {
  const id = ++n; waiting.set(id, m => m.error ? no(new Error(m.error.message)) : ok(m.result)); ws.send(JSON.stringify({ id, method, params }));
});
const js = async expr => {
  const r = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? 'page error');
  return r.result.value;
};
const pause = ms => new Promise(r => setTimeout(r, ms));
await cdp('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });

// Numbers shown in the last caption come from the simulator's own results.
const res = JSON.parse(readFileSync(join(root, 'docs', 'results.json'), 'utf8'));
const pct = x => `${(100 * x).toFixed(1)}%`;
const results = { sqnr: `${res.logit_sqnr_db_per_channel.toFixed(0)} dB`, agree: pct(res.top1_agreement_int8_vs_float32),
  util: `${Math.round(100 * res.utilization)}%`, acc: pct(res.accuracy_int8_per_channel) };

async function open(theme) {
  await cdp('Page.navigate', { url: `${pathToFileURL(join(root, 'demo', 'diagram.html')).href}?theme=${theme}&step=-1` });
  await pause(600);
  await js(`setResults(${JSON.stringify(results)})`);
}
const shot = async () => Buffer.from((await cdp('Page.captureScreenshot', { format: 'png' })).data, 'base64');

// 1. still diagram, light and dark
for (const theme of ['light', 'dark']) {
  await open(theme);
  await js('show(8)'); await pause(350);
  writeFileSync(join(root, 'docs', 'img', `pipeline-${theme}.png`), await shot());
}

// 2. GIF frames (light theme), each with its duration in ms
await open('light');
const frames = []; let k = 0;
async function frame(ms) { const name = `${String(k++).padStart(3, '0')}.png`; writeFileSync(join(out, name), await shot()); frames.push([name, ms]); }
await frame(1200);
for (let s = 0; s < 8; s++) {
  await js(`show(${s})`); await pause(320);
  if (s === 4) { for (let t = 0; t <= 14; t++) { await js(`wave(${t})`); await pause(40); await frame(t === 14 ? 900 : 130); } }
  else await frame(s === 7 ? 2600 : 1700);
}
await js('show(8)'); await pause(320); await frame(3000);
writeFileSync(join(out, 'durations.json'), JSON.stringify(frames));
ws.close(); chrome.kill();
await pause(300);
try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may still hold the profile on Windows */ }
console.log(`${frames.length} frames, ${frames.reduce((a, f) => a + f[1], 0) / 1000} s`);
