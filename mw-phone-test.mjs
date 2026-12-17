// Harness for the phone-access QR/URL auto-poll fix: extracts the REAL
// renderPhone/syncPhone/pollPhone/renderQr code from the desktop frontend
// and drives it with scripted engine_info responses.
import fs from 'fs';
const desk = fs.readFileSync('C:/AI-MODEL-STORAGE/AI Workspaces/Model Workshop/Model Workshop - Tauri/frontend/index.html', 'utf8');
function slice(src, a, b){ const i = src.indexOf(a); const j = src.indexOf(b, i + 1); if (i < 0 || j < 0) throw new Error('anchor missing: ' + a); return src.slice(i, j); }
const block = slice(desk, 'let phonePolling = false;', '(function initPhone');
new Function(block);
console.log('1) extracted block parses OK (' + block.length + ' chars)');

let pass = 0, fail = 0;
function eq(name, got, want){ if (got === want){ pass++; console.log('  OK  ' + name); } else { fail++; console.log('  FAIL ' + name + '\n       got:  ' + JSON.stringify(got) + '\n       want: ' + JSON.stringify(want)); } }

function makeEnv(queue, fallback, stats){
  const els = {};
  function $(id){ if (!els[id]) els[id] = { id, hidden: true, value: '', textContent: '', src: '' }; return els[id]; }
  const togState = {};
  const setTog = (id, v) => { togState[id] = v; };
  const t = (k) => k;
  const location = { hostname: 'tauri.localhost' };
  const qrcode = function(){ return { addData(){}, make(){}, createDataURL(){ return 'data:image/png;base64,TESTQR'; } }; };
  const phoneInvoke = () => () => { if (stats) stats.inv++; const r = queue.length ? queue.shift() : fallback; return Promise.resolve(r === undefined ? null : r); };
  const fastTimeout = (fn) => { setTimeout(fn, 0); };
  const fn = new Function('$','setTog','t','location','qrcode','phoneInvoke','setTimeout',
    block + '\nreturn { renderPhone, syncPhone, pollPhone, isPolling: () => phonePolling };');
  const api = fn($, setTog, t, location, qrcode, phoneInvoke, fastTimeout);
  return Object.assign({ els, $, togState }, api);
}
const wait = (ms) => new Promise(r => setTimeout(r, ms));
const URL1 = 'http://10.0.0.210:57981/?t=50_mRmhEQSHnZ92-ZaKQYg';

console.log('2) renderPhone states:');
{
  // T1: ready + lan_url -> box + QR visible, no polling
  const e = makeEnv([], { status: 'ready', lan_enabled: true, lan_url: URL1 });
  e.renderPhone({ status: 'ready', lan_enabled: true, lan_url: URL1 });
  eq('T1 url box visible', e.$('#phoneUrlBox').hidden, false);
  eq('T1 url value set', e.$('#phoneUrl').value, URL1);
  eq('T1 QR box visible', e.$('#phoneQrBox').hidden, false);
  eq('T1 QR image rendered', e.$('#phoneQr').src, 'data:image/png;base64,TESTQR');
  eq('T1 status hidden', e.$('#phoneStatus').hidden, true);
  eq('T1 toggle ON', e.togState['phoneSw'], true);
  eq('T1 no polling', e.isPolling(), false);
}
{
  // T2: starting + lan on, link later -> hint visible + auto-poll picks it up
  const starting = { status: 'starting', lan_enabled: true, lan_url: null };
  const e = makeEnv([starting], { status: 'ready', lan_enabled: true, lan_url: URL1 });
  e.renderPhone(starting);
  eq('T2 hint visible while waiting', e.$('#phoneStatus').hidden, false);
  eq('T2 hint text', e.$('#phoneStatus').textContent, 'phone_restarting');
  eq('T2 url box hidden while waiting', e.$('#phoneUrlBox').hidden, true);
  eq('T2 auto-poll started', e.isPolling(), true);
  await wait(80);
  eq('T2 link appeared via auto-poll', e.$('#phoneUrl').value, URL1);
  eq('T2 QR appeared via auto-poll', e.$('#phoneQrBox').hidden, false);
  eq('T2 status cleared', e.$('#phoneStatus').hidden, true);
  eq('T2 polling stopped', e.isPolling(), false);
}
{
  // T3: ready + lan on but link NEVER arrives -> polling must terminate (90-try cap), no infinite re-trigger
  const stuck = { status: 'ready', lan_enabled: true, lan_url: null };
  const stats = { inv: 0 };
  const e = makeEnv([], stuck, stats);
  e.renderPhone(stuck);
  eq('T3 polling started', e.isPolling(), true);
  let waited = 0;
  while (e.isPolling() && waited < 6000){ await wait(50); waited += 50; }
  eq('T3 polling terminated (bounded cap, no infinite loop)', e.isPolling(), false);
  eq('T3 ran the full 90-try cap', stats.inv, 90);
  const atEnd = stats.inv;
  await wait(300);
  eq('T3 no re-trigger after end', stats.inv, atEnd);
  eq('T3 url box still hidden', e.$('#phoneUrlBox').hidden, true);
}
{
  // T4: lan off -> nothing polls, status hidden
  const e = makeEnv([], { status: 'ready', lan_enabled: false, lan_url: null });
  e.renderPhone({ status: 'ready', lan_enabled: false, lan_url: null });
  eq('T4 no polling when lan off', e.isPolling(), false);
  eq('T4 status hidden', e.$('#phoneStatus').hidden, true);
  eq('T4 url box hidden', e.$('#phoneUrlBox').hidden, true);
}
{
  // T5: failed + lan on -> status hidden, no polling (don't nag about a dead engine)
  const e = makeEnv([], { status: 'failed', lan_enabled: true, lan_url: null });
  e.renderPhone({ status: 'failed', lan_enabled: true, lan_url: null });
  eq('T5 failed: no polling', e.isPolling(), false);
  eq('T5 failed: status hidden', e.$('#phoneStatus').hidden, true);
}
{
  // T6: null info -> everything hidden, toggle off
  const e = makeEnv([], null);
  e.renderPhone(null);
  eq('T6 toggle off', e.togState['phoneSw'], false);
  eq('T6 boxes hidden', e.$('#phoneUrlBox').hidden && e.$('#phoneQrBox').hidden && e.$('#phoneStatus').hidden, true);
  eq('T6 no polling', e.isPolling(), false);
}
console.log('\nRESULT: ' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);