// Test harness: extracts the REAL new speak()/a11yDescribe code from both app files
// and exercises it against stubbed speech + DOM. Nothing here is app code rewritten.
import fs from 'fs';
const desk = fs.readFileSync('C:/AI-MODEL-STORAGE/AI Workspaces/Model Workshop/Model Workshop - Tauri/frontend/index.html', 'utf8');
const mob  = fs.readFileSync('C:/AI-MODEL-STORAGE/AI Workspaces/Model Workshop/ModelWorkshop/index.html', 'utf8');

function slice(src, a, b){ const i = src.indexOf(a); const j = src.indexOf(b, i + 1); if (i < 0 || j < 0) throw new Error('anchor missing: ' + a); return src.slice(i, j); }
let pass = 0, fail = 0;
function eq(name, got, want){ if (got === want){ pass++; console.log('  OK  ' + name); } else { fail++; console.log('  FAIL ' + name + '\n       got:  ' + JSON.stringify(got) + '\n       want: ' + JSON.stringify(want)); } }
function has(name, s, sub){ if (s && s.includes(sub)){ pass++; console.log('  OK  ' + name); } else { fail++; console.log('  FAIL ' + name + ' (missing "' + sub + '", got: ' + JSON.stringify(s) + ')'); } }

// ---- 1. extraction + syntax ----
const blocks = {
  deskSpeak: slice(desk, 'function voiceLangOf(v){', 'function ttsVoices'),
  mobSpeak:  slice(mob,  'function voiceLangOf(v){', 'function ttsVoices'),
  deskDesc:  slice(desk, 'function a11yDescribe(target){', "document.addEventListener('mouseover'"),
  mobDesc:   slice(mob,  'function a11yDescribe(target){', "document.addEventListener('mouseover'"),
};
for (const k of Object.keys(blocks)) { new Function(blocks[k]); }
console.log('1) all 4 blocks extracted + parse OK');

// ---- 2. speak() env factory ----
function speakEnv(blockSrc){
  const liveMsgs = [], queue = [];
  const LANG_TAG = {en:'en-US', es:'es-ES', fr:'fr-FR', de:'de-DE', pt:'pt-BR', it:'it-IT', uk:'uk-UA', ja:'ja-JP', ko:'ko-KR', zh:'zh-CN'};
  const TTS = { ok: true, voices: [] };
  const S = { lang: 'en', set: { a11y: { voice: '', rate: 100, vol: 100 } } };
  const setLive = (m) => liveMsgs.push(m);
  const window = { Intl: Intl };
  class U { constructor(t){ this.text = t; } }
  const speechSynthesis = { cancel(){}, speak(u){ queue.push(u); } };
  const fn = new Function('LANG_TAG','TTS','S','setLive','window','SpeechSynthesisUtterance','speechSynthesis',
    blockSrc + '\nreturn { speak, voiceNotice, pickVoice, voiceLangOf };');
  const api = fn(LANG_TAG, TTS, S, setLive, window, U, speechSynthesis);
  return Object.assign({ liveMsgs, queue, TTS, S }, api);
}
const V = {
  david:    { name: 'Microsoft David - English (United States)', lang: 'en-US', localService: true },
  onlineEn: { name: 'Microsoft Aria Online (Natural) - English (United States)', lang: 'en-US', localService: false },
  helena:   { name: 'Microsoft Helena - Spanish (Spain)', lang: 'es-ES', localService: true },
  xiaoxiao: { name: 'Microsoft Xiaoxiao Online (Natural) - Chinese (China)', lang: 'zh-CN', localService: false },
  yunxi:    { name: 'Microsoft Yunxi Online (Natural) - Chinese (China)', lang: 'zh-CN', localService: false },
};

console.log('2) speak() voice/language selection (desktop block):');
{
  const e = speakEnv(blocks.deskSpeak);
  e.TTS.voices = [V.david, V.onlineEn, V.xiaoxiao, V.yunxi];
  // A: app EN, no saved voice -> local David wins over online-en
  e.S.lang = 'en'; e.S.set.a11y.voice = '';
  e.speak('hello', false);
  let u = e.queue[e.queue.length - 1];
  eq('A voice=David (local pref over online)', u.voice && u.voice.name.includes('David'), true);
  eq('A lang=en-US', u.lang, 'en-US');
  // B: app ZH -> first exact zh voice (Xiaoxiao), lang zh-CN
  e.S.lang = 'zh';
  e.speak('你好', false);
  u = e.queue[e.queue.length - 1];
  eq('B voice=Xiaoxiao (zh match)', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('B lang=zh-CN', u.lang, 'zh-CN');
  eq('B no notice (voice exists)', e.liveMsgs.length, 0);
  // C: app ZH but saved voice = David (MISMATCH) -> David ignored, Xiaoxiao used  [THE KEY FIX]
  e.S.set.a11y.voice = V.david.name;
  e.speak('你好', false);
  u = e.queue[e.queue.length - 1];
  eq('C mismatched saved voice IGNORED -> Xiaoxiao', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('C lang=zh-CN (not en-US)', u.lang, 'zh-CN');
  // D: app ZH, saved voice = Yunxi (zh match) -> honored
  e.S.set.a11y.voice = V.yunxi.name;
  e.speak('你好', false);
  u = e.queue[e.queue.length - 1];
  eq('D matching saved voice HONORED (Yunxi)', u.voice && u.voice.name.includes('Yunxi'), true);
  // G: local preference order flipped
  const e2 = speakEnv(blocks.deskSpeak);
  e2.TTS.voices = [V.onlineEn, V.david];
  e2.speak('hi', false);
  u = e2.queue[e2.queue.length - 1];
  eq('G local David preferred even when online listed first', u.voice && u.voice.name.includes('David'), true);
  // E: app ZH, NO zh voices -> fallback + one-time notice (option a)
  const e3 = speakEnv(blocks.deskSpeak);
  e3.TTS.voices = [V.david];
  e3.S.lang = 'zh';
  e3.speak('你好', false);
  eq('E notice fired once', e3.liveMsgs.length, 1);
  has('E notice mentions Chinese', e3.liveMsgs[0], 'Chinese');
  eq('E notice utterance queued (en-US)', e3.queue[0].lang, 'en-US');
  u = e3.queue[e3.queue.length - 1];
  eq('E main text still spoken with fallback (David)', u.voice && u.voice.name.includes('David'), true);
  eq('E main lang = fallback voice lang (consistent)', u.lang, 'en-US');
  // H: notice once-only per language+mode
  e3.voiceNotice('zh-cn', false);
  e3.voiceNotice('zh-cn', false);
  eq('H repeat missing-notice suppressed', e3.liveMsgs.length, 1);
  e3.voiceNotice('zh-cn', true);
  eq('H failed-notice is separate (fires once)', e3.liveMsgs.length, 2);
  has('H failed msg text', e3.liveMsgs[1], 'could not produce speech');
  // F: onerror filtering
  const e4 = speakEnv(blocks.deskSpeak);
  e4.TTS.voices = [V.xiaoxiao];
  e4.S.lang = 'zh';
  e4.speak('你好', false);
  const u4 = e4.queue[e4.queue.length - 1];
  u4.onerror({ error: 'interrupted' });
  eq('F interrupted error -> NO notice', e4.liveMsgs.length, 0);
  u4.onerror({ error: 'canceled' });
  eq('F canceled error -> NO notice', e4.liveMsgs.length, 0);
  u4.onerror({ error: 'synthesis-failed' });
  eq('F synthesis-failed -> notice', e4.liveMsgs.length, 1);
  // mobile block parity (no volume line): zh mismatch case
  const m = speakEnv(blocks.mobSpeak);
  m.TTS.voices = [V.david, V.xiaoxiao, V.helena];
  m.S.lang = 'zh'; m.S.set.a11y.voice = V.david.name;
  m.speak('你好', false);
  u = m.queue[m.queue.length - 1];
  eq('M1 mobile: mismatched David ignored -> Xiaoxiao', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('M2 mobile: lang=zh-CN', u.lang, 'zh-CN');
  m.S.lang = 'es'; m.S.set.a11y.voice = '';
  m.speak('hola', false);
  u = m.queue[m.queue.length - 1];
  eq('M3 mobile: es -> Helena', u.voice && u.voice.name.includes('Helena'), true);
}

// ---- 3. a11yDescribe fake-DOM ----
console.log('3) a11yDescribe wording:');
function matchSel(n, s){
  if (s.charAt(0) === '.') return n._classes.indexOf(s.slice(1)) >= 0;
  if (s === '[data-tip]') return n.getAttribute('data-tip') !== null;
  if (s === '[role="tab"]') return n.getAttribute('role') === 'tab';
  if (s === '[role="img"]') return n.getAttribute('role') === 'img';
  if (s === 'a[href]') return n.tagName === 'A' && n.getAttribute('href') !== null;
  return n.tagName === s.toUpperCase();
}
function mkEl(tag, attrs, opts){
  opts = opts || {};
  const e = {
    tagName: tag.toUpperCase(), _a: attrs || {}, _classes: opts.classes || [],
    textContent: opts.text || '', parentElement: null,
    labels: opts.labels || null, options: opts.options || null,
    selectedIndex: opts.selectedIndex !== undefined ? opts.selectedIndex : -1,
    checked: !!opts.checked, id: opts.id || '', value: opts.value || '', type: opts.type || '',
    classList: { contains(c){ return e._classes.indexOf(c) >= 0; } },
    getAttribute(k){ return (k in e._a) ? e._a[k] : null; },
    querySelector(sel){ return opts.qbutton || null; },
  };
  e.closest = (sel) => { const sels = sel.split(',').map(x => x.trim()); let n = e; while (n){ if (sels.some(s => matchSel(n, s))) return n; n = n.parentElement; } return null; };
  return e;
}
function descEnv(blockSrc, dict){
  const map = { fxSparkL: { textContent: 'Emblem sparkles' }, fxSimpleL: { textContent: '简化模式' }, scaleLbl: { textContent: 'Text size' } };
  const document = { getElementById: (id) => map[id] || null };
  const t = (k) => (dict && dict[k] !== undefined ? dict[k] : k);
  const fn = new Function('document', 't', blockSrc + '\nreturn a11yDescribe;');
  return { api: fn(document, t), map };
}
const EN = { a_toggle: 'toggle', a_on: 'on', a_off: 'off', a_curval: 'Current value' };
const ZH = { a_toggle: '开关', a_on: '开启', a_off: '关闭', a_curval: '当前值' };
{
  const { api } = descEnv(blocks.deskDesc, EN);
  // toggle ON (target = row div -> hop to button)
  const row = mkEl('div', {}, { classes: ['tog'] });
  const btn = mkEl('button', { 'aria-pressed': 'true', 'aria-labelledby': 'fxSparkL', 'data-tip': 'Some tip' }, { qbutton: btn => btn });
  btn.parentElement = row; row._qbtn = btn;
  row.querySelector = () => btn;
  eq('toggle ON via row', api(row), 'Emblem sparkles. toggle on');
  eq('toggle ON via button', api(btn), 'Emblem sparkles. toggle on');
  // toggle OFF
  const btn2 = mkEl('button', { 'aria-pressed': 'false', 'aria-labelledby': 'fxSimpleL' }, {});
  btn2.parentElement = mkEl('div', {}, { classes: ['tog'] });
  eq('toggle OFF (zh label, en dict)', api(btn2), '简化模式. toggle off');
  // checkbox
  const cb = mkEl('input', { 'aria-labelledby': 'teLbl' }, { type: 'checkbox', checked: true });
  const { api: api2 } = descEnv(blocks.deskDesc, EN);
  eq('checkbox placeholder (no map entry -> uses labels)', api2(cb), 'toggle on');
  // range scale (percent)
  const rg = mkEl('input', { 'aria-labelledby': 'scaleLbl' }, { type: 'range', id: 'scale', value: '100' });
  eq('range scale -> Current value: 100%', api(rg), 'Text size. Current value: 100%');
  // range aRate (x)
  const rg2 = mkEl('input', {}, { type: 'range', id: 'aRate', value: '100', labels: [{ textContent: 'Speech rate' }] });
  eq('range aRate -> 1.00x', api(rg2), 'Speech rate. Current value: 1.00\u00d7');
  // range sat (percent)
  const rg3 = mkEl('input', {}, { type: 'range', id: 'sat', value: '90', labels: [{ textContent: 'Color strength' }] });
  eq('range sat -> 90%', api(rg3), 'Color strength. Current value: 90%');
  // select
  const sel = mkEl('select', {}, { options: [{ textContent: 'Auto' }, { textContent: 'Helena \u00b7 Spanish (Spain)' }], selectedIndex: 1, labels: [{ textContent: 'Voice' }] });
  eq('select -> name. selected option', api(sel), 'Voice. Helena \u00b7 Spanish (Spain)');
  // button with short tip -> name + purpose
  const b3 = mkEl('button', { 'data-tip': 'Returns both switches to their starting state (text encoder and main model both on).' }, { text: 'Restore defaults' });
  eq('button tip appended', api(b3), 'Restore defaults. Returns both switches to their starting state (text encoder and main model both on).');
  // button with long tip -> name only
  const b4 = mkEl('button', { 'data-tip': 'x'.repeat(150) }, { text: 'Analyze' });
  eq('long tip NOT appended', api(b4), 'Analyze');
  // zh dict: toggle reads fully in Chinese
  const { api: apiZh } = descEnv(blocks.deskDesc, ZH);
  eq('zh toggle ON', apiZh(btn), 'Emblem sparkles. 开关 开启');
  eq('zh toggle OFF', apiZh(btn2), '简化模式. 开关 关闭');
  const rgZh = mkEl('input', {}, { type: 'range', id: 'scale', value: '100', labels: [{ textContent: '文本大小' }] });
  eq('zh range', apiZh(rgZh), '文本大小. 当前值: 100%');
  // mobile describe parity
  const { api: apiM } = descEnv(blocks.mobDesc, EN);
  const rowM = mkEl('div', {}, { classes: ['tog'] });
  const btnM = mkEl('button', { 'aria-pressed': 'true', 'aria-labelledby': 'fxSparkL' }, {});
  btnM.parentElement = rowM; rowM.querySelector = () => btnM;
  eq('mobile toggle ON', apiM(rowM), 'Emblem sparkles. toggle on');
  const rgM = mkEl('input', { 'aria-labelledby': 'scaleLbl' }, { type: 'range', id: 'scale', value: '125' });
  eq('mobile range scale', apiM(rgM), 'Text size. Current value: 125%');
}

console.log('\nRESULT: ' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);