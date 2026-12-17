// Harness for the cloud-voice hang-watcher / retry / cloudDead logic.
// Extracts the REAL speak() stack from both app files; uses controllable fake timers.
import fs from 'fs';
const desk = fs.readFileSync('C:/AI-MODEL-STORAGE/AI Workspaces/Model Workshop/Model Workshop - Tauri/frontend/index.html', 'utf8');
const mob  = fs.readFileSync('C:/AI-MODEL-STORAGE/AI Workspaces/Model Workshop/ModelWorkshop/index.html', 'utf8');
function slice(src, a, b){ const i = src.indexOf(a); const j = src.indexOf(b, i + 1); if (i < 0 || j < 0) throw new Error('anchor missing: ' + a); return src.slice(i, j); }
const dBlock = slice(desk, 'function voiceLangOf(v){', 'function ttsVoices');
const mBlock = slice(mob,  'function voiceLangOf(v){', 'function ttsVoices');
new Function(dBlock); new Function(mBlock);
console.log('1) both speak() blocks extracted + parse OK');

let pass = 0, fail = 0;
function eq(name, got, want){ if (got === want){ pass++; console.log('  OK  ' + name); } else { fail++; console.log('  FAIL ' + name + '\n       got:  ' + JSON.stringify(got) + '\n       want: ' + JSON.stringify(want)); } }
function has(name, s, sub){ if (s && s.includes(sub)){ pass++; console.log('  OK  ' + name); } else { fail++; console.log('  FAIL ' + name + ' (missing "' + sub + '")'); } }

const V = {
  david:    { name: 'Microsoft David - English (United States)', lang: 'en-US', localService: true },
  xiaoxiao: { name: 'Microsoft Xiaoxiao (晓晓) Online (Natural) - Chinese (Mandarin, Simplified)', lang: 'zh-CN', localService: false },
};

function makeEnv(blockSrc, voices){
  const liveMsgs = [], queue = [];
  let timers = {}, nextId = 1, cancels = 0;
  const fakeSetTimeout = (fn) => { const id = nextId++; timers[id] = fn; return id; };
  const fakeClearTimeout = (id) => { delete timers[id]; };
  const fireWatchers = () => { const cbs = Object.values(timers); timers = {}; cbs.forEach(cb => cb()); };
  const LANG_TAG = {en:'en-US', es:'es-ES', fr:'fr-FR', de:'de-DE', pt:'pt-BR', it:'it-IT', uk:'uk-UA', ja:'ja-JP', ko:'ko-KR', zh:'zh-CN'};
  const TTS = { ok: true, voices: voices.slice() };
  const S = { lang: 'en', set: { a11y: { voice: '', rate: 100, vol: 100 } } };
  const setLive = (m) => liveMsgs.push(m);
  const window = { Intl: Intl };
  class U { constructor(t){ this.text = t; } }
  const speechSynthesis = { cancel(){ cancels++; }, speak(u){ queue.push(u); } };
  const fn = new Function('LANG_TAG','TTS','S','setLive','window','SpeechSynthesisUtterance','speechSynthesis','setTimeout','clearTimeout',
    blockSrc + '\nreturn { speak, voiceNotice, pickVoice };');
  const api = fn(LANG_TAG, TTS, S, setLive, window, U, speechSynthesis, fakeSetTimeout, fakeClearTimeout);
  return { liveMsgs, queue, api, S, TTS,
    cancels: () => cancels, fireWatchers, timerCount: () => Object.keys(timers).length };
}

console.log('2) hang-watcher + retry (desktop block):');
{
  // S1: local English voice -> direct, no watcher, no notice
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.api.speak('hello', false);
  const u = e.queue[0];
  eq('S1 david assigned', u.voice && u.voice.name.includes('David'), true);
  eq('S1 lang en-US', u.lang, 'en-US');
  eq('S1 no watcher', e.timerCount(), 0);
  eq('S1 no notice', e.liveMsgs.length, 0);
}
{
  // S2: cloud zh voice hangs -> watcher cancels + notices once + retries voice-less
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.api.speak('你好', false);
  const u = e.queue[0];
  eq('S2 xiaoxiao assigned', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('S2 lang zh-CN', u.lang, 'zh-CN');
  eq('S2 watcher armed', e.timerCount(), 1);
  eq('S2 no notice yet', e.liveMsgs.length, 0);
  e.fireWatchers();
  eq('S2 hung utterance cancelled', e.cancels(), 1);
  eq('S2 notice fired once', e.liveMsgs.length, 1);
  has('S2 notice: could not produce speech', e.liveMsgs[0], 'could not produce speech');
  has('S2 notice names Chinese', e.liveMsgs[0], 'Chinese');
  eq('S2 queue = hung + notice + retry', e.queue.length, 3);
  const retry = e.queue[2];
  eq('S2 retry: no explicit voice (engine choice)', retry.voice === undefined || retry.voice === null, true);
  eq('S2 retry: lang zh-cn (case-insensitive)', retry.lang.toLowerCase(), 'zh-cn');
  eq('S2 no watcher for retry', e.timerCount(), 0);
  // S11: if the retry also errors, notice stays once-per-language
  retry.onerror({ error: 'synthesis-failed' });
  eq('S11 retry error: no second notice', e.liveMsgs.length, 1);
}
{
  // S3: cloud voice that DOES start -> watcher is a no-op
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.api.speak('你好', false);
  const u = e.queue[0];
  u.onstart();
  e.fireWatchers();
  eq('S3 started: no cancel', e.cancels(), 0);
  eq('S3 started: no notice', e.liveMsgs.length, 0);
  eq('S3 started: no retry', e.queue.length, 1);
}
{
  // S4: cloud voice errors -> notice + cloudDead; NEXT speak skips cloud immediately
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.api.speak('你好', false);
  e.queue[0].onerror({ error: 'synthesis-failed' });
  eq('S4 notice on error', e.liveMsgs.length, 1);
  e.api.speak('简化模式', false);
  const u2 = e.queue[e.queue.length - 1];
  eq('S4 next speak: immediate local fallback (David)', u2.voice && u2.voice.name.includes('David'), true);
  eq('S4 next speak: no watcher (no cloud retry)', e.timerCount(), 0);
  eq('S4 notice not repeated', e.liveMsgs.length, 1);
  // S10: other languages unaffected by zh cloudDead
  e.S.lang = 'en';
  e.api.speak('hello', false);
  const u3 = e.queue[e.queue.length - 1];
  eq('S10 en still uses david directly', u3.voice && u3.voice.name.includes('David'), true);
  eq('S10 en: no notice', e.liveMsgs.length, 1);
}
{
  // S5: benign onerror (interrupted) -> no notice; watcher no-op via started flag
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.api.speak('你好', false);
  e.queue[0].onerror({ error: 'interrupted' });
  eq('S5 interrupted: no notice', e.liveMsgs.length, 0);
  e.fireWatchers();
  eq('S5 interrupted: watcher no-op (no cancel/retry)', e.cancels(), 0);
  eq('S5 interrupted: no retry queued', e.queue.length, 1);
}
{
  // S6: language with NO voices at all -> missing notice + fallback (regression)
  const e = makeEnv(dBlock, [V.david]);
  e.S.lang = 'zh';
  e.api.speak('你好', false);
  eq('S6 missing notice', e.liveMsgs.length, 1);
  has('S6 notice text', e.liveMsgs[0], 'no usable Chinese voice');
  const u = e.queue[0];
  eq('S6 fallback david', u.voice && u.voice.name.includes('David'), true);
  eq('S6 no watcher', e.timerCount(), 0);
}
{
  // S7: saved cloud voice that MATCHES app language is honored + watched
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.S.set.a11y.voice = V.xiaoxiao.name;
  e.api.speak('你好', false);
  const u = e.queue[0];
  eq('S7 saved cloud voice honored', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('S7 watcher armed for it too', e.timerCount(), 1);
}
{
  // S8: a new speak replaces the pending watcher (no double-fire)
  const e = makeEnv(dBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.api.speak('a', false);
  eq('S8 first watcher armed', e.timerCount(), 1);
  e.api.speak('b', true);
  eq('S8 urgent cancel called', e.cancels(), 1);
  eq('S8 still exactly one watcher', e.timerCount(), 1);
  e.fireWatchers();
  eq('S8 fires once: cancels = 2 total', e.cancels(), 2);
  eq('S8 one notice', e.liveMsgs.length, 1);
  eq('S8 queue = a + b + notice + retry', e.queue.length, 4);
}
console.log('3) mobile block parity:');
{
  const e = makeEnv(mBlock, [V.david, V.xiaoxiao]);
  e.S.lang = 'zh';
  e.S.set.a11y.voice = V.david.name; // mismatched saved -> ignored -> xiaoxiao
  e.api.speak('你好', false);
  const u = e.queue[0];
  eq('M1 mismatched saved ignored -> xiaoxiao', u.voice && u.voice.name.includes('Xiaoxiao'), true);
  eq('M2 watcher armed', e.timerCount(), 1);
  e.fireWatchers();
  eq('M3 retry queued voice-less', e.queue.length, 3);
  const retry = e.queue[2];
  eq('M3 retry no voice + zh-cn', (retry.voice === undefined || retry.voice === null) && (retry.lang || '').toLowerCase() === 'zh-cn', true);
  eq('M3 notice once', e.liveMsgs.length, 1);
}
console.log('\nRESULT: ' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);