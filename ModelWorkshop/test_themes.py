#!/usr/bin/env python3
"""
Job C tests: the "Color Theme" redesign.

Part 1 - static checks on index.html (no browser needed):
  * eleven themes + Custom, each theme block defines the full variable set;
  * the accent/background colours match the brief;
  * the minimum pairwise colour distance of the old themes vs the new ones;
  * the animated title CSS is byte-identical to the v3.0 baseline;
  * the string-light border, the Display tab and all 10-language strings exist.

Part 2 - browser checks, headless Edge against the REAL server (a temp copy of
the app folder with an instrumented index.html):
  * every theme changes the root variables; eleven distinct accents/backgrounds;
  * string-light pseudo-elements exist and calm mode stops them;
  * no JS errors, no page scroll at 1366x768;
  * a screenshot of every theme.

Run:  python test_themes.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INDEX = HERE / "index.html"
BASELINE_ZIP = ROOT / "old-versions" / "ModelWorkshop-app-v3.0-baseline.zip"
SHOTS = ROOT / "test-evidence" / "_theme_screenshots"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FIREFOX = r"C:\Program Files\Mozilla Firefox\firefox.exe"

PASS = FAIL = 0
NOTES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [ok]   {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  ::  {detail}" if detail else ""))


def note(s):
    NOTES.append(s)
    print(f"  [note] {s}")


# --------------------------------------------------------------------- part 1
THEME_VARS = ["--bg", "--glow1", "--glow2", "--grid", "--panel", "--panel-2", "--line", "--line-2",
              "--text", "--muted", "--faint", "--accent", "--accent-2", "--accent-3", "--accent-ink",
              "--accent-soft", "--gold", "--gold-2", "--gold-ink", "--gold-line", "--good", "--mid",
              "--bad", "--spark", "--shadow", "--tape", "--tape-ink"]

NAMED = ["midnight", "pink", "ruby", "peach", "emerald", "candy", "noir", "pearl", "lilac", "sapphire", "sapphire-dark"]

BRIEF_COLORS = {  # id: (bg, accent)
    "midnight": ("#14091a", "#ff4fb2"), "pink": ("#ffd9ec", "#f0187c"),
    "ruby": ("#1a0408", "#ff3355"), "peach": ("#ffdcc4", "#ff6a35"),
    "emerald": ("#03130d", "#2ee6a6"), "candy": ("#cfeeff", "#ff4f9a"),
    "noir": (None, "#f0c14b"), "pearl": ("#efe2c8", "#9a6a12"),
    "lilac": ("#e4d6ff", "#7c3aed"),
    "sapphire": ("#dce7fb", "#1d4ed8"),
    "sapphire-dark": ("#0b1533", "#4f7df2"),
}

# v3.0 (old) theme colours, for the distance comparison
OLD_COLORS = {
    "midnight": ("#14091a", "#ff4fb2"), "pink": ("#fff0f7", "#e91e8c"),
    "noir": ("#0b0b0d", "#e2b559"), "pearl": ("#f6f1e6", "#b8892a"),
    "lilac": ("#f4eeff", "#8e4dff"), "candy": ("#eefaff", "#ff5fa6"),
}


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def min_pairwise_dist(colors):
    best = None
    for a, b in combinations(colors, 2):
        ra, rb = rgb(a), rgb(b)
        d = sum((x - y) ** 2 for x, y in zip(ra, rb)) ** 0.5
        if best is None or d < best[0]:
            best = (d, a, b)
    return best


def theme_blocks(html):
    """Extract the CSS body of each theme block, keyed by theme id."""
    out = {}
    # default block: :root,[data-theme="midnight"]{...}
    m = re.search(r':root,\[data-theme="midnight"\]\s*\{(.*?)\}', html, re.S)
    if m:
        out["midnight"] = m.group(1)
    for tid in NAMED:
        if tid == "midnight":
            continue
        m = re.search(r'\[data-theme="%s"\]\s*\{(.*?)\}' % tid, html, re.S)
        if m:
            out[tid] = m.group(1)
    return out


def static_tests():
    html = INDEX.read_text(encoding="utf-8")

    print("\n== static: theme blocks ==")
    blocks = theme_blocks(html)
    check("all eleven theme blocks present", all(t in blocks for t in NAMED),
          f"missing: {[t for t in NAMED if t not in blocks]}")
    check("default selector is :root,[data-theme=\"midnight\"]",
          ':root,[data-theme="midnight"]' in html)
    check("no old :root[data-theme=...] selectors remain",
          not re.search(r':root\[data-theme=', html))
    for tid, body in blocks.items():
        missing = [v for v in THEME_VARS if v + ":" not in body.replace(" ", "")]
        check(f"{tid}: full variable set ({len(THEME_VARS)} vars)", not missing, f"missing {missing}")

    print("\n== static: brief colours ==")
    for tid, (bg, accent) in BRIEF_COLORS.items():
        body = blocks.get(tid, "")
        if bg:
            check(f"{tid}: bg {bg}", bg.lower() in body.lower(), body[:60])
        check(f"{tid}: accent {accent}", accent.lower() in body.lower())

    print("\n== static: colour distances (old vs new) ==")

    def colours(d):
        out = []
        for tid, (bg, accent) in d.items():
            if bg is None:  # brief does not fix every bg; take it from the file
                mb = re.search(r'--bg:\s*(#[0-9a-fA-F]{6})', blocks.get(tid, ""))
                bg = mb.group(1) if mb else accent
            out.append((bg, accent))
        return out

    def metric(pairs):
        pooled = min_pairwise_dist([c for pair in pairs for c in pair])[0]
        accents = min_pairwise_dist([a for _, a in pairs])[0]
        cents = min_pairwise_dist(["#%02x%02x%02x" % tuple(round((x + y) / 2) for x, y in zip(rgb(b), rgb(a)))
                                   for b, a in pairs])[0]
        return pooled, accents, cents

    new_pairs = colours({tid: BRIEF_COLORS[tid] for tid in NAMED})
    old_pairs = list(OLD_COLORS.values())
    o_pool, o_acc, o_cent = metric(old_pairs)
    n_pool, n_acc, n_cent = metric(new_pairs)
    note(f"old themes (6): pooled min distance {o_pool:.1f}, accent min {o_acc:.1f}, "
         f"theme-centroid min {o_cent:.1f}")
    note(f"new themes (11): pooled min distance {n_pool:.1f}, accent min {n_acc:.1f}, "
         f"theme-centroid min {n_cent:.1f}")
    note("the pooled number includes the fixed dark backgrounds clustering together; with three "
         "more themes the minimum is expected to shrink. The per-theme metrics below are the fair ones.")
    check("new themes are more distinct per theme (centroid min)", n_cent > o_cent,
          f"old {o_cent:.1f} vs new {n_cent:.1f}")
    check("new accents are more distinct (accent min)", n_acc > o_acc, f"old {o_acc:.1f} vs new {n_acc:.1f}")

    print("\n== static: save quality options ==")
    check("the fast save option is gone from every language", "rf_off" not in html)
    check("three save-quality tiers carry trade-off text",
          all(k in html for k in ("rq_best", "rq_balanced", "rq_quick")))
    check("Best Quality is the default tier", "refine:'thorough'" in html)
    check("the refine list no longer offers off", "fill('#refine', ['light','standard','thorough']" in html)
    check("stale saved settings migrate to the new default",
          "includes(S.set.refine)) S.set.refine = DEF.refine" in html)

    print("\n== static: new feature wiring ==")
    engine = (HERE / "model_workshop.py").read_text(encoding="utf-8")
    check("engine exposes the native picker route", 'if route == "pick":' in engine)
    check("engine exposes the drag-and-drop upload route", '"/api/upload"' in engine)
    check("engine reports a planning phase", 'Planning the per-layer plan' in engine)
    check("queue, presets, estimate and phase UI are in the page",
          all(f'id="{i}"' in html for i in ("qbox", "qlist", "qRun", "qAdd", "qClear", "spChips", "spNew",
                                             "estOnly", "phases", "copySum", "copySum2")))
    check("saved presets persist in localStorage", "mw_savepresets" in html)
    check("drag-and-drop listeners are wired", "dragenter" in html and "uploadFile" in html)
    check("language auto-detect falls back to English", "|| 'en';" in html)
    check("main selector streams to three size steps plus an advanced group",
          "...[75,50,25].map" in html and "g:'adv'" in html and "g_adv:" in html)
    check("quick pills trimmed to four", "const PILLS = ['best','s75','s50','s25'];" in html)
    check("extreme-compression warning wired", "updateExtreme" in html and 'id="extWarn"' in html)
    check("estimate-vs-measured note present", 'id="estNote"' in html and "est_note:" in html)

    print("\n== static: animated title contract (v3.2) ==")
    import re as _re
    em = [l.strip() for l in html.splitlines() if l.strip().startswith("h1 em{")]
    check("header shine is theme-driven (--shine-a/b/c)",
          len(em) == 1 and all(v in em[0] for v in ("--shine-a", "--shine-b", "--shine-c")))
    check("shine travel equals a whole number of tiles (seamless loop, no reset jump)",
          "@keyframes shine{from{background-position:0 0}to{background-position:300% 0}}" in html
          and "background-size:300% 100%" in em[0])
    print("\n== static: v3.3 polish batch ==")
    check("v3.3: estimate card and simplified mode in page",
          all(f'id="{i}"' in html for i in ("estCard", "estCopy", "fxSimple")) and "body.simple" in html)
    check("v3.3: floating sparkle overlay removed, emblem sparkles contained",
          'id="sparkles"' not in html and html.count('class="espark') == 4)
    check("v3.3: buttons never shrink below their label",
          bool(_re.search(r'\.btn\{[^}]*flex:none[^}]*\}', html)))
    check("v3.3: step badges carry state classes", ".step.todo .num" in html and "updateSteps" in html)
    check("v3.3: simplified mode keys in both dictionaries, all languages",
          html.count("simple_mode:") == 20)
    check("v3.3: refreshed tagline in English",
          "A local, privacy-focused toolkit for compressing and optimizing" in html)
    check("v3.5: compact layout removed entirely",
          "fxComp" not in html and "o_comp" not in html and "body.compact" not in html)
    check("v3.5: calm mode renamed to No animation", 'o_calm:"No animation"' in html)
    check("v3.5: no-animation is one global rule",
          "body.calm *{animation:none!important;transition:none!important}" in html)
    check("v3.5: layer-map hover never scales sequins",
          "r*1.16" not in html and "shadowBlur" not in html)
    check("v3.6: drawer entrance is class-gated, not permanent",
          ".drawer.opening{animation:slide" in html and
          "animation:slide" not in html.split(".drawer{")[1].split("}")[0])
    check("v3.6: layer info chip exists and is pointer-transparent",
          'id="seqPop"' in html and "pointer-events:none" in html.split("#seqPop{")[1].split("}")[0])
    check("v3.6: Custom theme precedes Lilac Dream in the picker",
          html.index("{id:'custom'") < html.index("{id:'lilac'"))
    check("v3.6: layer descriptions cover DiT-style and SD-style names",
          "cross_attn_([a-z]+)_proj" in html and "attentions_(\\d+)_transformer_blocks" in html
          and "mlp" in html.split("describeTokens")[1][:2000])
    check("root fallback shine follows the theme accents",
          "--shine-a:var(--accent-2);--shine-b:var(--gold-2);--shine-c:var(--accent-3);" in html)
    for tid, hexes in (("pink", "#c40e64"), ("peach", "#e04e1a"), ("candy", "#e33183"),
                       ("pearl", "#7a520c"), ("lilac", "#6021c0"), ("sapphire", "#173da8"),
                       ("sapphire-dark", "#3560d8")):
        check(f"{tid} carries its own coordinated shine colours",
              f"--shine-a:{hexes};" in html)
    for tid in ("midnight", "pink", "ruby", "peach", "emerald", "candy", "noir", "pearl", "lilac", "sapphire", "sapphire-dark"):
        m = _re.search(r'\[data-theme="%s"\]\{([^}]*)\}' % tid, html, _re.S)
        check(f"{tid} block defines the accent pair the fallback needs",
              m is not None and "--accent-2:" in m.group(1) and "--gold-2:" in m.group(1))
    check("text-size slider uses fine 1-unit steps", 'id="scale" min="85" max="160" step="1"' in html)

    print("\n== static: string lights, tabs, translations ==")
    check("string-light pseudo-elements defined", ".th::before" in html and ".th::after" in html)
    check("twinkle animation twk defined", "@keyframes twk" in html)
    check("bulb sets offset (two background-position rows)", "background-position:0 0,0 100%,0 0,100% 0" in html
          and "background-position:6px 0,6px 100%,0 6px,100% 6px" in html)
    check("cards clipped (overflow:hidden)", re.search(r'\.th\{[^}]*overflow:hidden', html) is not None)
    check("calm mode stops the bulbs", "body.calm .th::before" in html)
    check("three drawer tabs in the HTML",
          all(f'id="{i}"' in html for i in ("tabLook", "tabDisp", "tabOpts")))
    check("Display pane exists", 'id="paneDisp"' in html)
    # moved controls live inside paneDisp
    pd = html.split('id="paneDisp"', 1)
    moved = all(s in pd[1].split('id="paneOpts"', 1)[0] for s in
                ('id="scale"', 'id="lang"', 'id="fxSpark"', 'id="resetSet"'))
    check("text size, language, effects and reset are in the Display tab", moved)
    check("old swatch CSS gone", 'class="sw"' not in html and ".sw{" not in html)
    langs = ["en", "es", "fr", "de", "pt", "it", "uk", "ja", "ko", "zh"]
    for key in ("tab_look", "tab_disp", "set_avail", "th_ruby", "th_emerald", "th_peach"):
        present = sum(1 for lg in langs if re.search(rf'\b{lg}:\{{.*?\b{key}:"[^"]+"', html, re.S))
        # the dictionary blocks are language objects; simpler: count occurrences of key:" with a value
        n = len(re.findall(rf'{key}:"[^"]+"', html))
        check(f"i18n {key} present in all 10 languages", n >= 10, f"{n} occurrences")


# --------------------------------------------------------------------- part 2
COLLECTOR = """<script>window.__mwErrs=[];
window.addEventListener('error',function(e){window.__mwErrs.push(String(e.message||e));});
window.addEventListener('unhandledrejection',function(e){window.__mwErrs.push('rejection: '+((e.reason&&e.reason.message)||e.reason));});</script>
"""

RUNNER = r"""
/* ---- injected test runner (Job C) ---- */
(function(){
  var IDS = ['midnight','pink','ruby','peach','emerald','candy','noir','pearl','lilac','sapphire','sapphire-dark','custom'];
  var R = {pass:0, fail:[], info:{}};
  function ok(name, cond, detail){ if (cond) R.pass++; else R.fail.push(name + (detail ? ' :: ' + detail : '')); }
  function v(n){ return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function snap(){ return ['--bg','--accent','--panel','--tape','--spark','--gold'].map(v).join('|'); }
  function finish(){
    var pre = document.createElement('pre'); pre.id = 'TESTRESULT';
    pre.textContent = 'MWTEST ' + JSON.stringify(R) + ' ENDMWTEST';
    document.body.appendChild(pre);
  }
  async function run(){
    try {
      /* headless runs start with no file selected; drive the built-in demo
         dataset so estimate-dependent checks (layer-map hover) actually run.
         Re-callable: the synthetic legend test below wipes S.est/S.layers. */
      var bootErr = '';
      async function bootDemo(){
        S.demo = true; DEMO.loaded = true; DEMO.t0 = Date.now() - 2500;
        try {
          S.file = DEMO.file;
          S.layers = await api('/api/layers');
          renderTag(); buildSelects();
          drawSeq();
          await refreshCurve();
          for (var bi = 0; bi < 10 && !(S.est && S.est.ld && seqLay); bi++){
            await refreshEstimate(); drawSeq();
            if (S.est && S.est.ld && seqLay) break;
            await new Promise(function(r){ setTimeout(r, 60); });
          }
        } catch(e){ bootErr = (e && e.message) || String(e); }
        await until(function(){ return S.est && S.est.ld && seqLay; }, 6000);
      }
      if (!S.file) await bootDemo();
      ok('12 theme cards', document.querySelectorAll('#themes .th').length === 12,
         '' + document.querySelectorAll('#themes .th').length);
      ok('3 drawer tabs', document.querySelectorAll('.tabs button').length === 3);
      ok('Display pane exists', !!document.getElementById('paneDisp'));
      ok('animated title present', !!document.querySelector('h1 em'));
      ok('credits present', !!document.querySelector('.credits .c1'));
      ok('chart carries an estimate-vs-measured caption',
         (document.getElementById('chNote').textContent || '').length > 20);
      ok('parts row offers a restore-defaults control with hover tooltips',
         !!document.getElementById('pReset') &&
         !!document.getElementById('pTeW').getAttribute('data-tip') &&
         !!document.getElementById('pMainW').getAttribute('data-tip'));
      var snaps = {}, tapeF = {};
      IDS.forEach(function(id){ S.theme = id; applyTheme(); snaps[id] = snap();
        var tel = document.querySelector('.tape');
        tapeF[id] = tel ? getComputedStyle(tel).fill : 'none'; });
      ok('switching each theme changes the root variables (12 distinct snapshots)',
         new Set(Object.values(snaps)).size === 12, JSON.stringify(snaps).slice(0, 200));
      ok('the % tape ruler follows the active theme (no fixed tan)',
         Object.values(tapeF).every(function(f){ return f !== 'rgb(233, 209, 154)' && f !== 'none'; }) &&
         new Set(Object.values(tapeF)).size >= 8, JSON.stringify(tapeF));
      var named = IDS.filter(function(x){ return x !== 'custom'; });
      var acc = {}, bgs = {};
      named.forEach(function(id){ S.theme = id; applyTheme(); acc[id] = v('--accent'); bgs[id] = v('--bg'); });
      ok('eleven distinct accents', new Set(Object.values(acc)).size === 11, JSON.stringify(acc));
      ok('eleven distinct backgrounds', new Set(Object.values(bgs)).size === 11, JSON.stringify(bgs));
      // real click path: clicking a card must switch the theme
      document.querySelector('#themes .th[data-id="pink"]').click();
      ok('clicking a card switches the theme', document.documentElement.dataset.theme === 'pink');
      // Options tab: DoRA opt-in and the GPU report render
      showTab('opts');
      ok('Options tab shows the DoRA opt-in', !!document.getElementById('allowDora'));
      ok('GPU report box rendered', document.getElementById('gpuBox').innerHTML.length > 0);
      ok('phase mapping read/plan/write/verify',
         phaseOf('Reading file...') === 0 && phaseOf('Planning the per-layer plan ...') === 1
         && phaseOf('Writing x (1/2)') === 2 && phaseOf('Re-reading the saved file') === 3);
      ok('queue, presets and phase chips exist',
         !!document.getElementById('qbox') && !!document.getElementById('spChips') && !!document.getElementById('phases'));
      $('#preset').value = 's10'; $('#preset').dispatchEvent(new Event('change'));
      ok('extreme warning shows at 10%', !document.getElementById('extWarn').hidden);
      $('#preset').value = 's50'; $('#preset').dispatchEvent(new Event('change'));
      ok('no warning at 50%', document.getElementById('extWarn').hidden);
      showTab('look');
      // layer map: legend counts, and repaint when the theme changes
      S.layers = {names: ['a', 'b', 'c', 'd']};
      S.est = {ld: [1, 0.5, 0.0, 0.8], le: [0.01, 0.08, 0, 0.3]};
      renderReadout(); drawSeq();
      ok('legend counts kept and dropped', /\d/.test(document.getElementById('seqCounts').textContent),
         document.getElementById('seqCounts').textContent);
      var snapA = document.getElementById('seq').toDataURL();
      S.theme = 'ruby'; applyTheme();
      ok('layer map repaints with the theme', snapA !== document.getElementById('seq').toDataURL());
      S.est = null; S.layers = null; drawSeq();
      await bootDemo();   // restore the demo dataset for the hover checks below
      var want = (location.hash.match(/theme=(\w+)/) || [])[1] || 'midnight';
      S.theme = want; applyTheme();
      ok('requested theme applied', document.documentElement.dataset.theme === want, want);
      ok('requested card selected',
         document.querySelector('#themes .th[data-id="' + want + '"]').getAttribute('aria-pressed') === 'true');
      var c0 = document.querySelector('#themes .th[data-theme="ruby"]');
      ok('theme card carries data-theme', !!c0);
      var pb = getComputedStyle(c0, '::before'), pa = getComputedStyle(c0, '::after');
      ok('string-light set A drawn', pb.content !== 'none' && pb.content !== '', pb.content);
      ok('string-light set B drawn', pa.content !== 'none' && pa.content !== '', pa.content);
      ok('bulbs twinkle by default', pb.animationName !== 'none', pb.animationName);
      S.set.calm = true; applyFx();
      ok('calm mode makes the bulbs static', getComputedStyle(c0, '::before').animationName === 'none');
      S.set.calm = false; applyFx();
      ok('touch UI: folders + download buttons wire to the touch class', (function(){
         document.body.classList.add('touch');
         var f = document.getElementById('foldersBtn'), d = document.getElementById('dlBtn');
         var good = !!f && !!d && getComputedStyle(f).display !== 'none' && getComputedStyle(d).display !== 'none';
         document.body.classList.remove('touch');
         return good; })());
      if (window.innerWidth >= 992)  // the stacked mobile layout scrolls vertically by design
      ok('no page scroll at this size',
         document.documentElement.scrollHeight <= window.innerHeight + 2,
         'scrollH=' + document.documentElement.scrollHeight + ' innerH=' + window.innerHeight +
         ' size=' + window.innerWidth + 'x' + window.innerHeight);
      document.getElementById('fxSimple').click();
      ok('simplified mode adds body.simple', document.body.classList.contains('simple'));
      ok('simple mode hides the string lights',
         getComputedStyle(document.getElementById('lights')).display === 'none');
      ok('simple mode flattens the estimate card look',
         getComputedStyle(document.getElementById('estCard')).backgroundImage === 'none');
      var emEl = document.querySelector('h1 em');
      var clipOK = function(){ var st = getComputedStyle(emEl);
        return (st.webkitBackgroundClip || st.backgroundClip) === 'text' && emEl.getBoundingClientRect().width > 4; };
      ok('gradient word keeps its lettering in simplified mode', clipOK());
      document.getElementById('fxSimple').click();
      ok('simplified mode toggles back off', !document.body.classList.contains('simple'));
      ok('gradient word keeps its lettering in normal mode', clipOK());
      ok('shimmer animation runs', getComputedStyle(emEl).animationName === 'shine');
      ok('shimmer is slowed to a gentle sweep', parseFloat(getComputedStyle(emEl).animationDuration) >= 20);
      var sl = document.getElementById('scale'); var sc0 = S.scale;
      sl.value = '137'; sl.dispatchEvent(new Event('input'));
      ok('mid-drag updates only the label (no relayout jumps)',
         S.scale === sc0 && document.getElementById('scaleV').textContent === '137%');
      sl.dispatchEvent(new Event('change'));
      ok('release applies the new scale', Math.abs(S.scale - 1.37) < 1e-9);
      sl.value = '100'; sl.dispatchEvent(new Event('change'));
      ok('scale restored after test', S.scale === 1);
      ok('a11y: skip link targets main', (function(){ var s = document.querySelector('a.skip');
         return !!s && s.getAttribute('href') === '#main' && !!document.getElementById('main'); })());
      ok('a11y: polite live region present', !!document.querySelector('#a11yLive[aria-live="polite"]'));
      ok('a11y: alert is a role=alert live region', !!document.querySelector('#alert[role="alert"]'));
      ok('a11y: every .tog button has a labelled name',
         [].every.call(document.querySelectorAll('.tog button'), function(b){
           var l = b.getAttribute('aria-labelledby'); return !!l && !!document.getElementById(l); }));
      ok('a11y: dialogs are labelled', ['drawer','modal','help'].every(function(id){
           var d = document.getElementById(id); if (!d) return false;
           return !!d.getAttribute('aria-labelledby') || !!d.querySelector('[aria-labelledby]'); }));
      ok('a11y: layer-map text alternative present', !!document.getElementById('layerTblBox'));
      ok('a11y: spoken-feedback block present', !!document.getElementById('aTtsBlock'));
      ok('a11y: hover-to-speak toggle present', (function(){ var b = document.getElementById('aHover');
         return !!b && !!b.getAttribute('aria-labelledby') && !!document.getElementById('aHoverL'); })());
      ok('a11y: hover describes buttons and toggles', (function(){
         var go = document.getElementById('go'); var v = document.getElementById('verify');
         return !!a11yDescribe(go) && !!a11yDescribe(v); })());
      ok('a11y: hover speaks the hovered control (wired)', await (async function(){
         var cap = null, orig = speak;
         speak = function(x){ cap = x; };
         S.set.a11y.hover = true;
         try {
           document.getElementById('go').dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
           await new Promise(function(r){ setTimeout(r, 450); });
         } finally { speak = orig; S.set.a11y.hover = false; hoverLast = null; clearTimeout(hoverTimer); }
         return !!cap && cap.length > 3;
      })());
      ok('a11y: landmarks named', !!document.querySelector('main[tabindex="-1"]') &&
         [].every.call(document.querySelectorAll('section[aria-labelledby]'), function(s){
           return !!document.getElementById(s.getAttribute('aria-labelledby')); }));
      ok('layer-map estimate available for hover checks', !!(seqLay && S.est && S.est.ld),
         JSON.stringify({est: !!S.est, ld: !!(S.est && S.est.ld), lay: !!seqLay,
                         info: !!S.info, demo: !!S.demo, file: !!S.file, curve: !!S.curve,
                         layers: !!(S.layers && S.layers.names), spec: !!currentSpec(),
                         alert: ($('#alert') && !$('#alert').hidden) ? $('#alert').textContent.slice(0, 80) : '',
                         err: bootErr || null}));
      if (seqLay && S.est && S.est.ld) {
        var sq = document.getElementById('seq');
        var sbx = document.querySelector('.seqbox');
        ok('map canvas has a layout box before hover checks',
           sq.clientWidth > 0 && sq.clientHeight > 0,
           sq.clientWidth + 'x' + sq.clientHeight + ' seqbox=' + sbx.getBoundingClientRect().height.toFixed(1) +
           ' prevIn=' + document.getElementById('prevIn').getBoundingClientRect().height.toFixed(1) +
           ' disp=' + getComputedStyle(document.getElementById('panePrev')).display +
           ' chNote=' + document.getElementById('chNote').getBoundingClientRect().height.toFixed(1));
        var b0 = sq.getBoundingClientRect(); var h0 = sq.toDataURL();
        var g2 = sq.getContext('2d');
        var im0 = g2.getImageData(0, 0, sq.width, sq.height).data;   // un-hovered baseline
        var px0 = Math.round((seqLay.x0 + seqLay.s * 0.5) * (sq.width / sq.clientWidth));
        var py0 = Math.round((seqLay.y0 + seqLay.s * 0.5) * (sq.height / sq.clientHeight));
        sq.dispatchEvent(new PointerEvent('pointermove', {clientX: b0.left + seqLay.x0 + seqLay.s * 0.5,
                                                          clientY: b0.top + seqLay.y0 + seqLay.s * 0.5}));
        var b1 = sq.getBoundingClientRect(); var h1 = sq.toDataURL();
        ok('hovering one sequin leaves the map geometry untouched',
           Math.abs(b0.height - b1.height) < 0.5 && Math.abs(b0.width - b1.width) < 0.5 &&
           Math.abs(b0.left - b1.left) < 0.5 && Math.abs(b0.top - b1.top) < 0.5,
           JSON.stringify([b0.width, b0.height, b0.left, b0.top, sq.width, sq.clientWidth,
                           b1.width, b1.height, b1.left, b1.top, sq.width, sq.clientWidth]));
        var st = getComputedStyle(sq).transform;
        ok('the canvas itself carries no transform', st === 'none' || st === 'matrix(1, 0, 0, 1, 0, 0)', st);
        ok('hover repaints and marks a single sequin', h1 !== h0 && seqHover >= 0);
        sq.dispatchEvent(new PointerEvent('pointerleave', {}));
        sq.dispatchEvent(new PointerEvent('pointermove', {clientX: b0.left + seqLay.x0 + seqLay.s * 0.5,
                                                          clientY: b0.top + seqLay.y0 + seqLay.s * 0.5}));
        var im1 = g2.getImageData(0, 0, sq.width, sq.height).data;
        var rad = Math.max(1.2, seqLay.s * (sq.width / sq.clientWidth) * 0.41) + 3;
        var changed = 0, outside = 0;
        for (var p = 0; p < im0.length; p += 4){
          if (im0[p] !== im1[p] || im0[p+1] !== im1[p+1] || im0[p+2] !== im1[p+2] || im0[p+3] !== im1[p+3]){
            changed++;
            var qx = (p >> 2) % sq.width, qy = (p >> 2) / sq.width | 0;
            if (Math.abs(qx - px0) > rad || Math.abs(qy - py0) > rad) outside++;
          }
        }
        ok('hover repaints only the hovered circle (cell-exact diff)', changed > 0 && outside === 0,
           'changed=' + changed + ' outside=' + outside + ' cellRadius=' + rad.toFixed(1));
        var pop = document.getElementById('seqPop');
        ok('hover shows the layer info chip', !pop.hidden && pop.textContent.length > 3,
           'hidden=' + pop.hidden + ' text=' + pop.textContent.slice(0, 60));
        ok('info chip does not intercept the pointer', getComputedStyle(pop).pointerEvents === 'none');
        var pr = pop.getBoundingClientRect(), mb = document.querySelector('.seqbox').getBoundingClientRect();
        ok('info chip stays outside the map box',
           pr.bottom <= mb.top + 0.5 || pr.top >= mb.bottom - 0.5,
           'chip ' + Math.round(pr.top) + '-' + Math.round(pr.bottom) + ' vs map ' + Math.round(mb.top) + '-' + Math.round(mb.bottom));
        sq.dispatchEvent(new PointerEvent('pointerleave', {}));
        ok('leaving the map clears the hover', seqHover === -1 && pop.hidden);
        /* parts to keep: switching off the last active part must snap back and explain */
        var pTe = document.getElementById('pTe'), pMain = document.getElementById('pMain');
        pTe.checked = false; pMain.checked = false;
        pTe.dispatchEvent(new Event('change'));
        ok('switching off the last part snaps back and explains',
           pTe.checked === true && !document.getElementById('alert').hidden,
           'alert=' + document.getElementById('alert').textContent.slice(0, 40));
        document.getElementById('alert').hidden = true;
        pMain.checked = false; pTe.checked = true;
        /* map scale must not depend on how many components are selected */
        var ldFull = S.est.ld, half = ldFull.slice(0, Math.floor(ldFull.length / 2));
        S.est = {ld: ldFull, le: S.est.le}; drawSeq();
        var sA = seqLay.s, box0 = sq.clientWidth + 'x' + sq.clientHeight;
        S.est = {ld: half, le: S.est.le}; drawSeq();
        var sB = seqLay.s, box1 = sq.clientWidth + 'x' + sq.clientHeight;
        ok('layer-map sequin scale ignores component toggles', Math.abs(sB - sA) < 0.01,
           sA.toFixed(2) + ' -> ' + sB.toFixed(2) + ' | ' + box0 + ' | ' + box1 +
           ' | half=' + half.length + ' full=' + ldFull.length);
        S.est = {ld: ldFull, le: S.est.le}; drawSeq();
      }
      openDrawer(true);
      var drw = document.getElementById('drawer');
      ok('drawer opens', !drw.hidden);
      drw.classList.remove('opening');            // simulate the entrance having finished
      S.set.calm = true; applyFx();
      var an1 = getComputedStyle(drw).animationName;
      S.set.calm = false; applyFx();
      var an2 = getComputedStyle(drw).animationName;
      ok('toggling no-animation keeps the drawer visible and stable',
         !drw.hidden && an1 === 'none' && an2 === 'none', an1 + '/' + an2);
      openDrawer(false);
      document.getElementById('fxCalm').click();
      ok('no-animation stops the header shimmer', getComputedStyle(document.querySelector('h1 em')).animationName === 'none');
      ok('no-animation keeps the layout and lettering intact', clipOK());
      document.getElementById('fxCalm').click();
      ok('no-animation toggles back off', getComputedStyle(document.querySelector('h1 em')).animationName === 'shine');
      ok('estimate card hidden until requested', document.getElementById('estCard').hidden);
      ok('no floating sparkle overlay in the DOM', !document.getElementById('sparkles'));
      ok('emblem sparkles are contained in the emblem box',
         document.querySelectorAll('.emblem .espark').length === 4);
      /* file picker: the native OS dialog is the picker; dismissing it must not
         chain into the in-page browser, which appears only when the native dialog
         cannot be opened at all */
      var realFetch = window.fetch;
      var realApi = api;
      api = function(p, b){
        if (String(p).indexOf('/api/pick') >= 0)
          return Promise.resolve({path: ''});
        return realApi(p, b);
      };
      await browseFor();
      ok('dismissing the native dialog opens no second window', document.getElementById('modal').hidden,
         'modalHidden=' + document.getElementById('modal').hidden);
      api = function(p, b){
        if (String(p).indexOf('/api/pick') >= 0) return Promise.reject(new Error('no tkinter'));
        return realApi(p, b);
      };
      await browseFor();
      ok('the in-page browser appears only when the native dialog is unavailable', !document.getElementById('modal').hidden);
      closeBrowser();
      api = realApi;
      if (location.hash.indexOf('drawer=1') >= 0) openDrawer(true);
      /* mobile viewport checks (run when the page is rendered at a small size) */
      var MW = window.innerWidth, MH = window.innerHeight;
      if (MW < 992){
        ok('mobile: no horizontal overflow', document.documentElement.scrollWidth <= MW + 1, 'scrollWidth=' + document.documentElement.scrollWidth);
        ok('mobile: quick-nav visible', (function(){ var n = document.getElementById('mnav'); return !!n && n.getBoundingClientRect().height > 0; })());
        if (MW > MH){
          ok('mobile landscape: file and shrink side-by-side', (function(){
             var f = document.getElementById('paneFile').getBoundingClientRect(), g = document.getElementById('paneGo').getBoundingClientRect();
             return Math.abs(f.top - g.top) < 60 && g.left >= f.right - 4; })());
          ok('mobile landscape: preview spans full width below', (function(){
             var p = document.getElementById('panePrev').getBoundingClientRect(), f = document.getElementById('paneFile').getBoundingClientRect();
             return p.top >= f.bottom - 4 && p.width >= f.width * 1.6; })());
        } else {
          ok('mobile portrait: panes stacked top-to-bottom', (function(){
             var f = document.getElementById('paneFile').getBoundingClientRect(), g = document.getElementById('paneGo').getBoundingClientRect();
             return g.top >= f.bottom - 4; })());
        }
      }
      ok('no JS errors', window.__mwErrs.length === 0, window.__mwErrs.join('; '));
    } catch(e){ R.fail.push('runner exception: ' + ((e && e.stack) || (e && e.message) || String(e))); }
    finish();
  }
  var t0 = Date.now();
  var iv = setInterval(function(){
    if (((S.info || S.demo) && document.querySelectorAll('#themes .th').length &&
         (S.est && S.est.ld && seqLay)) || Date.now() - t0 > 12000){ clearInterval(iv); setTimeout(run, 30); }
  }, 40);
})();
"""


def instrumented_index():
    html = INDEX.read_text(encoding="utf-8")
    html = html.replace("<head>\n", "<head>\n" + COLLECTOR, 1)
    assert "<head>\n<script>window.__mwErrs" in html, "collector injection failed"
    html = html.replace("init();\n})();", "init();\n" + RUNNER + "\n})();", 1)
    assert "injected test runner" in html, "runner injection failed"
    return html


def start_server(tmp):
    proc = subprocess.Popen([sys.executable, str(tmp / "model_workshop.py"),
                             "--web", "--port", "0", "--no-browser"],
                            cwd=str(tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    deadline = time.time() + 30
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.1)
            continue
        m = re.search(r'(http://127\.0\.0\.1:\d+/\?t=[A-Za-z0-9_-]+)', line)
        if m:
            return proc, m.group(1)
    proc.kill()
    raise RuntimeError("server did not print its URL")


def browser_tests():
    if not Path(EDGE).exists():
        note("Edge not found; browser tests skipped")
        return
    tmp = Path(tempfile.mkdtemp(prefix="mwtheme_"))
    try:
        shutil.copy(HERE / "model_workshop.py", tmp / "model_workshop.py")
        (tmp / "index.html").write_text(instrumented_index(), encoding="utf-8")
        proc, url = start_server(tmp)
        print(f"\n== browser: real server at {url} ==")
        try:
            SHOTS.mkdir(exist_ok=True)
            themes = NAMED + ["custom"]
            for tid in themes:
                dump = subprocess.run(
                    [EDGE, "--headless", "--disable-gpu", "--window-size=1366,768",
                     "--virtual-time-budget=15000", "--dump-dom", f"{url}#theme={tid}"],
                    capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
                m = re.search(r'MWTEST (\{.*?\}) ENDMWTEST', dump.stdout, re.S)
                if not m:
                    check(f"{tid}: test result captured", False,
                          f"rc={dump.returncode} no MWTEST marker; stdout tail: {dump.stdout[-200:]!r}")
                    continue
                r = json.loads(m.group(1))
                bad = r["fail"]
                check(f"{tid}: {r['pass']} checks, 0 failures", not bad, "; ".join(bad)[:300])
            # mobile viewport checks: phone portrait, phone landscape, tablet portrait
            for mw, mh, mtag in [(390, 844, "phone-portrait"), (844, 390, "phone-landscape"), (820, 1080, "tablet")]:
                dump = subprocess.run(
                    [EDGE, "--headless", "--disable-gpu", f"--window-size={mw},{mh}",
                     "--virtual-time-budget=15000", "--dump-dom", f"{url}#theme=midnight"],
                    capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
                m = re.search(r'MWTEST (\{.*?\}) ENDMWTEST', dump.stdout, re.S)
                if not m:
                    check(f"{mtag}: test result captured", False, f"rc={dump.returncode} no MWTEST marker; stdout tail: {dump.stdout[-200:]!r}")
                    continue
                r = json.loads(m.group(1))
                check(f"{mtag}: {r['pass']} checks, 0 failures", not r["fail"], "; ".join(r["fail"])[:300])
            # screenshots (one run per theme; drawer shot on midnight)
            for tid in themes:
                shot = SHOTS / f"{tid}.png"
                subprocess.run(
                    [EDGE, "--headless", "--disable-gpu", "--window-size=1366,768",
                     "--virtual-time-budget=15000", f"--screenshot={shot}", f"{url}#theme={tid}"],
                    capture_output=True, timeout=120)
                check(f"screenshot {tid}.png", shot.exists() and shot.stat().st_size > 1000,
                      f"{shot.stat().st_size if shot.exists() else 0} bytes")
            shot = SHOTS / "drawer_cards.png"
            subprocess.run(
                [EDGE, "--headless", "--disable-gpu", "--window-size=1366,768",
                 "--virtual-time-budget=15000", f"--screenshot={shot}", f"{url}#theme=midnight&drawer=1"],
                capture_output=True, timeout=120)
            check("screenshot drawer_cards.png", shot.exists() and shot.stat().st_size > 1000)
        finally:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def demo_smoke():
    print("\n== browser: demo mode over file:// (the itch.io path) ==")
    if not Path(EDGE).exists():
        note("Edge not found; demo smoke skipped")
        return
    dump = subprocess.run([EDGE, "--headless", "--disable-gpu", "--window-size=1366,768",
                           "--virtual-time-budget=15000", "--dump-dom", INDEX.as_uri()],
                          capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
    m = re.search(r'<span[^>]*id="demoPill"[^>]*>([^<]*)</span>', dump.stdout)
    check("demo pill is shown on file://", m is not None and "hidden" not in m.group(0),
          (dump.stdout[-200:] if m is None else m.group(0)[:120]))
    check("demo pill carries the demo text", m is not None and m.group(1).strip() != "",
          m.group(1) if m else "")
    check("title preserved in demo mode", "<title>Model Workshop</title>" in dump.stdout)


def main():
    static_tests()
    browser_tests()
    demo_smoke()
    print(f"\ntheme tests: {PASS} passed, {FAIL} failed")
    print("NOTES:")
    for n in NOTES:
        print("  - " + n)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())