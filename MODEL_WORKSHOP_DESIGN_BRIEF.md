# Model Workshop: design brief for a local AI agent

## 0. Read this first: what state the project is in
- **Baseline to start from:** `ModelWorkshop-app.zip` (version 3.0). Unzip it. It contains `model_workshop.py` (engine, local web server, CLI, self-test), `index.html` (the whole UI, one file, JS inline), launchers, README and TEST_REPORT.
- **That baseline still has the bug the owner reported:** `ModuleNotFoundError: No module named 'numpy'` when shrinking.
- **Three jobs were in progress and are NOT in the ZIP** (my working files were lost): (A) the numpy fix, (B) plug-and-play installation, (C) the Color Theme redesign. Sections 7 to 9 specify them fully. Do them in that order.
- **Rule for you:** never claim anything is fixed or tested unless you implemented it and ran the test. Report real results, including what could not be tested.

## 1. Product
- **Model Workshop** (formerly "LoHa Shrinker") compresses and optimises model adapters stored as `.safetensors`: LoRA, LoHa, LoKr, DoRA, DoHa. Everything runs locally; nothing is uploaded.
- **Owner:** Rixyn. Credits shown in the UI: "Rixyn" (larger) with "Claude" (much smaller) under it, bottom-left, discreet.
- **Owner's machine:** Windows 11, NVIDIA RTX 5060 Ti (16 GB VRAM), 32 GB RAM. A real adapter is about 700 MB.
- **Owner's priorities, in order:** preserve the trained model's quality; correct LoHa/DoHa maths; verify the actual saved file; GPU speed; compatibility and ease of use; rebrand while keeping the animated title.
- **Distribution:** a ZIP (download) plus a demo-only `index.html` for embedding on itch.io. The demo runs on mock data when no engine is reachable.

## 2. Architecture
- **`model_workshop.py`** is one file, assembled from parts: file I/O, layer detection, maths, analysis tables, planner, build, verification, HTTP server (stdlib `http.server`, binds 127.0.0.1, per-run token header `X-Token`, Host check), CLI, self-test.
- **`index.html`** is the UI: CSS variables for themes, i18n dictionary (10 languages), state in one closure, polling for jobs. It also contains a mock API for demo mode.
- **Layer model:** each layer is `loha`, `lora` or `lokr` (Tucker and DoRA flags). Each has a flat matricised weight change of shape (o, n).

## 3. Verified maths (checked against the real LyCORIS 4.x library)
- Compare against the library's *forward* path (`get_weight(shape) * scalar`). Its `get_diff_weight` merge helper applies the alpha/dim scale twice; do not use it as a reference.
- **LoHa:** `((A1 @ B1) * (A2 @ B2)) * alpha/dim` (Hadamard product).
  - Standard layers store `w_a (o,r)`, `w_b (r,n)`. A plain conv is stored flat with n = in·k·k, so the kernel size is not in the file.
  - Tucker: `w_a (r,o)`, `w_b (r,in)`, `t (r,r,kh,kw)`, via `einsum("i j k l, j r, i p -> p r k l", t, wb, wa)`.
- **LoRA:** `up @ down * alpha/rank`. Conv: down (r,in,kh,kw), up (o,r,1,1). Tucker-LoRA adds `lora_mid`.
- **LoKr:** `kron(w1, w2) * scale`. Scale is alpha/rank when w2 is decomposed (`lokr_w2_a/b`), else 1.
- **DoRA / DoHa:** `W' = (W0 + dW) * m / ||W0 + dW||` per output row, with `m = dora_scale`.
  - It depends on the base weights W0, which are not in the adapter file.
  - Measured: the same weight-change error gave final-weight errors from 0.009% to 4.06% depending only on W0.
  - **Therefore:** DoRA/DoHa layers are **locked** (copied bit-exact, `dora_scale` never re-rounded) by default. Reduction is an explicit, labelled **unsafe** opt-in. Fidelity then covers the weight change only, and every result carries a warning. Do not invent a formula.

## 4. Algorithms (keep as built)
- **Spectra:** `hadamard_svd` uses the face-splitting identity (QR on r²-wide factors) when r² < min(o,n); otherwise a dense SVD. LoRA spectra come from a QR/SVD of the r×r core.
- **Smaller LoHa:** truncate each Hadamard half separately (QR + SVD), fold the scale in, set alpha = new dim. Tucker layers use HOSVD. Optional Adam refit is slow and gains little, so it is off by default.
- **Format choice:** `keep` (smaller LoHa), `lora`, or `auto` (better of the two at the target). LoRA from plain-conv LoHa needs an "assume SD conv sizes" opt-in; otherwise that format is unavailable.
- **Planner:** per-layer option tables (bytes, squared error). A Lagrangian search over λ picks one option per layer to hit a size target or an error limit. Layers may be dropped. A quality target never returns something larger than precision-only.
- **Targets:** precision-only, size % / MB, fidelity (error) limit, fixed dim.

## 5. Safety and integrity (non-negotiable)
- **Write path:** write to a temp file next to the target, then re-open it from disk and verify, then atomically `os.replace`.
  - Verification checks: every expected key present and nothing extra; shapes; dtypes; no NaN/Inf; passthrough tensors, `dora_scale` and alpha bit-identical; metadata exactly as written; every layer rebuilt from the saved tensors and compared with the original (per-layer error within planned error × 1.15 + dtype tolerance, plus a global check).
  - Dtype tolerances: fp32 2e-4, fp16 6e-3, bf16 4e-2.
  - A failed check, crash, cancel or full disk leaves no output and no temp file, and an earlier output with the same name is untouched.
- **Never modify the original;** refuse any output path that would replace it. Check free disk space first. Refuse source files containing NaN/Inf or that are corrupt, with a clear message.
- **"Same as source" precision** means per-tensor dtype. Alpha and `dora_scale` are never re-rounded.
- **Reported fidelity** = 1 − relative error of the weight change, measured on the saved file. If verification is switched off, say "not measured".

## 6. GPU
- **Detection:** `gpu_info()` reports PyTorch version, CUDA build, devices with free/total VRAM, whether this PyTorch build contains kernels for the GPU's architecture, and, via `nvidia-smi`, cards the driver sees that PyTorch cannot use.
- **Device choice:** `auto` uses the GPU only if usable. An explicit `cuda` that cannot work is an error with instructions, never a silent CPU run. CPU and specific `cuda:N` stay selectable.
- **Out-of-memory recovery:** a per-layer runner retries once after emptying the cache, then does that layer on the CPU. Non-OOM errors propagate. It skips the GPU up front if a layer clearly will not fit. Progress text shows layer counts and GPU memory.
- **RTX 50-series (Blackwell)** needs PyTorch 2.7 or newer built for CUDA 12.8: `pip install torch --index-url https://download.pytorch.org/whl/cu128`. Never install or replace PyTorch silently; only print instructions or ask.

## 7. Job A: fix the numpy crash
- **Root cause (reproduced):** `safetensors.torch.save_file` imports numpy internally. Neither PyTorch nor the safetensors package requires numpy, so a plain install can lack it. The crash only appears at the save step, after all the work.
- **Fix:** drop the `safetensors` package. Implement the format in the engine using only the standard library and PyTorch.
  - Format: 8-byte little-endian header length, a JSON header (`dtype`, `shape`, `data_offsets` per tensor, optional `__metadata__` of string values), header padded with spaces to a multiple of 8, then raw bytes. Tensors are written sorted by (−dtype size, name). Flush and `fsync` before closing.
  - No numpy: write bytes with `ctypes.string_at(t.data_ptr(), nbytes)`; read with `torch.frombuffer(bytearray, dtype)`.
  - Reader validates strictly: header length sane, valid JSON, known dtypes, byte size = numel × itemsize, offsets contiguous with no overlap or hole, file length = header + data (rejects truncation and trailing bytes).
  - Also silence torch's "Failed to initialize NumPy" warning.
- **Tests required:**
  - own writer → own reader for every dtype, scalars, empty tensors, unicode metadata;
  - compatibility with the official package in both directions (skip with an explicit SKIP if it is unusable);
  - rejection of five kinds of damaged files;
  - a child process with `numpy` and `safetensors` made unimportable (meta-path blocker) that completes a full write → shrink → verify;
  - a mutation test that puts `safetensors.torch.save_file` back and proves the suite fails.

## 8. Job B: plug-and-play installation
- **Goal:** the only manual prerequisite is Python 3.9+. PyTorch becomes the only package, installed automatically and privately.
- **`launch.py`** (standard library only; every launcher script calls it):
  1. Use PyTorch from the private environment, else from the Python it was started with (checked in a child process, so a broken install, which can raise `OSError`, is treated as "not usable").
  2. If missing: show the plan and ask consent (non-interactive without `--yes` must refuse and install nothing).
  3. Create a venv in a per-user folder (Windows `%LOCALAPPDATA%\ModelWorkshop\env`, macOS `~/Library/Application Support/ModelWorkshop/env`, Linux `$XDG_DATA_HOME` or `~/.local/share`), then pip-install PyTorch there.
  4. Start the app with `MW_LAUNCHER=1` and forward all other arguments.
- **Build choice (pure, tested function):** NVIDIA card on Windows/Linux → CUDA 12.8 build (`.../whl/cu128`, about 2.8 GB); otherwise the small CPU build (`.../whl/cpu`, about 200 MB); macOS never gets CUDA.
- **Flags:** `--install-cuda`, `--install-cpu` (clean reinstall into the private env), `--env-info`, `--reset-env`, `--yes`, `--dry-run`.
- **Environment variables:** `MW_ENV_DIR`, `MW_ASSUME_YES`, `MW_INDEX_URL` (mirror; empty = default index), plus test hooks `MW_TORCH_SPEC`, `MW_IMPORT_CHECK`, `MW_APP`, `MW_NO_PAUSE`.
- **Launcher-aware instructions:** when `MW_LAUNCHER` is set, the app's GPU fix command is `python launch.py --install-cuda`.
- **Scripts:** `Start Model Workshop.bat/.command/start.sh`, `Check GPU.bat` (runs `--gpu-info`), `Install GPU support.bat`.
- **Also:** a GPU line in the server's start-up banner. Update the README and the app's missing-PyTorch message to point at the launcher.
- **Tests:** unit-test the build choice and paths; run the real flow with a small stand-in package instead of PyTorch (refusal without consent, first-run setup, second start without reinstall, reset, direct use when PyTorch already exists).
- **State honestly** that the real PyTorch download was not run in the test sandbox (size). Packaging a Windows `.exe` was considered and not done: it cannot be built or tested without Windows, and PyTorch makes it huge.

## 9. Job C: "Color Theme" redesign (UI only; do not change the page layout)
- **Rename** the drawer tab "Look" to **Color Theme** (all 10 languages). Move text size, language, effects and reset into a new **Display** tab so the name stays accurate. Keep the Options tab.
- **Nine themes plus Custom, one hue family each:**
  - **Midnight Run** (default, dark): plum with hot pink and gold, bg `#14091a`, accent `#ff4fb2`.
  - **Bubblegum Bliss** (light): bubblegum, bg `#ffd9ec`, accent `#f0187c`.
  - **Ruby Rapture** (dark): crimson with gold, bg `#1a0408`, accent `#ff3355`.
  - **Peach Euphoria** (light): coral, bg `#ffdcc4`, accent `#ff6a35`.
  - **1-UP** (dark): deep green, bg `#03130d`, accent `#2ee6a6`, gold metal.
  - **Cotton Candy** (light): sky blue with pink, bg `#cfeeff`, accent `#ff4f9a`, aqua metal.
  - **Raven's Gold** (dark): black with gold, silver metal, accent `#f0c14b`.
  - **Champagne Hour** (light): champagne and bronze, bg `#efe2c8`, accent `#9a6a12`.
  - **Lilac Lark** (light): violet, bg `#e4d6ff`, accent `#7c3aed`, lavender-silver metal.
  - **Sapphire Crown (Light)**: royal blue, bg `#dce7fb`, accent `#1d4ed8`, gold metal.
  - **Sapphire Crown (Dark)**: royal blue night, bg `#0b1533`, accent `#4f7df2`, same gold metal.
  - **Custom:** keep the existing colour wheel, saturation/brightness sliders and dark/light base exactly as they are.
- **Each theme defines the full variable set** (bg, two glows, grid, panels, lines, text/muted/faint, accent ×3, accent-ink/soft, metal ×3, good/mid/bad, spark, shadow, tape, tape-ink). Glows are strong enough that switching theme visibly retints the background, panels, header lights, bulbs, sparkles, chart curves and the sequin map. The header light-toggle pairs: midnight↔pink, ruby↔peach, emerald↔candy, noir↔pearl, lilac→midnight, sapphire↔sapphire-dark.
- **Theme cards:** each is a live mini-preview (header bar, three panes, curve, button) painted with that theme's *real* variables. Make the theme CSS selectors `[data-theme="x"]` (not `:root[...]`, and the default `:root,[data-theme="midnight"]`) so each card gets the variables by carrying `data-theme`. The Custom card gets its variables set inline from the current custom colours and shows a rainbow header strip.
- **Selected state:** an accent ring and a check badge.
- **String-light borders:** small, delicate bulbs (about 3 px) with a faint wire, drawn *inside* each card's perimeter and clipped to it (`inset: 4px`, `overflow: hidden`). Two pseudo-elements: set A in accent/gold bulbs every 12 px, set B in spark-coloured bulbs offset by 6 px. They twinkle in alternate phases (`twk`, about 2.8 s) and are static in calm mode.
- **Strings to add in all 10 languages:** `tab_look` = "Color Theme", `tab_disp` = "Display", `set_avail` = "Available color themes", `th_ruby`, `th_emerald`, `th_peach`.
- **Tests:** nine distinct accents and backgrounds; measure the minimum pairwise colour distance of the old themes versus the new ones and report both; switching each theme changes the root variables; no JS errors; no page scroll at 1366×768; screenshots of every theme.

## 10. UI as it exists (preserve, do not redesign)
- **One screen, no scrolling** (checked at 1024×640, 1366×768, 1920×1080). Three panes:
  - Left: your file.
  - Middle: preview.
  - Right: shrink "ticket".
- **Preview contents:** quick-size pills each showing the fidelity they keep; large readout of size / % of original / fidelity; a chart whose x-axis is a **tape measure** (click or drag the pin, or use arrow keys); **fidelity bulbs** (28 bulbs lit in proportion); a **sequin layer map** (canvas, one sequin per layer: brightness = share kept, hollow = dropped, ring colour = error, hover tooltip).
- **Other UI:** two curves (smaller LoHa, LoRA); stitched-seam progress with ETA; a receipt panel on completion (verified fidelity, worst layer, time); sparkle burst; built-in file browser modal (no tkinter); recent files; settings drawer; shortcuts overlay; system tray option (when on, closing the window only hides it and the tray icon's Quit stops the app and engine).
- **Shortcuts:** O, Ctrl+Enter, ←/→, 1–9, T, comma, ?.
- **Options:** quality boost, metadata (keep / light / none), parts to keep (text encoder, main), output name template (`{name}`, `{tag}`), if-exists behaviour, open folder when done, verification, device with GPU report and copyable fix command, DoRA opt-in, copy as command line, compact layout, calm mode, remember choices.
- **Animated title (preserve exactly):** `h1 em` has a gold→pink shimmering gradient, `animation: shine 7s linear infinite`, `background-size: 250%`, italic. Only the words change: "Model" is plain, "*Workshop*" is the animated word. Never alter the `h1`, `h1 .ai`, `h1 em` or `@keyframes shine` CSS; diff them before and after any change.
- **Languages (accurate, English default):** English, Español, Français, Deutsch, Português (Brasil), Italiano, Українська, 日本語, 한국어, 简体中文. Interface text is translated; technical log messages stay English. Keep strings short.
- **Demo mode:** if `/api/info` fails (itch.io or `file://`), use the built-in mock and show a "demo" pill. The demo example must be a plain LoHa, not DoHa, because DoHa would be locked.

## 11. API (JSON, token-guarded)
`/api/info` (version, device name, devices, GPU report), `/api/ls`, `/api/load`, `/api/layers`, `/api/status`, `/api/estimate`, `/api/curve`, `/api/shrink`, `/api/cancel`, `/api/reveal`, `/api/quit`. Requests carry `allow_dora`, `format`, `precision`, `spec`.

## 12. Testing standard
- `python model_workshop.py --self-test` must cover: standard and Tucker LoHa; DoHa safe and unsafe; LoHa→LoRA; fp16/bf16/fp32/source; saved-file verification; fault injection (missing tensor, scaled weights, NaN, wrong dtype, extra tensor, wrong shape, changed metadata, changed `dora_scale`, changed passthrough tensor, bytes flipped on disk, truncation, one small damaged layer); original and existing output preserved; cancel and full-disk cleanup; metadata modes; corrupt input; devices with simulated OOM; launcher decisions.
- **Mutation testing:** deliberately break the engine ten or more ways (e.g. trust in-memory data, remove the DoRA lock, re-round `dora_scale`, write straight to the target, skew the LoHa scale, remove the OOM fallback, drop the NaN check, remove original protection, ignore metadata, loosen tolerances, restore the official save) and confirm each makes the self-test fail.
- **Matrix test:** every amount × format × precision × DoRA setting on five file types (mixed, DoRA-only, LoRA-only, LoKr-only, LoHa), through the same code path the UI uses; zero unexpected failures.
- **Browser test:** headless Firefox against the real server (title, shimmer still running, credits, no scroll, GPU panel, DoRA flows, receipt, themes).
- **Always report:** counts of passed, failed and skipped; what could not be tested (real GPU, Windows, a 700 MB file, itch.io).

## 13. Last reported results (v3.0, before the lost work)
- **Self-test:** 71 passed, 0 failed, 1 skipped (GPU, none available).
- **Mutations:** 10 of 10 caught.
- **Matrix:** 1,176 combinations, 0 unexpected failures.
- **Browser:** 13 of 13.
- **Speed (CPU, 25 MB test file):** analysis 14.8 s; verified shrink 0.9 s.
- **Not run on real hardware:** the GPU path (tested with simulated failures only).

## 14. Deliverable checklist
1. Numpy-free engine with a built-in strict `.safetensors` reader/writer and the new tests.
2. `launch.py` plus launchers, and an updated README that says Python is the only prerequisite.
3. Color Theme tab with nine distinct themes, live-preview cards, string-light borders, Custom wheel intact, Display tab, translations.
4. All earlier features intact (nothing removed); animated title byte-identical.
5. Regenerated `TEST_REPORT.txt` from real runs, stating what was not tested.
6. A single ZIP (`ModelWorkshop-app.zip`) plus the demo-only ZIP.
