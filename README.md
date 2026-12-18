# Model Workshop

*Local AI Adapter Compressor & Optimizer

> **🎨 [Example images below](#shrink-cost-analysis)**

Model Workshop shrinks and optimizes AI adapter files, including LoRA, LoHa and LoKr, while measuring and showing exactly what each reduction takes away. With precision control, intelligent layer reduction, and verified results, you stay in control of the balance between file size and fidelity. Everything runs entirely on your computer. Your files are never uploaded, shared, or sent anywhere.
(The attached zip on Civitai is the full source; the ready-made build is on the github release page)

## **What is an adapter?**
A LoRA, LoHa or LoKr file (for example) is a small add-on that customizes an AI model with learned styles, characters, concepts or visual features. It works alongside the base model without changing the original file. Adapter sizes vary depending on how they were trained and stored. Model Workshop shrinks them to a size or fidelity target of your choice, showing exactly what changes and what each reduction costs. No blind compression. No hidden trade-offs. Every result is measured and verified.

## What MW does

- Shrinks an adapter to a size or a quality you choose
- Shows what each choice costs before you save
- Maps every layer so you can see what was kept, reduced or dropped
- Re-reads and checks every saved file before reporting success
- Runs as a Windows desktop app and as a phone remote over your Wi-Fi
- Eleven color themes, ten interface languages, spoken results and a
  quiet mode

## The Outputs folder

Shrunk files are saved by default in the "Outputs" folder next to the
app. The release ships with that folder already created and empty,
ready for your first save. As you save, you choose the file name
pattern, whether to replace an existing file or save under a new
number, whether the folder opens when you are done, and whether a
short celebration plays at the end.

## How it was tested

This build was verified on real files and real hardware, at
production scale:

- **Verification.** Every output was re-read and engine-verified
  before it was called a success.
- **Fidelity.** Measured, not estimated: a 700.2 MB LoHa shrunk to
  350.0 MB with 0.43% error; side by side against the originals, no
  discernible change, the only difference spotted a background flower
  in one section.
- **Formats.** LoRA, LoHa and DoHa (LoHa with DoRA scaling) verified in
  this build. The engine lists LoKr support, but no LoKr file has been
  verified yet; LoCon is not supported.
- **Install paths.** The same jobs ran through the system Python and
  through the self-contained bundle inside the release zip; both
  produced verified, re-checked output.
- **End to end.** The complete package was launched and exercised:
  desktop window, engine and phone remote.
- **Automated tests.** Accessibility, the phone page, and the
  guarantee that nothing ever calls home.
- **Engine self-checks.** GPU-versus-CPU equality, resilience to
  running out of video memory, and honest reporting of the device
  actually in use.


**Hardware.** The bundled PyTorch is CPU-only, so every run above was
performed on CPU. To enable GPU acceleration from source, run
`python launch.py --install-cuda`; RTX 50-series cards need the
"cu128" PyTorch index. `python model_workshop.py --gpu-info` prints
exactly what PyTorch can see of your graphics card.

## Shrink cost analysis

The panels below compare the same picture at different adapter sizes.
All renders used one machine and one setup: same base model, same
seed, same prompt, same sampler - only the adapter file changes. For
the character shots, one panel comes from halving the file without
cutting its rank, so size damage and structure damage can be told
apart.

### A character, four sizes

| 🟦 ORIGINAL<br>700 MB | 🟩 50% PRECISION-ONLY<br>350 MB | 🟨 50% RANK-CUT<br>350 MB | 🟥 35% SHRINK<br>245 MB |
|---|---|---|---|
| <img src="previews/character_original.jpg" width="300" alt="Original 700 MB adapter: blue-haired character in a white military uniform with a black chest strap, on a white background"> | <img src="previews/character_50_precision_only.jpg" width="300" alt="50 percent precision-only adapter, same character: matches the original - same face, strap and collar star"> | <img src="previews/character_50_rank_cut.jpg" width="300" alt="50 percent rank-reduced adapter, same character: at this seed also matches the original"> | <img src="previews/character_35_shrink.jpg" width="300" alt="35 percent shrunk adapter, same character: costume details drift - strap becomes a shoulder cord, background greys - but the character still reads as himself"> |

At this seed both 350 MB files match the original: same face, same
chest strap, same collar star. The 35% panel is where the costume
starts changing - the strap becomes a shoulder cord, the background
greys, the star is duplicated and changes to a more noticeable shape
- but the character still reads as himself. Below 35% expect real damage.

One caveat: small differences change with the seed. Another seed
showed a uniform difference at the 50% rank-cut panel that this seed
does not. That is why the app reports measured numbers before you
commit - and why this page puts pictures next to them.

### A landscape, no people

| 🌆 ORIGINAL | 🌆 50% RANK-CUT | 🌆 35% SHRINK |
|---|---|---|
| <img src="previews/city_original.jpg" width="430" alt="Original adapter on a landscape: futuristic monolithic city, pink sky, overgrown with flowers"> | <img src="previews/city_50_rank_cut.jpg" width="430" alt="50 percent rank-reduced adapter on the same landscape: scene preserved"> | <img src="previews/city_35_shrink.jpg" width="430" alt="35 percent shrunk adapter on the same landscape: scene preserved but weathering smooths and growth simplifies"> |

Different subject, same story: 50% keeps the whole scene, 35% keeps
the idea but smooths the weathering and simplifies the overgrowth.

### Where the loss shows

The 50% panel stays true to the original. The 35% panel keeps the
same character and style, but the loss shows: the hairstyle gains a
fringe, the face softens, and the lighting flattens.

<img src="previews/portrait_seed42_strip.jpg" width="900" alt="Three-panel strip: the original 700 MB portrait of a dark-haired character, the 50 percent shrink at 350 MB, and the 35 percent shrink at 245 MB; the 35 percent panel changes the hairstyle and softens the face">

### What the sizes mean

The file tested here stores every number at full precision.
Halving that precision is like saving a photo at a lighter quality
setting: same picture, half the storage, no visible difference. That
is why 50% matches the original. Going smaller than that is like
cropping the photo: the scene still reads, but parts are really
gone - and at 35% the loss is already visible in the panels above.
Between 50% and 100% the engine has nothing honest to offer,
and it says so when you ask instead of guessing.

## What it looks like

The screenshot below was taken from the real desktop app on Windows,
with the Sapphire Crown Dark theme on: the state with a real 700 MB
LoHa loaded - file card, output size, fidelity and the layer map, all
live.

![The app with a real 700 MB LoHa loaded: file card, output size and fidelity figures, and the layer map](screenshots/app-loaded-godchild.png)

## Colors, languages and sound

- Eleven color themes, switchable at any time (default: Midnight Run).
- The color wheel builds your own theme: pick any accent color, choose
  how strong and bright it is, and pick a dark or light base.
- Ten interface languages: English, Spanish, French, German,
  Portuguese, Italian, Ukrainian, Japanese, Korean and Chinese. The
  whole interface - menus, charts and spoken results - follows the
  selection.
- Speech: the app can read results aloud. English works right away.
  For other languages, add a voice in Windows Settings
  (Time & Language → Speech). On a phone it uses the phone's voice.
- Quiet mode: the "No animation" switch turns animations and
  decorations off, and the app also follows the Windows reduced-motion
  setting. The fidelity bulbs and the finish celebration can each be
  turned off on their own.

## Interface and settings

The desktop window and the phone remote share one engine. The phone
remote has its own portrait-friendly layout, but it is purely a remote
control.

Settings cover the shrink or fidelity target, precision, refinement
level, processing device, output file naming, phone access, tray
behavior, speech, language, theme and motion. "Remember my choices"
carries your preferences across sessions, and "Copy as command line"
exports the current job as a command you can paste anywhere.

Closing the desktop window does not have to quit the app. With "Desktop
tray" enabled in Settings, closing the window hides it, the engine
keeps running and phone access stays available; "Quit" on the tray
icon stops the app and the engine completely.

## Requirements

- Self-contained build: Windows 10 or 11, about 2 GB of free disk
  space, and no Python install needed. Internet is only needed to
  download the app.
- From source: Python 3.10 or newer and PyTorch.

## Using the app

1. Open Model Workshop and pick your adapter file.
2. Choose a size or quality target and check the numbers: size,
   fidelity, worst-affected layer.
3. Save. The app re-reads and verifies every output before it
   reports done.

## Install and run

Self-contained: download the zip from Releases, unzip it, and
double-click Model Workshop.exe.

From source (opens the browser interface):

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python ModelWorkshop/model_workshop.py

The Windows desktop app lives in the "Model Workshop - Tauri" folder.

## Phone remote

Phone access starts off. Switch on "Phone access (Wi-Fi)" in Settings
(Options tab); the app then shows a QR code. Scan it with your phone's
camera while both devices share the same Wi-Fi. A one-time token
protects the page, and the internet cannot reach it.

## Privacy

Your model files never leave your computer. There are no accounts, no
analytics and no telemetry.

## Troubleshooting

- Windows may say "Windows protected your PC" on first run. Choose
  "More info", then "Run anyway". This is normal for apps not signed
  with a paid certificate.
- The app starts quietly and never opens a console window beside the
  interface. If one ever appears, something outside this build
  started it.
- Running from source and nothing happens? Check for Python 3.10 or
  newer, and the PyTorch install command above.
- The phone cannot connect? Check that "Phone access (Wi-Fi)" is on,
  make sure both devices share the same Wi-Fi, and generate a fresh
  QR code.
- Shrinking feels slow and you expected a GPU? See "How it was
  tested" above: this build runs on CPU unless a CUDA-capable PyTorch
  is installed.

## What is in each folder

- Model Workshop - Tauri: the Windows desktop app
- ModelWorkshop: the engine and the phone-friendly web page
- mw-a11y-test.mjs, mw-cloudwatch-test.mjs, mw-phone-test.mjs:
  automated tests
- make-release.ps1: builds and verifies the Windows release zip
- stamp-runtime.ps1: stamps the engine source hash into the runtime
  bundle, so the release script can refuse a zip when the engine
  changed after the runtime was built
- MODEL_WORKSHOP_DESIGN_BRIEF.md: the design brief

## Version 3.3 highlights

- Self-contained build: Python and PyTorch bundled inside the app
- Unzip anywhere and run Model Workshop.exe - no setup needed
- Verified end to end: real LoRa and LoHa files shrink correctly

## Polish since the 3.3 tag

- The app now launches in silence: no console window, no empty black
  box beside the interface
- The published release zip was rebuilt and re-published carrying that
  fix, structure-verified against the original
- Release zips are no longer assembled by hand: make-release.ps1 runs
  the test suites first, rebuilds the exe, refreshes the page embedded
  in the engine runtime, and verifies the finished zip against the
  sources - a stale zip cannot ship quietly

## Version 3.3.1 highlights

- A stale engine left by a hard-killed app can no longer be inherited:
  each launch checks the engine it would reuse against the process that
  spawned it and replaces it when that process is gone
- The About dialog now shows the real release version instead of a
  placeholder
- README pass: shorter hardware note, clearer settings and phone
  sections, duplicate messages removed

## Version 3.2 highlights

- Upload temp-folder size cap and cleanup at startup
- Single-instance guard (prevents two servers from the same folder)
- Faster preset switching with cached estimates
- Fidelity chart shows exact size and error on hover

Built with care by Rixyn (github.com/Rixyn-Reboot), with AI assistance
from Claude and Qwen4. Released under the MIT License (see LICENSE).

> Current version: `3.3.1`
