# Model Workshop

*Shrink AI adapters.*

> **🎨 [Example images below](#shrink-cost-analysis)**

Model Workshop trims AI adapter files and measures, honestly and
exactly, what each trim takes away. The app works entirely on your
computer. It never uploads your files or sends anything back.

**What is an adapter?** A LoHa, LoRa or LoKr file is a small add-on
that teaches an AI image model a style, a character or a set of poses.
The base model stays untouched. The adapter layers on top of it.

Adapters grow large over time, which makes sharing and loading slow.
Model Workshop shrinks them to a size or quality of your choice and
tells you what that choice costs before you save. No guessing and no
silent losses: every number you see is measured, not guessed.

## What it does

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
- **Formats.** LoRA and LoHa verified in this build. The engine lists
  LoKr support, but no LoKr file has been verified yet; LoCon is not
  supported.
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

About the hardware, plainly: the PyTorch bundled with this build -
like the standard Windows install - is a CPU-only build, so every run
above was performed on the CPU. This machine does carry an NVIDIA
GeForce RTX 5060 Ti with 16 GB of video memory, and the engine is
ready for it: it reports GPU memory live during a run, retries a layer
on the CPU if video memory ever runs short, and gives a clear error
with instructions instead of silently pretending a GPU is working when
it is not. To enable GPU acceleration from source, run
`python launch.py --install-cuda`; RTX 50-series cards need a PyTorch
built for CUDA 12.8 (the "cu128" index), which the standard Windows
PyTorch install does not include. Whenever you are curious,
`python model_workshop.py --gpu-info` prints exactly what PyTorch can
see of your graphics card.

## Shrink cost analysis

The panels below compare the same picture at different adapter sizes.
All renders used one machine and one setup: same base model, same
seed, same prompt, same sampler - only the adapter file changes. For
the character shots, one panel comes from halving the file without
cutting its rank, so size damage and structure damage can be told
apart.

### A character adapter, four ways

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

### The same test on a second character

The 50% panel stays true to the original; the 35% panel changes the
hairstyle and softens the face.

<img src="previews/portrait_seed42_strip.jpg" width="900" alt="Three-panel strip: the original 700 MB portrait of a dark-haired character, the 50 percent shrink at 350 MB, and the 35 percent shrink at 245 MB; the 35 percent panel changes the hairstyle and softens the face">

### A DoHa adapter, shrunk three ways

The panels below use a different file type: a **DoHa** adapter (LoHa with
DoRA scaling), trained on NoobAI-XL and tested here on Illustrious XL. The
recipe is the same as the character tests above - one base model, one seed
(42), one prompt, one sampler (dpmpp_2m / karras, 28 steps, cfg 6.0,
832x1216) - and only the adapter file changes between panels. Panel 1 has no
adapter at all.

<img src="previews/doha_4panel.jpg" width="900" alt="Four-panel strip with captions naming the file type: panel 1 no adapter, base model only; panel 2 DoHa (LoHa + DoRA scaling) original, 247 MB; panel 3 DoHa 50 percent precision-halved, 123 MB; panel 4 DoHa 35 percent shrunk, 86 MB. The ornate jeweled circlet from the adapter appears in panels 2 to 4 and its design simplifies by panel 4">

At this seed the 50% and 35% files keep the adapter's character styling - the
jeweled circlet, the rich goldwork - while the original's closed-eyed pose is
the first thing to go. By 35% the circlet simplifies to a band with gems, but
the character still reads as herself. The 50% file halves storage precision
only; the 35% file also reduces the DoRA vectors, which is why the engine asks
for an explicit opt-in (`--allow-dora-reduction`) before doing it.

One environment note, plainly: while producing these panels we found the copy
of the base model in ComfyUI's checkpoints folder was damaged - three quarters
of its UNet weights were zeros - and renders made from it came out as static.
The intact copy from ComfyUI-Shared is in use now; the damaged file is kept
beside it as `illustriousXL_v01_corrupt.bak`.

### The same file at a second seed - and a watercolor panel

Repeating the four-way comparison at seed 777 changes which panel looks
"wrong", and that is the lesson:

<img src="previews/doha_4panel_seed777.jpg" width="900" alt="Four-panel strip at seed 777 with captions naming the file type: panel 1 no adapter, base model only; panel 2 DoHa (LoHa + DoRA scaling) original, 247 MB, soft watercolor-like bleeding; panels 3 and 4 DoHa 50 percent and 35 percent, crisp, keeping the jeweled circlet and gold collar">

At this seed the full-strength original turns soft and watercolor-like -
colors bleeding across the hair and straps - while the 50% and 35% files stay
crisp. At seed 42 the original was crisp but over-ornate and the shrunken
copies had open eyes. Same file, same settings: the difference is seed luck
combined with how hard the adapter overshoots.

Overshoot is the key word. A DoHa adds not only fine detail but broad color
and texture shifts, and at strength 1.0 on a base other than its own (a
NoobAI-trained file on Illustrious) those broad shifts push too hard. At seed
777 the overshoot shows up as watercolor bleeding; at seed 42 as extra
ornamentation. The diagnostic that pins it down - same file, same seed 777,
strength 0.8 - is crisp again:

<img src="previews/doha_diag_strength08_seed777.jpg" width="420" alt="The same DoHa original at strength 0.8 on seed 777: crisp lines and clean color, no watercolor bleeding">

The shrunken files stay crisp at both seeds because shrinking reduces the
size of the deltas, so the overshoot shrinks with them. Practical takeaway
for this file on this base: strength 0.6-0.8 looks best; 1.0 overshoots.

### The sizes you can reach

The file tested here stores every number at full precision.
Halving that precision is like saving a photo at a lighter quality
setting: same picture, half the storage, no visible difference. That
is why 50% matches the original. Going smaller than that is like
cropping the photo: the scene still reads, but parts are really
gone - and at 35% the loss is already visible in the panels above.
Between 50% and 100% the engine has nothing honest to offer,
and it says so when you ask instead of guessing.

## What it looks like

The screenshots below were taken from the real desktop app on Windows,
with the Sapphire Crown Dark theme on: the state right after launch,
and the state with a real 700 MB LoHa loaded - layer map, fidelity
curve and the shrink estimate, all live.

![The app right after launch, Sapphire Crown Dark theme](screenshots/app-opened-sapphire-dark.png)

![The app with a real LoHa loaded: layer map, fidelity curve and shrink estimate](screenshots/app-loaded-sapphire-dark.png)

## Colors, languages and sound

- Eleven color themes, switchable at any time: Midnight Run
  (the default - dark plum with hot pink and gold), Bubblegum Bliss,
  Ruby Rapture, Peach Euphoria, 1-UP, Cotton Candy, Raven's Gold,
  Champagne Hour, Lilac Lark and Sapphire Crown in light and dark versions.
- The color wheel builds your own theme: pick any accent color, choose
  how strong and bright it is, and pick a dark or light base.
- Ten interface languages: English, Spanish, French, German,
  Portuguese, Italian, Ukrainian, Japanese, Korean and Chinese. Menus,
  charts and spoken results all follow the choice.
- Speech: the app can read results aloud with your system's voice.
  English works offline out of the box. Other languages need a one-time
  voice pack: install the voice in Windows Settings under Time &
  Language, then Speech, and the app picks it up. On a phone it uses
  the phone's own voice.
- Quiet mode: the "No animation" switch turns animations and
  decorations off, and the app also follows the Windows reduced-motion
  setting. The fidelity bulbs and the finish celebration can each be
  turned off on their own.

## Settings and screens

Two screens share one engine: the desktop window, and a phone remote
with its own portrait-friendly layout. The phone never holds your
files - it is a remote control, and all processing happens on the PC.
Settings cover the shrink target or fidelity target, precision,
refinement level, processing device, output file naming, phone
access, tray behavior, speech, language, theme and motion. "Remember
my choices" keeps your preferences between sessions, and "Copy as
command line" hands you the same job as a command you can paste
anywhere.

Closing the desktop window can keep the app alive in the system
tray instead of exiting: switch "Desktop tray" on in Settings and
the window just hides - phone access keeps working while it sits
there - and Quit on the tray icon stops the app and the engine for
good.

## Requirements

- Self-contained build: Windows 10 or 11, about 2 GB of free disk
  space, and no Python install needed. Internet is only needed to
  download the app.
- From source: Python 3.10 or newer and PyTorch.

## How to use it

1. Open Model Workshop and pick your adapter file.
2. Pick how small you want it, or how good you want it to stay.
3. Read the numbers before saving: estimated size, fidelity score,
   and the worst-affected layer.
4. Save. The file is re-read and checked before the app reports
   done.

## How to run it

Self-contained, recommended: download the latest release from this
repository's Releases page, unzip it, and double-click
Model Workshop.exe.

From source, from the repository folder:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python ModelWorkshop/model_workshop.py

That opens the browser interface. The Windows desktop app lives in the
"Model Workshop - Tauri" folder, built with Rust and Tauri 2.

## Using it from your phone

Phone access is off by default. Open Settings and turn on "Phone
access (Wi-Fi)" in the Options tab; the app then shows a link and a
QR code. Scan it with your phone's camera while the phone shares your
Wi-Fi. The phone page is protected by a one-time token and is not
reachable from the internet. Your files never move to the phone; all
shrinking happens on the PC, where your files live.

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
- make-release.ps1: builds the Windows release zip - runs the tests
  first, rebuilds the exe, refreshes the page embedded in the engine
  runtime, and verifies the finished zip against the sources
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

## Version 3.2 highlights

- Upload temp-folder size cap and cleanup at startup
- Single-instance guard (prevents two servers from the same folder)
- Faster preset switching with cached estimates
- Fidelity chart shows exact size and error on hover

Built with care by Rixyn (github.com/Rixyn-Reboot), with AI assistance
from Claude and Qwen4. This repository is private for now; a license
will be chosen before any public release.

> Current version: `3.3`
