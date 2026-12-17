# Model Workshop

Model Workshop makes AI adapter files smaller without losing their
character, and everything happens on your computer. Nothing is ever
uploaded.

An adapter (a LoHa, LoRA or LoKr file) is a small add-on that teaches
an AI image model a style, a character or a pose set. Adapters can be
large, slow to share and slow to load. Model Workshop shrinks them,
keeps track of exactly what that costs in quality, and lets you pick
the balance yourself.

Current version: 3.3

## What it does

- Reads your adapter files layer by layer
- Shrinks them to a size you choose, or to a quality you choose
- Shows exactly what each choice costs, with honest measured
  numbers, never guesses
- Shows a per-layer map of what was kept, reduced or dropped
- Re-reads every saved file and checks it before saying "done"
- Seven color themes, ten interface languages, and results read
  aloud in the language you picked
- Animations and decorations can be switched off for a calm,
  quiet interface
- Runs on the desktop (Windows), and from your phone too: scan a
  QR code and shrink files over your local Wi-Fi

## The Outputs folder

Shrunk files land by default in the "Outputs" folder that sits next
to the app. The release zip ships with that folder already there and
empty, ready for your first save. Per-save options in the app let you
change the file name pattern, replace an existing file or save under
a new number, open the folder when done, and choose whether a little
celebration plays when a shrink finishes. Everything stays on your
machine.

## Speed and your graphics card: what was tested

Honest notes about the hardware behind the verified results:

- Every end-to-end result quoted for this build was produced on the
  CPU. The system Python uses PyTorch 2.15.0+cpu, and the bundled
  runtime inside the release carries the same CPU-only build, so both
  paths exercised the CPU.
- The development machine has an NVIDIA GeForce RTX 5060 Ti with
  16 GB of video memory. Because no CUDA-capable PyTorch is installed
  for it, the engine's automatic device selection correctly chose the
  CPU instead of pretending to use the GPU. An unusable GPU is never
  silently ignored: asking for CUDA without a working setup is a clear
  error with instructions, not a hidden CPU run.
- Verified numbers, all on CPU: a Grimly LoRA went 87.7 MB down to
  43.8 MB, and a GodChild LoHa went 700.2 MB down to 350.0 MB with a
  measured 0.43% error. Both outputs were re-read and engine-verified.
- The engine does contain a full GPU path: per-layer CUDA processing,
  live GPU memory reporting while you work, one automatic retry plus
  CPU fallback for any layer that exceeds video memory, and a built-in
  GPU-versus-CPU equality check. On this machine that path is present
  but untested, because no CUDA-capable PyTorch is installed. Note
  that RTX 50-series cards need a PyTorch built for CUDA 12.8 (the
  "cu128" index); the standard Windows PyTorch install is CPU-only.
- To put a GPU to work from source, run: python launch.py --install-cuda
  Afterwards the engine reports on every run which device it really
  used, and "python model_workshop.py --gpu-info" prints what PyTorch
  can see of your graphics card.

## Look, feel and languages

- Seven color themes, switchable at any time from Settings
  ("Available color themes"): Pink Glam, Midnight Glam (the default,
  dark plum with hot pink and gold), Ruby Velvet, Peach Fizz, Emerald
  Salon, Noir Deco and Pearl Deco.
- Ten interface languages: English, Spanish, French, German,
  Portuguese, Italian, Russian, Japanese, Korean and Chinese. Menus,
  labels, charts and spoken results all follow the choice.
- Speech: the app can read results aloud using your system's voice.
  English works offline for everyone, out of the box. Other languages
  need a one-time offline voice pack: open Windows Settings, then
  Time & Language, then Speech, and install the voice for your
  language; the app picks it up automatically. On a phone it uses the
  phone's built-in voice.
- Calm mode: the "No animation" switch in Settings turns animations
  and decorations off, and the app also honors the Windows
  reduced-motion setting on its own. The fidelity bulbs and the
  finish celebration are separate toggles you can silence too.

## Settings and screens

- Two screens, one engine: the desktop window, and a phone remote
  with its own portrait-friendly layout. The phone never holds your
  files; it is only a remote control.
- Settings cover the shrink target or fidelity target, precision,
  refinement level, processing device, output file naming, phone
  access, tray behavior, speech, language, color theme and motion.
  "Remember my choices" keeps your preferences between sessions, and
  "Copy as command line" hands you the same job as a CLI command.

## Requirements

- Self-contained build: Windows 10 or 11, about 2 GB of free disk
  space. No Python install needed. Internet is only needed to
  download the app.
- From source: Python 3.10 or newer and PyTorch.

## How to use it

1. Open Model Workshop and pick your adapter file.
2. Pick how small you want it (a size) or how good you want it to
   stay (a fidelity target).
3. Look at the numbers before saving: the estimated size, the
   fidelity score and the worst-affected layer.
4. Save. The saved file is re-read and checked before the app tells
   you it is done.

## How to run it

Self-contained build (recommended): download the latest release
from this repository's Releases page, unzip it, and double-click
Model Workshop.exe.

From source, run these two lines from the repository folder:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python ModelWorkshop/model_workshop.py

That opens the browser interface. The Windows desktop app lives in
the "Model Workshop - Tauri" folder and is built with Rust and
Tauri 2.

## Using it from your phone

The app shows a QR code. Scan it with your phone's camera while your
phone is on the same Wi-Fi network as your PC. The phone page is
protected by a one-time token and is not reachable from the internet.
Your files never move to the phone: it is only a remote control, and
all shrinking happens on the PC.

## Privacy

Your model files never leave your computer. The phone interface is
only reachable on your local Wi-Fi network, protected by a one-time
token. It is not reachable from the internet. There are no accounts,
no analytics and no telemetry.

## Troubleshooting

- Windows may say "Windows protected your PC" on first run. Click
  "More info", then "Run anyway". This is normal for apps that are
  not signed with a paid certificate.
- The app starts quietly: it never opens a console window alongside
  the interface. If you ever see one, something outside this build
  started it.
- The app does not start when running from source: check that
  Python 3.10 or newer is installed, and that PyTorch was installed
  with the command above.
- The phone cannot connect: make sure the phone and the PC are on
  the same Wi-Fi network, and use a freshly generated QR code.
- Shrinking feels slow and you expected the GPU: see "Speed and your
  graphics card" above; this build runs on CPU unless a CUDA-capable
  PyTorch is installed.

## What is in each folder

- Model Workshop - Tauri: the Windows desktop app
- Model Workshop - Tauri/design: icon generators, previews and
  backups for every badge iteration
- ModelWorkshop: the engine and the phone-friendly web page
- mw-a11y-test.mjs, mw-cloudwatch-test.mjs, mw-phone-test.mjs:
  automated tests
- MODEL_WORKSHOP_DESIGN_BRIEF.md: the design brief

## Version 3.3 highlights

- Self-contained build: Python and PyTorch are bundled inside the app folder
- Unzip anywhere and run Model Workshop.exe - no setup needed
- Verified end-to-end: real LoRa and LoHa files shrink correctly

## Polish since the 3.3 tag

- The approved v8 badge (blue and white with gold accents) is now the
  icon everywhere: desktop shortcut, window, taskbar and the
  published release zip
- The app launches without a console window; the empty black box is
  gone for good
- The published release zip was rebuilt and re-published with those
  two fixes, structure-verified against the original

## Version 3.2 highlights

- Upload temp-folder size cap and cleanup at startup
- Single-instance guard (prevents two servers from the same folder)
- Faster preset switching with cached estimates
- Fidelity chart shows exact size and error on hover

This is a private repository for now. A license will be chosen
before any public release. Built by Rixyn (github.com/Rixyn-Reboot).