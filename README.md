# Model Workshop

*Make AI adapters smaller - and show you exactly what it costs.*

Model Workshop trims AI adapter files and measures, honestly and
exactly, what each trim takes away. Everything happens on your own
computer: nothing is uploaded, nothing is phoned home, nothing is
peeked at.

An adapter - a LoHa, LoRa or LoKr file - is a small add-on that teaches
an AI image model a style, a character or a set of poses. They grow
large over time, which makes them slow to share and slow to load.
Model Workshop reduces them to the size or quality you choose, tells
you precisely what that choice costs, and lets you set the balance
yourself. No guessing and no silent losses: every number on screen is
a measured one, visible before you commit.

Current version: 3.3

## What it does

- Reads adapter files layer by layer
- Reduces them to a size you choose, or to a quality you choose
- Shows what each choice costs, in measured numbers
- Maps every layer so you can see what was kept, reduced or dropped
- Re-reads every saved file and checks it before reporting success
- Offers seven color themes and ten interface languages, with results
  read aloud
- Lets you switch animations and decorations off for a quiet
  interface
- Runs as a desktop app on Windows, and as a phone remote over your
  own Wi-Fi

## The Outputs folder

Shrunk files are saved by default in the "Outputs" folder next to the
app. The release ships with that folder already created and empty,
ready for your first save. As you save, you choose the file name
pattern, whether to replace an existing file or save under a new
number, whether the folder opens when you are done, and whether a
short celebration plays at the end. All of it stays on your machine.

## How it was tested

This build was verified on real files, on real hardware, in more than
one way:

- Real files, real runs. One LoRA went 87.7 MB down to 43.8 MB, and
  one LoHa went 700.2 MB down to 350.0 MB with a measured 0.43%
  error. Every output was re-read and engine-verified before it was
  called a success. Compared side by side against the originals, the
  shrunk files showed no discernible change - the only difference
  spotted was a background flower in one section, for example.
- Two paths tested. The same jobs ran through the system Python and
  through the self-contained bundle that ships inside the release zip;
  both produced verified, re-checked output.
- The complete package was launched and exercised end to end: desktop
  window, engine and phone remote.
- Automated tests cover accessibility, the phone page, and the
  guarantee that nothing ever calls home.
- The engine carries its own checks: GPU-versus-CPU equality,
  resilience to running out of video memory, and honest reporting of
  which device is actually being used.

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

## Themes, languages and speech

- Seven color themes, switchable at any time: Pink Glam, Midnight Glam
  (the default - dark plum with hot pink and gold), Ruby Velvet,
  Peach Fizz, Emerald Salon, Noir Deco and Pearl Deco.
- Ten interface languages: English, Spanish, French, German,
  Portuguese, Italian, Russian, Japanese, Korean and Chinese. Menus,
  charts and spoken results all follow the choice.
- Speech: the app can read results aloud using your system's voice.
  English works offline for everyone, out of the box. Other languages
  need a one-time offline voice pack - install the voice in Windows
  Settings under Time & Language, then Speech, and the app picks it up
  automatically. On a phone it uses the phone's own voice.
- Quiet mode: the "No animation" switch turns animations and
  decorations off, and the app also follows the Windows reduced-motion
  setting. The fidelity bulbs and the finish celebration can each be
  switched off separately.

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

The app shows a QR code. Scan it with your phone's camera while the
phone shares your Wi-Fi. The phone page is protected by a one-time
token and is not reachable from the internet. Your files never move to
the phone; all shrinking happens on the PC, where your files live.

## Privacy

Your model files never leave your computer. The phone interface is
reachable only on your local Wi-Fi, protected by a one-time token, and
is not reachable from the internet. There are no accounts, no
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
- The phone cannot connect? Make sure both devices share the same
  Wi-Fi, and generate a fresh QR code.
- Shrinking feels slow and you expected a GPU? See "How it was
  tested" above: this build runs on CPU unless a CUDA-capable PyTorch
  is installed.

## What is in each folder

- Model Workshop - Tauri: the Windows desktop app
- ModelWorkshop: the engine and the phone-friendly web page
- mw-a11y-test.mjs, mw-cloudwatch-test.mjs, mw-phone-test.mjs:
  automated tests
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

## Version 3.2 highlights

- Upload temp-folder size cap and cleanup at startup
- Single-instance guard (prevents two servers from the same folder)
- Faster preset switching with cached estimates
- Fidelity chart shows exact size and error on hover

Built with care by Rixyn (github.com/Rixyn-Reboot). This repository is
private for now; a license will be chosen before any public release.