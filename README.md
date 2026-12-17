# Model Workshop

*Make AI adapters smaller - and show you exactly what it costs.*

Model Workshop trims AI adapter files and measures, honestly and
exactly, what each trim takes away. Every part of that work happens on
your own computer. Nothing is uploaded, nothing is phoned home,
nothing is peeked at.

An adapter - a LoHa, LoRa or LoKr file - is a little add-on that
teaches an AI image model a style, a character or a set of poses.
Adapters tend to grow fat: large, slow to share, slow to load. Model
Workshop trims them with a careful hand, measures exactly what the
trim costs in quality, and lets you choose the balance yourself. No
guesses, no silent losses - just honest numbers you can see before you
commit.

Current version: 3.3

## What it does

- Reads your adapter layer by layer, like a bookkeeper with a
  magnifying glass
- Shrinks to a size you choose, or to a quality you choose
- Shows what each choice costs, in measured numbers, never guesses
- Maps every layer so you can see what was kept, reduced or dropped
- Re-reads every saved file and checks it before it dares to say
  "done"
- Comes in seven color themes and ten languages, and can read your
  results aloud
- Animations and decorations you can switch off for quiet days
- Lives on your desktop and on your phone, over your own Wi-Fi

## The Outputs folder

Your shrunk treasures land in the Outputs folder that sits beside the
app. The release arrives with that folder waiting - empty and eager.
As you save, you choose the file name pattern, whether to replace an
old file or start a new number, whether the folder opens when you are
finished, and whether a small celebration plays. All of it stays on
your machine, where it belongs.

## The proof: how this was tested

We like our promises measured, so here is the receipt:

- Real files, real runs. A Grimly LoRA went 87.7 MB down to 43.8 MB.
  A GodChild LoHa went 700.2 MB down to 350.0 MB with a measured
  0.43% error. Every output was re-read and engine-verified before
  anyone was allowed to call it a success.
- Tested twice over: once through the system Python, and once through
  the self-contained bundle that ships inside the release zip. Both
  produced verified, re-read output.
- The whole package was launched and exercised end to end - window,
  engine and phone remote included.
- Automated tests keep watch over the things that matter:
  accessibility, the phone page, and the promise that nothing ever
  calls home.
- The engine keeps its own report card: GPU-versus-CPU equality
  checks, out-of-memory resilience, and device-honesty checks that
  run wherever the hardware allows.

And the hardware truth, told plainly and without embarrassment: the
PyTorch that ships with this build - and the standard Windows install
that most people have - is a CPU-only build, so every run above was
earned on the CPU. The graphics door, however, is built, metered and
waiting. This machine carries an NVIDIA GeForce RTX 5060 Ti with 16
GB of video memory; the engine meters that memory live while you
work, retries and falls back layer by layer should it ever run short,
and refuses to pretend a GPU is working when it is not. To open the
door, run `python launch.py --install-cuda` from source (RTX 50-series
cards want the CUDA 12.8 "cu128" build; the plain Windows PyTorch
install will not see the card). Whenever you are curious,
`python model_workshop.py --gpu-info` prints exactly what PyTorch can
see of your graphics card.

## Look, feel and languages

- Seven color themes, switchable at any moment: Pink Glam, Midnight
  Glam (the default - dark plum with hot pink and gold), Ruby Velvet,
  Peach Fizz, Emerald Salon, Noir Deco and Pearl Deco.
- Ten interface languages: English, Spanish, French, German,
  Portuguese, Italian, Russian, Japanese, Korean and Chinese. Menus,
  charts and spoken words all follow your choice.
- Speech: the app can read results aloud in your language. English
  works offline for everyone, out of the box. Other languages ask for
  a one-time offline voice pack - Windows Settings, Time & Language,
  Speech, install your voice, and the app picks it up. On a phone it
  happily borrows the phone's own voice.
- Calm mode: the "No animation" switch silences animations and
  decorations, the app honors the Windows reduced-motion setting on
  its own, and the fidelity bulbs and the finish celebration each have
  their own silencer.

## Settings and screens

Two screens share one engine: the desktop window, and a phone remote
with a portrait-friendly layout of its own. The phone never holds your
files - it is a remote control, nothing more. Settings cover the
shrink target or fidelity target, precision, refinement, device,
output naming, phone access, tray behavior, speech, language, theme
and motion. "Remember my choices" keeps your preferences between
sessions, and "Copy as command line" hands you the same job as a
command you can paste anywhere.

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
4. Save. The file is re-read and checked before the app says a word.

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
phone shares your Wi-Fi. The phone page is guarded by a one-time token
and is not reachable from the internet. Your files never move to the
phone; the shrinking happens on the PC, where your files live.

## Privacy

Your model files never leave your computer. The phone interface is
reachable only on your local Wi-Fi, guarded by a one-time token, and
is not reachable from the internet. There are no accounts, no
analytics and no telemetry. Nothing to opt out of.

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
- Shrinking feels slow and you expected a GPU? See "The proof" above:
  this build runs on CPU unless a CUDA-capable PyTorch is installed.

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