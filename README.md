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
- Runs on the desktop (Windows), and from your phone too: scan a
  QR code and shrink files over your local Wi-Fi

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

## Speech notes

The app can read its results aloud using your system's voice.

- English works offline for everyone, out of the box.
- Other languages need a one-time offline voice pack: open Windows
  Settings, then Time & Language, then Speech, and install the voice
  for your language. The app picks it up automatically.
- On a phone, it uses the phone's built-in voice.

## Privacy

Your model files never leave your computer. The phone interface is
only reachable on your local Wi-Fi network, protected by a one-time
token. It is not reachable from the internet. There are no accounts,
no analytics and no telemetry.

## Troubleshooting

- Windows may say "Windows protected your PC" on first run. Click
  "More info", then "Run anyway". This is normal for apps that are
  not signed with a paid certificate.
- The app does not start when running from source: check that
  Python 3.10 or newer is installed, and that PyTorch was installed
  with the command above.
- The phone cannot connect: make sure the phone and the PC are on
  the same Wi-Fi network, and use a freshly generated QR code.

## What is in each folder

- Model Workshop - Tauri: the Windows desktop app
- ModelWorkshop: the engine and the phone-friendly web page
- mw-a11y-test.mjs, mw-cloudwatch-test.mjs, mw-phone-test.mjs:
  automated tests
- MODEL_WORKSHOP_DESIGN_BRIEF.md: the design brief

## Version 3.3 highlights

- Self-contained build: Python and PyTorch are bundled inside the app folder
- Unzip anywhere and run Model Workshop.exe - no setup needed
- Verified end-to-end: real LoRa and LoHa files shrink correctly

## Version 3.2 highlights

- Upload temp-folder size cap and cleanup at startup
- Single-instance guard (prevents two servers from the same folder)
- Faster preset switching with cached estimates
- Fidelity chart shows exact size and error on hover

This is a private repository for now. A license will be chosen
before any public release. Built by Rixyn (github.com/Rixyn-Reboot).