# Model Workshop

Model Workshop makes AI adapter files (LoHa, LoRA, LoKr) smaller
without losing their character — and everything happens on your
computer. Nothing is ever uploaded.

## What it does

- Reads your adapter files layer by layer
- Shrinks them to a size you choose, or to a quality you choose
- Shows exactly what each choice costs, with honest measured
  numbers — never guesses
- Runs on the desktop (Windows), and from your phone too: scan a
  QR code and shrink files over your local Wi-Fi

## How to run it

Self-contained build (recommended): download the latest release
from this repository's Releases page, unzip it, and double-click
Model Workshop.exe. No setup needed.

From source: you need Python 3.10 or newer and PyTorch (the CPU
version is fine), then run these two lines from the repository
folder:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python ModelWorkshop/model_workshop.py

That opens the browser interface. The Windows desktop app lives in
the "Model Workshop - Tauri" folder and is built with Rust and
Tauri 2.

## Speech notes

The app can read its results aloud using your system's voice.

- English works offline for everyone, out of the box.
- Other languages need a one-time offline voice pack: open Windows
  Settings, then Time & Language, then Speech, and install the
  voice for your language. The app picks it up automatically.
- On a phone, it uses the phone's built-in voice.

## Privacy

Your model files never leave your computer. The phone interface is
only reachable on your local Wi-Fi network, protected by a one-time
token. It is not reachable from the internet.

## What is in each folder

- Model Workshop - Tauri — the Windows desktop app
- ModelWorkshop — the engine and the phone-friendly web page
- mw-a11y-test.mjs, mw-cloudwatch-test.mjs, mw-phone-test.mjs —
  automated tests
- MODEL_WORKSHOP_DESIGN_BRIEF.md — the design brief

This is a private repository for now. A license will be chosen
before any public release.