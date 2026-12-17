# Model Workshop

Shrink LoHa / LoRA / LoKr AI file adapters — smaller files, same character,
**100% on your computer**. Nothing is ever uploaded.

## What it does
- Analyses `.safetensors` adapters (LoHa, LoRA, LoKr) layer by layer
- Shrinks to a target size **or** minimum fidelity, measuring real weight
  error — never guesses
- Per-layer keep/drop map with honest worst-layer reporting
- Desktop app (Windows) plus a phone-friendly web interface: scan a QR
  code and shrink files from your phone over your local Wi-Fi

## Running it
### Self-contained build (recommended)
Download the latest release from this repo's **Releases** page, unzip,
and run `Model Workshop.exe`. No Python install needed.

### From source
Requires Python 3.10+ and PyTorch (CPU is fine):

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
python "ModelWorkshop/model_workshop.py"     # opens the browser interface
```

Desktop shell (Tauri 2 + Rust): open `Model Workshop - Tauri` and run
`cargo tauri dev`, or build with `cargo tauri build`.

## Speech / voice notes
The app can read results aloud using your system's voices:
- **English** works offline out of the box, for everyone.
- **Other languages** need a one-time offline voice pack:
  Windows Settings → Time & Language → Speech (or add the language and
  choose its speech options). The app automatically prefers offline voices.
- **Phone** uses your phone's built-in text-to-speech.

## Privacy
- Model files never leave your computer.
- The phone interface is served over your local Wi-Fi with a one-time
  token; it is not reachable from the internet.

## Repository layout
| Folder | What's inside |
|---|---|
| `Model Workshop - Tauri/` | Desktop app shell (Rust + Tauri 2, embedded desktop UI) |
| `ModelWorkshop/` | The Python engine (`model_workshop.py`) + the phone-friendly web UI |
| `mw-*.mjs` | Test harnesses (speech, accessibility, phone layout) |
| `MODEL_WORKSHOP_DESIGN_BRIEF.md` | Design brief |

## License
Private repository for now — a license will be chosen before any public release.