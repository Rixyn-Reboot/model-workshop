Model Workshop 3.2
==================
Compress and optimise model adapters (.safetensors): LoRA, LoHa, LoKr, DoRA and DoHa.
Everything runs on your own computer: nothing is uploaded, no account, no internet needed after install.

START
  Windows : double-click  "Start Model Workshop.bat"
  macOS   : double-click  "Start Model Workshop.command"   (first time: right-click > Open)
  Linux   : ./start.sh
All of these go through launch.py, which sets up PyTorch on first run. A browser tab opens with the app
(one screen, no scrolling). Close the console window, or press Quit, to stop.
Windows: "Check GPU.bat" tells you exactly what PyTorch can see of your graphics card;
         "Install GPU support.bat" clean-installs the CUDA build at any time.

FIRST RUN
Python 3.9+ (from python.org) is the ONLY prerequisite - no pip installs needed by you. On first start the
launcher offers to install PyTorch, the single package the app needs, into a private environment under
your user profile, and starts the app from it. Nothing is installed without your consent, and your own
Python installation is never touched.
  * NVIDIA card (e.g. RTX 5060 Ti, RTX 40/30 series)? The launcher picks the CUDA 12.8 build (~2.8 GB)
    automatically. RTX 50-series (Blackwell) cards need PyTorch built for CUDA 12.8 (cu128); the plain
    `pip install torch` on Windows installs a CPU-only build, which cannot use your GPU.
  * No GPU / just trying it? The launcher picks the small CPU build (~200 MB).
  * Already have PyTorch where the app starts? The launcher uses it directly and creates nothing.
  * Prefer installing it yourself?   pip install torch   (plus --index-url
    https://download.pytorch.org/whl/cu128 for an NVIDIA card).
  * Launcher options:   python launch.py --env-info      what the launcher sees
                        python launch.py --install-cuda / --install-cpu    clean reinstall privately
                        python launch.py --reset-env     delete the private environment
                        python launch.py --dry-run       show the plan, change nothing
                        python launch.py --yes           never ask (shortcuts, scripts)
"auto" uses the GPU only when it really works; choosing CUDA manually when it cannot work is an error with
instructions, never a silent CPU run. You can always pick CPU or a specific GPU in Options > Device.

THE SCREEN
  Left    Your file: Browse, paste a path, or a recent file. Switch the text encoder / main model on or off.
  Middle  Preview: quick-size pills show the fidelity each size keeps. The chart plots fidelity against size for both
          formats; its axis is a tape measure (click or drag). Hover near a curve to read the exact size % / error %
          at that point. Bulbs light up with fidelity. The layer map shows
          every layer as a sequin (brighter = more kept, hollow = dropped, ring colour = error); hover for details.
  Right   Shrink: amount, format, precision, save location. A receipt shows the result measured on the SAVED file.
  Cog     Look (themes, colour wheel, text size, language, effects) and Options (quality boost, metadata, file-name
          template, if-exists behaviour, verification, DoRA opt-in, device + GPU report, command-line copy ...).
  Keys    O open, Ctrl+Enter shrink, Left/Right size, 1-9 quick sizes, T theme, comma settings, ? help.

HOW A RESULT IS MADE SAFE
  1. The result is written to a temporary file next to the target (never over the original).
  2. That file is closed, re-opened from disk and checked: every tensor present, shape and precision as intended, no
     NaN/Inf, passthrough tensors and DoRA magnitude vectors bit-identical, metadata as written, and every layer rebuilt
     from the saved tensors and compared with the original weights (overall and worst-layer error).
  3. Only if all checks pass is the file moved into place (atomically). A failed check, a crash, a cancel or a full disk
     leaves no output and no temporary file, and an earlier output with the same name is untouched.
  4. The original file is never modified, and the app refuses an output path that would replace it.

SUPPORT TABLE
  Fully supported (verified from the saved file)
    LoHa, standard      -> smaller LoHa, or LoRA
    LoHa, Tucker conv   -> smaller LoHa (HOSVD), or LoRA
    LoRA / DyLoRA       -> SVD rank reduction (standard, conv, Tucker-LoRA input)
    LoKr                -> rank reduction of the second factor
    Precision fp16 / bf16 / fp32 / same as source (per tensor), metadata keep / light / none
  Limited
    DoRA / DoHa         -> kept EXACTLY by default (see below). Reduction is an explicit, unsafe opt-in.
    Plain conv LoHa -> LoRA needs the kernel size, which files do not store: off by default
                       (Options > "assume standard Stable Diffusion conv sizes" turns it on).
    IA3, OFT/BOFT, full diffs, PEFT-style LoRA -> not recognised as shrinkable: precision only.
    GPU: implemented and unit-tested with simulated failures; see TEST_REPORT.txt for what was and was not run on real hardware.

DoRA / DoHa: WHAT IS TRUE AND WHAT IS NOT CLAIMED
  The effective weight of a DoRA layer is  W' = m * (W0 + dW) / ||W0 + dW||  (per output row, m = dora_scale).
  The row norm depends on the BASE weights W0, which are not in the adapter file. The same error in dW can change the
  final weights by anywhere from ~0.01% to several percent depending only on W0 (see TEST_REPORT.txt). So a fidelity
  number computed from the file alone would be misleading, and no formula is invented. Therefore:
    * DoRA/DoHa layers are copied exactly (weights and dora_scale bit-identical; only your chosen precision applies).
    * The size budget is spent on the other layers; if DoRA layers prevent reaching the target, the app says so.
    * Options > "Allow rank reduction of DoRA / DoHa layers (unsafe)" enables reduction. The reported fidelity then
      covers the weight change only, and every result and receipt carries a warning. dora_scale is still never changed.

OTHER HONEST NOTES
  * "Fidelity" = 1 minus the relative error of the weight change, measured on the saved file. A strong guide, not a
    promise about image quality: always test a shrunk file.
  * Which format is closer (smaller LoHa or LoRA) depends on your file, which is why Auto exists.
  * "Quality boost" is slow on a CPU and usually gains very little. Off by default.
  * Translations cover the interface; technical log messages stay in English.

COMMAND LINE
launch.py forwards every argument to the app (and guarantees PyTorch is available):
    python launch.py my_file.safetensors --size-pct 50
    python launch.py my_file.safetensors --max-error-pct 3 --format auto --device cuda
    python launch.py my_file.safetensors --precision-only --name-template "{name}-fp16"
    python launch.py my_file.safetensors --analyze
    python launch.py --gpu-info                  graphics card report with the exact fix command
    python launch.py --self-test                 maths, saved-file verification, fault injection, safety rules
You can also call model_workshop.py directly if you manage your own PyTorch.

TROUBLESHOOTING
  * Window closes instantly: run the launcher from a terminal to read the message.
  * "DLL" error on Windows: install the Microsoft Visual C++ Redistributable (https://aka.ms/vs/17/release/vc_redist.x64.exe).
  * "Model Workshop is ALREADY RUNNING from this folder": close the other window first, or add --force to run two copies.
  * On failure, model_workshop_error.txt is saved next to the script with the details.

OLD VERSIONS
  Known-working snapshots of earlier versions are frozen in ..\versions\ (never deleted or overwritten).
  See ..\versions\README.txt for exactly how to launch or restore any of them.
