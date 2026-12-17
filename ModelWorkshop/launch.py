#!/usr/bin/env python3
"""
Model Workshop launcher.

Python 3.9+ is the ONLY thing you need on your computer. This launcher installs PyTorch
(the single dependency) into a private environment under your user profile, then starts
the app from it. Nothing is ever installed without your consent.

    python launch.py                 install PyTorch if needed, then start the app
    python launch.py --install-cuda  clean-install the CUDA 12.8 (NVIDIA) build privately
    python launch.py --install-cpu   clean-install the small CPU build privately
    python launch.py --env-info      show what the launcher sees (environment, build choice)
    python launch.py --reset-env     delete the private environment
    python launch.py --dry-run       show what would happen, change nothing
    python launch.py --yes           never ask (for shortcuts and scripts)

Every other argument is forwarded to the app, e.g.:
    python launch.py my_file.safetensors --size-pct 50
    python launch.py --gpu-info

The private environment lives in:
    Windows  %LOCALAPPDATA%\\ModelWorkshop\\env
    macOS    ~/Library/Application Support/ModelWorkshop/env
    Linux    $XDG_DATA_HOME/ModelWorkshop/env  or  ~/.local/share/ModelWorkshop/env
Your own Python installation is never modified.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_SCRIPT = "model_workshop.py"
BUILD_MB = {"cu128": 2800, "cpu": 200}  # rough download sizes, shown to the user


# --------------------------------------------------------------------- environment
def env_dir():
    """Where the private environment lives. MW_ENV_DIR overrides it (used by the tests)."""
    override = os.environ.get("MW_ENV_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ModelWorkshop" / "env"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ModelWorkshop" / "env"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "ModelWorkshop" / "env"


def env_python():
    d = env_dir()
    if sys.platform == "win32":
        return d / "Scripts" / "python.exe"
    return d / "bin" / "python"


def torch_usable(python):
    """True only if this interpreter can really import torch. The check runs in a child
    process, so a broken install - which can raise OSError at import time - counts as
    'not usable' instead of crashing the launcher."""
    try:
        if not Path(python).exists():
            return False
        cp = subprocess.run([str(python), "-c", os.environ.get("MW_IMPORT_CHECK", "import torch")],
                            capture_output=True, timeout=300)
        return cp.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def torch_version(python):
    try:
        cp = subprocess.run([str(python), "-c", "import torch; print(torch.__version__)"],
                            capture_output=True, text=True, timeout=300)
        return cp.stdout.strip() if cp.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------- build choice
def has_nvidia():
    if sys.platform == "darwin":
        return False  # macOS never gets CUDA
    return shutil.which("nvidia-smi") is not None


def pick_build(nvidia, plat):
    """Pure, tested: which PyTorch build to install. NVIDIA on Windows/Linux gets the
    CUDA 12.8 build (~2.8 GB); everything else gets the small CPU build (~200 MB)."""
    if nvidia and plat in ("win32", "linux"):
        return "cu128"
    return "cpu"


def index_url(build):
    """The pip index for a build. MW_INDEX_URL replaces the default index (a mirror);
    empty means the default."""
    mirror = os.environ.get("MW_INDEX_URL", "").strip()
    base = mirror or "https://download.pytorch.org/whl"
    return base.rstrip("/") + "/" + build


def torch_spec(build):
    """What pip installs: the real torch by default. MW_TORCH_SPEC is a test hook that
    swaps in a stand-in package instead of downloading PyTorch."""
    return os.environ.get("MW_TORCH_SPEC", "").strip() or "torch"


# --------------------------------------------------------------------- actions
def create_env(ed):
    ed.mkdir(parents=True, exist_ok=True)
    print(f"Creating the private environment in {ed} ...")
    rc = subprocess.call([sys.executable, "-m", "venv", str(ed)])
    return rc == 0 and env_python().exists()


def install_torch(build):
    ep = env_python()
    spec = torch_spec(build)
    if spec == "torch":
        url = index_url(build)
        print(f"Installing the {build} build of PyTorch (~{BUILD_MB.get(build, '?')} MB) from {url} ...")
        cmd = [str(ep), "-m", "pip", "install", "torch", "--index-url", url]
    else:
        print(f"Installing PyTorch from: {spec}")
        cmd = [str(ep), "-m", "pip", "install", spec]
    print("This happens once, only if PyTorch is missing. Your own Python is never touched.")
    return subprocess.call(cmd) == 0


def assume_yes():
    return os.environ.get("MW_ASSUME_YES", "").strip().lower() in ("1", "true", "yes")


def interactive():
    return bool(sys.stdin and sys.stdin.isatty()) and not os.environ.get("MW_NO_PAUSE")


def fail(msg):
    print("\n" + msg)
    sys.exit(1)


# --------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="launch.py",
        description="Model Workshop launcher: installs PyTorch privately if needed, then starts the app.")
    ap.add_argument("--install-cuda", action="store_true",
                    help="clean-install the CUDA 12.8 (NVIDIA) build of PyTorch into the private environment")
    ap.add_argument("--install-cpu", action="store_true",
                    help="clean-install the CPU build of PyTorch into the private environment")
    ap.add_argument("--env-info", action="store_true", help="show what the launcher sees and exit")
    ap.add_argument("--reset-env", action="store_true", help="delete the private environment and exit")
    ap.add_argument("--yes", action="store_true", help="do not ask for consent to install")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    args, app_args = ap.parse_known_args(argv)

    ed, ep = env_dir(), env_python()

    if args.reset_env:
        if ed.exists():
            shutil.rmtree(ed, ignore_errors=True)
            print(f"Removed the private environment: {ed}")
        else:
            print(f"No private environment to remove: {ed}")
        return 0

    if args.env_info:
        build = pick_build(has_nvidia(), sys.platform)
        print(f"Python this launcher runs on : {sys.executable} ({platform.python_version()})")
        print(f"Private environment          : {ed}" + ("  (exists)" if ed.exists() else "  (not created yet)"))
        print(f"PyTorch in private environment: " + (f"usable ({torch_version(ep)})" if torch_usable(ep) else "not usable"))
        print(f"PyTorch in this Python        : " + (f"usable ({torch_version(sys.executable)})"
                                                    if torch_usable(sys.executable) else "not usable"))
        print(f"NVIDIA GPU found              : {has_nvidia()}")
        print(f"Build it would choose         : {build} (~{BUILD_MB.get(build, '?')} MB)")
        if ep.exists() and torch_usable(ep):
            print(f"App would run with            : {ep}")
        elif torch_usable(sys.executable):
            print("App would run with            : the Python you started (it already has PyTorch)")
        else:
            print("App would run with            : the private environment (after installing PyTorch there)")
        return 0

    force = "cu128" if args.install_cuda else ("cpu" if args.install_cpu else None)

    if force:
        if args.dry_run:
            print(f"Dry run: would delete {ed} (if present), install the {force} build there, then start the app.")
            return 0
        if ed.exists():
            print(f"Removing the old environment at {ed} ...")
            shutil.rmtree(ed, ignore_errors=True)
        if not create_env(ed):
            fail("Could not create the private environment. See the messages above.")
        if not install_torch(force) or not torch_usable(ep):
            fail("Could not install PyTorch. See the pip message above.")
        python = ep
    else:
        build = pick_build(has_nvidia(), sys.platform)
        if args.dry_run:
            if ep.exists() and torch_usable(ep):
                print(f"Dry run: PyTorch is ready in the private environment; would start the app from {ep}.")
            elif torch_usable(sys.executable):
                print("Dry run: the Python you started already has PyTorch; "
                      "would start the app directly, installing nothing.")
            else:
                print(f"Dry run: would create {ed}, install the {build} build of PyTorch "
                      f"(~{BUILD_MB.get(build, '?')} MB)"
                      + (" (an NVIDIA GPU was found)" if build == "cu128" else "")
                      + ", then start the app from it.")
            return 0
        if ep.exists() and torch_usable(ep):
            python = ep  # 1. the private environment first, when it has PyTorch
        elif torch_usable(sys.executable):
            python = sys.executable  # direct use: the Python you started already has PyTorch
        else:
            print("PyTorch is not installed yet. The plan:")
            print(f"  * create a private environment in {ed}")
            print(f"  * install the {build} build of PyTorch there (~{BUILD_MB.get(build, '?')} MB)"
                  + (" (an NVIDIA GPU was found)" if build == "cu128" else ""))
            print("  * start the app from it. Your own Python installation is never touched.")
            if not (args.yes or assume_yes()):
                if not interactive():
                    print("\nNothing was installed. Run this again in a terminal to be asked,")
                    print("or use --yes to accept the plan non-interactively.")
                    return 1
                try:
                    ans = input("\nInstall PyTorch into the private environment now? [Y/n] ").strip().lower()
                except (EOFError, OSError):
                    ans = "n"
                if ans not in ("", "y", "yes"):
                    print("Nothing was installed. Either run this launcher again and answer yes,")
                    print("or install PyTorch yourself with:  pip install torch")
                    return 1
            if not create_env(ed):
                fail("Could not create the private environment. See the messages above.")
            if not install_torch(build) or not torch_usable(ep):
                fail("Could not install PyTorch. See the pip message above.")
            python = ep

    app = os.environ.get("MW_APP", "").strip() or str(HERE / APP_SCRIPT)
    env = dict(os.environ)
    env["MW_LAUNCHER"] = "1"
    print(f"\nStarting Model Workshop ...\n")
    return subprocess.run([str(python), app] + app_args, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())