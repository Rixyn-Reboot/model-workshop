#!/usr/bin/env python3
"""
Tests for launch.py (the Job B deliverable).

Two halves:
  1. Unit tests for the pure decision functions (build choice, environment paths,
     index URLs) - no network, no installs.
  2. The REAL launcher flow against a small stand-in package instead of PyTorch:
     a hand-built wheel that provides a fake `torch` module. This exercises
     venv creation, pip install, the consent rules and the launch handoff for real,
     without downloading the 200 MB - 2.8 GB PyTorch.

Run:  python test_launch.py
"""
import base64
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [ok]   {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


# --------------------------------------------------------------------- helpers
def make_torch_wheel(path, version="99.0"):
    """A minimal, pip-installable wheel that provides a fake `torch` package."""
    dist = "faketorch-0.dist-info"
    files = {
        "torch/__init__.py": f'__version__ = "{version}"\nMARKER = "stand-in"\n'.encode(),
        f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: faketorch\nVersion: 0\n".encode(),
        f"{dist}/WHEEL": ("Wheel-Version: 1.0\nGenerator: model-workshop-test\n"
                          "Root-Is-Purelib: true\nTag: py3-none-any\n").encode(),
    }
    rec = []
    for name, data in files.items():
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rec.append(f"{name},sha256={h},{len(data)}")
    rec.append(f"{dist}/RECORD,,")
    files[f"{dist}/RECORD"] = ("\n".join(rec) + "\n").encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


APP_SCRIPT = """\
import os, sys
print("APP_RAN", sys.executable)
print("APP_ARGS", " ".join(sys.argv[1:]))
print("APP_LAUNCHER", os.environ.get("MW_LAUNCHER", ""))
"""

# Simulates "the starting Python has no PyTorch, the private environment does":
# the import check passes only for an interpreter inside the test's env directory.
CHECK_CODE = (
    "import os, sys\n"
    "private = os.path.join('env', 'Scripts' if os.name == 'nt' else 'bin')\n"
    "sys.exit(0 if private in sys.executable else 1)\n"
)


def run_launcher(args, tmp, stdin_devnull=True, timeout=600):
    env = dict(os.environ)
    env.update({
        "MW_ENV_DIR": str(tmp / "env"),
        "MW_APP": str(tmp / "app.py"),
        "MW_NO_PAUSE": "1",
        "MW_TORCH_SPEC": str(tmp / "faketorch-0-py3-none-any.whl"),
        "MW_IMPORT_CHECK": CHECK_CODE,
    })
    return subprocess.run([sys.executable, str(HERE / "launch.py")] + args,
                          env=env, capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL if stdin_devnull else None)


# --------------------------------------------------------------------- unit tests
def unit_tests():
    print("\n== unit: build choice ==")
    check("NVIDIA on Windows -> cu128", launch.pick_build(True, "win32") == "cu128")
    check("NVIDIA on Linux -> cu128", launch.pick_build(True, "linux") == "cu128")
    check("NVIDIA on macOS -> cpu (never CUDA)", launch.pick_build(True, "darwin") == "cpu")
    check("no NVIDIA on Windows -> cpu", launch.pick_build(False, "win32") == "cpu")
    check("no NVIDIA on macOS -> cpu", launch.pick_build(False, "darwin") == "cpu")
    real_plat = sys.platform
    try:
        sys.platform = "darwin"
        check("has_nvidia is always False on macOS", launch.has_nvidia() is False)
    finally:
        sys.platform = real_plat

    print("\n== unit: environment paths ==")
    old = {k: os.environ.get(k) for k in ("MW_ENV_DIR", "LOCALAPPDATA", "XDG_DATA_HOME")}
    try:
        os.environ["MW_ENV_DIR"] = "Z:\\custom\\env"
        check("MW_ENV_DIR overrides everything", str(launch.env_dir()) == "Z:\\custom\\env")
        del os.environ["MW_ENV_DIR"]

        os.environ["LOCALAPPDATA"] = "C:\\Users\\test\\AppData\\Local"
        real_plat = sys.platform
        try:
            sys.platform = "win32"
            check("Windows default under %LOCALAPPDATA%",
                  str(launch.env_dir()) == "C:\\Users\\test\\AppData\\Local\\ModelWorkshop\\env")
            sys.platform = "darwin"
            check("macOS default under ~/Library/Application Support",
                  "ModelWorkshop" in str(launch.env_dir()) and "env" in str(launch.env_dir()).split(os.sep)[-1])
            sys.platform = "linux"
            os.environ["XDG_DATA_HOME"] = "/home/test/.local/share"
            check("Linux default under $XDG_DATA_HOME",
                  str(launch.env_dir()).replace("\\", "/") == "/home/test/.local/share/ModelWorkshop/env")
            del os.environ["XDG_DATA_HOME"]
            check("Linux fallback under ~/.local/share",
                  str(launch.env_dir()).endswith(os.path.join(".local", "share", "ModelWorkshop", "env"))
                  or str(launch.env_dir()).endswith(os.path.join(".local/share", "ModelWorkshop", "env")))
        finally:
            sys.platform = real_plat
        check("env_python is Scripts/python.exe on Windows",
              launch.env_python().name == "python.exe")  # this machine is Windows
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print("\n== unit: index URLs and specs ==")
    old_url = os.environ.get("MW_INDEX_URL")
    old_spec = os.environ.get("MW_TORCH_SPEC")
    try:
        os.environ.pop("MW_INDEX_URL", None)
        check("default index is the PyTorch wheel index",
              launch.index_url("cu128") == "https://download.pytorch.org/whl/cu128")
        os.environ["MW_INDEX_URL"] = "https://mirror.example.com/pytorch"
        check("MW_INDEX_URL replaces the default index",
              launch.index_url("cpu") == "https://mirror.example.com/pytorch/cpu")
        os.environ["MW_INDEX_URL"] = ""
        check("empty MW_INDEX_URL means the default index",
              launch.index_url("cpu") == "https://download.pytorch.org/whl/cpu")
        os.environ.pop("MW_TORCH_SPEC", None)
        check("default spec is torch", launch.torch_spec("cpu") == "torch")
        os.environ["MW_TORCH_SPEC"] = "C:\\stand-in.whl"
        check("MW_TORCH_SPEC swaps in a stand-in package", launch.torch_spec("cpu") == "C:\\stand-in.whl")
    finally:
        for k, v in (("MW_INDEX_URL", old_url), ("MW_TORCH_SPEC", old_spec)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print("\n== unit: torch_usable is a safe child-process check ==")
    check("a working interpreter with torch -> usable", launch.torch_usable(sys.executable) is True)
    check("a missing interpreter -> not usable", not launch.torch_usable("Z:\\no\\such\\python.exe"))
    # A broken torch installation can raise OSError at import time. The check runs in a
    # child process, so that failure must count as 'not usable' instead of crashing us.
    old_check = os.environ.get("MW_IMPORT_CHECK")
    try:
        os.environ["MW_IMPORT_CHECK"] = "import torch; raise OSError('simulated broken torch')"
        check("import raising OSError -> not usable, no crash", launch.torch_usable(sys.executable) is False)
        os.environ["MW_IMPORT_CHECK"] = "import sys; sys.exit(3)"
        check("import exiting non-zero -> not usable", launch.torch_usable(sys.executable) is False)
    finally:
        if old_check is None:
            os.environ.pop("MW_IMPORT_CHECK", None)
        else:
            os.environ["MW_IMPORT_CHECK"] = old_check


# --------------------------------------------------------------------- flow tests
def flow_tests():
    print("\n== flow: refusal without consent (non-interactive) ==")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "app.py").write_text(APP_SCRIPT)
        make_torch_wheel(td / "faketorch-0-py3-none-any.whl")
        r = run_launcher([], td)
        check("non-interactive without --yes refuses (exit 1)", r.returncode == 1, f"rc={r.returncode}")
        check("refusal installs nothing (no environment)", not (td / "env").exists())
        check("refusal explains what to do", "Nothing was installed" in r.stdout)
        check("refusal does not run the app", "APP_RAN" not in r.stdout)

        print("\n== flow: first run installs and launches ==")
        r = run_launcher(["--yes"], td)
        check("first run succeeds", r.returncode == 0, r.stdout[-400:] + r.stderr[-400:])
        check("the app was launched", "APP_RAN" in r.stdout)
        check("the app sees MW_LAUNCHER=1", "APP_LAUNCHER 1" in r.stdout)
        check("the private environment exists", (td / "env").exists())
        ep = str(td / "env" / ("Scripts" if sys.platform == "win32" else "bin") /
               ("python.exe" if sys.platform == "win32" else "python"))
        cp = subprocess.run([ep, "-c", "import torch; print(torch.__version__, torch.MARKER)"],
                            capture_output=True, text=True)
        check("the stand-in torch is importable in the private env",
              cp.returncode == 0 and "99.0 stand-in" in cp.stdout, cp.stdout + cp.stderr)

        print("\n== flow: arguments are forwarded to the app ==")
        r = run_launcher(["--yes", "my_file.safetensors", "--size-pct", "50"], td)
        check("app received the file and flags", "APP_ARGS my_file.safetensors --size-pct 50" in r.stdout,
              r.stdout[-300:])

        print("\n== flow: second launch does not reinstall ==")
        torch_dir = subprocess.run([ep, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"],
                                   capture_output=True, text=True).stdout.strip()
        marker = Path(torch_dir) / "__init__.py"
        if marker.exists():
            marker.write_text(marker.read_text() + "\n# SECOND_RUN_MARKER\n")
        r = run_launcher(["--yes"], td)
        check("second launch succeeds", r.returncode == 0, r.stdout[-300:])
        still = marker.exists() and "SECOND_RUN_MARKER" in marker.read_text()
        check("the environment was not rebuilt (marker survived)", still)

        print("\n== flow: --reset-env deletes the private environment ==")
        r = run_launcher(["--reset-env"], td)
        check("reset succeeds", r.returncode == 0, r.stdout[-200:])
        check("the environment directory is gone", not (td / "env").exists())

        print("\n== flow: --dry-run changes nothing and launches nothing ==")
        r = run_launcher(["--dry-run"], td)
        check("dry run succeeds", r.returncode == 0, r.stdout[-200:])
        check("dry run prints a plan", "Dry run" in r.stdout)
        check("dry run created no environment", not (td / "env").exists())
        check("dry run did not launch the app", "APP_RAN" not in r.stdout)

        print("\n== flow: --env-info reports ==")
        r = run_launcher(["--env-info"], td)
        check("env-info succeeds", r.returncode == 0, r.stdout[-200:])
        check("env-info names the environment path", str(td / "env") in r.stdout)

    print("\n== flow: direct use when the starting Python already has PyTorch ==")
    try:
        import torch  # noqa: F401
        have_torch = True
    except Exception:
        have_torch = False
    if not have_torch:
        print("  [skip] the starting Python has no PyTorch; cannot test the direct-use path")
        return
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "app.py").write_text(APP_SCRIPT)
        make_torch_wheel(td / "faketorch-0-py3-none-any.whl")
        env = dict(os.environ)
        env.update({"MW_ENV_DIR": str(td / "env"), "MW_APP": str(td / "app.py"), "MW_NO_PAUSE": "1"})
        r = subprocess.run([sys.executable, str(HERE / "launch.py")], env=env,
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
        check("launches without any consent when PyTorch is present", r.returncode == 0,
              r.stdout[-300:] + r.stderr[-300:])
        check("the app ran under the starting Python (no venv)", f"APP_RAN {sys.executable}" in r.stdout,
              r.stdout[-300:])
        check("no private environment was created", not (td / "env").exists())


def main():
    unit_tests()
    flow_tests()
    print(f"\nlauncher tests: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())