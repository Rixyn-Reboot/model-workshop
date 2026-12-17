#!/usr/bin/env python3
"""Mutation harness for Model Workshop.

Deliberately breaks the engine in 11 ways (design brief section 12) and confirms each
break makes the self-test fail. A mutation that the self-test does NOT catch is reported
as a hole. Each mutation runs in its own process, in-process, by monkey-patching the
module - exactly as a developer's careless edit would do at runtime.

Usage:  python test_mutations.py [name ...]     (no names = all)
Exit code 0 = every mutation was caught, 1 = at least one hole (or a harness error).
"""
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Each entry: (name, description, python code that patches the module `m` then runs the suite).
# The child prints PATCH_OK, then runs m.self_test(); rc != 0 (or a crash) means CAUGHT.
MUTATIONS = {
    "trust_memory": (
        "verification trusts what was written in memory instead of re-reading the saved file",
        """
def _fake(ad, path, manifest, alphas, expected_meta, plan, mode_dtype, runner, deep=True,
          progress=None, cancel=None, lo=0.0, hi=1.0):
    return dict(ok=True, deep=deep, problems=[], layers=len(ad.layers), err_global=0.0,
                err_max=0.0, worst=[], dora_unverified=0, tensors=len(manifest),
                summary="fake verification")
m.verify_saved = _fake
"""),
    "no_dora_lock": (
        "the DoRA/DoHa lock is removed (unsafe reduction without opt-in)",
        """
_orig = m.load_adapter
def _load(src, assume_conv=False, parts=("te", "main"), allow_dora=False):
    ad = _orig(src, assume_conv, parts, allow_dora)
    ad.allow_dora = True  # mutation: pretend the user opted in
    return ad
m.load_adapter = _load
"""),
    "reround_scales": (
        "alpha and dora_scale are re-rounded with the weights instead of kept bit-exact",
        "m.EXACT_SUFFIXES = ()\n"),
    "direct_write": (
        "the result is written straight to the target instead of a temp file + atomic replace",
        "m._temp_path = lambda dst: m.Path(dst)\n"),
    "skew_loha_alpha": (
        "the LoHa scale is skewed (alpha multiplied by 1.5 on write)",
        """
_orig = m.build_layer
def _skew(L, choice, out_dtype, dev, steps):
    out = _orig(L, choice, out_dtype, dev, steps)
    for k in list(out):
        if k.endswith(".alpha"):
            out[k] = out[k] * 1.5
    return out
m.build_layer = _skew
"""),
    "skew_hadamard": (
        "the Hadamard factors are skewed (first half multiplied by 1.5)",
        """
_orig = m.loha_truncate
def _skew(L, prep, d):
    h1, h2 = _orig(L, prep, d)
    return [x * 1.5 for x in h1], h2
m.loha_truncate = _skew
"""),
    "no_oom_fallback": (
        "the GPU out-of-memory fallback is removed (no retry, no CPU fallback)",
        """
def _norun(self, fn, est_bytes=0):
    self.layers += 1
    return fn(self.device)
m.DeviceRunner.run = _norun
"""),
    "ignore_metadata": (
        "metadata handling is ignored (the saved file always gets empty metadata)",
        "m.process_meta = lambda meta, mode, ad, plan: {}\n"),
    "loose_tolerance": (
        "verification tolerances are loosened to meaningless values",
        "import torch as _t\nm.DTYPE_TOL = {_t.float32: 10.0, _t.float16: 10.0, _t.bfloat16: 10.0}\n"),
    "no_original_protection": (
        "the original file is no longer protected from being overwritten",
        "m.os.path.samefile = lambda a, b: False\n"),
    "no_temp_cleanup": (
        "temporary files are never cleaned up",
        "m._remove = lambda p: None\n"),
}

CHILD = '''\
import sys
sys.path.insert(0, {here!r})
import model_workshop as m
try:
{patch}
except BaseException as e:
    print("PATCH_FAILED", type(e).__name__, e)
    sys.exit(2)
print("PATCH_OK")
try:
    rc = m.self_test()
except BaseException as e:
    print("SELFTEST_CRASHED", type(e).__name__, str(e)[:120])
    sys.exit(0)  # a hard crash is still "the suite fails"
print("SELFTEST_RC", rc)
sys.exit(0 if rc != 0 else 1)
'''


def run_one(name):
    desc, patch = MUTATIONS[name]
    code = CHILD.format(here=str(HERE), patch=textwrap.indent(patch, "    "))
    cp = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                        timeout=3600, cwd=str(HERE))
    out = cp.stdout
    if "PATCH_FAILED" in out:
        return name, desc, "HARNESS ERROR", out.strip().splitlines()[-1][:120]
    if "PATCH_OK" not in out:
        return name, desc, "HARNESS ERROR", (out + cp.stderr).strip()[-120:]
    tail = [ln for ln in out.splitlines() if "FAIL" in ln]
    if cp.returncode == 0 and "SELFTEST_RC 0" in out:
        return name, desc, "NOT CAUGHT", "self-test still passed with this mutation"
    return name, desc, "caught", (tail[0].strip()[:110] if tail else (cp.stdout + cp.stderr).strip().splitlines()[-1][:110])


def main():
    names = sys.argv[1:] or list(MUTATIONS)
    unknown = [n for n in names if n not in MUTATIONS]
    if unknown:
        print("unknown mutation(s):", ", ".join(unknown))
        return 2
    results = []
    for n in names:
        print(f"\n=== mutation: {n} ===", flush=True)
        results.append(run_one(n))
        name, desc, verdict, detail = results[-1]
        print(f"  {verdict}: {desc}\n  ({detail})", flush=True)
    holes = [r for r in results if r[2] != "caught"]
    print(f"\nmutations: {len(results) - len(holes)}/{len(results)} caught")
    for r in holes:
        print(f"  HOLE: {r[0]} - {r[1]} ({r[3]})")
    return 1 if holes else 0


if __name__ == "__main__":
    sys.exit(main())