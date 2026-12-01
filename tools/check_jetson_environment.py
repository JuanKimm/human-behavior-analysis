"""Compare a Jetson's current environment with the recorded Nano/NX snapshot.

This tool installs nothing and does not mark the integration as validated.
It uses the standard library; package imports run in an isolated child process.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def run_command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=60)
        return dict(returncode=p.returncode, stdout=p.stdout.strip(), stderr=p.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(returncode=None, stdout="", stderr=str(exc))


def requirements(path):
    pins, vcs = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pin = re.fullmatch(r"([\w.-]+)==([^\s;]+)", line)
        git = re.fullmatch(r"([\w.-]+)\s*@\s*git\+(.+)@([0-9a-f]{40})", line)
        if pin:
            pins[pin[1]] = pin[2]
        elif git:
            vcs[git[1]] = dict(url=git[2], commit=git[3])
        else:
            raise ValueError("Unsupported snapshot entry: " + line)
    return pins, vcs


def package_matches(name, actual, expected):
    # Jetson wheels can carry a local build suffix. Their GPU support is tested below.
    if name in ("torch", "torchvision"):
        return actual.split("+", 1)[0] == expected
    return actual == expected


def snapshot_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def compare_packages(path):
    pins, vcs = requirements(path)
    current, differences = {}, []
    for name, want in pins.items():
        try:
            got = metadata.version(name)
        except metadata.PackageNotFoundError:
            got = None
        current[name] = got
        if got is None or not package_matches(name, got, want):
            differences.append(dict(package=name, expected=want, actual=got))
    for name, want in vcs.items():
        try:
            dist = metadata.distribution(name)
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            got = dict(version=dist.version, commit=direct.get("vcs_info", {}).get("commit_id"))
        except (metadata.PackageNotFoundError, ValueError):
            got = dict(version=None, commit=None)
        current[name] = got
        if got["commit"] != want["commit"]:
            differences.append(dict(package=name, expected=want, actual=got))
    return dict(status="match" if not differences else "mismatch", current=current,
                differences=differences, requirements_file=str(path.name))


def device_kind(model):
    text = model.lower().replace("-", " ")
    if "orin" in text and "nano" in text:
        return "orin-nano"
    if "orin" in text and "nx" in text:
        return "orin-nx"
    return None


def hardware(profile):
    model_path = Path("/proc/device-tree/model")
    try:
        model = model_path.read_text().replace("\x00", "").strip()
    except OSError:
        model = ""
    kind = device_kind(model)
    arch = platform.machine().lower()
    if platform.system() != "Linux" or arch not in ("aarch64", "arm64"):
        status = "mismatch"
    elif kind is None:
        status = "unconfirmed"
    else:
        status = "match" if kind == profile else "mismatch"
    return dict(status=status, requested_profile=profile, detected_profile=kind,
                model=model, architecture=arch, system=platform.system(), kernel=platform.release())


RUNTIME_PROBE = r'''
import importlib, json, os
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_OFFLINE'] = 'true'
out = {'imports': {}, 'errors': []}
for name in ('numpy', 'cv2', 'ultralytics', 'lap', 'sklearn', 'torchreid'):
    try:
        module = importlib.import_module(name)
        out['imports'][name] = str(getattr(module, '__version__', 'import_ok'))
    except Exception as exc:
        out['errors'].append(name + ': ' + str(exc))
try:
    import torch
    out.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda,
               cuda_available=torch.cuda.is_available())
    if not out['cuda_available']:
        raise RuntimeError('torch.cuda.is_available() is False')
    out['gpu_name'] = torch.cuda.get_device_name(0)
    x = torch.ones((16, 16), device='cuda')
    value = (x @ x).sum().item()
    torch.cuda.synchronize()
    if value != 4096.0:
        raise RuntimeError('Unexpected CUDA matrix result: ' + str(value))
    out['cuda_matmul'] = 'passed'
    import torchvision
    from torchvision.ops import nms
    out['torchvision'] = str(torchvision.__version__)
    boxes = torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.]], device='cuda')
    scores = torch.tensor([.9,.8], device='cuda')
    if nms(boxes, scores, .5).cpu().tolist() != [0]:
        raise RuntimeError('Unexpected torchvision CUDA NMS result')
    out['torchvision_cuda_nms'] = 'passed'
except Exception as exc:
    out['errors'].append('GPU runtime: ' + str(exc))
out['status'] = 'passed' if not out['errors'] else 'failed'
print('JETSON_CHECK_JSON=' + json.dumps(out))
'''


def runtime_probe():
    result = run_command([sys.executable, "-c", RUNTIME_PROBE])
    lines = [s for s in result["stdout"].splitlines() if s.startswith("JETSON_CHECK_JSON=")]
    if result["returncode"] != 0 or not lines:
        return dict(status="failed", process=result)
    out = json.loads(lines[-1].split("=", 1)[1])
    if result["stderr"]:
        out["stderr"] = result["stderr"]
    return out


def report(profile, metadata_only=False):
    references = json.loads((ROOT / "environment/jetson_profiles.json").read_text(encoding="utf-8"))
    ref = references["profiles"][profile]
    live = dict(python=platform.python_version())
    try:
        live["os_release"] = platform.freedesktop_os_release()
    except (OSError, AttributeError):
        live["os_release"] = {}
    live["cuda_toolkit_command"] = run_command(["nvcc", "--version"])
    for package in ("nvidia-jetpack", "nvidia-l4t-core"):
        cmd = run_command(["dpkg-query", "-W", "-f=${Version}", package])
        live[package] = cmd["stdout"] if cmd["returncode"] == 0 else None
    runtime = dict(status="not_run") if metadata_only else runtime_probe()
    live["torch_cuda"] = runtime.get("torch_cuda")
    system_differences = [dict(component=k, expected=want, actual=live.get(k))
                          for k, want in ref["system_reference"].items() if live.get(k) != want]
    dependency = run_command([sys.executable, "-m", "pip", "check"])
    dependency["status"] = "passed" if dependency["returncode"] == 0 else "failed"
    packages = compare_packages(ROOT / ref["requirements_file"])
    actual_blob = snapshot_blob(ROOT / ref["requirements_file"])
    provenance = dict(status="match" if actual_blob == ref["source_blob"] else "mismatch",
                      expected_blob=ref["source_blob"], actual_blob=actual_blob)
    board = hardware(profile)
    system_status = ("not_recorded" if not ref["system_reference"] else
                     "match" if not system_differences else "mismatch")
    passed = (provenance["status"] == "match" and packages["status"] == "match" and board["status"] == "match"
              and system_status in ("match", "not_recorded") and runtime["status"] == "passed"
              and dependency["status"] == "passed")
    pc = json.loads((ROOT / "config/module_config.json").read_text(encoding="utf-8"))
    pc_expected = pc["environment_contract"]["required_distribution_versions"]
    pc_differences = [dict(package=k, expected=v, actual=packages["current"].get(k))
                      for k, v in pc_expected.items() if packages["current"].get(k) != v]
    from mtmc_fall.environment import verify_environment
    try:
        integration = dict(status="match", versions=verify_environment())
    except RuntimeError as exc:
        integration = dict(status="mismatch", reason=str(exc))
    return dict(status="checks_passed" if passed else "needs_review", profile=profile,
                recorded_at_utc=datetime.now(timezone.utc).isoformat(), executable=sys.executable,
                source=dict(repository=references["source_repository"], branch=references["source_branch"],
                            commit=references["source_commit"], package_blob=ref["source_blob"]),
                checkout=dict(commit=run_command(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
                              branch=run_command(["git", "-C", str(ROOT), "branch", "--show-current"])),
                hardware=board, packages=packages,
                snapshot_provenance=provenance,
                system_reference=dict(status=system_status, actual=live, differences=system_differences),
                runtime=runtime, pip_check=dependency,
                known_recorded_warning=ref.get("known_recorded_warning"),
                pc_preprocessing_contract=dict(status="match" if not pc_differences else "mismatch",
                                               differences=pc_differences),
                integration_environment_contract=integration,
                integrated_e2e_validated=False,
                note="Matches to a recorded snapshot are not PC/Colab parity or integration approval.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("orin-nano", "orin-nx"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metadata-only", action="store_true", help="Skip package/GPU imports; never marks runtime passed")
    args = parser.parse_args()
    result = report(args.profile, args.metadata_only)
    output = args.output or ROOT / "outputs" / ("environment_" + args.profile + "_" +
                                               datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key in ("snapshot_provenance", "hardware", "packages", "system_reference", "runtime", "pip_check",
                "pc_preprocessing_contract", "integration_environment_contract"):
        item = result[key]
        print(key + ": " + item["status"])
        for difference in item.get("differences", []):
            print("  " + json.dumps(difference, ensure_ascii=False))
        for error in item.get("errors", []):
            print("  " + error)
        if item.get("reason"):
            print("  " + item["reason"])
    if result["pip_check"]["status"] == "failed":
        print(result["pip_check"]["stdout"] or result["pip_check"]["stderr"])
    print("status:", result["status"], "integrated_e2e_validated: False")
    print("report:", output.resolve())
    return 0 if result["status"] == "checks_passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
