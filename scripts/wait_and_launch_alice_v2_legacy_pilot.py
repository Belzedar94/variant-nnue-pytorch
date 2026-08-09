"""Wait for the CUDA training lane, run the preflight, and launch Alice once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


SCHEMA = "ALICE_V2_TIED_LEGACY_LAUNCH_MANIFEST_V1"
STATUS_SCHEMA = "ALICE_V2_TIED_LEGACY_LAUNCH_STATUS_V1"


class LaunchError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        target.write(_canonical(value))
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _python_processes() -> list[dict[str, Any]]:
    command = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Select-Object ProcessId,ParentProcessId,CreationDate,Name,CommandLine | "
        "ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        check=True,
        capture_output=True,
        text=True,
    )
    if not completed.stdout.strip():
        return []
    payload = json.loads(completed.stdout)
    return payload if isinstance(payload, list) else [payload]


def _cuda_python_pids() -> set[int]:
    completed = subprocess.run(
        [
            "nvidia-smi.exe",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result: set[int] = set()
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", 1)]
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        if Path(fields[1]).name.lower() == "python.exe":
            result.add(int(fields[0]))
    return result


def _git_state(repository: Path) -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty_paths": dirty}


def _matching(processes: list[dict[str, Any]], needle: str) -> list[dict[str, Any]]:
    lowered = needle.lower()
    return [
        process
        for process in processes
        if lowered in str(process.get("CommandLine") or "").lower()
    ]


def _pid_alive(pid: int) -> bool:
    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 0 }} else {{ exit 1 }}",
        ],
        capture_output=True,
    )
    return completed.returncode == 0


def _acquire_lock(path: Path) -> int | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            existing_pid = int(payload["pid"])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            existing_pid = -1
        if existing_pid > 0 and _pid_alive(existing_pid):
            return None
        stale = path.with_name(path.name + ".stale-" + datetime.now().strftime("%Y%m%d%H%M%S"))
        os.replace(path, stale)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        json.dump({"pid": os.getpid(), "created_at": _now()}, target, sort_keys=True)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    return os.getpid()


def _write_status(path: Path, state: str, **details: object) -> None:
    _atomic_json(
        path,
        {
            "schema": STATUS_SCHEMA,
            "updated_at": _now(),
            "state": state,
            **details,
        },
    )


def _validate_manifest(manifest: dict[str, Any], manifest_path: Path) -> None:
    if manifest.get("schema") != SCHEMA:
        raise LaunchError("launch manifest schema mismatch")
    for key in (
        "repository",
        "expected_commit",
        "status_path",
        "preflight_receipt",
        "training_output",
        "training_log",
        "preflight_command",
        "training_command",
    ):
        if key not in manifest:
            raise LaunchError(f"launch manifest is missing {key}")
    if not isinstance(manifest["preflight_command"], list) or not manifest["preflight_command"]:
        raise LaunchError("preflight command is empty")
    if not isinstance(manifest["training_command"], list) or not manifest["training_command"]:
        raise LaunchError("training command is empty")
    manifest["manifest_path"] = str(manifest_path.resolve())
    manifest["manifest_sha256"] = _sha256(manifest_path)


def wait_and_launch(manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_manifest(manifest, manifest_path)
    repository = Path(manifest["repository"]).resolve()
    status_path = Path(manifest["status_path"]).resolve()
    preflight_receipt = Path(manifest["preflight_receipt"]).resolve()
    training_output = Path(manifest["training_output"]).resolve()
    training_log = Path(manifest["training_log"]).resolve()
    poll_seconds = float(manifest.get("poll_seconds", 2.0))
    stable_polls_required = int(manifest.get("stable_polls", 2))
    if stable_polls_required < 1 or poll_seconds < 0.5:
        raise LaunchError("unsafe watcher polling configuration")

    if (training_output / "receipt.json").is_file():
        result = {"already_complete": True, "receipt": str(training_output / "receipt.json")}
        _write_status(status_path, "already-complete", **result)
        return result

    git = _git_state(repository)
    if git["commit"] != manifest["expected_commit"] or git["dirty_paths"]:
        raise LaunchError(f"trainer checkout is not the sealed clean commit: {git}")

    stable = 0
    last_snapshot: dict[str, object] | None = None
    while True:
        processes = _python_processes()
        alice = _matching(processes, "alice_v2_legacy_train.py")
        if alice:
            result = {"already_running": True, "alice_processes": alice}
            _write_status(status_path, "already-running", **result)
            return result
        horde = _matching(processes, "horde_training_control.py")
        cuda_python = _cuda_python_pids()
        other_cuda = [
            process
            for process in processes
            if int(process.get("ProcessId") or -1) in cuda_python
            and int(process.get("ProcessId") or -1) != os.getpid()
        ]
        lane_free = not horde and not other_cuda
        stable = stable + 1 if lane_free else 0
        snapshot = {
            "stable_free_polls": stable,
            "required_free_polls": stable_polls_required,
            "horde_processes": horde,
            "other_cuda_python_processes": other_cuda,
        }
        if snapshot != last_snapshot:
            _write_status(status_path, "waiting-for-cuda-lane", **snapshot)
            last_snapshot = snapshot
        if stable >= stable_polls_required:
            break
        time.sleep(poll_seconds)

    _write_status(status_path, "running-preflight", manifest_sha256=manifest["manifest_sha256"])
    preflight = subprocess.run(
        [str(value) for value in manifest["preflight_command"]],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    if preflight.returncode != 0 or not preflight_receipt.is_file():
        raise LaunchError(
            "launch preflight failed: "
            + json.dumps(
                {
                    "returncode": preflight.returncode,
                    "stdout_tail": preflight.stdout[-4000:],
                    "stderr_tail": preflight.stderr[-4000:],
                },
                ensure_ascii=True,
            )
        )
    preflight_payload = json.loads(preflight_receipt.read_text(encoding="utf-8"))
    if not preflight_payload.get("passed"):
        raise LaunchError("launch preflight receipt does not pass")

    # A Horde controller may have started while the bounded preflight ran.
    processes = _python_processes()
    horde = _matching(processes, "horde_training_control.py")
    if horde:
        _write_status(
            status_path,
            "horde-raced-preflight",
            horde_processes=horde,
            preflight_receipt=str(preflight_receipt),
            preflight_sha256=_sha256(preflight_receipt),
        )
        return wait_and_launch(manifest_path)

    if training_output.exists() and any(training_output.iterdir()):
        raise LaunchError("training output became non-empty before launch")
    training_output.mkdir(parents=True, exist_ok=True)
    training_log.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NO_WINDOW
        )
    with training_log.open("ab", buffering=0) as log:
        process = subprocess.Popen(
            [str(value) for value in manifest["training_command"]],
            cwd=repository,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            close_fds=True,
        )
    time.sleep(2.0)
    if process.poll() is not None:
        raise LaunchError(f"Alice training exited immediately with code {process.returncode}")
    result = {
        "launched_at": _now(),
        "pid": process.pid,
        "manifest_path": manifest["manifest_path"],
        "manifest_sha256": manifest["manifest_sha256"],
        "preflight_receipt": str(preflight_receipt),
        "preflight_sha256": _sha256(preflight_receipt),
        "training_output": str(training_output),
        "training_log": str(training_log),
        "command": manifest["training_command"],
        "trainer": git,
    }
    _write_status(status_path, "launched", **result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    status_path: Path | None = None
    lock_path: Path | None = None
    lock_owner: int | None = None
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        status_path = Path(manifest["status_path"]).resolve()
        lock_path = status_path.with_name("launch-watcher.lock")
        lock_owner = _acquire_lock(lock_path)
        if lock_owner is None:
            print(json.dumps({"already_watching": True, "lock": str(lock_path)}, indent=2))
            return 0
        result = wait_and_launch(args.manifest)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError, LaunchError) as error:
        if status_path is not None:
            _write_status(status_path, "failed", error=str(error))
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if lock_path is not None and lock_owner == os.getpid() and lock_path.is_file():
            lock_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
