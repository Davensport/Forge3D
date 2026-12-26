"""Resumable, cancellable local model downloader with SHA-256 and safetensors header verification."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import struct
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal

from forge3d.config.settings import atomic_write_text
from forge3d.core.models import utc_now_iso
from forge3d.models.catalog import LocalModelEntry, ModelFileSpec

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024  # 1 MiB
DISK_SAFETY_MARGIN_BYTES = 1024 * 1024 * 1024  # 1 GiB headroom


class DownloadCancelledError(RuntimeError):
    """Raised when user cancels a model download (partial .part files remain for Resume)."""


@dataclass
class VerificationResult:
    ok: bool
    model_id: str
    message: str
    checked_files: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def compute_sha256(
    path: Path,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    total = path.stat().st_size
    done = 0
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelledError("Verification cancelled.")
            chunk = fh.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
            if progress_cb:
                progress_cb(done, total)
    return h.hexdigest().lower()


def validate_safetensors_header(path: Path) -> tuple[bool, str]:
    """Verify safetensors binary framing (8-byte LE uint64 header length + valid UTF-8 JSON)."""
    try:
        file_size = path.stat().st_size
        if file_size < 16:
            return False, f"File too small to be valid safetensors ({file_size} bytes)."
        with path.open("rb") as fh:
            hdr_len_raw = fh.read(8)
            if len(hdr_len_raw) != 8:
                return False, "Truncated safetensors header length."
            (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
            if hdr_len == 0 or hdr_len > 100 * 1024 * 1024 or (8 + hdr_len) > file_size:
                return False, f"Corrupt safetensors header length ({hdr_len} bytes for file size {file_size})."
            hdr_bytes = fh.read(hdr_len)
            parsed = json.loads(hdr_bytes.decode("utf-8"))
            if not isinstance(parsed, dict) or not parsed:
                return False, "Safetensors header JSON is empty or invalid."
            tensor_keys = [k for k in parsed.keys() if k != "__metadata__"]
            return True, f"Valid safetensors header ({len(tensor_keys)} tensors)."
    except Exception as exc:
        return False, f"Safetensors header check failed: {exc}"


def validate_gguf_header(path: Path) -> tuple[bool, str]:
    """Verify GGUF binary framing (magic bytes 'GGUF' + version uint32 + tensor count uint64)."""
    try:
        file_size = path.stat().st_size
        if file_size < 24:
            return False, f"File too small to be valid GGUF ({file_size} bytes)."
        with path.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                return False, f"Invalid GGUF magic bytes: {magic!r}."
            ver, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if ver not in (2, 3):
                return False, f"Unexpected GGUF version: {ver}."
            return True, f"Valid GGUF v{ver} header ({n_tensors} tensors, {n_kv} kv entries)."
    except Exception as exc:
        return False, f"GGUF header check failed: {exc}"


def verify_model_installation(
    entry: LocalModelEntry,
    models_dir: Path,
    progress_cb: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    write_manifest: bool = True,
) -> VerificationResult:
    """Verify downloaded model files against size, published SHA-256, and safetensors header."""
    target_dir = entry.model_dir(models_dir)
    if not target_dir.exists():
        return VerificationResult(False, entry.model_id, f"Model directory not found: {target_dir}")
    if not entry.files:
        return VerificationResult(False, entry.model_id, "No file manifest registered for this model.")

    checked: list[dict] = []
    errors: list[str] = []

    for spec in entry.files:
        fpath = target_dir / spec.rel_path
        if not fpath.exists():
            if spec.required:
                errors.append(f"Missing required file: {spec.rel_path}")
            continue

        actual_size = fpath.stat().st_size
        rec: dict = {
            "rel_path": spec.rel_path,
            "size_bytes": actual_size,
            "expected_size_bytes": spec.size_bytes,
            "sha256_ok": None,
            "header_ok": None,
        }
        if spec.size_bytes > 0 and actual_size != spec.size_bytes:
            errors.append(
                f"Size mismatch for {spec.rel_path}: got {actual_size:,} bytes, expected {spec.size_bytes:,}."
            )

        if fpath.suffix.lower() == ".safetensors":
            hdr_ok, hdr_msg = validate_safetensors_header(fpath)
            rec["header_ok"] = hdr_ok
            rec["header_msg"] = hdr_msg
            if not hdr_ok:
                errors.append(f"{spec.rel_path}: {hdr_msg}")
        elif fpath.suffix.lower() == ".gguf":
            hdr_ok, hdr_msg = validate_gguf_header(fpath)
            rec["header_ok"] = hdr_ok
            rec["header_msg"] = hdr_msg
            if not hdr_ok:
                errors.append(f"{spec.rel_path}: {hdr_msg}")

        if spec.sha256:
            if progress_cb:
                progress_cb(f"Verifying SHA-256: {spec.rel_path}", 0, actual_size)
            digest = compute_sha256(
                fpath,
                progress_cb=(
                    (lambda d, t, rp=spec.rel_path: progress_cb(f"Verifying SHA-256: {rp}", d, t))
                    if progress_cb
                    else None
                ),
                cancel_event=cancel_event,
            )
            rec["sha256"] = digest
            rec["sha256_ok"] = digest == spec.sha256.lower()
            if not rec["sha256_ok"]:
                errors.append(
                    f"SHA-256 mismatch for {spec.rel_path}: got {digest[:16]}…, expected {spec.sha256[:16]}…."
                )

        checked.append(rec)

    ok = len(errors) == 0
    if ok and write_manifest:
        manifest = {
            "model_id": entry.model_id,
            "version": entry.version,
            "verified": True,
            "verified_at": utc_now_iso(),
            "files": checked,
        }
        atomic_write_text(target_dir / "install_manifest.json", json.dumps(manifest, indent=2), keep_backup=False)
    elif not ok:
        manifest_path = target_dir / "install_manifest.json"
        if manifest_path.exists():
            try:
                manifest_path.unlink()
            except OSError:
                pass

    msg = "All required files verified successfully." if ok else "; ".join(errors)
    return VerificationResult(ok=ok, model_id=entry.model_id, message=msg, checked_files=checked, errors=errors)


def _download_single_file(
    spec: ModelFileSpec,
    dest_path: Path,
    file_progress_cb: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """Download one file atomically via <file>.part supporting HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and (spec.size_bytes == 0 or dest_path.stat().st_size == spec.size_bytes):
        if file_progress_cb:
            sz = dest_path.stat().st_size
            file_progress_cb(sz, sz)
        return

    part_path = dest_path.with_name(dest_path.name + ".part")
    existing = part_path.stat().st_size if part_path.exists() else 0
    if spec.size_bytes > 0 and existing > spec.size_bytes:
        # Stale/oversized partial file — restart cleanly
        part_path.unlink()
        existing = 0

    headers = {"User-Agent": "Forge3D-ModelManager/0.2"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(spec.url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status == 206:
            mode = "ab"
            done = existing
        else:
            mode = "wb"
            done = 0

        total = spec.size_bytes
        if total <= 0:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = done + int(cl)

        with part_path.open(mode) as fh:
            while True:
                if cancel_event and cancel_event.is_set():
                    fh.flush()
                    raise DownloadCancelledError(f"Download cancelled for {spec.rel_path} (partial file saved).")
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if file_progress_cb:
                    file_progress_cb(done, total)
            fh.flush()

    if spec.size_bytes > 0 and part_path.stat().st_size != spec.size_bytes:
        raise RuntimeError(
            f"Incomplete download for {spec.rel_path}: got {part_path.stat().st_size:,} of {spec.size_bytes:,} bytes."
        )
    part_path.replace(dest_path)


def check_free_disk_space(target_dir: Path, required_bytes: int) -> tuple[bool, int]:
    """Return (has_enough_space, free_bytes) checking the nearest existing parent directory."""
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free >= (required_bytes + DISK_SAFETY_MARGIN_BYTES), int(usage.free)


def download_model_files(
    entry: LocalModelEntry,
    models_dir: Path,
    progress_cb: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    verify_after: bool = True,
) -> VerificationResult:
    """Download all files in entry.files with resume support and optional verification."""
    if not entry.files:
        raise ValueError(f"Model '{entry.model_id}' does not have a downloadable file manifest.")

    target_dir = entry.model_dir(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Compute exact remaining bytes for disk check
    already_bytes = 0
    total_bytes = sum(f.size_bytes for f in entry.files)
    for spec in entry.files:
        fp = target_dir / spec.rel_path
        pp = fp.with_name(fp.name + ".part")
        if fp.exists():
            already_bytes += fp.stat().st_size
        elif pp.exists():
            already_bytes += pp.stat().st_size
    remaining = max(0, total_bytes - already_bytes)
    enough, free_bytes = check_free_disk_space(target_dir, remaining)
    if not enough:
        raise RuntimeError(
            f"Insufficient disk space at {target_dir}: need {remaining / (1024**3):.2f} GiB "
            f"(+1 GiB margin), only {free_bytes / (1024**3):.2f} GiB free."
        )

    completed_before = 0
    for spec in entry.files:
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled before next file.")
        dest = target_dir / spec.rel_path
        label = f"Downloading {spec.rel_path}"

        def _on_file_prog(done: int, _ftotal: int, base: int = completed_before, lbl: str = label) -> None:
            if progress_cb:
                progress_cb(lbl, base + done, total_bytes)

        _download_single_file(spec, dest, file_progress_cb=_on_file_prog, cancel_event=cancel_event)
        completed_before += dest.stat().st_size if dest.exists() else spec.size_bytes

    if verify_after:
        return verify_model_installation(
            entry,
            models_dir,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            write_manifest=True,
        )
    return VerificationResult(True, entry.model_id, "Download finished (verification skipped).")


class ModelDownloadWorker(QThread):
    """Background Qt worker for resumable, cancellable model downloads."""

    progress_changed = Signal(str, int, int)  # message, bytes_done, bytes_total
    finished_result = Signal(bool, bool, str)  # ok, cancelled, message

    def __init__(self, entry: LocalModelEntry, models_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.entry = entry
        self.models_dir = models_dir
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = download_model_files(
                self.entry,
                self.models_dir,
                progress_cb=lambda msg, d, t: self.progress_changed.emit(msg, d, t),
                cancel_event=self._cancel_event,
                verify_after=True,
            )
            self.finished_result.emit(res.ok, False, res.message)
        except DownloadCancelledError as exc:
            self.finished_result.emit(False, True, str(exc))
        except Exception as exc:
            logger.exception("Model download failed for %s", self.entry.model_id)
            self.finished_result.emit(False, False, str(exc))
