"""Transfer experiment files using the existing authenticated SAM SSH launcher."""

import argparse
import base64
import hashlib
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path, PurePosixPath


REMOTE_ROOT = PurePosixPath("/workspace/sam-polyp-a-20261125")
CHUNK_BYTES = 3 * 256 * 1024
HASH_HEADER = re.compile(rb"SAM_POLYP_SHA256 ([0-9a-f]{64})")


def remote_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if REMOTE_ROOT not in path.parents or ".." in path.parts or any(c in value for c in "\x00\r\n"):
        raise ValueError(f"Expected a file inside {REMOTE_ROOT}")
    return path


def checked_path(path: PurePosixPath) -> tuple[str, str]:
    quoted = shlex.quote(str(path))
    check = (
        f'test "$(realpath -m -- {quoted})" = {quoted} '
        "|| { echo 'Remote path resolves outside the expected location' >&2; exit 1; }; "
    )
    return quoted, check


def ssh_process(command: str, *, stdin: int) -> subprocess.Popen:
    launcher = Path(os.environ["USERPROFILE"]) / ".ssh" / "sam-polyp-a.exe"
    return subprocess.Popen([str(launcher), "--command", command], stdin=stdin, stdout=subprocess.PIPE)


def read_digest(line: bytes) -> str:
    match = HASH_HEADER.fullmatch(line.strip())
    if match is None:
        raise RuntimeError("SSH output did not include the expected SHA-256 confirmation")
    return match.group(1).decode("ascii")


def push(local: Path, remote: PurePosixPath) -> str:
    dest, check = checked_path(remote)
    parent = shlex.quote(str(remote.parent))
    template = shlex.quote(str(remote) + ".part.XXXXXX")
    with local.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        command = (
            f"set -eu; {check}mkdir -p -- {parent}; part=$(mktemp -- {template}); "
            'trap \'rm -f -- "$part"\' EXIT; base64 --decode > "$part"; '
            f'printf "%s  %s\\n" {digest} "$part" | sha256sum --check --status; '
            f'mv -fT -- "$part" {dest}; printf "SAM_POLYP_SHA256 %s\\n" {digest}'
        )
        with ssh_process(command, stdin=subprocess.PIPE) as process:
            try:
                with process.stdin as stream:
                    for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
                        stream.write(base64.b64encode(chunk) + b"\n")
            except BrokenPipeError:
                pass
            process.stdin = None
            output, _ = process.communicate()
            if process.returncode != 0:
                raise RuntimeError(f"Upload rejected by remote command (exit {process.returncode})")
    if read_digest(output) != digest:
        raise RuntimeError("Remote SHA-256 disagrees with the local file")
    return digest


def pull(remote: PurePosixPath, local: Path) -> str:
    source, check = checked_path(remote)
    command = (
        f"set -eu; {check}digest=$(sha256sum -- {source}); digest=${{digest%% *}}; "
        f'printf "SAM_POLYP_SHA256 %s\\n" "$digest"; base64 --wrap=4096 -- {source}'
    )
    local.parent.mkdir(parents=True, exist_ok=True)
    received = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=local.parent, prefix=f".{local.name}.", suffix=".part", delete=False) as handle:
        part = Path(handle.name)
        try:
            with ssh_process(command, stdin=subprocess.DEVNULL) as process:
                try:
                    expected = read_digest(process.stdout.readline(256))
                    for line in process.stdout:
                        chunk = base64.b64decode(line.rstrip(b"\r\n"), validate=True)
                        handle.write(chunk)
                        received.update(chunk)
                except (ValueError, RuntimeError, OSError):
                    process.kill()
                    raise
                if process.wait() != 0:
                    raise RuntimeError(f"Download rejected by remote command (exit {process.returncode})")
            handle.close()
            if received.hexdigest() != expected:
                raise RuntimeError("Local SHA-256 disagrees with the remote file")
            os.replace(part, local)
        finally:
            handle.close()
            part.unlink(missing_ok=True)
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    try:
        if args.action == "push":
            digest = push(Path(args.source), remote_path(args.destination))
        else:
            digest = pull(remote_path(args.source), Path(args.destination))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{digest}  {args.destination}")


if __name__ == "__main__":
    main()
