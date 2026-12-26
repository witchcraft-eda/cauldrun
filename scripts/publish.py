"""Check and publish the Cauldrun workspace to crates.io.

    python3 scripts/publish.py                    # check and dry-run
    python3 scripts/publish.py --publish          # upload using Cargo's credentials
    python3 scripts/publish.py --resume           # preview the remaining crates
    python3 scripts/publish.py --resume --publish # finish the same release

Use --resume only for an interrupted release from the same source revision.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


def _index_url(name):
    lower = name.lower()

    if len(lower) == 1:
        prefix = "1"
    elif len(lower) == 2:
        prefix = "2"
    elif len(lower) == 3:
        prefix = f"3/{lower[0]}"
    else:
        prefix = f"{lower[:2]}/{lower[2:4]}"

    return f"https://index.crates.io/{prefix}/{lower}"


def _fetch_index_entries(name):
    """Fetch sparse index JSON entries for `name`, returning an empty list on 404."""
    request = Request(
        _index_url(name),
        headers={"User-Agent": "cauldrun-release (https://github.com/witchcraft-eda/cauldrun)"},
    )

    try:
        with urlopen(request, timeout=30) as response:
            return [json.loads(line) for line in response if line.strip()]
    except HTTPError as error:
        if error.code == 404:
            return []
        raise


def published(name, version):
    """Check the exact version in the crates.io sparse index, including yanks."""
    for entry in _fetch_index_entries(name):
        if entry["vers"] == version:
            if entry["yanked"]:
                raise RuntimeError(f"{name} {version} was yanked. Choose a new version.")
            return True

    return False


def is_crates_io_publishable(package):
    """Return True if the package allows publishing to crates.io."""
    target_registries = package.get("publish")
    return target_registries is None or "crates-io" in target_registries


def ensure_clean_worktree():
    """Refuse live uploads from a dirty git working tree."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if status.strip():
        raise RuntimeError(
            "Git working tree has uncommitted changes. Commit or stash before --publish."
        )


def cargo(*args, **kwargs):
    print("+ cargo", *args, flush=True)
    subprocess.run(["cargo", *args], cwd=ROOT, check=True, **kwargs)


def check_workspace(package_names):
    fmt_args = ["fmt", "--check"]
    for name in package_names:
        fmt_args.extend(["-p", name])

    cargo(*fmt_args)
    cargo("clippy", "--workspace", "--all-targets", "--all-features", "--", "-D", "warnings")
    cargo("test", "-p", "cauldrun", "--no-default-features")
    cargo("test", "--workspace")
    cargo("test", "--workspace", "--all-features")

    env = os.environ.copy()
    env["RUSTDOCFLAGS"] = (env.get("RUSTDOCFLAGS", "") + " -D warnings").strip()
    cargo("doc", "--no-deps", "--workspace", "--all-features", env=env)


def release(*, publish, resume):
    if publish:
        ensure_clean_worktree()

    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ROOT
        )
    )
    args = ["publish", "--workspace", "--registry", "crates-io", "--all-features"]
    if not publish:
        args.extend(["--dry-run", "--allow-dirty"])

    pending = []
    for package in metadata["packages"]:
        if not is_crates_io_publishable(package):
            continue

        name, version = package["name"], package["version"]
        if resume and published(name, version):
            print(f"Skipping {name} {version} (already published)", flush=True)
            args.extend(["--exclude", name])
        else:
            pending.append(f"{name} {version}")

    if not pending:
        print("No packages left to publish.")
        return

    mode = "Publish" if publish else "Dry run"
    print(f"{mode} on crates.io", *pending, sep="\n  ", flush=True)
    check_workspace([pkg["name"] for pkg in metadata["packages"]])

    verify_target_dir = ROOT / "target" / "publish-verify"
    shutil.rmtree(verify_target_dir, ignore_errors=True)

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    registry_src = cargo_home / "registry" / "src"
    if registry_src.is_dir():
        for entry in registry_src.glob("-*/cauldrun-*"):
            shutil.rmtree(entry, ignore_errors=True)

    args.extend(["--target-dir", str(verify_target_dir)])

    try:
        cargo(*args)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        if publish:
            print(
                "If any crates were uploaded, run python3 scripts/publish.py --resume "
                "to preview the remaining crates before retrying with --resume --publish.",
                file=sys.stderr,
            )
        raise
    finally:
        shutil.rmtree(verify_target_dir, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="upload to crates.io")
    mode.add_argument("--dry-run", action="store_true", help="verify without uploading (default)")
    parser.add_argument("--resume", action="store_true", help="skip versions already on crates.io")
    args = parser.parse_args(argv)

    try:
        release(publish=args.publish, resume=args.resume)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Release stopped. {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
