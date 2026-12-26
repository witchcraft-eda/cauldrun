#!/usr/bin/env bash
# Reproducible Phase-3 formal verification & fuzzing runner for Cauldrun.
#
# Usage:
#   scripts/verify_formal.sh [--all | --kani | --tlc | --miri | --loom | --fuzz | --check-tools]
#
# Environment variables:
#   TLA2TOOLS_JAR   Path to tla2tools.jar (auto-discovered if on PATH or ~/tla2tools.jar)
#   FUZZ_MAX_TIME   Seconds per cargo-fuzz target when running --fuzz (default: 30)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

FUZZ_MAX_TIME="${FUZZ_MAX_TIME:-30}"

RUN_KANI=0
RUN_TLC=0
RUN_MIRI=0
RUN_LOOM=0
RUN_FUZZ=0
CHECK_ONLY=0

if [[ $# -eq 0 ]]; then
    RUN_KANI=1
    RUN_TLC=1
    RUN_MIRI=1
    RUN_LOOM=1
    RUN_FUZZ=1
else
    for arg in "$@"; do
        case "$arg" in
            --all)
                RUN_KANI=1; RUN_TLC=1; RUN_MIRI=1; RUN_LOOM=1; RUN_FUZZ=1 ;;
            --kani) RUN_KANI=1 ;;
            --tlc) RUN_TLC=1 ;;
            --miri) RUN_MIRI=1 ;;
            --loom) RUN_LOOM=1 ;;
            --fuzz) RUN_FUZZ=1 ;;
            --check-tools) CHECK_ONLY=1 ;;
            -h|--help)
                sed -n '2,11p' "$0"
                exit 0
                ;;
            *)
                echo "unknown option: $arg" >&2
                exit 2
                ;;
        esac
    done
fi

find_tla_jar() {
    if [[ -n "${TLA2TOOLS_JAR:-}" && -f "$TLA2TOOLS_JAR" ]]; then
        echo "$TLA2TOOLS_JAR"
        return 0
    fi
    for candidate in \
        "$HOME/tla2tools.jar" \
        "/usr/local/share/tla/tla2tools.jar" \
        "/opt/tla/tla2tools.jar"; do
        if [[ -f "$candidate" ]]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "=== Cauldrun Formal Verification Tool Availability ==="
    printf "  cargo-kani : %s\n" "$(command -v cargo-kani || echo 'missing (install: cargo install --locked kani-verifier && cargo kani setup)')"
    printf "  java + tlc : %s\n" "$(command -v tlc || find_tla_jar || echo 'missing (set TLA2TOOLS_JAR or install tlc)')"
    printf "  miri       : %s\n" "$(cargo +nightly miri --version 2>/dev/null || echo 'missing (rustup +nightly component add miri rust-src)')"
    printf "  cargo-fuzz : %s\n" "$(command -v cargo-fuzz || echo 'missing (cargo install cargo-fuzz)')"
    exit 0
fi

if [[ "$RUN_KANI" -eq 1 ]]; then
    echo "=== [1/5] Running Kani bounded model checking on cauldrun-core ==="
    if ! command -v cargo-kani >/dev/null 2>&1; then
        echo "error: cargo-kani not found (run on Linux/WSL2 with: cargo install --locked kani-verifier && cargo kani setup)" >&2
        exit 1
    fi
    cargo kani -p cauldrun-core
fi

if [[ "$RUN_TLC" -eq 1 ]]; then
    echo "=== [2/5] Running TLC model checker on TLA+ specifications ==="
    SPECS=(Sme2Governor HardwareArbiter WorkStealingDeque)
    TLC_META_DIR="${TMPDIR:-/tmp}/cauldrun-tlc-states"
    if command -v tlc >/dev/null 2>&1; then
        for spec in "${SPECS[@]}"; do
            echo "--- Checking docs/proofs/tla/${spec}.tla ---"
            tlc -metadir "$TLC_META_DIR" -config "docs/proofs/tla/${spec}.cfg" "docs/proofs/tla/${spec}.tla"
        done
    elif JAR_PATH="$(find_tla_jar)"; then
        for spec in "${SPECS[@]}"; do
            echo "--- Checking docs/proofs/tla/${spec}.tla ---"
            java -XX:+UseParallelGC -cp "$JAR_PATH" tlc2.TLC \
                -metadir "$TLC_META_DIR" \
                -config "docs/proofs/tla/${spec}.cfg" \
                "docs/proofs/tla/${spec}.tla"
        done
    else
        echo "error: neither 'tlc' nor 'tla2tools.jar' found (set TLA2TOOLS_JAR=/path/to/tla2tools.jar)" >&2
        exit 1
    fi
fi

if [[ "$RUN_MIRI" -eq 1 ]]; then
    echo "=== [3/5] Running Miri strict-provenance checks ==="
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --no-default-features --features alloc
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-core --all-features
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-scheduler --lib -- shm::tests
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p cauldrun-cluster --lib -- \
        blob::tests cas::tests crypto::tests::hmac crypto::tests::chacha20poly1305 \
        daemon::tests mdns::tests::mdns_ policy::tests::artifact_policy protocol::tests
fi

if [[ "$RUN_LOOM" -eq 1 ]]; then
    echo "=== [4/5] Running exhaustive loom concurrency models ==="
    RUSTFLAGS="--cfg loom" cargo test -p cauldrun-scheduler --test loom_concurrency --release
fi

if [[ "$RUN_FUZZ" -eq 1 ]]; then
    echo "=== [5/5] Running deterministic adversarial fuzz corpus & cargo-fuzz targets ==="
    cargo test -p cauldrun-cluster --test cr19_fuzz_and_routing --release

    if command -v cargo-fuzz >/dev/null 2>&1; then
        pushd crates/cauldrun-cluster >/dev/null
        for target in fuzz_wire_frame fuzz_mdns_packet fuzz_pairing_uri fuzz_encrypted_envelope; do
            echo "--- Running cargo +nightly fuzz run ${target} (${FUZZ_MAX_TIME}s) ---"
            cargo +nightly fuzz run "$target" -- -max_total_time="$FUZZ_MAX_TIME"
        done
        popd >/dev/null
    else
        echo "note: cargo-fuzz not installed; deterministic 20,000-case adversarial corpus passed."
    fi
fi

echo "=== All requested formal & fuzz verification checks passed ==="
