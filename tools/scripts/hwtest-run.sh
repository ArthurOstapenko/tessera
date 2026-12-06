#!/bin/sh
# Entrypoint for tessera hwtest containers and prebuilt macOS bundles.
set -eu

suite="${1:-}"
case "$suite" in
    -h|--help)
        cat <<'EOF'
usage: hwtest-run.sh <tests|probe|cases|hw>

Environment:
  HWTEST_ROOT              Workspace or extracted bundle root (default: /src)
  HWTEST_OUT               Output directory for result.json and junit.xml (default: /out)
  HWTEST_BIN_DIR           Directory holding tesserax and cargo-nextest
  HWTEST_ARCHIVE           Path to cargo-nextest archive (.tar.zst)
  TESSERA_HWTEST_BACKEND   Backend name: cuda, rocm, intel, or metal (default on macOS)
  TESSERA_COMMIT           Commit SHA recorded in result.json
  TESSERA_HWTEST_IMAGE     Image or bundle digest recorded in result.json
  TESSERA_HWTEST_AGENT     Agent identifier recorded in result.json
EOF
        exit 0
        ;;
    tests|probe|cases|hw) ;;
    *)
        echo "tessera-hwtest: unknown suite '$suite' (want tests, probe, cases, or hw)" >&2
        exit 2
        ;;
esac

root="${HWTEST_ROOT:-${TESSERA_HWTEST_SRC:-/src}}"
out="${HWTEST_OUT:-${TESSERA_HWTEST_OUT:-/out}}"
if [ -n "${HWTEST_BIN_DIR:-}" ]; then
    bin_dir="$HWTEST_BIN_DIR"
elif [ -d "$root/bin" ]; then
    bin_dir="$root/bin"
else
    bin_dir="/usr/local/bin"
fi
if [ -d "$bin_dir" ]; then
    PATH="$bin_dir:$PATH"
    export PATH
fi

if [ -n "${HWTEST_ARCHIVE:-}" ]; then
    archive="$HWTEST_ARCHIVE"
elif [ -n "${TESSERA_HWTEST_ARCHIVE:-}" ]; then
    archive="$TESSERA_HWTEST_ARCHIVE"
elif [ -f "$root/archive/tests.tar.zst" ]; then
    archive="$root/archive/tests.tar.zst"
else
    archive="/opt/tessera/tests.tar.zst"
fi

backend="${HWTEST_BACKEND:-${TESSERA_HWTEST_BACKEND:-}}"
if [ -z "$backend" ] && [ "$(uname -s)" = "Darwin" ]; then
    backend="metal"
fi
if [ -z "$backend" ]; then
    echo "tessera-hwtest: HWTEST_BACKEND or TESSERA_HWTEST_BACKEND is required" >&2
    exit 2
fi

commit="${HWTEST_COMMIT:-${TESSERA_COMMIT:-}}"
if [ -z "$commit" ] && [ -f "$root/COMMIT" ]; then
    commit=$(tr -d '\r\n' < "$root/COMMIT")
fi
image="${HWTEST_IMAGE:-${TESSERA_HWTEST_IMAGE:-}}"
agent="${HWTEST_AGENT:-${TESSERA_HWTEST_AGENT:-hwtest}}"

mkdir -p "$out"
log_file="$out/run.log"
cases_file="$out/cases.jsonl"
machine_file="$out/machine.json"
junit_file="$out/junit.xml"
result_file="$out/result.json"
rm -f "$log_file" "$cases_file" "$machine_file" "$junit_file" "$result_file"

now_ms() {
    if date +%s%3N >/dev/null 2>&1; then
        v=$(date +%s%3N)
        case "$v" in
            *N) echo "$(($(date +%s) * 1000))" ;;
            *) echo "$v" ;;
        esac
    else
        echo "$(($(date +%s) * 1000))"
    fi
}

t0=$(now_ms)
if command -v tesserax >/dev/null 2>&1; then
    env -u CI TERN_TSP=0 tesserax machine >"$machine_file" 2>>"$log_file" || printf '{}\n' >"$machine_file"
else
    printf '{}\n' >"$machine_file"
fi

rc=0
if [ "$suite" = "probe" ]; then
    cat "$machine_file" >"$log_file"
else
    case "$suite" in
        tests)
            filter='test(/cases_match$/) | package(tessera-gpukit) | binary_id(tessera-engine::sampling_test) | package(tessera-intel-linear) | test(/resid_gate_edge|trellis_relu2/)'
            ;;
        cases)
            filter='test(/cases_match$/)'
            ;;
        hw)
            filter='package(tessera-gpukit) | binary_id(tessera-engine::sampling_test) | package(tessera-intel-linear) | test(/resid_gate_edge|trellis_relu2/)'
            ;;
    esac
    extract_dir="$out/nextest-extract"
    rm -rf "$extract_dir"
    mkdir -p "$extract_dir"
    set +e
    if [ -f "$archive" ]; then
        (
            cd "$root"
            env -u CI \
                TESSERA_REQUIRE_GPU="$backend" \
                TESSERA_CASES_REPORT="$cases_file" \
                cargo-nextest nextest run \
                --archive-file "$archive" \
                --extract-to "$extract_dir" \
                --workspace-remap "$root" \
                --profile hwtest \
                --no-fail-fast \
                -E "$filter"
        ) >"$log_file" 2>&1
        rc=$?
    else
        (
            cd "$root"
            env -u CI \
                TESSERA_REQUIRE_GPU="$backend" \
                TESSERA_CASES_REPORT="$cases_file" \
                CARGO_TARGET_DIR="$extract_dir" \
                cargo nextest run \
                --workspace \
                --profile hwtest \
                --no-fail-fast \
                -E "$filter"
        ) >"$log_file" 2>&1
        rc=$?
    fi
    set -e
    for candidate in \
        "$extract_dir/target/nextest/hwtest/junit.xml" \
        "$extract_dir/nextest/hwtest/junit.xml" \
        "$root/target/nextest/hwtest/junit.xml"; do
        if [ -f "$candidate" ]; then
            cp "$candidate" "$junit_file"
            break
        fi
    done
    rm -rf "$extract_dir" "$root/target/nextest"
fi

t1=$(now_ms)
dur=$((t1 - t0))
if [ "$rc" -eq 0 ]; then
    outcome="pass"
else
    outcome="fail"
fi

tail_file="$out/log-tail.txt"
if [ -f "$log_file" ]; then
    tail -c 32000 "$log_file" >"$tail_file"
else
    : >"$tail_file"
fi

if command -v jq >/dev/null 2>&1; then
    cases_input="$out/cases-empty.jsonl"
    if [ -s "$cases_file" ] && jq -s 'true' "$cases_file" >/dev/null 2>&1; then
        cases_input="$cases_file"
    else
        : >"$cases_input"
    fi
    jq -n \
        --slurpfile m "$machine_file" \
        --slurpfile cases "$cases_input" \
        --rawfile log_tail "$tail_file" \
        --arg sha "$commit" \
        --arg image "$image" \
        --arg suite "$suite" \
        --arg backend "$backend" \
        --arg agent "$agent" \
        --arg outcome "$outcome" \
        --argjson duration_ms "$dur" \
        --argjson exit_code "$rc" \
        '($m[0] // {}) as $dev | {
          protocol: 1,
          run: {repo: "kindlingai/tessera", sha: $sha, image: $image},
          suite: $suite,
          device: {
            backend: ($dev.backend // $backend),
            arch: ($dev.device_arch // ""),
            name: ($dev.device // ""),
            driver: ($dev.driver // ""),
            memory_bytes: ((($dev.device_memory_gb // 0) * 1073741824) | floor),
            os: ($dev.os // ""),
            cpu_arch: ($dev.arch // "")
          },
          agent: $agent,
          duration_ms: $duration_ms,
          exit_code: $exit_code,
          outcome: $outcome,
          tests: [],
          cases: $cases,
          log_tail: $log_tail
        }' >"$result_file"
    rm -f "$tail_file" "$out/cases-empty.jsonl"
fi

exit "$rc"
