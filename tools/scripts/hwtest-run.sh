#!/bin/sh
# Entrypoint for tessera hwtest images and native runs.
set -eu

suite="${1:-}"
backend="${TESSERA_HWTEST_BACKEND:-}"
out="${TESSERA_HWTEST_OUT:-/out}"
src="${TESSERA_HWTEST_SRC:-/src}"
archive="${TESSERA_HWTEST_ARCHIVE:-/opt/tessera/tests.tar.zst}"
commit="${TESSERA_COMMIT:-}"
image="${TESSERA_HWTEST_IMAGE:-}"
agent="${TESSERA_HWTEST_AGENT:-hwtest}"

case "$suite" in
    probe|cases|hw) ;;
    *)
        echo "tessera-hwtest: unknown suite '$suite' (want probe, cases, or hw)" >&2
        exit 2
        ;;
esac

if [ -z "$backend" ]; then
    echo "tessera-hwtest: TESSERA_HWTEST_BACKEND is required" >&2
    exit 2
fi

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
    if [ "$suite" = "cases" ]; then
        filter='test(/cases_match$/)'
    else
        filter='package(tessera-gpukit) | binary_id(tessera-engine::sampling_test) | package(tessera-intel-linear) | test(/resid_gate_edge|trellis_relu2/)'
    fi
    target_dir="$out/nextest-target"
    mkdir -p "$target_dir"
    set +e
    if [ -f "$archive" ]; then
        env -u CI \
            TESSERA_REQUIRE_GPU="$backend" \
            TESSERA_CASES_REPORT="$cases_file" \
            CARGO_TARGET_DIR="$target_dir" \
            cargo-nextest nextest run \
            --archive-file "$archive" \
            --workspace-remap "$src" \
            --profile ci \
            --no-fail-fast \
            -E "$filter" >"$log_file" 2>&1
        rc=$?
    else
        (
            cd "$src"
            env -u CI \
                TESSERA_REQUIRE_GPU="$backend" \
                TESSERA_CASES_REPORT="$cases_file" \
                CARGO_TARGET_DIR="$target_dir" \
                cargo nextest run \
                --workspace \
                --profile ci \
                --no-fail-fast \
                -E "$filter"
        ) >"$log_file" 2>&1
        rc=$?
    fi
    set -e
    if [ -f "$target_dir/nextest/ci/junit.xml" ]; then
        cp "$target_dir/nextest/ci/junit.xml" "$junit_file"
    fi
    rm -rf "$target_dir"
fi

t1=$(now_ms)
dur=$((t1 - t0))
if [ "$rc" -eq 0 ]; then
    outcome="pass"
else
    outcome="fail"
fi

tail_text=""
if [ -f "$log_file" ]; then
    tail_text=$(tail -c 32000 "$log_file")
fi

if command -v jq >/dev/null 2>&1; then
    cases_json="[]"
    if [ -s "$cases_file" ]; then
        cases_json=$(jq -s '.' "$cases_file" 2>/dev/null || echo "[]")
    fi
    jq -n \
        --slurpfile m "$machine_file" \
        --arg sha "$commit" \
        --arg image "$image" \
        --arg suite "$suite" \
        --arg backend "$backend" \
        --arg agent "$agent" \
        --arg outcome "$outcome" \
        --arg log_tail "$tail_text" \
        --argjson duration_ms "$dur" \
        --argjson exit_code "$rc" \
        --argjson cases "$cases_json" \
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
fi

exit "$rc"
