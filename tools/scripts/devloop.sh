#!/bin/sh
# Builds and runs tessera-serve and tessera-eval with this machine's GPU backend.
set -eu

usage() {
    cat <<EOF
usage: $0 <command> [args]

commands:
  features                  print the cargo features that build uses
  build                     release build of tessera-serve, tessera-eval and tesserax
  bench <model-dir> [args]  run tessera-eval --model <model-dir> --new 64 [args]
                            \$DEVLOOP_RUNS times (default 3), print the medians
  serve <model-dir> [args]  build, then run tessera-serve --model <model-dir> [args]
  realmark [args]           run realmark's ripal.py against a running tessera-serve

environment:
  DEVLOOP_FEATURES  cargo features for build, bench and serve (default: detected,
                    cuda with an NVIDIA GPU, rocm with an AMD GPU, else none)
  DEVLOOP_RUNS      tessera-eval runs for bench (default 3)
  DEVLOOP_URL       server base URL for realmark (default http://127.0.0.1:8080/v1)
  DEVLOOP_REALMARK  realmark checkout (default ~/.cache/tessera/realmark)
  PYTHON            python 3.10 or later for realmark (default python3)

bench and serve build first, so the binaries match the source. Compiled
kernels stay in ~/.cache/tessera/kernels (TESSERA_KERNEL_CACHE) across runs.
EOF
}

root=$(git rev-parse --show-toplevel)
target=${CARGO_TARGET_DIR:-$root/target}

features() {
    if [ -n "${DEVLOOP_FEATURES+set}" ]; then
        echo "$DEVLOOP_FEATURES"
    elif [ -e /dev/nvidiactl ] || [ -e /proc/driver/nvidia/version ]; then
        echo cuda
    elif [ -e /dev/kfd ]; then
        echo rocm
    else
        echo
    fi
}

build() {
    set -- cargo build --release --locked -p tessera-serve -p tessera-eval -p tessera-cli
    picked=$(features)
    if [ -n "$picked" ]; then
        set -- "$@" --features "$picked"
    fi
    echo "devloop: $*" >&2
    (cd "$root" && "$@")
}

need_model() {
    if [ $# -lt 1 ] || [ -z "$1" ]; then
        echo "devloop: $cmd needs a model directory" >&2
        usage >&2
        exit 2
    fi
}

# Prints the value of the first "$1": number line in a tessera-eval report.
field() {
    awk -v key="\"$1\":" '$1 == key { sub(/,$/, "", $2); print $2; exit }'
}

# Prints the median of the numbers on stdin.
median() {
    sort -g | awk '{ v[NR] = $1 } END { print (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2 }'
}

bench() {
    dir=$1
    shift
    runs=${DEVLOOP_RUNS:-3}
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    i=1
    while [ "$i" -le "$runs" ]; do
        "$target/release/tessera-eval" --model "$dir" --new 64 "$@" >"$out/run"
        decode=$(field decode_tokens_per_s <"$out/run")
        prefill=$(field prefill_ms <"$out/run")
        token=$(field per_token_ms <"$out/run")
        echo "run $i: decode $decode tok/s, prefill $prefill ms, $token ms/token"
        echo "$decode" >>"$out/decode"
        echo "$prefill" >>"$out/prefill"
        echo "$token" >>"$out/token"
        i=$((i + 1))
    done
    echo "median of $runs: decode $(median <"$out/decode") tok/s," \
        "prefill $(median <"$out/prefill") ms, $(median <"$out/token") ms/token"
}

realmark() {
    url=${DEVLOOP_URL:-http://127.0.0.1:8080/v1}
    dir=${DEVLOOP_REALMARK:-$HOME/.cache/tessera/realmark}
    python=${PYTHON:-python3}
    if [ ! -f "$dir/ripal.py" ]; then
        git clone --depth 1 https://github.com/kindlingai/realmark "$dir"
    fi
    for arg in "$@"; do
        case "$arg" in
        --model | --model=*) exec "$python" "$dir/ripal.py" --base-url "$url" "$@" ;;
        esac
    done
    model=$("$python" -c 'import json, sys, urllib.request
print(json.load(urllib.request.urlopen(sys.argv[1] + "/models"))["data"][0]["id"])' "$url")
    exec "$python" "$dir/ripal.py" --base-url "$url" --model "$model" "$@"
}

cmd=${1:-}
[ $# -gt 0 ] && shift
case "$cmd" in
features) features ;;
build) build ;;
bench)
    need_model "$@"
    build
    bench "$@"
    ;;
serve)
    need_model "$@"
    dir=$1
    shift
    build
    exec "$target/release/tessera-serve" --model "$dir" "$@"
    ;;
realmark) realmark "$@" ;;
-h | --help | help) usage ;;
*)
    usage >&2
    exit 2
    ;;
esac
