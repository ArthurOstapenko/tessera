#!/usr/bin/env bash
# Computes change-aware CI job triggers and Cargo/nextest scopes.
# Reads git diff, lint.toml, and cargo metadata with zero Rust compilation.
# Prints single-line key=value outputs for GITHUB_OUTPUT.
# Env: BASE, HEAD (default HEAD), EVENT (default GITHUB_EVENT_NAME or
# pull_request), PR_LABELS (JSON array or comma/newline list).
# Test flags: --files <path> --diff <path> --metadata <path>.
set -euo pipefail

BASE=${BASE:-}
HEAD=${HEAD:-HEAD}
EVENT=${EVENT:-${GITHUB_EVENT_NAME:-pull_request}}
PR_LABELS=${PR_LABELS:-}

files_arg=""
diff_arg=""
meta_arg=""

while [ $# -gt 0 ]; do
    case "$1" in
    --files)
        [ $# -ge 2 ] || { echo "ci-plan: --files requires a path" >&2; exit 2; }
        files_arg=$2
        shift 2
        ;;
    --diff)
        [ $# -ge 2 ] || { echo "ci-plan: --diff requires a path" >&2; exit 2; }
        diff_arg=$2
        shift 2
        ;;
    --metadata)
        [ $# -ge 2 ] || { echo "ci-plan: --metadata requires a path" >&2; exit 2; }
        meta_arg=$2
        shift 2
        ;;
    *)
        echo "ci-plan: unknown argument: $1" >&2
        exit 2
        ;;
    esac
done

repo_root=$(git rev-parse --show-toplevel)
lint_toml="$repo_root/lint.toml"
ext_re=""
allow_path=""
if [ -f "$lint_toml" ]; then
    ext_re=$(awk '
      /^[[:space:]]*extensions[[:space:]]*=/ { in_ext = 1 }
      in_ext {
        sub(/#.*$/, "")
        buf = buf $0
        if (index($0, "]") > 0) {
          sub(/^[^[]*\[/, "", buf)
          sub(/\].*$/, "", buf)
          gsub(/"|[[:space:]]/, "", buf)
          gsub(/,+/, "|", buf)
          sub(/^\|/, "", buf)
          sub(/\|$/, "", buf)
          print buf
          exit
        }
      }
    ' "$lint_toml")
    allow_path=$(awk '
      /^[[:space:]]*similar_allow[[:space:]]*=/ {
        sub(/#.*$/, "")
        sub(/^[^=]*=[[:space:]]*"/, "")
        sub(/"[[:space:]]*$/, "")
        print
        exit
      }
    ' "$lint_toml")
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Checks whether PR_LABELS contains `ci-full`. Accepts empty, null, JSON
# array, or newline/comma-separated label names.
ci_full=false
trimmed_labels=$(printf '%s' "$PR_LABELS" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
if [ -n "$trimmed_labels" ] && [ "$trimmed_labels" != "null" ]; then
    case "$trimmed_labels" in
    \[*)
        if printf '%s\n' "$trimmed_labels" | jq -e 'type == "array" and (index("ci-full") != null)' >/dev/null 2>&1; then
            ci_full=true
        fi
        ;;
    *)
        if printf '%s\n' "$trimmed_labels" | tr ',' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | grep -qx 'ci-full'; then
            ci_full=true
        fi
        ;;
    esac
fi

base_missing=false
if [ -n "$files_arg" ]; then
    cp "$files_arg" "$tmp/files"
    if [ -n "$diff_arg" ]; then
        cp "$diff_arg" "$tmp/diff"
    else
        : >"$tmp/diff"
    fi
else
    if ! git cat-file -e "$HEAD^{commit}" 2>/dev/null; then
        echo "ci-plan: invalid HEAD commit: $HEAD" >&2
        exit 1
    fi
    if [ -z "$BASE" ] || ! git cat-file -e "$BASE^{commit}" 2>/dev/null; then
        base_missing=true
        : >"$tmp/files"
        : >"$tmp/diff"
    else
        git diff --no-renames --name-only "$BASE...$HEAD" >"$tmp/files"
        if [ -n "$diff_arg" ]; then
            cp "$diff_arg" "$tmp/diff"
        else
            git diff --no-renames "$BASE...$HEAD" -- '*.rs' '*Cargo.toml' >"$tmp/diff"
        fi
    fi
fi

# Scans added and removed diff lines for cfg guards so new platform or
# feature gates trigger the matching CI jobs automatically.
grep -E '^[+-]' "$tmp/diff" | grep -Ev '^(\+\+\+|---)' >"$tmp/diff_lines" || true

has_diff_match() {
    if grep -qE "$1" "$tmp/diff_lines"; then
        echo true
    else
        echo false
    fi
}

dyn_aarch64=$(has_diff_match 'target_arch|std::arch::aarch64|is_aarch64_feature_detected')
dyn_macos=$(has_diff_match 'target_os')
dyn_cuda=$(has_diff_match 'feature[[:space:]]*=[[:space:]]*"cuda"')
dyn_rocm=$(has_diff_match 'feature[[:space:]]*=[[:space:]]*"rocm"')
dyn_intel=$(has_diff_match 'feature[[:space:]]*=[[:space:]]*"intel"')
dyn_tern=$(has_diff_match 'feature[[:space:]]*=[[:space:]]*"tern"')
dyn_grammar=$(has_diff_match 'feature[[:space:]]*=[[:space:]]*"(llguidance|guided)"')

if [ -n "$meta_arg" ]; then
    meta_file=$meta_arg
else
    meta_file="$tmp/meta.json"
    cargo metadata --no-deps --format-version 1 >"$meta_file"
fi

jq -rn \
    --slurpfile meta "$meta_file" \
    --rawfile files_raw "$tmp/files" \
    --arg event "$EVENT" \
    --arg ext_re "$ext_re" \
    --arg allow_path "$allow_path" \
    --argjson ci_full "$ci_full" \
    --argjson base_missing "$base_missing" \
    --argjson dyn_aarch64 "$dyn_aarch64" \
    --argjson dyn_macos "$dyn_macos" \
    --argjson dyn_cuda "$dyn_cuda" \
    --argjson dyn_rocm "$dyn_rocm" \
    --argjson dyn_intel "$dyn_intel" \
    --argjson dyn_tern "$dyn_tern" \
    --argjson dyn_grammar "$dyn_grammar" \
'
($files_raw | split("\n") | map(select(length > 0)) | unique) as $paths |
($meta[0].workspace_root | rtrimstr("/")) as $root |
($meta[0].packages | map({
  name,
  dir: (.manifest_path | ltrimstr($root + "/") | rtrimstr("/Cargo.toml")),
  deps_all: ([.dependencies[].name] | unique),
  deps_normal: ([.dependencies[] | select(.kind == null or .kind == "build") | .name] | unique)
})) as $pkgs |
($pkgs | sort_by(-(.dir | length))) as $pkgs_by_prefix |
($pkgs | map({key: .name, value: .}) | from_entries) as $pkg_map |

def owner($p):
  first($pkgs_by_prefix[] | .dir as $d | select($p == $d or ($p | startswith($d + "/"))) | .name) // null;

def rdeps_all($start):
  def step($seen):
    ($seen + ($pkgs | map(select(.deps_all | any(. as $d | $seen | index($d)))) | map(.name))) | unique;
  $start | unique | until(step(.) == .; step(.));

def fdeps_normal($start):
  def step($seen):
    ($seen + ($seen | map($pkg_map[.] | select(. != null) | .deps_normal[]) | map(select($pkg_map[.] != null)))) | unique;
  $start | unique | until(step(.) == .; step(.));

def intersects($a; $b):
  ($a | any(. as $x | $b | index($x) != null));

def fmt_pkgs($list):
  ($list | unique | map("-p " + .) | join(" "));

def is_global($p):
  $p == "Cargo.toml" or
  $p == "Cargo.lock" or
  $p == "rust-toolchain.toml" or
  $p == "clippy.toml" or
  $p == ".cargo/config.toml" or
  $p == ".config/nextest.toml" or
  $p == ".github/workflows/ci.yml" or
  $p == ".github/workflows/macos.yml" or
  $p == "tools/scripts/ci-plan.sh" or
  $p == "tools/scripts/test-runner.sh";

def is_metadata($p):
  (($p | endswith(".md")) and $p != "frontend/command/HELP.md") or
  ($p | startswith("maps/")) or
  ($p | startswith("stickler/")) or
  ($p | startswith(".agents/")) or
  $p == "lint.toml" or
  $p == ".release-please-manifest.json" or
  $p == "release-please-config.json" or
  $p == ".github/tier-setters.txt" or
  $p == ".github/generated-paths.txt" or
  $p == "LICENSE" or
  $p == "CREDITS.md";

def is_code_file($p):
  if ($ext_re | length) == 0 then true
  else ($p | test("\\.(" + $ext_re + ")$"))
  end;

($base_missing or ($paths | length) == 0) as $empty_or_missing |
(fdeps_normal(["tessera-engine"]) + ($pkgs | map(select(.dir | startswith("frontend/")) | .name)) | unique) as $publish_crates |

($empty_or_missing or ($paths | any(endswith(".rs")))) as $has_rs |
($empty_or_missing or ($paths | any(is_code_file(.)))) as $has_code |
($empty_or_missing or ($paths | any(. == "Cargo.toml" or . == "Cargo.lock" or endswith("/Cargo.toml")))) as $has_manifest |
($empty_or_missing or ($paths | any(. == "tools/publish/install.sh" or . == "tools/scripts/install-test.sh"))) as $has_install |
(
  $empty_or_missing or
  ($paths | any(startswith("tools/publish/") or . == "Cargo.toml" or . == "Cargo.lock")) or
  ($paths | any(endswith("/Cargo.toml") and ((owner(.) as $o | $o != null and ($publish_crates | index($o) != null)))))
) as $has_publish |

($paths | any(is_global(.))) as $hit_global |
($paths | map(select((is_global(.) | not) and (is_metadata(.) | not)))) as $non_meta |
($non_meta | map({path: ., crate: owner(.)})) as $mapped |
($mapped | map(select(.crate == null) | .path)) as $unmatched |
($mapped | map(select(.crate != null) | .crate) | unique) as $touched |

(
  if $empty_or_missing or $ci_full or $hit_global or (($unmatched | length) > 0) then "full"
  elif ($touched | length) == 0 then "none"
  else "scoped"
  end
) as $scope |
($scope != "none") as $build |

(
  if $event == "push" or $event == "merge_group" then false
  else (
    $empty_or_missing or
    ($ext_re | length) == 0 or
    $has_code or
    ($paths | any(. == "lint.toml")) or
    (($allow_path | length) > 0 and ($paths | any(. == $allow_path)))
  )
  end
) as $similarity |

"not test(/_kernels_compile$/)" as $excl |

["tessera-cuda-attention", "tessera-cuda-kernels", "tessera-cuda-linear"] as $cuda_only |
["tessera-rocm-kernels", "tessera-rocm-linear"] as $rocm_only |
["tessera-cuda-rocm-attention", "tessera-cuda-rocm-trellis", "tessera-device-linear"] as $cuda_rocm_shared |
["tessera-metal-attention", "tessera-metal-kernels", "tessera-metal-linear"] as $metal_only |
["tessera-intel-linear"] as $intel_only |
["tessera-models-dense", "tessera-models-moe", "tessera-models-diffusion", "tessera-models-encoders"] as $single_models |
($pkgs | map(select(.dir | startswith("frontend/")) | .name)) as $frontend_crates |
($pkgs | map(select((.dir | startswith("tools/")) or (.dir | startswith("examples/"))) | .name)) as $tools_examples_crates |
($cuda_only + $rocm_only + $cuda_rocm_shared + $metal_only + $intel_only + $single_models + $frontend_crates + $tools_examples_crates | unique) as $isolated_universe |

(rdeps_all($touched)) as $r_all |
(
  $scope == "full" or
  ($event == "push" and $build) or
  ($touched | any(. as $c | $isolated_universe | index($c) == null))
) as $workspace_wide |

def crate_tests($c):
  if ($cuda_only | index($c) != null) then
    {
      full: [$c, "tessera-rules", "tessera-models-dense", "tessera-models-moe", "tessera-models-encoders"],
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^(glm53::(whole|module)_test|kimi_k31::extra_test|qwen3::resident_test)::/)"},
        {pkg: "tessera-engine", expr: "(binary_id(tessera-engine::bf16_row_scale_test) | test(/^schedule_test::/))"}
      ]
    }
  elif ($rocm_only | index($c) != null) then
    {
      full: [$c, "tessera-rules", "tessera-models-dense", "tessera-models-encoders"],
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^qwen3::resident_test::/)"}
      ]
    }
  elif ($cuda_rocm_shared | index($c) != null) then
    {
      full: ([$c, "tessera-rules", "tessera-models-dense", "tessera-models-moe", "tessera-models-encoders"] +
        (rdeps_all([$c]) | map(select(. as $x | ($cuda_only + $rocm_only + $cuda_rocm_shared) | index($x) != null)))),
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^(glm53::(whole|module)_test|kimi_k31::extra_test|qwen3::resident_test)::/)"},
        {pkg: "tessera-engine", expr: "(binary_id(tessera-engine::bf16_row_scale_test) | test(/^schedule_test::/))"}
      ]
    }
  elif ($metal_only | index($c) != null) then
    {
      full: [$c, "tessera-rules"],
      targeted: [
        {pkg: "tessera-models-moe", expr: "binary_id(tessera-models-moe::inkling2_test)"}
      ]
    }
  elif ($intel_only | index($c) != null) then
    {
      full: [$c, "tessera-rules"],
      targeted: []
    }
  elif ($frontend_crates | index($c) != null) then
    {
      full: rdeps_all([$c]),
      targeted: []
    }
  elif ($tools_examples_crates | index($c) != null) then
    {
      full: rdeps_all([$c]),
      targeted: []
    }
  elif $c == "tessera-models-dense" then
    {
      full: ["tessera-models-dense", "tessera-models"],
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^(eg2|ergo|gemma4|granite|nanogpt|qwen2|qwen3|qwen35|qwen3_asr|qwen4_dense|qwen4_moe|smollm2)::/)"},
        {pkg: "tessera-engine", expr: "((binary_id(tessera-engine::engine_test) & test(=engine_matches_interpreter)) | (binary_id(tessera-engine) & test(=target_test::engine_lowering_report)))"}
      ]
    }
  elif $c == "tessera-models-moe" then
    {
      full: ["tessera-models-moe", "tessera-models"],
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^(deepseek|ergo|ernie55|glm53|hy4|inkling2|kimi_k31)::/)"},
        {pkg: "tessera-engine", expr: "((binary_id(tessera-engine::engine_test) & test(=engine_matches_interpreter)) | (binary_id(tessera-engine) & test(=target_test::engine_lowering_report)))"}
      ]
    }
  elif $c == "tessera-models-diffusion" then
    {
      full: ["tessera-models-diffusion", "tessera-models"],
      targeted: [
        {pkg: "tessera-bundle", expr: "test(/^sprite::sprite_test::/)"},
        {pkg: "tessera-engine", expr: "((binary_id(tessera-engine::engine_test) & test(=engine_matches_interpreter)) | (binary_id(tessera-engine) & test(=target_test::engine_lowering_report)))"}
      ]
    }
  elif $c == "tessera-models-encoders" then
    {
      full: ["tessera-models-encoders", "tessera-models"],
      targeted: [
        {pkg: "tessera-parity", expr: "test(/^(nemotron_parse|qwen3_vl|tagger)::/)"},
        {pkg: "tessera-engine", expr: "((binary_id(tessera-engine::engine_test) & test(=engine_matches_interpreter)) | (binary_id(tessera-engine) & test(=target_test::engine_lowering_report)))"}
      ]
    }
  else
    {full: [], targeted: []}
  end;

(
  if ($build | not) then
    {clippy_crates: "", test_crates: "", test_filter: ""}
  elif $workspace_wide then
    {clippy_crates: "--workspace", test_crates: "--workspace", test_filter: $excl}
  else
    ($touched | map(crate_tests(.))) as $parts |
    ($parts | map(.full[]) | unique) as $full_pkgs |
    (
      $parts | map(.targeted[])
      | map(select(.pkg as $p | $full_pkgs | index($p) == null))
      | group_by(.pkg)
      | map({
          pkg: .[0].pkg,
          expr: (map(.expr) | unique | join(" | "))
        })
    ) as $targeted_pkgs |
    ($full_pkgs + ($targeted_pkgs | map(.pkg)) | unique) as $all_test_pkgs |
    (
      if ($targeted_pkgs | length) == 0 then
        $excl
      else
        (
          ($full_pkgs | map("package(=" + . + ")")) +
          ($targeted_pkgs | map("(package(=" + .pkg + ") & (" + .expr + "))"))
          | join(" | ")
        ) as $inc |
        "(" + $inc + ") & " + $excl
      end
    ) as $tf |
    {
      clippy_crates: fmt_pkgs($r_all),
      test_crates: fmt_pkgs($all_test_pkgs),
      test_filter: $tf
    }
  end
) as $scopes |

["tessera-checkpoint", "tessera-device", "tessera-engine", "tessera-gpukit", "tessera-host", "tessera-jit", "tessera-kv", "tessera-mem", "tessera-platform", "tessera-serve", "tessera-tasks"] as $aarch64_crates |
(fdeps_normal(["tessera-host", "tessera-jit", "tessera-gpukit", "tessera-platform"])) as $arm64_fdeps |

["tessera-checkpoint", "tessera-command", "tessera-dl", "tessera-engine", "tessera-engine-comm", "tessera-frontend-settings", "tessera-gpukit", "tessera-kv", "tessera-platform", "tessera-run"] as $macos_os_crates |
["tessera-metal-attention", "tessera-metal-kernels", "tessera-metal-linear", "tessera-linear", "tessera-lower", "tessera-codegen", "tessera-kernel-macro", "tessera-kernels", "tessera-attention", "tessera-rules", "tessera-models-core", "tessera-models-dense", "tessera-models-moe", "tessera-platform"] as $macos_kernel_crates |
(fdeps_normal(["tessera-codegen", "tessera-lower", "tessera-gpukit", "tessera-platform"])) as $macos_fdeps |

["tessera-command", "tessera-device", "tessera-device-grid", "tessera-device-linear", "tessera-dl", "tessera-engine", "tessera-gpukit", "tessera-hessians", "tessera-ranks", "tessera-run"] as $cuda_feature_crates |
["tessera-command", "tessera-device", "tessera-device-grid", "tessera-device-linear", "tessera-dl", "tessera-engine", "tessera-gpukit", "tessera-ranks", "tessera-rocm-linear", "tessera-run"] as $rocm_feature_crates |

["tessera-cuda-attention", "tessera-cuda-kernels", "tessera-cuda-linear", "tessera-cuda-rocm-attention", "tessera-cuda-rocm-trellis", "tessera-device", "tessera-device-grid", "tessera-device-linear", "tessera-linear", "tessera-kernels", "tessera-attention", "tessera-rules", "tessera-platform", "tessera-codegen", "tessera-lower", "tessera-kernel-macro", "tessera-models-core", "tessera-models-dense", "tessera-models-moe"] as $cuda_kernel_crates |
["tessera-rocm-kernels", "tessera-rocm-linear", "tessera-cuda-rocm-attention", "tessera-cuda-rocm-trellis", "tessera-device", "tessera-device-grid", "tessera-device-linear", "tessera-linear", "tessera-kernels", "tessera-attention", "tessera-rules", "tessera-platform", "tessera-codegen", "tessera-lower", "tessera-kernel-macro", "tessera-models-core", "tessera-models-dense", "tessera-models-moe"] as $rocm_kernel_crates |
(fdeps_normal(["tessera-codegen", "tessera-lower", "tessera-platform"])) as $kernel_fdeps |

["tessera-grammar", "tessera-tokenize"] as $grammar_crates |

(
  if ($build | not) then []
  elif $scope == "full" or $event == "push" or $has_manifest or $has_publish then
    ["none", "cuda", "rocm"]
  else
    (intersects($touched; $cuda_feature_crates) or $dyn_cuda or $dyn_intel) as $need_cuda |
    (intersects($touched; $rocm_feature_crates) or $dyn_rocm) as $need_rocm |
    ($need_cuda or $need_rocm or $dyn_tern) as $need_none |
    ((if $need_none then ["none"] else [] end) +
     (if $need_cuda then ["cuda"] else [] end) +
     (if $need_rocm then ["rocm"] else [] end))
  end
) as $features_legs |
(($features_legs | length) > 0) as $features |

(
  $build and (
    $scope == "full" or
    $event == "push" or
    intersects($touched; $grammar_crates) or
    ($paths | any(
      . == "engine/hooks/src/guide.rs" or
      . == "engine/hooks/src/guide_test.rs" or
      startswith("engine/hooks/src/guide/") or
      startswith("engine/engine/src/guide") or
      . == "frontend/tasks/src/guided.rs" or
      startswith("frontend/tasks/src/guided/")
    )) or
    $dyn_grammar
  )
) as $grammar_test |

(
  $build and (
    $scope == "full" or
    intersects($touched; $cuda_kernel_crates + $kernel_fdeps) or
    ($paths | any(test("\\.(cu|cuh)$")))
  )
) as $platforms_cuda |

(
  $build and (
    $scope == "full" or
    intersects($touched; $rocm_kernel_crates + $kernel_fdeps) or
    ($paths | any(test("\\.hip$|/hiprtc\\.h$")))
  )
) as $platforms_rocm |

($platforms_cuda or $platforms_rocm) as $platforms |
(
  if $platforms_cuda and $platforms_rocm then
    "test(/^cuda_sm[89]_kernels_compile$/) | test(=rocm_kernels_compile) | test(=kernel_files_agree)"
  elif $platforms_cuda then
    "test(/^cuda_sm[89]_kernels_compile$/) | test(=kernel_files_agree)"
  elif $platforms_rocm then
    "test(=rocm_kernels_compile) | test(=kernel_files_agree)"
  else
    ""
  end
) as $platforms_filter |

(
  $build and (
    $scope == "full" or
    $event == "push" or
    intersects($touched; $aarch64_crates + $arm64_fdeps) or
    $dyn_aarch64
  )
) as $arm64 |
(if $arm64 then $scopes.test_crates else "" end) as $arm64_crates |
(if $arm64 then $scopes.test_filter else "" end) as $arm64_filter |

(
  if ($build | not) or $event == "push" or $event == "merge_group" then
    false
  else
    $scope == "full" or
    intersects($touched; $macos_kernel_crates + $kernel_fdeps) or
    ($paths | any(endswith(".metal")))
  end
) as $macos_kernels |

(
  if ($build | not) or $event == "push" or $event == "merge_group" then
    false
  else
    $macos_kernels or
    intersects($touched; $macos_os_crates + $macos_fdeps) or
    $dyn_macos or
    $has_install
  end
) as $macos |

(if $macos then $scopes.clippy_crates else "" end) as $macos_crates |
(
  $macos and (
    $scope == "full" or
    $has_manifest or
    intersects($touched; $cuda_feature_crates + $rocm_feature_crates) or
    $dyn_cuda or $dyn_rocm or $dyn_intel
  )
) as $macos_features |

(
  $build and (
    $scope == "full" or
    $has_manifest or
    intersects($touched; $cuda_feature_crates + $rocm_feature_crates) or
    $dyn_cuda or $dyn_rocm or $dyn_intel
  )
) as $queue_features |

"scope=\($scope)",
"ci_full=\($ci_full)",
"build=\($build)",
"has_rs=\($has_rs)",
"has_code=\($has_code)",
"similarity=\($similarity)",
"has_manifest=\($has_manifest)",
"has_install=\($has_install)",
"has_publish=\($has_publish)",
"clippy_crates=\($scopes.clippy_crates)",
"test_crates=\($scopes.test_crates)",
"test_filter=\($scopes.test_filter)",
"features=\($features)",
"features_legs=\($features_legs | tojson)",
"grammar_test=\($grammar_test)",
"platforms=\($platforms)",
"platforms_cuda=\($platforms_cuda)",
"platforms_rocm=\($platforms_rocm)",
"platforms_filter=\($platforms_filter)",
"arm64=\($arm64)",
"arm64_crates=\($arm64_crates)",
"arm64_filter=\($arm64_filter)",
"macos=\($macos)",
"macos_crates=\($macos_crates)",
"macos_features=\($macos_features)",
"macos_kernels=\($macos_kernels)",
"queue_features=\($queue_features)"
'
