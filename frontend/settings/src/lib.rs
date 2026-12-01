//! Settings read once from the environment, passed down.

use serde::Deserialize;
use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};
use tessera_engine::{Asks, Attic, Backend, Memory, Pick, Reads, Settings};

/// Each GPU runtime load error from the automatic pick.
static NO_GPU: OnceLock<String> = OnceLock::new();

/// Why a GPU build fell back to the CPU.
pub fn no_gpu() -> Option<String> {
    read();
    let why = NO_GPU.get()?;
    let choices: Vec<String> = gpus()
        .map(|b| format!("TESSERA_BACKEND={}", b.name()))
        .collect();
    Some(format!(
        "tesserax runs on the CPU because no GPU runtime is ready ({why}). \
         Set {} to require that GPU and stop on its error, \
         or TESSERA_BACKEND=host to keep the CPU without this message",
        choices.join(" or ")
    ))
}

/// The GPU backends this build has.
fn gpus() -> impl Iterator<Item = Backend> {
    Backend::ALL
        .iter()
        .copied()
        .filter(|b| tessera_engine::built(*b))
}

/// The GPU that loads, else `None` and the reason.
fn automatic(settings: &Settings) -> Option<Backend> {
    // The toolkit folders, such as ROCM_PATH, guide the runtime search.
    tessera_engine::configure(settings);
    let gpu = tessera_engine::gpu();
    if gpu.is_none()
        && let Some(why) = tessera_engine::missing()
    {
        let _ = NO_GPU.set(why);
    }
    gpu
}

/// `chose`, else the GPU that loads, else the host.
fn decide(
    chose: Option<Pick>,
    found: impl FnOnce() -> Option<Backend>,
    unbuilt: impl FnOnce() -> Option<Backend>,
) -> Result<Pick, String> {
    if let Some(pick) = chose {
        return Ok(pick);
    }
    if let Some(gpu) = found() {
        return Ok(Pick::Gpu(gpu));
    }
    match unbuilt() {
        None => Ok(Pick::Host),
        Some(gpu) => Err(format!(
            "this host has a {0} GPU, but this build has no {0} backend. \
             Rebuild with --features {0}, or set TESSERA_BACKEND=host \
             or TESSERA_BACKEND=cpu to run on the CPU",
            gpu.name()
        )),
    }
}

/// A `TESSERA_BACKEND` value this build can use, if any.
fn chosen(value: Option<&str>) -> Option<Pick> {
    match value? {
        "host" => return Some(Pick::Host),
        "cpu" => return Some(Pick::Cpu),
        _ => {}
    }
    let named = Backend::named(value?)?;
    if !tessera_engine::built(named) {
        let names: Vec<&str> = gpus().map(Backend::name).collect();
        panic!(
            "TESSERA_BACKEND={}: this build supports host, cpu and {}",
            named.name(),
            names.join(", ")
        );
    }
    Some(Pick::Gpu(named))
}

/// The `TESSERA_` variables.
#[derive(Deserialize)]
struct Env {
    backend: Option<String>,
    lanes: Option<usize>,
    costs: Option<PathBuf>,
    check: Option<PathBuf>,
    names: Option<PathBuf>,
    recipes: Option<PathBuf>,
    emulate: Option<Backend>,
    verbs: Option<String>,
    /// Bytes, maybe suffixed K, M, G or T, or `off`.
    memory: Option<String>,
    /// `true` lets weights page or load by stage.
    allow_weight_streaming: Option<bool>,
    /// `true` copies paged weights ahead of their reader.
    stage_weights: Option<bool>,
    /// `cached` or `direct`.
    reads: Option<String>,
    /// Launches per profile report, or `dynamic`.
    profile: Option<String>,
    kernels: Option<PathBuf>,
    /// Compiled image cache directory, or `off`.
    kernel_cache: Option<String>,
    /// Extra NVRTC or hiprtc flags, whitespace separated.
    nvrtc: Option<String>,
    dump_sites: Option<PathBuf>,
    lower_report: Option<PathBuf>,
    device: Option<usize>,
    /// Display-carveout lender: `1`/`on`, `off`, or socket path.
    attic: Option<String>,
    /// Key file for the display-carveout lender.
    attic_key_file: Option<PathBuf>,
    /// Minimum batch rows for split-batch overlap, or `0`.
    split_rows: Option<usize>,
    /// Minimum batch rows for row ownership, or `0`.
    own_rows: Option<usize>,
    /// Sidecar vision checkpoint path override.
    vision_path: Option<PathBuf>,
}

/// A variable a request may set for one command.
pub struct Knob {
    /// The `Env` field, so `TESSERA_` plus this in capitals.
    pub name: &'static str,
    /// The knob's effect, for the model that picks commands.
    pub about: &'static str,
    /// A JSON schema `pattern` that values must match.
    pub pattern: &'static str,
    /// Whether `read` takes a value.
    pub takes: fn(&str) -> bool,
}

/// The variables a request may set.
pub const KNOBS: [Knob; 2] = [
    Knob {
        name: "profile",
        about: "a count times kernels, one report per that many launches. dynamic times requests that ask",
        pattern: "^([1-9][0-9]{0,8}|dynamic)$",
        takes: |v| v == "dynamic" || v.parse::<u32>().is_ok_and(|n| n > 0),
    },
    Knob {
        name: "allow_weight_streaming",
        about: "true lets weights page from the host when the model does not fit",
        pattern: "^true$",
        takes: |v| v == "true",
    },
];

/// The `TESSERA_` name of knob `name`.
pub fn knob_var(name: &str) -> String {
    format!("TESSERA_{}", name.to_ascii_uppercase())
}

/// Every environment variable `read` accepts, sorted.
pub fn env_vars() -> Vec<String> {
    struct Probe(&'static [&'static str]);
    impl<'de> serde::Deserializer<'de> for &mut Probe {
        type Error = serde::de::value::Error;
        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            _: V,
        ) -> Result<V::Value, Self::Error> {
            self.0 = fields;
            Err(serde::de::Error::custom(""))
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes
            byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _: V,
        ) -> Result<V::Value, Self::Error> {
            Err(serde::de::Error::custom(""))
        }
    }
    let mut probe = Probe(&[]);
    let _ = <Env as Deserialize>::deserialize(&mut probe);
    let mut vars: Vec<String> = probe
        .0
        .iter()
        .map(|f| format!("TESSERA_{}", f.to_ascii_uppercase()))
        .collect();
    for extra in [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_TOKEN",
        "SPARK_ATTIC_KEY_FILE",
        "SPARK_ATTIC_SOCK",
    ] {
        vars.push(extra.to_string());
    }
    vars.extend(TOOLKIT_VARS.map(String::from));
    vars.sort();
    vars
}

/// Variables that name a GPU toolkit folder.
const TOOLKIT_VARS: [&str; 3] = ["CUDA_HOME", "CUDA_PATH", "ROCM_PATH"];

/// The settings for `read`, filled on the first call.
static CURRENT: RwLock<Option<Settings>> = RwLock::new(None);

/// `TESSERA_` variables, with any knobs over them.
pub fn read() -> Settings {
    if let Some(current) = CURRENT.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return current.clone();
    }
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    current.get_or_insert_with(|| parse(&[])).clone()
}

/// Sets knobs over the environment. `[]` clears all knobs.
pub fn knobs(knobs: &[(String, String)]) -> Result<(), String> {
    for (name, value) in knobs {
        let Some(knob) = KNOBS.iter().find(|k| k.name == name) else {
            return Err(format!("{name} is not a knob"));
        };
        if !(knob.takes)(value) {
            return Err(format!(
                "{}={value} does not match the knob pattern",
                knob_var(name)
            ));
        }
    }
    let settings = parse(knobs);
    *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = Some(settings);
    Ok(())
}

/// Reads `TESSERA_` variables. Bad values panic, empty ones are unset.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
fn parse(knobs: &[(String, String)]) -> Settings {
    let mut set: Vec<(String, String)> = std::env::vars().filter(|(_, v)| !v.is_empty()).collect();
    for (name, value) in knobs {
        let var = knob_var(name);
        set.retain(|(k, _)| *k != var);
        set.push((var, value.clone()));
    }
    let env: Env = envy::prefixed("TESSERA_")
        .from_iter(set)
        .unwrap_or_else(|e| panic!("TESSERA_ environment: {e}"));
    if let Some(device) = env.device {
        tessera_engine::select(device);
    }
    let chose = chosen(env.backend.as_deref());
    let cache = |dir: &str| Some(std::env::home_dir()?.join(".cache/tessera").join(dir));
    let costs = env.costs.or_else(|| cache("costs"));
    let check = env.check.or_else(|| cache("check"));
    let recipes = env.recipes.or_else(|| cache("recipes"));
    let kernel_cache = match env.kernel_cache.as_deref() {
        Some("off") => None,
        Some(path) => Some(PathBuf::from(path)),
        None => cache("kernels"),
    };
    let nvrtc = env
        .nvrtc
        .as_deref()
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    let (profile, asks) = match env.profile.as_deref() {
        None => (None, None),
        Some("dynamic") => (None, Some(Asks::default())),
        Some(n) => match n.parse::<u64>() {
            Ok(n) => ((n > 0).then_some(n), None),
            Err(e) => panic!("TESSERA_PROFILE={n}: want a count or dynamic: {e}"),
        },
    };
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let mut toolkit_homes = Vec::new();
    for name in TOOLKIT_VARS {
        toolkit_homes.extend(
            var(name)
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| (name.to_string(), p)),
        );
    }
    let hub = (var("HF_HUB_CACHE"))
        .or_else(|| var("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| Some(std::env::home_dir()?.join(".cache/huggingface/hub")));
    let mut settings = Settings {
        backend: Pick::Host,
        host_lanes: env.lanes.unwrap_or(32),
        costs,
        check,
        names: env.names,
        recipes,
        emulate: env.emulate,
        verbs: env.verbs,
        memory: env.memory.map_or(Memory::Device, |m| memory(&m)),
        weight_streaming: env.allow_weight_streaming.unwrap_or(false),
        weight_staging: env.stage_weights.unwrap_or(false),
        reads: env.reads.map_or(Reads::Cached, |r| reads(&r)),
        hub,
        temp: Some(std::env::temp_dir()),
        hf_token: token(&var, std::env::home_dir()),
        profile,
        asks,
        kernels: env.kernels,
        kernel_cache,
        toolkit_homes,
        nvrtc,
        dump_sites: env.dump_sites,
        lower_report: env.lower_report,
        device: env.device,
        attic: parse_attic(env.attic.as_deref(), env.attic_key_file, &var),
        split_rows: env.split_rows.unwrap_or(4096),
        own_rows: env.own_rows.unwrap_or(64),
        vision_path: env.vision_path,
    };
    let backend = decide(chose, || automatic(&settings), tessera_engine::unbuilt);
    settings.backend = backend.unwrap_or_else(|e| panic!("{e}"));
    settings
}

/// The Hugging Face host.
pub const HUB: &str = "huggingface.co";

/// The hub URL of `file` in `repo` at `revision`.
pub fn resolve(repo: &str, revision: &str, file: &str) -> String {
    format!("https://{HUB}/{repo}/resolve/{revision}/{file}")
}

/// `HF_TOKEN`, else the token file the Hugging Face tools write.
fn token(var: &dyn Fn(&str) -> Option<PathBuf>, home: Option<PathBuf>) -> Option<String> {
    let text = match var("HF_TOKEN") {
        Some(t) => t.to_string_lossy().into_owned(),
        None => {
            let home = var("HF_HOME").or_else(|| Some(home?.join(".cache/huggingface")));
            std::fs::read_to_string(home?.join("token")).ok()?
        }
    };
    Some(text.trim().to_string()).filter(|t| !t.is_empty())
}

/// A `TESSERA_MEMORY` value. Bad values panic.
fn memory(value: &str) -> Memory {
    if value == "off" {
        return Memory::Off;
    }
    let units = [("K", 10), ("M", 20), ("G", 30), ("T", 40)];
    let (digits, shift) = units
        .iter()
        .find_map(|(u, shift)| Some((value.strip_suffix(u)?, *shift)))
        .unwrap_or((value, 0));
    match digits.parse::<u64>() {
        Ok(n) => Memory::Bytes(n << shift),
        Err(e) => panic!("TESSERA_MEMORY={value}: {e}"),
    }
}

/// A `TESSERA_READS` value. Bad values panic.
fn reads(value: &str) -> Reads {
    match value {
        "cached" => Reads::Cached,
        "direct" => Reads::Direct,
        _ => panic!("TESSERA_READS={value}: want cached or direct"),
    }
}

/// Default `spark-attic` settings, honoring `SPARK_ATTIC_*` overrides.
#[allow(clippy::disallowed_methods, reason = "the one sanctioned reader")]
pub fn attic_default() -> Attic {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    Attic {
        socket: var("SPARK_ATTIC_SOCK").unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_SOCKET)),
        key_file: var("SPARK_ATTIC_KEY_FILE")
            .unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_KEY_FILE)),
    }
}

/// Parses `TESSERA_ATTIC` and `TESSERA_ATTIC_KEY_FILE`.
fn parse_attic(
    value: Option<&str>,
    key_file: Option<PathBuf>,
    var: &dyn Fn(&str) -> Option<PathBuf>,
) -> Option<Attic> {
    let raw = value?;
    let socket = match raw {
        "0" | "off" | "false" => return None,
        "1" | "on" | "true" => {
            var("SPARK_ATTIC_SOCK").unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_SOCKET))
        }
        other => PathBuf::from(other),
    };
    let key_file = key_file
        .or_else(|| var("SPARK_ATTIC_KEY_FILE"))
        .unwrap_or_else(|| PathBuf::from(Attic::DEFAULT_KEY_FILE));
    Some(Attic { socket, key_file })
}

#[cfg(test)]
mod lib_test;
