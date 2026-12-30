//! The `save` host call.

use super::{Backend, store::write_atomic};
use crate::machine::{fabric_flag, peers_count, v2_ask, v2_machine};
use crate::source::{Source, Stop};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use tessera_recipe::Recipe;

/// Where `save` writes, and the recipe it completes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Save {
    pub output: Option<PathBuf>,
    pub base: Option<String>,
    /// The recipe's model id. Unset: the server's name.
    pub model: Option<String>,
    /// The v2 variant the overlay entry is for.
    pub variant: Option<String>,
    /// Serve fields the recipe states itself.
    pub stated: Map<String, Value>,
}

/// Sets the model id, variant and stated serve fields.
pub(crate) fn overlay_target(save: &mut Save, src: &Source, flags: &[String]) -> Result<(), Stop> {
    let failed = |e: serde_json::Error| Stop::Failed(e.to_string());
    let Some(state) = &src.v2 else {
        let serve = src.recipe.as_ref().map(|r| serde_json::to_value(&r.serve));
        let stated = match serve.transpose().map_err(failed)? {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        };
        save.model = src.recipe.as_ref().map(|r| r.name.clone());
        save.stated = stated;
        return Ok(());
    };
    let specs = crate::size::specs(&tessera_frontend_settings::read());
    let machine = v2_machine(
        &specs,
        peers_count(flags),
        fabric_flag(flags),
        Some(&state.bundle),
    )?;
    let ask = v2_ask(&state.ask, flags)?;
    let out = tessera_recipe::v2::resolve(&state.bundle, &state.extra, &machine, &ask)?;
    let name = out.raw["chosen"]["variant"]
        .as_str()
        .ok_or_else(|| Stop::Failed("the recipe has no variant for this machine".into()))?;
    let model = &state.bundle.model;
    let variants = model["variants"].as_array().map_or(&[][..], Vec::as_slice);
    let mut stated = Map::new();
    for part in [
        &model["base"],
        variants
            .iter()
            .find(|v| v["name"] == name)
            .unwrap_or(&Value::Null),
    ] {
        if let Value::Object(serve) = &part["serve"] {
            stated.extend(serve.clone());
        }
    }
    save.model = state.bundle.model_id().map(String::from);
    save.variant = Some(name.into());
    save.stated = stated;
    Ok(())
}

/// Writes an overlay entry, or a TOML recipe for `.toml`.
pub(crate) fn save_recipe(
    args: &Value,
    save: &Save,
    backend: &dyn Backend,
) -> Result<Value, String> {
    let lower = match (args.get("lower"), args.get("shape")) {
        (Some(lower), _) => lower.clone(),
        (None, Some(shape)) => json!({ "shape": shape }),
        (None, None) => return Err("save expects {\"lower\": {...}} or {\"shape\": [...]}".into()),
    };
    let serve = args.get("serve").cloned().unwrap_or_else(|| json!({}));
    let mut body = json!({ "lower": lower, "serve": serve });
    if let Some(draft) = args.get("draft") {
        body["draft"] = draft.clone();
    }
    let output = save.output.as_deref();
    let toml = output
        .and_then(|p| p.extension())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    let existing = match output.map(std::fs::read_to_string) {
        Some(Err(e)) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.to_string()),
        found => found.and_then(Result::ok),
    };
    let text = if toml {
        // Daemons read TOML. Drop with them.
        let is_recipe = |t: &&str| Recipe::parse(t, Path::new("recipe.toml")).is_ok();
        let base = match &save.base {
            Some(base) => Some(base.as_str()),
            None => existing.as_deref().filter(is_recipe),
        };
        tessera_recipe::tuned_toml(base, &body).map_err(|e| e.to_string())?
    } else {
        let schema = backend.schema()?;
        let field = |key: &str| {
            let found = schema.get(key).and_then(Value::as_str);
            found.ok_or(format!("`{key}` is missing from the server schema"))
        };
        let (kind, chip) = (field("backend")?, field("chip")?);
        let model = match &save.model {
            Some(model) => model,
            None => field("model")?,
        };
        let nodes = schema
            .get("world_size")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let at = tessera_recipe::TunedScope {
            model,
            nodes: nodes.max(1) as u32,
            backend: kind,
            arch: crate::source::kindling_arch(kind, chip),
            variant: save.variant.as_deref(),
            stated: &save.stated,
        };
        let note = format!("tesserax tune {}", crate::version::build());
        tessera_recipe::tuned_overlay(existing.as_deref(), &at, &body, &note)
            .map_err(|e| e.to_string())?
    };
    let saved_path = match output {
        Some(path) => {
            write_atomic(path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
            Value::String(path.display().to_string())
        }
        None => Value::Null,
    };
    Ok(json!({ "path": saved_path, "text": text }))
}
