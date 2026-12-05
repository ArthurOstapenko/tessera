use crate::Overrides;
use crate::names::{Rule, resolve, rules};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;
use tessera_checkpoint::{Error, Offer, Shards, Slice, Stored};
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::keys::Unresolved;
use tessera_engine::shared::Swiglu;
use tessera_engine::{Graph, Norm, PathSeg, Pins, Shape, Steps, Weight};

/// The toy decoder, with its own head.
fn graph() -> Graph {
    let mut c = Config::toy(1, 8);
    c.tied = false;
    stepper::<Norm, Swiglu>(&c)
}

/// Each field's Hugging Face and GGUF spellings.
const SPELLINGS: [(&str, &str, &str); 14] = [
    ("embed", "model.embed_tokens", "token_embd"),
    ("head", "lm_head", "output"),
    ("norm", "model.norm", "output_norm"),
    ("ln1", "input_layernorm", "attn_norm"),
    ("ln2", "post_attention_layernorm", "ffn_norm"),
    ("q", "self_attn.q_proj", "attn_q"),
    ("k", "self_attn.k_proj", "attn_k"),
    ("v", "self_attn.v_proj", "attn_v"),
    ("o", "self_attn.o_proj", "attn_output"),
    ("q_norm", "self_attn.q_norm", "attn_q_norm"),
    ("k_norm", "self_attn.k_norm", "attn_k_norm"),
    ("gate", "mlp.gate_proj", "ffn_gate"),
    ("up", "mlp.up_proj", "ffn_up"),
    ("down", "mlp.down_proj", "ffn_down"),
];

/// A weight path's name, Hugging Face's or GGUF's.
pub(crate) fn tensor_name(path: &[PathSeg], gguf: bool) -> Option<String> {
    use PathSeg::{Field, Index};
    let (field, layer) = match path {
        [Field(f)] => (f, None),
        [Field(layers), Index(i), .., Field(f)] if layers == "layers" => (f, Some(i)),
        _ => return None,
    };
    let (_, hf, ggml) = SPELLINGS.iter().find(|(name, ..)| name == field)?;
    let (name, blocks) = match gguf {
        true => (ggml, "blk"),
        false => (hf, "model.layers"),
    };
    Some(match layer {
        Some(i) => format!("{blocks}.{i}.{name}.weight"),
        None => format!("{name}.weight"),
    })
}

/// Every weight in one spelling, sized to fit.
fn offered(g: &Graph, gguf: bool) -> Vec<Slice> {
    let mut out = Vec::new();
    for w in &g.weights {
        let name = tensor_name(&w.path, gguf).unwrap();
        out.push(slice(name, shape_of(g, &w.ty.shape), Stored::F32));
    }
    out
}

#[test]
fn both_spellings_resolve() {
    let g = graph();
    for gguf in [false, true] {
        let slices = offered(&g, gguf);
        let names: Vec<String> = resolve(&g, &slices, &[])
            .unwrap()
            .into_iter()
            .map(|c| c.name)
            .collect();
        let want: Vec<String> = slices.iter().map(|s| s.name.clone()).collect();
        assert_eq!(names, want);
    }
    let mut conv = offered(&g, false);
    let q = conv
        .iter_mut()
        .find(|s| s.name.contains("0.self_attn.q_proj"))
        .unwrap();
    q.shape = vec![q.shape[0], 2, q.shape[1] / 2];
    assert!(resolve(&g, &conv, &[]).is_ok());
    assert!(rules(include_str!("../names/qwen3_vl.json")).unwrap().len() >= 40);
}

#[test]
fn refuses_doubt() {
    let g = graph();
    let mut slices = offered(&g, false);
    let q = slices
        .iter()
        .find(|s| s.name.contains("0.self_attn.q_proj"))
        .unwrap();
    let extra = Slice {
        name: "model.layers.0.self_attn.q.weight".into(),
        ..q.clone()
    };
    slices.push(extra);
    slices.retain(|s| s.name != "model.norm.weight");
    let down = slices
        .iter_mut()
        .find(|s| s.name.contains("0.mlp.down"))
        .unwrap();
    down.shape.reverse();
    let Err(Unresolved {
        missing, ambiguous, ..
    }) = resolve(&g, &slices, &[])
    else {
        panic!("doubt refused");
    };
    assert_eq!(missing, ["layers.0.mlp.down", "norm"]);
    assert_eq!(ambiguous.len(), 1);
    assert!(ambiguous[0].0.ends_with(".q") && ambiguous[0].1.len() == 2);
}

#[test]
fn rules_decide() {
    let g = graph();
    let mut slices = offered(&g, false);
    slices
        .iter_mut()
        .for_each(|s| s.name = s.name.replace("q_proj", "query"));
    assert!(resolve(&g, &slices, &[]).is_err());
    let repo = rules(r#"{"layers.*.q": "model.layers.*.self_attn.query"}"#).unwrap();
    let names = resolve(&g, &slices, &[&repo]).unwrap();
    let q = "model.layers.0.self_attn.q_proj.weight";
    let at = g
        .weights
        .iter()
        .position(|w| tensor_name(&w.path, false).unwrap() == q);
    assert_eq!(
        names[at.unwrap()].name,
        "model.layers.0.self_attn.query.weight"
    );
    let user = rules(r#"{"layers.*.q": "elsewhere.*"}"#).unwrap();
    let failed = resolve(&g, &slices, &[&repo, &user]).unwrap_err();
    assert_eq!(failed.missing, ["layers.0.q", "layers.1.q"]);
    let text = failed.to_string();
    assert!(
        text.contains("layers.0.q (expected elsewhere.0): in no slice"),
        "{text}"
    );
    let wrapped = crate::names::context(
        Box::new(failed),
        "MTP layer 78",
        Some("drop --mtp to serve the target model alone."),
    );
    let shown = wrapped.to_string();
    assert!(shown.contains("MTP layer 78:"), "{shown}");
    assert!(shown.contains("hint: drop --mtp"), "{shown}");
    let wrong = rules(r#"{"norm": "model.layers.0.self_attn.query"}"#).unwrap();
    let failed = resolve(&g, &slices, &[&repo, &wrong]).unwrap_err();
    assert!(
        failed
            .to_string()
            .contains("norm: model.layers.0.self_attn.query.weight")
    );
}

pub(crate) fn slice(
    name: impl Into<String>,
    shape: impl Into<Vec<usize>>,
    stored: Stored,
) -> Slice {
    Slice {
        name: name.into(),
        shape: shape.into(),
        stored,
    }
}

/// `shape` with the sizes `g` fixes.
pub(crate) fn shape_of(g: &Graph, shape: &Shape) -> Vec<usize> {
    let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
    shape.0.iter().map(axis).collect()
}

/// `stem` as a tensor name: bare, or with `.weight`.
pub(crate) fn stem_name(stem: &str, bare: bool) -> String {
    match bare {
        true => stem.to_owned(),
        false => format!("{stem}.weight"),
    }
}

/// Each weight's slice by `rules`. `{}` stems split per expert.
pub(crate) fn rule_slices(
    g: &Graph,
    rules: &[Rule],
    stored: Stored,
    bare: impl Fn(&str) -> bool,
) -> Vec<Slice> {
    let mut out = Vec::new();
    for w in &g.weights {
        let path = PathSeg::dotted(&w.path);
        let hit = rules.iter().find(|(p, _)| *p == path);
        let (_, stem) = hit.unwrap_or_else(|| panic!("no rule for {path}"));
        let shape = shape_of(g, &w.ty.shape);
        if stem.contains("{}") {
            for e in 0..shape[0] {
                let name = stem_name(&stem.replace("{}", &e.to_string()), false);
                out.push(slice(name, &shape[1..], stored));
            }
            continue;
        }
        out.push(slice(stem_name(stem, bare(stem)), shape, stored));
    }
    out
}

/// The pinned form's name for the weight at `dot`.
pub(crate) fn pin_form(g: &Graph, pins: &Pins, dot: &str) -> Option<&'static str> {
    let w = g.weights.iter().find(|w| PathSeg::dotted(&w.path) == dot)?;
    Some(pins.form(&w.path).name())
}

/// Slices with f32 values, packed as little-endian f32.
pub(crate) struct FloatOffer {
    pub(crate) slices: Vec<Slice>,
    pub(crate) floats: HashMap<String, Vec<f32>>,
}

impl Offer for FloatOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let vals = self.floats.get(name).cloned();
        vals.ok_or_else(|| Error::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        let vals = self.floats(name)?;
        Ok(vals.into_iter().flat_map(f32::to_le_bytes).collect())
    }
}

/// A safetensors file. Tensors keep the order they join in.
#[derive(Default)]
pub(crate) struct St {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl St {
    /// Call this before any tensor joins.
    pub(crate) fn meta(&mut self, meta: Value) -> &mut Self {
        self.header.insert("__metadata__".into(), meta);
        self
    }

    pub(crate) fn raw(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        raw: &[u8],
    ) -> &mut Self {
        let from = self.data.len();
        self.data.extend_from_slice(raw);
        let entry =
            json!({"dtype": dtype, "shape": shape, "data_offsets": [from, self.data.len()]});
        self.header.insert(name.into(), entry);
        self
    }

    pub(crate) fn f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> &mut Self {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.raw(name, "F32", shape, &raw)
    }

    pub(crate) fn zeros(&mut self, name: &str, dtype: &str, shape: &[usize]) -> &mut Self {
        let width = match dtype {
            "F32" => 4,
            "F16" | "BF16" => 2,
            "I8" | "U8" | "F8_E4M3" => 1,
            _ => panic!("no width for {dtype}"),
        };
        let raw = vec![0u8; width * shape.iter().product::<usize>()];
        self.raw(name, dtype, shape, &raw)
    }

    pub(crate) fn write(&self, path: &Path) {
        let text = serde_json::to_vec(&self.header).unwrap();
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&text);
        bytes.extend_from_slice(&self.data);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
}

/// `slices` as f32 safetensors. Each slice's values are its index.
fn written(dir: &Path, slices: &[Slice]) {
    let mut st = St::default();
    for (at, s) in slices.iter().enumerate() {
        st.f32(&s.name, &s.shape, &vec![at as f32; s.elements()]);
    }
    st.write(&dir.join("model.safetensors"));
}

#[test]
fn untied_head_loads() {
    let dir = tessera_testkit::Scratch::new("untied");
    let config = json!({
        "model_type": "qwen3", "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 4, "head_dim": 8, "intermediate_size": 32,
        "num_key_value_heads": 2, "rope_theta": 1e4, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let (arch, c) = crate::config(&dir, [1, 8], &Overrides::default()).unwrap();
    let g = (crate::family::decoder::family(&arch).unwrap().step)(&c);
    written(&dir, &offered(&g, false));
    let shards = Shards::open(&dir).unwrap();
    let (weights, _) = crate::pull(&g, &shards, c.stack.layers, &[]).unwrap();
    let head = [PathSeg::Field("head".into())];
    let at = g.weights.iter().position(|w| w.path == head).unwrap();
    let Weight::Floats(t) = &weights[at] else {
        panic!("f32 slices load as floats");
    };
    // lm_head's values, not the embedding's.
    assert!(t.floats().unwrap().iter().all(|v| *v == at as f32));
}

#[test]
fn user_rules_step() {
    let dir = tessera_testkit::Scratch::new("user-rules");
    let config = json!({
        "model_type": "qwen3_5_text", "vocab_size": 64, "hidden_size": 32,
        "num_hidden_layers": 1, "layer_types": ["full_attention"], "head_dim": 16,
        "intermediate_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 6, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 100.0, "partial_rotary_factor": 0.25}
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    St::default()
        .zeros("odd.weight", "F32", &[1])
        .write(&dir.join("model.safetensors"));
    let (user, ov) = ([("embed".into(), "odd".into())], Overrides::default());
    let built = crate::load_named(&dir, [1, 8], &user, Steps::Plain, &ov, None);
    let err = built.err().unwrap().to_string();
    assert!(err.contains("odd.weight has another shape"), "{err}");
}
