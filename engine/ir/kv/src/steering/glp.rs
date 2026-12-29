//! GGUF rank-one control vectors.

use super::{MANIFEST, Mode, Model, PAYLOAD, Profile, Schedule, Scope, hex};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

struct Header<'a>(&'a [u8]);

enum Field<'a> {
    Text(&'a str),
    Integer(i128),
    Float(f64),
    Scales(Vec<f64>),
    Other,
}

impl Field<'_> {
    fn number(&self) -> Result<f64, String> {
        match self {
            Self::Float(x) if x.is_finite() => Ok(*x),
            Self::Integer(n) => Ok(*n as f64),
            _ => Err("expected finite GLP number".into()),
        }
    }

    fn text(&self) -> Result<&str, String> {
        match self {
            Self::Text(s) if !s.is_empty() => Ok(s),
            _ => Err("expected non-empty GLP string".into()),
        }
    }
}

impl<'a> Header<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let (bytes, tail) = self.0.split_first_chunk::<N>().ok_or("short GGUF header")?;
        self.0 = tail;
        Ok(*bytes)
    }

    fn word(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    fn size(&mut self) -> Result<usize, String> {
        usize::try_from(u64::from_le_bytes(self.take()?)).map_err(|_| "GGUF size overflow".into())
    }

    fn text(&mut self) -> Result<&'a str, String> {
        let size = self.size()?;
        let (bytes, tail) = self.0.split_at_checked(size).ok_or("short GGUF string")?;
        self.0 = tail;
        std::str::from_utf8(bytes).map_err(|e| format!("GGUF string: {e}"))
    }

    fn scalar(&mut self, ty: u32) -> Result<Field<'a>, String> {
        Ok(match ty {
            0 => Field::Integer(u8::from_le_bytes(self.take()?).into()),
            1 => Field::Integer(i8::from_le_bytes(self.take()?).into()),
            2 => Field::Integer(u16::from_le_bytes(self.take()?).into()),
            3 => Field::Integer(i16::from_le_bytes(self.take()?).into()),
            4 => Field::Integer(self.word()?.into()),
            5 => Field::Integer(i32::from_le_bytes(self.take()?).into()),
            6 => Field::Float(f64::from(f32::from_le_bytes(self.take()?))),
            7 if self.take::<1>()?[0] <= 1 => Field::Other,
            8 => Field::Text(self.text()?),
            10 => Field::Integer(u64::from_le_bytes(self.take()?).into()),
            11 => Field::Integer(i64::from_le_bytes(self.take()?).into()),
            12 => Field::Float(f64::from_le_bytes(self.take()?)),
            _ => return Err("unsupported GGUF metadata type".into()),
        })
    }

    fn fields(&mut self, count: usize) -> Result<HashMap<&'a str, Field<'a>>, String> {
        let mut fields = HashMap::new();
        for _ in 0..count {
            let key = self.text()?;
            let ty = self.word()?;
            let field = if ty == 9 {
                let item = self.word()?;
                let n = self.size()?;
                let mut scales = Vec::new();
                for _ in 0..n {
                    let value = self.scalar(item)?;
                    if key == "glp.layer_scales" {
                        scales.push(value.number()?);
                    }
                }
                Field::Scales(scales)
            } else {
                self.scalar(ty)?
            };
            if fields.insert(key, field).is_some() {
                return Err(format!("duplicate GGUF metadata: {key}"));
            }
        }
        Ok(fields)
    }
}

fn aligned(n: usize, align: usize, file: &[u8]) -> Result<usize, String> {
    let end = n
        .checked_next_multiple_of(align)
        .ok_or("GGUF offset overflow")?;
    if file
        .get(n..end)
        .is_none_or(|pad| pad.iter().any(|&b| b != 0))
    {
        return Err("invalid GGUF padding".into());
    }
    Ok(end)
}

pub(super) fn load(file: &[u8], model: Model<'_>) -> Result<Profile, String> {
    let header = &file[..file.len().min(MANIFEST)];
    let mut h = Header(&header[4..]);
    if !matches!(h.word()?, 2 | 3) {
        return Err("unsupported GGUF version".into());
    }
    let n = h.size()?;
    let count = h.size()?;
    let fields = h.fields(count)?;
    let get = |key: &str| fields.get(key).ok_or_else(|| format!("missing {key}"));
    if !matches!(get("glp.spec_version")?, Field::Integer(1..=3))
        || !matches!(get("glp.rank")?, Field::Integer(1))
        || fields.contains_key("glp.dir_scales")
    {
        return Err("GLP requires spec 1 through 3 and rank 1".into());
    }
    let mode = match get("glp.mode")?.text()? {
        "project" => Mode::Project,
        "add" => Mode::Add,
        _ => return Err("unsupported GLP mode".into()),
    };
    if !matches!(
        get("glp.hook_point")?.text()?,
        "residual_stream_post_layer" | "ffn_out_pre_residual"
    ) {
        return Err("incompatible GLP hook_point".into());
    }
    let revision = model
        .revision
        .ok_or("GLP requires a known model revision")?;
    let pin = get("glp.base_revision")
        .or_else(|_| get("general.base_model.0.version"))?
        .text()?;
    if pin != revision {
        return Err("GLP base_revision mismatch".into());
    }
    let align = match fields.get("general.alignment") {
        None => 32,
        Some(Field::Integer(a)) => usize::try_from(*a)
            .ok()
            .filter(|n| n.is_power_of_two() && *n <= MANIFEST)
            .ok_or("invalid GGUF alignment")?,
        _ => return Err("invalid GGUF alignment".into()),
    };
    let base = fields
        .get("glp.alpha_default")
        .map(Field::number)
        .transpose()?
        .unwrap_or(1.0);
    let scales = match fields.get("glp.layer_scales") {
        None => None,
        Some(Field::Scales(values)) => Some(values),
        _ => return Err("invalid GLP layer_scales".into()),
    };
    let width = model.hidden.checked_mul(4).ok_or("GLP width overflow")?;
    if width == 0 || n == 0 || n > model.layers || n > PAYLOAD.min(file.len()) / width {
        return Err("invalid GLP size".into());
    }
    let mut layers = Vec::new();
    let mut alphas = Vec::new();
    for _ in 0..n {
        let layer: u32 = h
            .text()?
            .strip_prefix("direction.")
            .and_then(|s| s.parse().ok())
            .ok_or("invalid GLP tensor name")?;
        if layer == 0
            || layer as usize >= model.layers
            || layers.last().is_some_and(|&l| l >= layer)
        {
            return Err("invalid GLP layer order or bounds".into());
        }
        let scale = match scales {
            Some(v) => *v.get(layer as usize).ok_or("short GLP layer_scales")?,
            None => 1.0,
        };
        if h.word()? != 1 || h.size()? != model.hidden || h.word()? != 0 {
            return Err("expected a hidden-width GLP F32 vector".into());
        }
        let offset = h.size()?;
        if offset
            != layers
                .len()
                .checked_mul(width.next_multiple_of(align))
                .ok_or("GLP offset overflow")?
        {
            return Err("unexpected GLP tensor offset".into());
        }
        layers.push(layer);
        alphas.push(base * scale);
    }
    let mut pos = aligned(header.len() - h.0.len(), align, file)?;
    let mut payload = Vec::with_capacity(n * width);
    for _ in 0..n {
        pos = aligned(pos, align, file)?;
        payload.extend_from_slice(file.get(pos..pos + width).ok_or("short GLP vector")?);
        pos += width;
    }
    if pos != file.len() && aligned(pos, align, file)? != file.len() {
        return Err("trailing GGUF bytes".into());
    }
    let digest = get("glp.content_sha256")?.text()?;
    let name: String = get("general.name")?
        .text()?
        .chars()
        .skip_while(|c| !c.is_ascii_alphanumeric())
        .take(128)
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '-'
            }
        })
        .collect();
    let generator = get("glp.generator")?.text()?;
    let identity = json!({
        "alphas": alphas,
        "directions": {"byte_count": payload.len(), "dtype": "float32-le", "file": "directions.f32", "sha256": digest},
        "layers": layers,
        "mode": mode,
        "model": {"hidden_size":model.hidden, "layer_count":model.layers, "revision":revision},
        "profile_name": name,
        "provenance": {
            "dataset_manifests": {"final":digest, "train":digest, "validation":digest},
            "extraction_commit": digest,
            "extraction_tool": format!("glp:{generator}"),
            "fit_sha256": hex(&Sha256::digest(file)),
        },
        "schema_version": 1,
        "scope": "full",
    });
    let raw = serde_json::to_vec(&identity).map_err(|e| e.to_string())?;
    Schedule {
        name,
        scope: Scope::Full,
        mode,
        layers,
        alphas,
    }
    .validate(model, &raw, &payload, digest)
}
