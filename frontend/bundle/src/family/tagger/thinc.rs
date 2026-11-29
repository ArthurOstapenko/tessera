// SPDX-License-Identifier: MIT
// Ported from spaCy. Copyright ExplosionAI GmbH, see LICENSE.md.

//! Thinc's saved models: msgpack nodes, attributes and float arrays.

use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::collections::HashMap;
use std::fmt;
use tessera_tokenize::Error;

pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// One layer: its name, integer attributes and parameter arrays.
pub struct Node {
    pub name: String,
    pub attrs: HashMap<String, i64>,
    pub params: HashMap<String, Array>,
}

/// One borrowed msgpack scalar, skipping compound values.
enum Atom<'a> {
    U64(u64),
    I64(i64),
    Str(&'a str),
    Bytes(&'a [u8]),
    Other,
}

impl<'a> Atom<'a> {
    fn as_key(&self) -> Option<&'a [u8]> {
        match *self {
            Self::Str(s) => Some(s.as_bytes()),
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I64(v) => Some(v),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for Atom<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct AtomVisitor;
        impl<'de> Visitor<'de> for AtomVisitor {
            type Value = Atom<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any msgpack value")
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(Atom::U64(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(Atom::I64(v))
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(Atom::Str(v))
            }
            fn visit_borrowed_bytes<E>(self, v: &'de [u8]) -> Result<Self::Value, E> {
                Ok(Atom::Bytes(v))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(Atom::Other)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(Atom::Other)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(Atom::Other)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(Atom::Other)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Atom::Other)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Atom::Other)
            }
        }
        d.deserialize_any(AtomVisitor)
    }
}

struct NodeMeta<'a>(Option<&'a str>);

impl<'de> Deserialize<'de> for NodeMeta<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = NodeMeta<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a node map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut name = None;
                while let Some(k) = map.next_key::<Atom<'de>>()? {
                    if k.as_key() == Some(b"name") && name.is_none() {
                        name = map.next_value::<Atom<'de>>()?.as_str();
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
                Ok(NodeMeta(name))
            }
        }
        d.deserialize_map(V)
    }
}

struct RawAttrMap(HashMap<String, i64>);

impl<'de> Deserialize<'de> for RawAttrMap {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawAttrMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an attrs map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                while let Some(k) = map.next_key::<Atom<'de>>()? {
                    let v = map.next_value::<Atom<'de>>()?;
                    if let (Some(k), Some(raw)) = (k.as_str(), v.as_key())
                        && let Ok(inner) = rmp_serde::from_slice::<Atom<'_>>(raw)
                        && let Some(n) = inner.as_i64()
                    {
                        out.insert(k.to_string(), n);
                    }
                }
                Ok(RawAttrMap(out))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawAttrMap(HashMap::new()))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawAttrMap(HashMap::new()))
            }
        }
        d.deserialize_any(V)
    }
}

struct ShapeSeq(Option<Vec<usize>>);

impl<'de> Deserialize<'de> for ShapeSeq {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = ShapeSeq;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a shape sequence")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                let mut ok = true;
                while let Some(v) = seq.next_element::<Atom<'de>>()? {
                    match v.as_u64() {
                        Some(n) => out.push(n as usize),
                        None => ok = false,
                    }
                }
                Ok(ShapeSeq(ok.then_some(out)))
            }
        }
        d.deserialize_seq(V)
    }
}

struct RawArray<'a> {
    kind: Option<&'a str>,
    shape: Option<Option<Vec<usize>>>,
    data: Option<&'a [u8]>,
}

impl<'de> Deserialize<'de> for RawArray<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawArray<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a parameter array map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let (mut kind, mut shape, mut data) = (None, None, None);
                while let Some(k) = map.next_key::<Atom<'de>>()? {
                    match k.as_key() {
                        Some(b"type") if kind.is_none() => {
                            kind = map.next_value::<Atom<'de>>()?.as_str();
                        }
                        Some(b"shape") if shape.is_none() => {
                            shape = Some(map.next_value::<ShapeSeq>()?.0);
                        }
                        Some(b"data") if data.is_none() => {
                            data = map.next_value::<Atom<'de>>()?.as_key();
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }
                Ok(RawArray { kind, shape, data })
            }
        }
        d.deserialize_map(V)
    }
}

struct RawParamMap<'a>(Vec<(&'a str, RawArray<'a>)>);

impl<'de> Deserialize<'de> for RawParamMap<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawParamMap<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a params map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some(k) = map.next_key::<Atom<'de>>()? {
                    if let Some(k) = k.as_str() {
                        out.push((k, map.next_value::<RawArray<'de>>()?));
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }
                Ok(RawParamMap(out))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawParamMap(Vec::new()))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawParamMap(Vec::new()))
            }
        }
        d.deserialize_any(V)
    }
}

struct Model<'a> {
    nodes: Option<Vec<NodeMeta<'a>>>,
    attrs: Option<Vec<RawAttrMap>>,
    params: Option<Vec<RawParamMap<'a>>>,
}

impl<'de> Deserialize<'de> for Model<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Model<'de>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Thinc model map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let (mut nodes, mut attrs, mut params) = (None, None, None);
                while let Some(k) = map.next_key::<Atom<'de>>()? {
                    match k.as_key() {
                        Some(b"nodes") if nodes.is_none() => nodes = Some(map.next_value()?),
                        Some(b"attrs") if attrs.is_none() => attrs = Some(map.next_value()?),
                        Some(b"params") if params.is_none() => params = Some(map.next_value()?),
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }
                Ok(Model {
                    nodes,
                    attrs,
                    params,
                })
            }
        }
        d.deserialize_map(V)
    }
}

fn decode_array(raw: RawArray<'_>) -> Result<Array, Error> {
    if raw.kind != Some("<f4") {
        return Err(format!("array of {:?}, not little-endian f32", raw.kind).into());
    }
    let shape = raw
        .shape
        .ok_or("array without a shape")?
        .ok_or("bad array shape")?;
    let bytes = raw.data.ok_or("array without data")?;
    let data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(Array { shape, data })
}

/// Each layer of a saved Thinc model, in index order.
pub fn read(bytes: &[u8]) -> Result<Vec<Node>, Error> {
    let model: Model<'_> = rmp_serde::from_slice(bytes)?;
    let nodes = model.nodes.ok_or("model without nodes")?;
    let mut attrs = model.attrs.ok_or("model without attrs")?.into_iter();
    let mut params = model.params.ok_or("model without params")?.into_iter();
    let mut out = Vec::with_capacity(nodes.len());
    for node in nodes {
        let ints = attrs.next().map_or_else(HashMap::new, |a| a.0);
        let raw_params = params.next().map_or_else(Vec::new, |p| p.0);
        let mut arrays = HashMap::with_capacity(raw_params.len());
        for (k, raw) in raw_params {
            arrays.insert(k.to_string(), decode_array(raw)?);
        }
        out.push(Node {
            name: node.0.unwrap_or_default().to_string(),
            attrs: ints,
            params: arrays,
        });
    }
    Ok(out)
}

/// The `lexeme_norm` table of a pipeline's `vocab/lookups.bin`.
pub(super) fn lexeme_norms(bytes: &[u8]) -> Result<HashMap<u64, String>, Error> {
    struct Table(HashMap<u64, String>);
    impl<'de> Deserialize<'de> for Table {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct TV;
            impl<'de> Visitor<'de> for TV {
                type Value = Table;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a lexeme_norm map")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                    while let Some(k) = map.next_key::<Atom<'de>>()? {
                        let v = map.next_value::<Atom<'de>>()?;
                        if let (Some(k), Some(v)) = (k.as_u64(), v.as_str()) {
                            out.insert(k, v.to_string());
                        }
                    }
                    Ok(Table(out))
                }
                fn visit_unit<E>(self) -> Result<Self::Value, E> {
                    Ok(Table(HashMap::new()))
                }
                fn visit_none<E>(self) -> Result<Self::Value, E> {
                    Ok(Table(HashMap::new()))
                }
            }
            d.deserialize_any(TV)
        }
    }

    struct Norms(HashMap<u64, String>);
    impl<'de> Deserialize<'de> for Norms {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct RV;
            impl<'de> Visitor<'de> for RV {
                type Value = Norms;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a lookups map")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = None;
                    while let Some(k) = map.next_key::<Atom<'de>>()? {
                        if k.as_key() == Some(b"lexeme_norm") && out.is_none() {
                            out = Some(map.next_value::<Table>()?.0);
                        } else {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                    Ok(Norms(out.unwrap_or_default()))
                }
            }
            d.deserialize_map(RV)
        }
    }

    Ok(rmp_serde::from_slice::<Norms>(bytes)?.0)
}
