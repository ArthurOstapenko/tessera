//! The `/v1/embeddings` request body.

use super::{Bag, Refusal, bad, check_bag, check_model, refuse};
use crate::Model;
use serde::Deserialize;
use serde::de::{self, IgnoredAny, SeqAccess, Visitor};
use serde_json::Value;
use std::borrow::Cow;
use tessera_tasks::api::{EmbedInput, EmbedMessage, EmbedOptions, EmbedPart};
use tessera_tasks::vision::decode_uri;

macro_rules! map_visit {
    ($ty:ident, $expect:literal, { $($key:literal => $field:ident),+ $(,)? }, |$r:ident, $k:ident, $m:ident| $unk:expr $(, $req:ident: $name:literal)*) => {
        impl<'de> Deserialize<'de> for $ty<'de> {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct Visit;
                impl<'de> Visitor<'de> for Visit {
                    type Value = $ty<'de>;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str($expect)
                    }
                    fn visit_map<A: de::MapAccess<'de>>(self, mut $m: A) -> Result<Self::Value, A::Error> {
                        let mut $r = $ty::default();
                        while let Some($k) = $m.next_key::<Cow<'de, str>>()? {
                            match $k.as_ref() {
                                $($key => $r.$field = $m.next_value()?,)+
                                _ => $unk,
                            }
                        }
                        $(if $r.$req.is_none() { return Err(de::Error::missing_field($name)); })*
                        Ok($r)
                    }
                }
                d.deserialize_map(Visit)
            }
        }
    };
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EmbedInputWire {
    Text(String),
    Texts(Vec<String>),
    Ids(Vec<u32>),
    IdLists(Vec<Vec<u32>>),
}

#[derive(Default)]
struct ImageUrl<'a> {
    url: Option<Cow<'a, str>>,
    extra: Vec<String>,
}

map_visit!(ImageUrl, "an image_url object", { "url" => url }, |r, k, m| {
    let _: IgnoredAny = m.next_value()?;
    r.extra.push(k.into_owned());
}, url: "url");

#[derive(Default)]
struct EmbedPartWire<'a> {
    kind: Option<Cow<'a, str>>,
    text: Option<Cow<'a, str>>,
    image_url: Option<ImageUrl<'a>>,
    image: Option<Cow<'a, str>>,
    extra: Vec<String>,
}

map_visit!(
    EmbedPartWire,
    "a message content part",
    { "type" => kind, "text" => text, "image_url" => image_url, "image" => image },
    |r, k, m| {
        let _: IgnoredAny = m.next_value()?;
        r.extra.push(k.into_owned());
    },
    kind: "type"
);

enum EmbedContent<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<EmbedPartWire<'a>>),
}

impl<'de> Deserialize<'de> for EmbedContent<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> Visitor<'de> for Visit {
            type Value = EmbedContent<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string or content parts")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(EmbedContent::Text(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(EmbedContent::Text(Cow::Owned(v.to_owned())))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element()? {
                    parts.push(part);
                }
                Ok(EmbedContent::Parts(parts))
            }
        }
        d.deserialize_any(Visit)
    }
}

#[derive(Default)]
struct EmbedMsgWire<'a> {
    role: Option<Cow<'a, str>>,
    content: Option<EmbedContent<'a>>,
    extra: Vec<String>,
}

map_visit!(
    EmbedMsgWire,
    "a message object",
    { "role" => role, "content" => content },
    |r, k, m| {
        let _: IgnoredAny = m.next_value()?;
        r.extra.push(k.into_owned());
    },
    role: "role",
    content: "content"
);

#[derive(Default)]
struct EmbedRequest<'a> {
    model: Option<Value>,
    input: Option<EmbedInputWire>,
    messages: Option<Vec<EmbedMsgWire<'a>>>,
    dimensions: Option<usize>,
    encoding_format: Option<Cow<'a, str>>,
    normalize: Option<bool>,
    add_generation_prompt: Option<bool>,
    extra: Bag,
}

map_visit!(
    EmbedRequest,
    "an embeddings request object",
    {
        "model" => model,
        "input" => input,
        "messages" => messages,
        "dimensions" => dimensions,
        "encoding_format" => encoding_format,
        "normalize" => normalize,
        "add_generation_prompt" => add_generation_prompt,
    },
    |r, k, m| { r.extra.insert(k.into_owned(), m.next_value()?); }
);

/// Parses and validates `/v1/embeddings` in one zero-copy pass.
pub(crate) fn parse_embeddings(
    model: &Model,
    body: &[u8],
) -> Result<(Vec<EmbedInput>, EmbedOptions, bool), Refusal> {
    let req: EmbedRequest<'_> =
        serde_json::from_slice(body).map_err(|e| refuse(400, e.to_string(), None))?;
    check_model(model, req.model.as_ref(), |m| m == model.info.name)?;
    let mut nested = Vec::new();
    for (i, msg) in req.messages.iter().flatten().enumerate() {
        nested.extend(msg.extra.iter().map(|k| format!("messages[{i}].{k}")));
        if let Some(EmbedContent::Parts(parts)) = &msg.content {
            for (j, part) in parts.iter().enumerate() {
                let p = format!("messages[{i}].content[{j}]");
                nested.extend(part.extra.iter().map(|k| format!("{p}.{k}")));
                for k in part.image_url.iter().flat_map(|u| &u.extra) {
                    nested.push(format!("{p}.image_url.{k}"));
                }
            }
        }
    }
    check_bag(model, &req.extra, nested)?;
    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(_) => {
            return Err(bad(
                "`encoding_format` must be \"float\" or \"base64\"",
                "encoding_format",
            ));
        }
    };
    if req.dimensions == Some(0) {
        return Err(bad("`dimensions` must be positive", "dimensions"));
    }
    let options = EmbedOptions {
        dimensions: req.dimensions,
        normalize: req.normalize.unwrap_or(true),
    };
    if let Some(input) = req.input {
        let items = match input {
            EmbedInputWire::Text(s) => vec![EmbedInput::Text(s)],
            EmbedInputWire::Texts(v) if !v.is_empty() => {
                v.into_iter().map(EmbedInput::Text).collect()
            }
            EmbedInputWire::Ids(ids) if !ids.is_empty() => vec![EmbedInput::Tokens(ids)],
            EmbedInputWire::IdLists(ls) if !ls.is_empty() && ls.iter().all(|x| !x.is_empty()) => {
                ls.into_iter().map(EmbedInput::Tokens).collect()
            }
            _ => return Err(bad("`input` must not be empty", "input")),
        };
        return Ok((items, options, as_base64));
    }
    let msgs = req
        .messages
        .filter(|m| !m.is_empty())
        .ok_or_else(|| bad("`input` or non-empty `messages` is required", "input"))?;
    let mut out = Vec::with_capacity(msgs.len());
    for msg in msgs {
        let parts = match msg.content.unwrap() {
            EmbedContent::Text(t) => vec![EmbedPart::Text(t.into_owned())],
            EmbedContent::Parts(ps) => ps
                .into_iter()
                .map(|p| match p.kind.unwrap().as_ref() {
                    "text" => p
                        .text
                        .map(|t| EmbedPart::Text(t.into_owned()))
                        .ok_or_else(|| bad("missing `text` field", "messages")),
                    k @ ("image_url" | "image") => {
                        let uri = if k == "image_url" {
                            p.image_url.and_then(|u| u.url)
                        } else {
                            p.image
                        }
                        .ok_or_else(|| bad("missing image payload", "messages"))?;
                        decode_uri(&uri)
                            .map(EmbedPart::Image)
                            .map_err(|e| bad(e.to_string(), "messages"))
                    }
                    other => Err(bad(
                        format!("unsupported content part type `{other}`"),
                        "messages",
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        out.push(EmbedMessage {
            role: msg.role.unwrap().into_owned(),
            parts,
        });
    }
    let item = EmbedInput::Messages {
        messages: out,
        add_generation_prompt: req.add_generation_prompt.unwrap_or(true),
    };
    Ok((vec![item], options, as_base64))
}
