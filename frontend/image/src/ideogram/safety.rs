//! Optional Hive v3 text and visual moderation hooks.

use serde_json::{Value, json};
use tessera_tasks::Error;

const HIVE_TEXT_URL: &str = "https://api.thehive.ai/api/v3/hive/text-moderation";
const HIVE_VISUAL_URL: &str = "https://api.thehive.ai/api/v3/hive/visual-moderation";
pub(crate) const HIVE_TEXT_THRESHOLD: f64 = 1.0;
pub(crate) const HIVE_VISUAL_THRESHOLD: f64 = 0.9;

const TEXT_CLASSES: &[&str] = &[
    "bullying",
    "child_exploitation",
    "child_safety",
    "drugs",
    "hate",
    "self_harm",
    "self_harm_intent",
    "sexual",
    "sexual_description",
    "violence",
    "violent_description",
];

const VISUAL_CLASSES: &[&str] = &[
    "general_nsfw",
    "general_suggestive",
    "yes_sexual_activity",
    "yes_sexual_intent",
    "yes_realistic_nsfw",
    "very_bloody",
    "yes_animal_abuse",
    "yes_self_harm",
    "yes_confederate",
    "yes_kkk",
    "yes_nazi",
];

fn parse_flags(payload: &Value, allowed: &[&str], threshold: f64) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let Some(outputs) = payload.get("output").and_then(Value::as_array) else {
        return out;
    };
    for entry in outputs {
        let Some(classes) = entry.get("classes").and_then(Value::as_array) else {
            continue;
        };
        for cls in classes {
            let Some(name) = cls.get("class").and_then(Value::as_str) else {
                continue;
            };
            let Some(val) = cls.get("value").and_then(Value::as_f64) else {
                continue;
            };
            if val >= threshold && allowed.contains(&name) {
                out.push((name.to_string(), val));
            }
        }
    }
    out
}

/// Runs Hive v3 text moderation over `prompt`.
pub(crate) fn moderate_prompt(
    prompt: &str,
    api_key: &str,
    threshold: f64,
) -> Result<Vec<(String, f64)>, Error> {
    let body = serde_json::to_string(&json!({"input": [{"text": prompt}]}))?;
    let resp = tessera_http::client::AGENT
        .post(HIVE_TEXT_URL)
        .set("Authorization", &format!("Bearer {api_key}"))
        .set("Content-Type", "application/json")
        .send_string(&body)?;
    let val: Value = serde_json::from_reader(resp.into_reader())?;
    Ok(parse_flags(&val, TEXT_CLASSES, threshold))
}

/// Runs Hive v3 visual moderation over PNG-encoded image bytes.
pub(crate) fn moderate_image_png(
    png_bytes: &[u8],
    api_key: &str,
    threshold: f64,
) -> Result<Vec<(String, f64)>, Error> {
    let boundary = "----TesseraHiveBoundary7MA4YWxkTrZu0gW";
    let mut payload = Vec::with_capacity(png_bytes.len() + 256);
    payload.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"media\"; filename=\"image.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    payload.extend_from_slice(png_bytes);
    payload.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let resp = tessera_http::client::AGENT
        .post(HIVE_VISUAL_URL)
        .set("Authorization", &format!("Bearer {api_key}"))
        .set(
            "Content-Type",
            &format!("multipart/form-data; boundary={boundary}"),
        )
        .send_bytes(&payload)?;
    let val: Value = serde_json::from_reader(resp.into_reader())?;
    Ok(parse_flags(&val, VISUAL_CLASSES, threshold))
}
