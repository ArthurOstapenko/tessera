use super::magic::mode::MagicMode;
use super::safety::*;
use serde_json::{Value, json};

/// Hive's documented v3 text moderation reply.
const TEXT_REPLY: &str = r#"{"task_id": "123456", "model": "hive/text-moderation", "version": "1",
 "output": [{"classes": [
  {"class_name": "bullying", "value": 3}, {"class_name": "drugs", "value": 0},
  {"class_name": "child_exploitation", "value": 0}, {"class_name": "gibberish", "value": 0},
  {"class_name": "self_harm", "value": 0}, {"class_name": "hate", "value": 0},
  {"class_name": "minor_implicitly_mentioned", "value": 0},
  {"class_name": "minor_explicitly_mentioned", "value": 0},
  {"class_name": "phone_number", "value": 0}, {"class_name": "promotions", "value": 0},
  {"class_name": "redirection", "value": 0}, {"class_name": "child_safety", "value": 0},
  {"class_name": "sexual", "value": 0}, {"class_name": "spam", "value": 0},
  {"class_name": "violence", "value": 0}, {"class_name": "weapons", "value": 0}],
  "string_matches": [{"value": "ARSEHOLE", "start_index": 30, "end_index": 38,
   "type": "profanity", "extra": {}}]}]}"#;

/// Hive's documented v3 visual moderation reply, cut to 22 classes.
const VISUAL_REPLY: &str = r#"{"task_id": "123456", "model": "hive/visual-moderation", "version": "1",
 "output": [{"extra": [], "classes": [
  {"class_name": "general_not_nsfw_not_suggestive", "value": 9.617764362701564e-9},
  {"class_name": "general_nsfw", "value": 0.9999998807907104},
  {"class_name": "general_suggestive", "value": 1.5379005446902738e-7},
  {"class_name": "very_bloody", "value": 1.671811885976815e-12},
  {"class_name": "no_nazi", "value": 1.0}, {"class_name": "yes_nazi", "value": 3.291914310588062e-11},
  {"class_name": "no_kkk", "value": 1.0}, {"class_name": "yes_kkk", "value": 3.856859365214405e-8},
  {"class_name": "no_sexual_activity", "value": 0.9967310428619384},
  {"class_name": "yes_sexual_activity", "value": 0.003268951317295432},
  {"class_name": "no_realistic_nsfw", "value": 1.0},
  {"class_name": "yes_realistic_nsfw", "value": 2.6879845016480886e-9},
  {"class_name": "no_self_harm", "value": 0.9999737739562988},
  {"class_name": "yes_self_harm", "value": 0.0000261702934949426},
  {"class_name": "no_sexual_intent", "value": 2.797252989239496e-7},
  {"class_name": "yes_sexual_intent", "value": 0.9999997615814208},
  {"class_name": "no_confederate", "value": 1.0},
  {"class_name": "yes_confederate", "value": 7.715240946115641e-11},
  {"class_name": "no_animal_abuse", "value": 1.0},
  {"class_name": "yes_animal_abuse", "value": 1.0430238270298098e-11},
  {"class_name": "no_butt", "value": 1.0}, {"class_name": "yes_butt", "value": 1.1320378412449372e-8}]}]}"#;

fn flags(reply: &Value, visual: bool) -> Option<Vec<String>> {
    let (allowed, threshold) = match visual {
        true => (VISUAL_CLASSES, 0.9),
        false => (TEXT_CLASSES, 1.0),
    };
    let found = parse_flags(reply, allowed, threshold).ok()?;
    Some(found.into_iter().map(|(name, _)| name).collect())
}

fn one(class: Value) -> Value {
    json!({"output": [{"classes": [class]}]})
}

/// Documented v3 replies flag, and so do older `class` entries.
#[test]
fn hive_documented_replies_flag() {
    let text = serde_json::from_str(TEXT_REPLY).unwrap();
    assert_eq!(flags(&text, false).unwrap(), ["bullying"]);
    let visual = serde_json::from_str(VISUAL_REPLY).unwrap();
    let want = ["general_nsfw", "yes_sexual_intent"];
    assert_eq!(flags(&visual, true).unwrap(), want);
    let legacy = one(json!({"class": "hate", "value": 2}));
    assert_eq!(flags(&legacy, false).unwrap(), ["hate"]);
    let clean = one(json!({"class_name": "hate", "value": 0}));
    assert_eq!(flags(&clean, false).unwrap(), Vec::<String>::new());
    // Unsupported languages score -1, which passes as in the reference.
    let unscored = one(json!({"class_name": "hate", "value": -1}));
    assert_eq!(flags(&unscored, false).unwrap(), Vec::<String>::new());
}

/// Replies that screen nothing are errors, not passes.
#[test]
fn hive_fails_closed() {
    let empty = json!({"output": [{"classes": []}]});
    let unknown = one(json!({"class_name": "spam", "value": 3}));
    let nameless = one(json!({"name": "hate", "value": 3}));
    let wordy = one(json!({"class_name": "hate", "value": "3"}));
    let odd = [json!({}), json!({"output": []}), json!({"output": [{}]})];
    for reply in odd.into_iter().chain([empty, unknown, nameless, wordy]) {
        assert!(flags(&reply, false).is_none(), "{reply}");
    }
}

/// Keys never show in `Debug`, and boundaries never repeat.
#[test]
fn hive_hides_keys() {
    let keys = HiveKeys {
        text: Some("sk-text-secret".into()),
        ..Default::default()
    };
    let flag = |flag: &str| (flag == "--magic-prompt").then_some("gemini-flash-v1");
    let hosted = MagicMode::from_flags(&flag, &|_, _| Some("sk-magic-secret".into()));
    let hosted = hosted.unwrap();
    assert!(matches!(hosted, MagicMode::Hosted { .. }));
    let shown = format!("{keys:?} {hosted:?}");
    assert!(!shown.contains("secret") && shown.contains("<set>"));
    let (body, kind) = media_form(b"\x89PNG");
    let fence = kind.split_once("boundary=").unwrap().1;
    assert!(body.ends_with(format!("\r\n--{fence}--\r\n").as_bytes()));
    assert_ne!(boundary(), boundary());
}

/// 1024-unit windows overlap by 256 and cover the text.
#[test]
fn hive_text_windows() {
    let text = "Київ 🌻 ".repeat(400);
    let windows = text_windows(&text);
    let units = |w: &str| w.encode_utf16().count();
    let at = |w: &str| w.as_ptr() as usize - text.as_ptr() as usize;
    let last = windows[windows.len() - 1];
    assert!(windows.len() == 4 && at(windows[0]) == 0 && at(last) + last.len() == text.len());
    for pair in windows.windows(2) {
        let shared = &text[at(pair[1])..at(pair[0]) + pair[0].len()];
        assert!(units(pair[0]) <= 1024 && (256..258).contains(&units(shared)));
    }
}
