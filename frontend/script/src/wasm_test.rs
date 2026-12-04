use crate::{Error, Guest, Host, Limits, Script};
use serde_json::json;
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn guest_edits_and_throws() {
    let source = "let n = 0;
export function step(s) { n += 1; s.x[0] *= 2; if (s.at > 1) throw new Error('no ' + s.at); return { n } }";
    let mut s = Script::load("test.js", source, Limits::default()).unwrap();
    let mut x = [1.5f32];
    let got = s
        .call("step", &json!({ "at": 1 }), &mut [("x", &mut x)])
        .unwrap();
    assert_eq!((got, x), (json!({ "n": 1 }), [3.0]));
    let got = s.call("step", &json!({ "at": 2 }), &mut [("x", &mut x)]);
    assert!(
        matches!(&got, Err(Error::Thrown(_, m)) if m.contains("no 2")),
        "{got:?}"
    );
    s.reset().unwrap();
    let got = s
        .call("step", &json!({ "at": 0 }), &mut [("x", &mut x)])
        .unwrap();
    assert_eq!(got, json!({ "n": 1 }));
}

#[test]
fn guest_limits() {
    let limits = Limits {
        fuel: 1 << 30,
        memory: 64 << 20,
    };
    let source = "const keep = [];
export function spin(s) { for (;;) {} }
export function hog(s) { for (;;) keep.push(new Float64Array(1 << 16)) }
export function ok(s) { return 7 }";
    let mut s = Script::load("test.js", source, limits).unwrap();
    let got = s.call("spin", &json!({}), &mut []);
    assert!(matches!(got, Err(Error::Fuel(..))), "{got:?}");
    let got = s.call("hog", &json!({}), &mut []);
    assert!(matches!(got, Err(Error::Memory(..))), "{got:?}");
    assert_eq!(s.call("ok", &json!({}), &mut []).unwrap(), json!(7));
}

#[test]
fn guest_calls_host() {
    let source = "export function ask(s) {
  const sum = host('add', { x: s.x });
  try { host('nope', null) } catch (e) { return { sum, e: e.message } }
}";
    let add = |name: &str, args: serde_json::Value| match name {
        "add" => Ok(json!(args["x"].as_f64().unwrap_or_default() + 1.0)),
        _ => Err(format!("no {name}")),
    };
    let host: Host = Rc::new(RefCell::new(add));
    let guest = Guest::shared().unwrap();
    let mut s = Script::with_host(guest, "test.js", source, Limits::default(), Some(host)).unwrap();
    let got = s.call("ask", &json!({ "x": 2 }), &mut []).unwrap();
    assert_eq!(got, json!({ "sum": 3, "e": "no nope" }));
}

#[test]
fn strips_typescript() {
    let source = "interface Input { at: number; x: Float32Array; }
type Out = { n: number };
let n: number = 0;
export function step(s: Input): Out {
  n += 1 as number;
  s.x[0] *= 2;
  if (s.at > 1) throw new Error('boom');
  return { n } satisfies Out;
}";
    let mut s = Script::load("driver.ts", source, Limits::default()).unwrap();
    let mut x = [1.5f32];
    let got = s
        .call("step", &json!({ "at": 1 }), &mut [("x", &mut x)])
        .unwrap();
    assert_eq!((got, x), (json!({ "n": 1 }), [3.0]));
    let err = s.call("step", &json!({ "at": 2 }), &mut [("x", &mut x)]);
    assert!(
        matches!(&err, Err(Error::Thrown(_, m)) if m.contains("boom") && m.contains("driver.ts:7")),
        "{err:?}"
    );
    let bad = Script::load("bad.ts", "export enum E { A = 1 }", Limits::default()).err();
    assert!(
        matches!(&bad, Some(Error::Thrown(n, m)) if n == "bad.ts" && m.contains("enum")),
        "{bad:?}"
    );
}
