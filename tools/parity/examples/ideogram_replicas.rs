//! Distribute one JSON image request across Tessera HTTP replicas.

use serde_json::{Value, json};
use std::io::{self, Read};
use std::sync::{LazyLock, mpsc};
use std::time::{Duration, Instant};
use std::{env, thread};
use tessera_engine::codec::{image_size, load_image};
use tessera_http::{base64_decode, client};
use tessera_tasks::{Error, api::fresh, vision::decode_uri};

const USAGE: &str =
    "ideogram_replicas [--check-replay] [--timeout-s N] [--slots N] URL ... < request.json
Pass a single string prompt. Use magic_prompt=true or false to split n>1.
Each URL accepts one concurrent request unless --slots is set.
The first server runs Magic Prompt and optional replay. Edits take image or images.";

static REQUEST_ID: LazyLock<String> =
    LazyLock::new(|| format!("ideogram-{}-{}", std::process::id(), fresh()));

struct Options {
    urls: Vec<String>,
    timeout: Duration,
    replay: bool,
    slots: usize,
}

fn options() -> Result<Options, Error> {
    let mut urls = Vec::new();
    let mut timeout = Duration::from_secs(1800);
    let mut replay = false;
    let mut slots = 1;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check-replay" => replay = true,
            "--slots" => slots = args.next().ok_or(USAGE)?.parse()?,
            "--timeout-s" => timeout = Duration::from_secs(args.next().ok_or(USAGE)?.parse()?),
            url if url.starts_with("http://") || url.starts_with("https://") => {
                let base = url.trim_end_matches('/').to_owned();
                if urls.contains(&base) || base.contains(['?', '#', '@']) {
                    return Err("supply distinct base URLs without credentials or queries".into());
                }
                urls.push(base);
            }
            _ => return Err(USAGE.into()),
        }
    }
    if urls.is_empty() || timeout.is_zero() || slots == 0 {
        return Err(USAGE.into());
    }
    Ok(Options {
        urls,
        timeout,
        replay,
        slots,
    })
}

fn output_size(body: &Value) -> Result<Option<(usize, usize)>, Error> {
    if let Some(size) = body["size"].as_str().filter(|s| *s != "auto") {
        let (w, h) = size.split_once('x').ok_or("expected WxH")?;
        return Ok(Some((w.parse()?, h.parse()?)));
    }
    let Some(mut image) = body.get("image").or_else(|| body.get("images")) else {
        return Ok(None);
    };
    while let Some(list) = image.as_array() {
        image = list.first().ok_or("empty reference list")?;
    }
    let uri = image.as_str().or_else(|| image["image_url"].as_str());
    let bytes = decode_uri(uri.ok_or("missing reference data")?)?;
    Ok(Some(image_size(&bytes)?))
}

fn check(item: &Value, seed: u32, expand: bool, size: Option<(usize, usize)>) -> Result<(), Error> {
    if item["seed"] != seed {
        return Err(format!("expected seed {seed}, got {}", item["seed"]).into());
    }
    if expand {
        let caption = item["revised_prompt"].as_str().filter(|s| !s.is_empty());
        if caption.is_none() || item.get("b64_json").is_some() {
            return Err("invalid expand_only reply".into());
        }
    } else {
        let encoded = item["b64_json"].as_str().ok_or("missing b64_json")?;
        let bytes = base64_decode(encoded)?;
        if !bytes.starts_with(b"\x89PNG\r\n\x1a\n")
            || !bytes.ends_with(b"\0\0\0\0IEND\xae\x42\x60\x82")
        {
            return Err("expected a complete PNG".into());
        }
        let expected = match size {
            Some(size) => size,
            None => serde_json::from_value(item["render"]["generated"].clone())?,
        };
        let image = load_image(&bytes)?;
        let got = (image.width() as usize, image.height() as usize);
        if got != expected {
            return Err(format!("PNG dimensions {got:?}, expected {expected:?}").into());
        }
        if let Some(render) = item.get("render")
            && render["seed"] != seed
        {
            return Err("render seed mismatch".into());
        }
    }
    Ok(())
}

fn check_adapters(body: &Value, item: &Value) -> Result<(), Error> {
    let used = &item["render"]["adapters"];
    let scale = |v: &Value| v["scale"].as_f64().unwrap_or(1.) as f32;
    let requested: Vec<_> = body["loras"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|v| scale(v) != 0.)
        .collect();
    if requested.is_empty() && used.is_null() {
        return Ok(());
    }
    let Some(actual) = used["loras"].as_array() else {
        return Err("missing LoRA metadata".into());
    };
    let mode = body["lora_mode"].as_str().unwrap_or("auto");
    if requested.is_empty()
        || actual.len() != requested.len()
        || !matches!(used["mode"].as_str(), Some("dynamic" | "cached" | "merged"))
        || (mode != "auto" && used["mode"] != mode)
    {
        return Err("replica used a different LoRA stack".into());
    }
    for (a, b) in requested.into_iter().zip(actual) {
        let version = b["revision"].as_str().ok_or("missing adapter revision")?;
        if version.len() != 64
            || !version.bytes().all(|v| v.is_ascii_hexdigit())
            || a["name"] != b["name"]
            || !b["scale"].is_number()
            || scale(a) != scale(b)
            || (!a["revision"].is_null() && a["revision"] != version)
        {
            return Err("replica used a different adapter".into());
        }
    }
    Ok(())
}

fn post(url: &str, timeout: Duration, body: &Value, seed: u32, n: usize) -> Result<Value, Error> {
    let start = Instant::now();
    let client = client::builder().redirects(0).timeout(timeout).build();
    let req = client
        .post(url)
        .set("X-Request-Id", &REQUEST_ID)
        .set("Content-Type", "application/json");
    let response = match req.send_bytes(&serde_json::to_vec(body)?) {
        Ok(r) => r,
        Err(e) => {
            let why = e.to_string();
            e.into_response().ok_or(why)?
        }
    };
    let status = response.status();
    let mut bytes = Vec::new();
    response.into_reader().read_to_end(&mut bytes)?;
    let http_s = start.elapsed().as_secs_f64();
    if status != 200 {
        return Err(format!("{url} HTTP {status} {}", String::from_utf8_lossy(&bytes)).into());
    }
    let reply: Value = serde_json::from_slice(&bytes)?;
    let items = reply["data"].as_array().ok_or("missing data array")?;
    if items.len() != n {
        return Err(format!("{url} sent {} results for n={n}", items.len()).into());
    }
    let expand = body["expand_only"] == true;
    let size = if expand { None } else { output_size(body)? };
    for (i, item) in items.iter().enumerate() {
        check(item, seed.wrapping_add(i as u32), expand, size)?;
        if !expand {
            check_adapters(body, item)?;
        }
    }
    eprintln!("{url} seed={seed} n={n} expand_only={expand} http_s={http_s:.6}");
    Ok(reply)
}

fn distribute(opts: &Options, body: &Value, seed: u32, n: usize) -> Result<Value, Error> {
    let count = opts.urls.len().saturating_mul(opts.slots).min(n);
    let (send, receive) = mpsc::channel();
    for (i, url) in opts.urls.iter().cycle().take(count).enumerate() {
        let start = i * n / count;
        let len = (i + 1) * n / count - start;
        let first = seed.wrapping_add(start as u32);
        let mut part = body.clone();
        part["seed"] = json!(first);
        part["n"] = json!(len);
        let tx = send.clone();
        let url = url.clone();
        let timeout = opts.timeout;
        thread::Builder::new().spawn(move || {
            let reply = post(&url, timeout, &part, first, len);
            let _ = tx.send((start, reply));
        })?;
    }
    drop(send);
    let mut data = vec![Value::Null; n];
    let mut answer = Value::Null;
    for (start, result) in receive {
        let mut reply = result?;
        let Value::Array(items) = reply["data"].take() else {
            return Err("missing data array".into());
        };
        for (i, item) in items.into_iter().enumerate() {
            data[start + i] = item;
        }
        if start == 0 {
            answer = reply;
        }
    }
    if data.iter().any(Value::is_null) {
        return Err("a replica worker stopped without a reply".into());
    }
    for key in ["generated", "references", "snapback", "generator"] {
        let first = &data[0]["render"][key];
        if data.iter().skip(1).any(|x| x["render"][key] != *first) {
            return Err(format!("replicas disagree on render.{key}").into());
        }
    }
    for key in ["loras", "mode", "factor_dtype"] {
        let first = &data[0]["render"]["adapters"][key];
        if data
            .iter()
            .skip(1)
            .any(|x| x["render"]["adapters"][key] != *first)
        {
            return Err(format!("replicas disagree on adapter {key}").into());
        }
    }
    answer["data"] = Value::Array(data);
    Ok(answer)
}

fn run(mut opts: Options, mut body: Value) -> Result<Value, Error> {
    if !body["prompt"].is_string() {
        return Err("supply one string prompt".into());
    }
    let edit = body.get("image").is_some() || body.get("images").is_some();
    let route = if edit { "edits" } else { "generations" };
    for url in &mut opts.urls {
        url.push_str(&format!("/v1/images/{route}"));
    }
    let n = match &body["n"] {
        Value::Null => 1,
        value => value
            .as_u64()
            .filter(|n| (1..=10).contains(n))
            .ok_or("expected n in 1..=10")? as usize,
    };
    let seed = match &body["seed"] {
        Value::Null => fresh(),
        value => u32::try_from(value.as_u64().ok_or("expected a u32 seed")?)?,
    };
    let expand = match &body["expand_only"] {
        Value::Null => false,
        value => value.as_bool().ok_or("expand_only must be boolean")?,
    };
    let magic = match &body["magic_prompt"] {
        Value::Null if expand => true,
        Value::Null if n == 1 || (opts.urls.len() == 1 && opts.slots == 1) => false,
        value => value
            .as_bool()
            .ok_or("set magic_prompt explicitly to split n>1")?,
    };
    if expand && (!magic || n != 1 || opts.replay) {
        return Err("expand_only requires Magic Prompt, n=1 and no replay".into());
    }
    let first = &opts.urls[0];
    let mut revision = Value::Null;
    if magic {
        let mut request = body.clone();
        request["seed"] = json!(seed);
        request["n"] = json!(1);
        request["expand_only"] = json!(true);
        request["magic_prompt"] = json!(true);
        if !expand {
            let fields = request.as_object_mut().ok_or("expected a request object")?;
            for name in [
                "mask",
                "mask_mode",
                "change_reference",
                "loras",
                "lora_mode",
            ] {
                fields.remove(name);
            }
        }
        let mut reply = post(first, opts.timeout, &request, seed, 1)?;
        if expand {
            return Ok(reply);
        }
        revision = reply["data"][0].take();
        body["prompt"] = revision["revised_prompt"].clone();
        body["magic_prompt"] = json!(false);
        body["expand_only"] = json!(false);
    }
    let mut answer = distribute(&opts, &body, seed, n)?;
    for (i, item) in answer["data"]
        .as_array_mut()
        .ok_or("missing data")?
        .iter_mut()
        .enumerate()
    {
        for name in ["revised_prompt", "brief"] {
            if let Some(value) = revision.get(name) {
                item[name] = value.clone();
            }
        }
        if opts.replay {
            let current = seed.wrapping_add(i as u32);
            let mut replay = body.clone();
            replay["seed"] = json!(current);
            replay["n"] = json!(1);
            replay["magic_prompt"] = json!(false);
            if let Some(caption) = item.get("revised_prompt") {
                replay["prompt"] = caption.clone();
            }
            let check = post(first, opts.timeout, &replay, current, 1)?;
            if check["data"][0]["b64_json"] != item["b64_json"] {
                return Err(format!("replay mismatch at seed {current}").into());
            }
        }
    }
    Ok(answer)
}

fn main() -> Result<(), Error> {
    if env::args().nth(1).as_deref() == Some("--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let opts = options()?;
    let body = serde_json::from_reader(io::stdin().lock())?;
    let reply = run(opts, body)?;
    serde_json::to_writer(io::stdout().lock(), &reply)?;
    println!();
    Ok(())
}
