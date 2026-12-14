//! Magic Prompt forms against BF16, teacher-forced on BF16 answers.

use serde_json::Value;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::mpsc;
use tessera_engine::{
    Allowed, Batch, Engine, Event, Fair, Fault, Guide, Pick, Reason, Request, Settings,
    VisualPrompt, gpu,
};
use tessera_image::ideogram::pipeline::IdeogramOptions;
use tessera_image::ideogram::{Ask, CallKind, MagicBench};
use tessera_tasks::api::Image;

/// Text-to-image prompts.
const PROMPTS: [&str; 12] = [
    "A travel poster for Lisbon with the headline 'LISBOA' and the line 'Summer 1962'",
    "A bakery chalkboard sign that says 'Fresh croissants every morning'",
    "A street sign in Kyiv with arrows labeled 'Хрещатик' and 'Майдан Незалежності'",
    "A guesthouse sign that reads 'Ласкаво просимо' and below it 'Відчинено цілодобово'",
    "A honey jar label that reads 'Мед з Полтави' with a smaller line '500 г'",
    "A neon sign in a rainy alley with three lines: 'OPEN', 'LATE NIGHT', 'NOODLES'",
    "An infographic titled 'How tea is made' with steps 'Pick', 'Wither', 'Roll', 'Dry'",
    "A birthday card that reads 'Happy 30th, Maya!' with balloons",
    "A wine label for 'Château Lumière' with the year '2019' and 'Grand Cru Classé'",
    "A school chalkboard with the lines 'Домашнє завдання' and 'Вивчити вірш Шевченка'",
    "A minimalist logo for a coffee brand called 'Northbean'",
    "A photo of a golden retriever wearing sunglasses on a beach",
];
/// The aspect ratio of each prompt.
const ASPECTS: [&str; 12] = [
    "2:3", "3:2", "1:1", "16:9", "4:5", "2:3", "2:3", "1:1", "4:5", "3:2", "1:1", "3:2",
];
/// Edits of the reference image.
const EDITS: [&str; 4] = [
    "Add a shop sign above the door that reads 'BOOKS & COFFEE'",
    "Add a festive banner across the top that says 'З Новим роком!'",
    "Put a label on the wall that reads 'Крихке — обережно' in red letters",
    "Replace the sky with a snowy mountain range at sunset",
];
const CASES: usize = PROMPTS.len() + EDITS.len();
const SEEDS: [u64; 2] = [101, 202];
/// Body and head forms. The first is the reference.
const FORMS: [[&str; 2]; 5] = [
    ["bf16", "bf16"],
    ["int4_g32", "mxfp8"],
    ["int4_g32", "bf16"],
    ["mxfp8", "mxfp8"],
    ["mxfp8", "bf16"],
];
/// Log-probabilities kept per position.
const TOP: usize = 256;
const SLOTS: usize = 8;
/// The prompt with the longest answers.
const LONGEST: usize = 6;
const STAGES: [&str; 3] = ["brief", "caption", "edit"];

/// The prompt, aspect ratio and edit flag of case `i`.
fn case_at(i: usize) -> (&'static str, &'static str, bool) {
    match PROMPTS.get(i) {
        Some(prompt) => (prompt, ASPECTS[i], false),
        None => (EDITS[i - PROMPTS.len()], "", true),
    }
}

/// The strings a prompt quotes.
fn asked(prompt: &str) -> Vec<&str> {
    prompt.split('\'').skip(1).step_by(2).collect()
}

/// One reference call: its prompt rows and its answer.
struct Call {
    stage: usize,
    case: usize,
    tokens: Vec<u32>,
    visual: Option<VisualPrompt>,
    answer: Vec<u32>,
}

#[derive(Default)]
struct Answer {
    ids: Vec<u32>,
    end: Option<Reason>,
    tops: Vec<Vec<(u32, f32)>>,
}

/// The most device bytes an engine held.
#[derive(Default)]
struct Peak(u64);

/// Allows only the next token of a fixed answer.
struct Forced(Vec<u32>, usize);

impl Guide for Forced {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        // `One` skips the model, so offer it as `Few`.
        let id = self.0.get(self.1).ok_or("past the forced answer")?;
        Ok(Allowed::Few(vec![*id]))
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        if self.0.get(self.1) != Some(&id) {
            return Err(format!("token {} is not {id}", self.1).into());
        }
        self.1 += 1;
        Ok(())
    }
}

/// Runs `requests` in one batch.
fn run(engine: &mut Engine, requests: Vec<Request>, peak: &mut Peak) -> Vec<Answer> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    let mut events = Vec::new();
    for request in requests {
        let (tx, rx) = mpsc::channel();
        batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
        events.push(rx);
    }
    while batch.step().unwrap() {
        peak.0 = peak.0.max(batch.bytes());
    }
    drop(batch);
    let mut out = Vec::new();
    for rx in events {
        let mut answer = Answer::default();
        for event in rx.try_iter() {
            match event {
                Event::Token(id) => answer.ids.push(id),
                Event::Logprob(lp) => answer.tops.push(lp.top),
                Event::Done(reason) => answer.end = Some(reason),
                _ => {}
            }
        }
        out.push(answer);
    }
    out
}

/// An encoded reference image and its size.
type Reference = (Vec<u8>, (usize, usize));
/// Job, stage and request of each call in a round.
type Round<'a> = Vec<(usize, usize, Ask<'a>)>;

/// Runs one round of calls, keeping each answer.
fn round(
    bench: &mut MagicBench,
    jobs: &[(usize, u64)],
    asks: Round,
    (calls, last): (&mut Vec<Call>, &mut [Option<String>]),
    peak: &mut Peak,
) -> Vec<(usize, String)> {
    let mut requests = Vec::new();
    for (_, stage, ask) in &asks {
        let kind = [CallKind::Brief, CallKind::Caption, CallKind::Edit][*stage];
        requests.push(bench.request(kind, ask).unwrap());
    }
    let shapes: Vec<_> = requests
        .iter()
        .map(|r| (r.tokens.clone(), r.visual.clone()))
        .collect();
    let answers = run(bench.engine(), requests, peak);
    let mut briefs = Vec::new();
    for (((j, stage, _), (tokens, visual)), got) in asks.iter().zip(shapes).zip(answers) {
        let text = bench.tokenizer().decode(&got.ids);
        let done = got.end == Some(Reason::Stop);
        if *stage == 0 {
            if let Some(Ok(brief)) = done.then(|| MagicBench::brief(&text)) {
                briefs.push((*j, brief));
            }
        } else {
            last[*j] = done.then_some(text);
        }
        calls.push(Call {
            stage: *stage,
            case: jobs[*j].0,
            tokens,
            visual,
            answer: got.ids,
        });
    }
    briefs
}

/// The pipeline's question for one job.
fn ask<'a>((case, seed): (usize, u64), prompt: &'a str, image: &'a Reference) -> Ask<'a> {
    let (_, aspect_ratio, edit) = case_at(case);
    let (references, sizes) = match edit {
        true => (
            std::slice::from_ref(&image.0),
            std::slice::from_ref(&image.1),
        ),
        false => (&[][..], &[][..]),
    };
    Ask {
        prompt,
        aspect_ratio,
        references,
        sizes,
        seed: Some(seed),
        ..Default::default()
    }
}

/// Briefs and edits, then captions, in the pipeline order.
fn expand(
    bench: &mut MagicBench,
    jobs: &[(usize, u64)],
    image: &Reference,
    peak: &mut Peak,
) -> (Vec<Call>, Vec<Option<String>>) {
    let (mut calls, mut last) = (Vec::new(), vec![None; jobs.len()]);
    let mut first = Vec::new();
    for (j, &(case, _)) in jobs.iter().enumerate() {
        let (prompt, _, edit) = case_at(case);
        first.push((j, if edit { 2 } else { 0 }, ask(jobs[j], prompt, image)));
    }
    let briefs = round(bench, jobs, first, (&mut calls, &mut last), peak);
    let second = briefs.iter().map(|(j, b)| (*j, 1, ask(jobs[*j], b, image)));
    round(bench, jobs, second.collect(), (&mut calls, &mut last), peak);
    (calls, last)
}

/// Each position's top log-probabilities under the forced answers.
fn force(engine: &mut Engine, calls: &[Call]) -> Tops {
    let mut requests = Vec::new();
    for call in calls {
        requests.push(Request {
            tokens: call.tokens.clone(),
            max_tokens: call.answer.len(),
            guide: Some(Box::new(Forced(call.answer.clone(), 0))),
            logprobs: Some(TOP),
            visual: call.visual.clone(),
            ..Default::default()
        });
    }
    let answers = run(engine, requests, &mut Peak::default());
    let mut out = Vec::new();
    for (call, got) in calls.iter().zip(answers) {
        assert_eq!(got.ids, call.answer, "a forced answer changed");
        assert_eq!(
            got.tops.len(),
            call.answer.len(),
            "a position has no scores"
        );
        out.push(got.tops);
    }
    out
}

/// KL(p || q) over shared ids, the rest as one bucket.
fn kl(p: &[(u32, f32)], q: &[(u32, f32)]) -> f64 {
    let q_of: HashMap<u32, f64> = q.iter().map(|&(id, lq)| (id, f64::from(lq))).collect();
    let (mut sum, mut p_in, mut q_in) = (0.0, 0.0, 0.0);
    for &(id, lp) in p {
        if let Some(&lq) = q_of.get(&id) {
            let (lp, pp) = (f64::from(lp), f64::from(lp).exp());
            (sum, p_in, q_in) = (sum + pp * (lp - lq), p_in + pp, q_in + lq.exp());
        }
    }
    let (p_rest, q_rest) = ((1.0 - p_in).max(0.0), (1.0 - q_in).max(0.0));
    match p_rest > 0.0 {
        true => sum + p_rest * (p_rest / q_rest.max(f64::MIN_POSITIVE)).ln(),
        false => sum,
    }
}

/// Where a value from `start` stops at `close`.
fn value_end(text: &str, start: usize, close: &str) -> usize {
    let mut end = start;
    while let Some(k) = text[end..].find(close) {
        end += k;
        // A JSON quote after a backslash belongs to the value.
        if close != "\"" || !text[..end].ends_with('\\') {
            return end;
        }
        end += 1;
    }
    text.len()
}

/// Byte ranges of the text values in an answer.
fn spans(text: &str, stage: usize, asked: &[&str]) -> Vec<Range<usize>> {
    let marks: &[(&str, &str)] = match stage {
        0 => &[("text: '", "'"), ("text: \\\"", "\\\"")],
        1 => &[("\"text\":\"", "\"")],
        _ => &[],
    };
    let mut out = Vec::new();
    for &(open, close) in marks {
        for (at, _) in text.match_indices(open) {
            let start = at + open.len();
            out.push(start..value_end(text, start, close));
        }
    }
    for want in asked.iter().filter(|_| stage == 2) {
        out.extend(text.match_indices(want).map(|(at, s)| at..at + s.len()));
    }
    out
}

/// Whether each answer token lies in a text value.
fn in_text(bench: &MagicBench, call: &Call) -> Vec<bool> {
    let text = bench.tokenizer().decode(&call.answer);
    let spans = spans(&text, call.stage, &asked(case_at(call.case).0));
    let mut out = Vec::new();
    let mut from = 0;
    for k in 1..=call.answer.len() {
        let to = bench.tokenizer().decode(&call.answer[..k]).len();
        out.push(spans.iter().any(|s| from < s.end && s.start < to));
        from = to;
    }
    out
}

/// Strings kept exactly, kept in any case, and lost.
fn kept(jobs: &[(usize, u64)], last: &[Option<String>]) -> ([usize; 3], Vec<String>) {
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let (mut out, mut lost) = ([0; 3], Vec::new());
    for (&(case, seed), answer) in jobs.iter().zip(last) {
        let value = answer.as_deref().and_then(|a| serde_json::from_str(a).ok());
        let mut texts = Vec::new();
        let (prompt, _, edit) = case_at(case);
        collect(&value.unwrap_or(Value::Null), edit, &mut texts);
        let all = flat(&texts.join("\n"));
        for want in asked(prompt) {
            let any = all.to_lowercase().contains(&flat(want).to_lowercase());
            out[0] += usize::from(all.contains(&flat(want)));
            out[1] += usize::from(any);
            out[2] += 1;
            if !any {
                lost.push(format!("{want:?} in case {case}, seed {seed}: {texts:?}"));
            }
        }
    }
    (out, lost)
}

/// `text` values, or every string when `all`.
fn collect(v: &Value, all: bool, out: &mut Vec<String>) {
    match v {
        Value::Object(map) => {
            for (key, item) in map {
                match (item, all || key == "text") {
                    (Value::String(s), true) => out.push(s.clone()),
                    _ => collect(item, all, out),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|i| collect(i, all, out)),
        _ => {}
    }
}

/// A street scene: sky, wall, door and windows.
fn reference() -> Reference {
    let (w, h) = (768, 512);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let px = match (x, y) {
                (330..440, 280..512) => [90, 60, 40],
                (520..680, 260..380) | (90..250, 260..380) => [170, 200, 220],
                (_, 0..170) => [110, 160, (200 + y / 6) as u8],
                (_, 460..) => [120, 120, 120],
                _ => [200, 180, 150],
            };
            rgba.extend([px[0], px[1], px[2], 255]);
        }
    }
    let png = tessera_tasks::png::encode(&Image {
        width: w,
        height: h,
        rgba,
    });
    (png.unwrap(), (w, h))
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// The `at` quantile of `v`, by rank.
fn quantile(mut v: Vec<f64>, at: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let k = ((at * v.len() as f64).ceil() as usize).clamp(1, v.len().max(1));
    v.get(k - 1).copied().unwrap_or(f64::NAN)
}

/// Top log-probabilities at each position of each call.
type Tops = Vec<Vec<Vec<(u32, f32)>>>;

/// Prints each stage against the reference. Returns the mean KL.
fn compare(name: &str, calls: &[Call], [want, got]: [&Tops; 2], texts: &[Vec<bool>]) -> f64 {
    let mut all = Vec::new();
    for (stage, label) in STAGES.iter().enumerate() {
        let (mut kls, mut top, mut text) = (Vec::new(), [0usize; 2], [0usize; 2]);
        for (c, _) in calls.iter().enumerate().filter(|(_, c)| c.stage == stage) {
            for (k, (p, q)) in want[c].iter().zip(&got[c]).enumerate() {
                let d = kl(p, q);
                assert!(d.is_finite() && d > -1e-4, "KL {d} at {k} of call {c}");
                let same = usize::from(p[0].0 == q[0].0);
                kls.push(d);
                top = [top[0] + same, top[1] + 1];
                if texts[c][k] {
                    text = [text[0] + same, text[1] + 1];
                }
            }
        }
        let share = |[a, n]: [usize; 2]| a as f64 / n.max(1) as f64;
        println!(
            "{name} | {label} | {} | {:.5} | {:.5} | {:.4} | {:.4} ({})",
            kls.len(),
            mean(&kls),
            quantile(kls.clone(), 0.95),
            share(top),
            share(text),
            text[1],
        );
        all.extend(kls);
    }
    mean(&all)
}

/// Needs `TESSERA_IDEOGRAM46_DIR` set to an Ideogram 4.6 repository.
#[test]
#[ignore]
#[expect(
    clippy::disallowed_methods,
    reason = "the weights directory comes from the caller"
)]
fn forms_against_bf16() {
    let dir = std::env::var("TESSERA_IDEOGRAM46_DIR").unwrap();
    let dir = Path::new(&dir);
    let settings = Settings {
        backend: Pick::Gpu(gpu().expect("a GPU is required")),
        ..Default::default()
    };
    let image = reference();
    let jobs: Vec<(usize, u64)> = (0..CASES).flat_map(|c| SEEDS.map(|s| (c, s))).collect();
    let open = |[body, head]: [&str; 2], magic_slots| {
        let opts = IdeogramOptions {
            magic_dtype: body.into(),
            magic_head_dtype: head.into(),
            magic_slots,
            ..Default::default()
        };
        MagicBench::open(dir, &opts, &settings).unwrap()
    };
    let mut bench = open(FORMS[0], SLOTS);
    let (calls, reference) = expand(&mut bench, &jobs, &image, &mut Peak::default());
    let want = force(bench.engine(), &calls);
    let texts: Vec<Vec<bool>> = calls.iter().map(|c| in_text(&bench, c)).collect();
    drop(bench);
    let lost = reference.iter().filter(|r| r.is_none()).count();
    let grammar = IdeogramOptions::default().magic_grammar;
    println!(
        "{} calls, {lost} of {} lost, grammar {grammar}",
        calls.len(),
        jobs.len()
    );
    println!("form | stage | positions | mean KL | p95 KL | top-1 | top-1 in text (n)");
    let head = "kept exact | kept any case | lost | same as BF16";
    println!("form | {head} | GB loaded | GB peak (one slot)");
    let mut self_kl = f64::NAN;
    for form in FORMS {
        // The pipeline's single slot, through its longest prompt.
        let mut one = open(form, 1);
        let loaded = one.engine().bytes() as f64 / 1e9;
        let mut peak = Peak::default();
        expand(&mut one, &[(LONGEST, SEEDS[0])], &image, &mut peak);
        let peak = peak.0 as f64 / 1e9;
        drop(one);
        let mut bench = open(form, SLOTS);
        let got = force(bench.engine(), &calls);
        let name = form.join("+");
        let mean_kl = compare(&name, &calls, [&want, &got], &texts);
        if form == FORMS[0] {
            self_kl = mean_kl;
        }
        let (_, last) = expand(&mut bench, &jobs, &image, &mut Peak::default());
        drop(bench);
        let ([exact, any, asked], missed) = kept(&jobs, &last);
        let lost = last.iter().filter(|l| l.is_none()).count();
        let same = last.iter().zip(&reference).filter(|(a, b)| a == b).count();
        println!(
            "{name} | {exact}/{asked} | {any}/{asked} | {lost} | {same} | {loaded:.2} | {peak:.2}"
        );
        missed.iter().for_each(|m| println!("{name} lost {m}"));
    }
    assert!(self_kl.abs() < 1e-4, "BF16 against itself: KL {self_kl}");
}
