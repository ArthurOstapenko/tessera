use crate::api::{Format, Params, ToolChoice, ToolSpec};
use crate::guided::{Guides, Subspan};
use crate::scopes::{Boost, Curve, Sequence, guide, tool_guide};
use tessera_chat::ResponseParser;
use tessera_engine::{Allowed, Edit, Fault, Guide};
use tessera_tokenize::hf::Hf;

#[test]
fn boost_specs() {
    let start = |spec| Boost::parse(spec).unwrap().unwrap().start.tokens(1000);
    assert_eq!(start("start=16384,per1k=2,max=10"), 16384);
    assert_eq!(start("start=0.5x,per1k=2,max=10"), 500);
    assert_eq!(start(" start = 16384|0.5x , per1k=2,max=10"), 500);
    assert_eq!(Boost::parse("start=1,per1k=0,max=10"), Ok(None));
    for s in "start start=0|0.5x start=1.5x max=inf max=1,max=2 x=1".split(' ') {
        assert!(Boost::parse(s).is_err(), "{s}");
    }
}

#[test]
fn sequence_specs() {
    let s = Sequence::parse("thinking=1:1.5:8:10, answer = 0:2:4:5").unwrap();
    let curve = Curve {
        mult: 1.0,
        base: 1.5,
        min: 8,
        cap: 10.0,
    };
    assert_eq!((s.thinking, s.answer), (Some(curve), None));
    let v = br#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0}}}"#;
    let mut p = Params::default();
    p.sequence.thinking = Some(curve);
    let err = guide(None, &Hf::from_json(v).unwrap(), &p, &[]).err();
    assert_eq!(err.unwrap().1, "sequence_penalty");
    let bad = "guard=1:1:1:1 answer=1:1:1 answer=1:0.5:1:1 answer=1:1:0:1 answer=1:1:1:inf answer=1:1:1:1,answer=1:1:1:1 tool=1:1:1:1";
    assert!(bad.split(' ').all(|s| Sequence::parse(s).is_err()));
}

/// Edits change as block markers move the scope.
#[test]
fn scoped_edits() {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2,"<tool_call>":3,"</tool_call>":4}}}"#;
    let config = r#"{"response_template":{"fields":{"thinking":{"open":"<think>\n","close":"</think>"},"tool_calls":{"open":"<tool_call>","close":"</tool_call>","content":"json"}}}}"#;
    let tok = Hf::from_json(vocab.as_bytes()).unwrap();
    let mut p = Params::default();
    (p.max_tokens, p.starts_thinking, p.penalties.presence) = (8, true, 0.5);
    p.thinking.presence = 1.0;
    p.thinking.boost = Boost::parse("start=1,per1k=1000,max=10").unwrap();
    let err = guide(None, &tok, &p, &[]).err().unwrap();
    assert_eq!(err.1, "thinking_presence_penalty");
    let parser = ResponseParser::from_config(config).unwrap();
    let mut g = guide(parser.as_ref(), &tok, &p, &[]).unwrap();
    let edit = |id, add| Edit { id, add, rep: 1.0 };
    for (id, edits) in [
        (0, vec![edit(0, -1.5), edit(2, 1.0)]),
        (0, vec![edit(0, -1.5), edit(2, 2.0)]),
        (2, vec![edit(0, -0.5), edit(2, -0.5)]),
        (3, vec![]),
    ] {
        g.accept(id).unwrap();
        assert_eq!(g.edits(), edits, "after {id}");
    }
}

#[test]
fn tool_guide_forces_prefix() {
    let vocab = r#"{"added_tokens":[{"id":1,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2,"<tool_call>":3,"ping":4}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"},"tool_calls":{"open_pattern":"<tool_call>\\s*(?P<name>[^<\\s]+)","call_prefix":"<tool_call> {name}","close":"</tool_call>","content":"tags","content_args":{"pattern":"<arg_key>(?P<key>.*)</arg_key><arg_value>(?P<value>.*)</arg_value>"}}}}}"#;
    let tok = Hf::from_json(vocab.as_bytes()).unwrap();
    let p = ResponseParser::from_config(cfg).unwrap();
    let mk = |rp: Option<&ResponseParser>, a: &Params| {
        let (g, enf) = tool_guide(rp, &tok, a, None, false).unwrap();
        assert!(!enf);
        g.unwrap()
    };
    let direct = Params {
        tool_choice: ToolChoice::Function("ping".into()),
        ..Params::default()
    };
    let mut g = mk(p.as_ref(), &direct);
    for (want, allowed) in [(3, Allowed::Few(vec![1, 3])), (4, Allowed::One(4))] {
        assert_eq!(g.allowed().unwrap(), allowed);
        g.accept(want).unwrap();
    }
    assert_eq!(g.allowed().unwrap(), Allowed::Any);
    // Thinking first: the call waits for its close.
    let mut g = mk(p.as_ref(), &direct);
    for (tok_id, next) in [(1, Allowed::Any), (0, Allowed::Any), (2, Allowed::One(3))] {
        g.accept(tok_id).unwrap();
        assert_eq!(g.allowed().unwrap(), next);
    }
    let mut think = Params::default();
    (think.starts_thinking, think.tool_choice) = (true, ToolChoice::Required);
    let mut g = mk(p.as_ref(), &think);
    for (tok_id, next) in [(0, Allowed::Any), (2, Allowed::One(3)), (3, Allowed::Any)] {
        g.accept(tok_id).unwrap();
        assert_eq!(g.allowed().unwrap(), next);
    }
    let mp = ResponseParser::from_config(&cfg.replace("</think>", "<think> a </think>")).unwrap();
    let mut mg = mk(mp.as_ref(), &think);
    for tok_id in [0, 1, 0, 1, 0, 1, 0, 2] {
        assert_eq!(mg.allowed().unwrap(), Allowed::Any);
        mg.accept(tok_id).unwrap();
    }
    assert_eq!(mg.allowed().unwrap(), Allowed::One(3));
}

#[test]
fn tool_guide_subspan() {
    #[derive(Clone)]
    struct Sub(&'static [u32], usize, usize);
    impl Subspan for Sub {
        fn allowed(&mut self) -> Result<Allowed, Fault> {
            Ok(Allowed::One(self.0[self.1]))
        }
        fn forced(&mut self) -> Vec<u32> {
            let n = if self.1 == 0 { self.2 } else { 0 };
            self.1 += n;
            self.0[..n].to_vec()
        }
        fn accept(&mut self, id: u32) -> Result<(), Fault> {
            assert_eq!(id, self.0[self.1]);
            self.1 += 1;
            Ok(())
        }
        fn finished(&mut self) -> bool {
            self.1 >= self.0.len()
        }
        fn fork(&self) -> Box<dyn Subspan> {
            Box::new(self.clone())
        }
    }
    impl Guides for Sub {
        fn guide(&self, _: &Format) -> Result<Box<dyn Guide>, crate::Error> {
            Err("x".into())
        }
        fn lark_subspan(&self, _: &str, _: bool) -> Result<Box<dyn Subspan>, crate::Error> {
            (!self.0.is_empty())
                .then(|| self.fork())
                .ok_or("bad".into())
        }
    }
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2,"<tool_call>":3}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"},"tool_calls":{"open":"<tool_call> ","close":"</tool_call>","content":"json"}}}}"#;
    let tok = Hf::from_json(vocab.as_bytes()).unwrap();
    let p = ResponseParser::from_config(cfg).unwrap();
    let raw = p.as_ref().unwrap().call_prefix_for(Some("p"), false, false);
    let pre = tok.encode_marked(&raw.unwrap()).unwrap();
    let mut params = Params::default();
    (params.starts_thinking, params.tool_choice) = (true, ToolChoice::Function("p".into()));
    params.tools.push(ToolSpec {
        name: "p".into(),
        parameters: None,
        strict: true,
    });
    let ok = Sub(&[5, 6, 7], 0, 2);
    let (g, enf) = tool_guide(p.as_ref(), &tok, &params, Some(&ok), false).unwrap();
    let mut g = g.unwrap();
    let mut wf = g.fork().unwrap();
    assert!(enf && g.allowed().unwrap() == Allowed::Any && g.forced().is_empty() && !g.done());
    [0, 2].into_iter().for_each(|id| g.accept(id).unwrap());
    let mut pf = g.fork().unwrap();
    for &id in &pre {
        assert_eq!(g.allowed().unwrap(), Allowed::One(id));
        g.accept(id).unwrap();
    }
    let mut bf = g.fork().unwrap();
    assert!(g.forced() == vec![5, 6] && g.allowed().unwrap() == Allowed::One(7));
    g.accept(7).unwrap();
    assert!(g.allowed().unwrap() == Allowed::Any && !g.done());
    assert!(bf.forced() == vec![5, 6] && pf.allowed().unwrap() == Allowed::One(pre[0]));
    assert_eq!(wf.allowed().unwrap(), Allowed::Any);
    params.starts_thinking = false;
    let run = |s: &Sub, m| tool_guide(p.as_ref(), &tok, &params, Some(s), m).unwrap();
    for sub in [Sub(&[5, 6], 0, 2), Sub(&[9], 1, 0)] {
        let (g2, enf) = run(&sub, false);
        let mut g2 = g2.unwrap();
        pre.iter().for_each(|&id| g2.accept(id).unwrap());
        let _ = g2.forced();
        assert!(enf && g2.allowed().unwrap() == Allowed::Any && !g2.done());
    }
    assert!(!run(&Sub(&[], 0, 0), false).1 && !run(&ok, true).1);
}
