//! Rules propose kernels for a site, collected at link time.

use crate::Extent;
use crate::Step;
use crate::form::Load;
use crate::tree::{T, Tree};
use crate::{Arg, Launch, Shape};
use crate::{Error, Unsupported};
use crate::{Kernel, KernelRef};
use std::fmt;
use tessera_codegen::kept::Layout;
use tessera_engine_settings::Backend;
use tessera_graph::Mask;

#[doc(hidden)]
pub use tessera_registry::register;

/// The sizes one attention works over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attn {
    pub seqs: usize,
    pub queries: usize,
    /// The key count. Decode reads it at launch.
    pub keys: Extent,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    /// Rows one slot may hold in the kept keys.
    pub context: usize,
    /// Where kept rows lie.
    pub kept: &'static dyn Layout,
    /// Slots the query rows span, at most.
    pub segments: usize,
    pub mask: Mask,
    /// Stored form of keys, values and outputs.
    pub k_form: &'static dyn Load,
    pub v_form: &'static dyn Load,
    pub out_form: &'static dyn Load,
}

impl Attn {
    /// Inputs to an attention kernel's time.
    pub fn sizes(&self) -> Vec<usize> {
        let keys = self.keys.most();
        vec![
            self.seqs,
            self.queries,
            keys,
            self.heads,
            self.width,
            self.segments,
        ]
    }

    /// Hash of every field affecting attention `load()`.
    pub fn load_key(&self) -> u64 {
        crate::load_key((
            (
                self.seqs,
                self.queries,
                self.keys,
                self.heads,
                self.kv_heads,
                self.width,
            ),
            (self.context, self.kept.name(), self.segments, self.mask),
            (self.k_form.name(), self.v_form.name(), self.out_form.name()),
        ))
    }

    /// The most keys one query sees.
    pub fn seen(&self) -> usize {
        let keys = self.keys.most();
        let (back, ahead) = self.mask.window(keys);
        keys.min(back.saturating_add(ahead).saturating_add(1))
    }

    /// How far back and ahead a query sees.
    pub fn reach(&self) -> [Arg; 2] {
        let far = u32::MAX as usize;
        let (back, ahead) = self.mask.window(far);
        [Arg::count(back), Arg::count(ahead)]
    }

    /// One group of `threads` per `across`, over whole sequences.
    pub fn launch(
        &self,
        buffers: impl IntoIterator<Item = Arg>,
        tail: impl IntoIterator<Item = Arg>,
        across: usize,
        threads: usize,
    ) -> Launch {
        let args = buffers
            .into_iter()
            .chain(self.args())
            .chain(tail)
            .chain(self.reach());
        Launch {
            args: args.collect(),
            shape: Shape::Grid {
                across,
                down: 1,
                threads,
            },
        }
    }

    /// The layout's scalars, which come after a kernel's own.
    pub fn kept_args(&self) -> Vec<Arg> {
        let values = self.kept.values(self.seqs, self.context);
        values.into_iter().map(|v| Arg::count(v as usize)).collect()
    }

    /// A ragged launch: buffers, host KV, page table, four sizes.
    pub fn rows_args(&self, step: &Step) -> Vec<Arg> {
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            step.read(3),
            step.read(4),
        ];
        if self.kept.page().is_some() {
            args.push(Arg::KeptHost(step.reads[1]));
            args.push(Arg::KeptHost(step.reads[2]));
        }
        args.extend(step.kept(self.kept));
        args.extend([
            Arg::count(self.queries),
            Arg::size(self.keys),
            Arg::count(self.heads),
            Arg::count(self.kv_heads),
        ]);
        args
    }

    /// Keys before its own that a row sees.
    pub fn back(&self) -> Arg {
        Arg::count(self.mask.window(u32::MAX as usize).0)
    }

    /// Queries, keys, the keys before the queries, heads, kv heads.
    pub fn args(&self) -> Vec<Arg> {
        vec![
            Arg::count(self.queries),
            Arg::size(self.keys),
            Arg::size(self.keys.less(self.queries)),
            Arg::count(self.heads),
            Arg::count(self.kv_heads),
        ]
    }
}

/// A tree node, an earlier draft, or kept rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, derive_more::From)]
pub enum Read {
    Node(T),
    #[from(ignore)]
    Draft(usize),
    /// Kept rows by index. The launch may also write these.
    #[from(ignore)]
    Kept(u32),
}

pub type SwapPeer = (T, &'static str, &'static dyn Load, bool);
pub(crate) type FormTag = (&'static dyn Load, bool);

/// One launch a rule proposes, writing `len` elements.
#[derive(Clone, Debug)]
pub struct Draft {
    pub kernel: KernelRef,
    pub reads: Vec<Read>,
    pub len: usize,
    /// Drafts sharing a choice form one way. The cheapest wins.
    pub choice: usize,
    /// The region output it writes, for readers past the cover.
    pub writes: Option<T>,
    /// Extra tree outputs `(node, len)` this launch also writes.
    pub also: Vec<(T, usize)>,
    /// Temporary scratch elements (`f32`) freed after this launch.
    pub scratch: usize,
    /// Zeroed `u32` counter elements needed by this launch.
    pub counters: usize,
    pub(crate) write_form: Option<&'static dyn Load>,
    /// Alternate kernel used when `rule` wins `at`.
    pub(crate) if_chosen: Option<(T, &'static str, KernelRef, Option<FormTag>)>,
}

impl Draft {
    pub fn new<R: Into<Read>>(
        kernel: impl Kernel + 'static,
        reads: impl IntoIterator<Item = R>,
        len: usize,
    ) -> Self {
        Self {
            kernel: KernelRef::new(kernel),
            reads: reads.into_iter().map(Into::into).collect(),
            len,
            choice: 0,
            writes: None,
            also: Vec::new(),
            scratch: 0,
            counters: 0,
            write_form: None,
            if_chosen: None,
        }
    }

    /// The same draft, also writing node `t` (`len` elements).
    pub fn also(mut self, t: T, len: usize) -> Self {
        self.also.push((t, len));
        self
    }

    /// The same draft, with `len` temporary `f32` scratch elements.
    pub fn scratch(mut self, len: usize) -> Self {
        self.scratch = len;
        self
    }

    /// The same draft, with `len` zeroed `u32` arrival counters.
    pub fn counters(mut self, len: usize) -> Self {
        self.counters = len;
        self
    }

    /// The same draft, as part of way `choice`.
    pub fn choice(mut self, choice: usize) -> Self {
        self.choice = choice;
        self
    }

    /// Uses `kernel` when `rule` wins `at`.
    pub fn when_chosen(mut self, at: T, rule: &'static str, kernel: impl Kernel + 'static) -> Self {
        self.if_chosen = Some((at, rule, KernelRef::new(kernel), None));
        self
    }

    /// Uses `k` when peer `(at, rule)` agrees on `(form, writes)`.
    pub fn when_chosen_form(mut self, to: SwapPeer, k: impl Kernel + 'static) -> Self {
        self.if_chosen = Some((to.0, to.1, KernelRef::new(k), Some((to.2, to.3))));
        self
    }
}

/// Inline single-way or multi-way draft iterator.
pub(crate) enum Ways {
    One(Option<Vec<Draft>>),
    Many(std::vec::IntoIter<Vec<Draft>>),
}

impl Iterator for Ways {
    type Item = Vec<Draft>;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::One(slot) => slot.take(),
            Self::Many(it) => it.next(),
        }
    }
}

/// A rule's drafts grouped into ways, in first-seen order.
pub(crate) fn ways(drafts: Vec<Draft>) -> Vec<Vec<Draft>> {
    if drafts.is_empty() {
        return Vec::new();
    }
    let first = drafts[0].choice;
    if drafts.len() == 1 || drafts[1..].iter().all(|d| d.choice == first) {
        return vec![drafts];
    }
    let mut ways: Vec<(usize, Vec<Draft>)> = Vec::new();
    for d in drafts {
        match ways.iter_mut().find(|(c, _)| *c == d.choice) {
            Some((_, way)) => way.push(d),
            None => ways.push((d.choice, vec![d])),
        }
    }
    ways.into_iter().map(|(_, way)| way).collect()
}

/// Coarse node categories for fast rule bucketing.
pub(crate) const TERM_KINDS: usize = 9;
pub(crate) const TERM_STAGE: u16 = 1 << 0;
pub(crate) const TERM_REDUCE: u16 = 1 << 7;

pub(crate) fn term_kind(term: &crate::tree::Term) -> usize {
    use crate::tree::Term;
    use tessera_graph::Op;
    match term {
        Term::Stage(_) => 0,
        Term::Op(Op::Matmul) => 1,
        Term::Op(Op::Attend(_)) => 2,
        Term::Op(Op::Mix(_)) => 3,
        Term::Op(Op::Append(_)) => 4,
        Term::Op(Op::View(_)) => 5,
        Term::Op(Op::Select(_)) => 6,
        Term::Op(Op::Max(_) | Op::Mean(_)) => 7,
        Term::Op(_) | Term::Leaf(_) => 8,
    }
}

/// Rules bucketed by `term_kind` and region eligibility (`[plain, all]`).
pub(crate) struct RuleBuckets([[Vec<(usize, &'static Rule)>; TERM_KINDS]; 2]);

impl RuleBuckets {
    pub(crate) fn build(rules: &[&'static Rule], all_rules: &[&'static Rule]) -> Self {
        let mut by = [0, 1].map(|_| std::array::from_fn(|_| Vec::new()));
        for &rule in rules {
            let id = all_rules
                .iter()
                .position(|&r| std::ptr::eq(r, rule))
                .unwrap_or(0);
            let (mask, reg) = (rule.propose.terms(), rule.propose.regions());
            let [plain, all] = &mut by;
            for (k, (p, a)) in plain.iter_mut().zip(all.iter_mut()).enumerate() {
                if (mask & (1u16 << k)) != 0 {
                    a.push((id, rule));
                    if !reg {
                        p.push((id, rule));
                    }
                }
            }
        }
        Self(by)
    }

    pub(crate) fn get(&self, kind: usize, has_region: bool) -> &[(usize, &'static Rule)] {
        &self.0[usize::from(has_region)][kind]
    }
}

/// Drafts for a tree node, covering nodes above their reads.
pub trait Propose: Send + Sync {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>>;
    /// Whether it covers whole regions. Readers stop at their outputs.
    fn regions(&self) -> bool {
        false
    }
    /// Node categories this rule may match.
    fn terms(&self) -> u16 {
        u16::MAX
    }
    /// Whether this rule is a fast or fused path.
    fn fast(&self) -> bool {
        false
    }
    /// Platform backends this rule does not target.
    fn lacks(&self) -> &'static [Backend] {
        &[]
    }
    /// Why this rule declined `at`, when `at` matches its op.
    fn why_not(&self, _tree: &Tree, _at: T) -> Option<String> {
        None
    }
    /// Stable content digest for a runtime rule across restarts.
    fn digest(&self) -> Option<[u64; 2]> {
        None
    }
}

/// The form `rule!` registers.
pub type ProposeFn = fn(&Tree, T) -> Option<Vec<Draft>>;

/// Explains why a fast-path rule declined a matching site.
pub type WhyNotFn = fn(&Tree, T) -> Option<String>;

impl Propose for ProposeFn {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        self(tree, at)
    }
}

/// A plain proposer narrowed to specific node categories.
pub(crate) struct TermRule {
    pub(crate) propose: ProposeFn,
    pub(crate) terms: u16,
}

impl Propose for TermRule {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        (self.propose)(tree, at)
    }
    fn terms(&self) -> u16 {
        self.terms
    }
}

/// A fast-path rule with rejection diagnostics and excluded backends.
pub struct FastRule {
    pub propose: ProposeFn,
    pub why_not: WhyNotFn,
    pub lacks: &'static [Backend],
}

impl Propose for FastRule {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        (self.propose)(tree, at)
    }

    fn fast(&self) -> bool {
        true
    }

    fn lacks(&self) -> &'static [Backend] {
        self.lacks
    }

    fn why_not(&self, tree: &Tree, at: T) -> Option<String> {
        (self.why_not)(tree, at)
    }
}

/// A named proposer.
pub struct Rule {
    pub name: &'static str,
    pub propose: &'static dyn Propose,
    /// The registering module.
    pub module: &'static str,
}

impl Rule {
    /// A rule made at run time. It is never freed.
    pub fn made(name: &str, module: &str, propose: impl Propose + 'static) -> &'static Rule {
        Box::leak(Box::new(Rule {
            name: Box::leak(name.into()),
            propose: Box::leak(Box::new(propose)),
            module: Box::leak(module.into()),
        }))
    }
}

impl fmt::Debug for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} in {}", self.name, self.module)
    }
}

/// Rules with one name, module and digest are one rule.
impl PartialEq for Rule {
    fn eq(&self, other: &Self) -> bool {
        (self.name, self.module, self.propose.digest())
            == (other.name, other.module, other.propose.digest())
    }
}

tessera_registry::registry! {
    pub static RULES: All<Rule>;
}

/// Lists declined composite bodies. Its closure names rules here.
pub type Declines = for<'a> fn(&Tree<'a>, &dyn Fn(&str) -> bool) -> Vec<String>;

tessera_registry::registry! {
    /// Each linked scan for declined composite bodies.
    pub static DECLINES: All<Declines>;
}

fn none_declined(_: &Tree, _: &dyn Fn(&str) -> bool) -> Vec<String> {
    Vec::new()
}

// A link section must hold one entry on Linux.
register!([DECLINES]: All<Declines>, "none" => none_declined);

/// Registers a rule. Selection then asks it at every node.
#[macro_export]
macro_rules! rule {
    ($name:literal, $propose:path) => {
        const _: () = {
            $crate::rule::register! {
                [$crate::rule::RULES]: All<$crate::rule::Rule>,
                $name => $crate::rule::Rule {
                    name: $name,
                    propose: &($propose as $crate::rule::ProposeFn),
                    module: module_path!(),
                }
            }
        };
    };
    ($name:literal, $propose:path, terms = $terms:expr) => {
        const _: () = {
            static RULE: $crate::rule::TermRule = $crate::rule::TermRule {
                propose: $propose,
                terms: $terms,
            };
            $crate::rule::register! {
                [$crate::rule::RULES]: All<$crate::rule::Rule>,
                $name => $crate::rule::Rule {
                    name: $name,
                    propose: &RULE,
                    module: module_path!(),
                }
            }
        };
    };
    ($name:literal, $propose:path, why = $why:path) => {
        $crate::rule!($name, $propose, why = $why, lacks = &[]);
    };
    ($name:literal, $propose:path, lacks = $lacks:expr) => {
        const _: () = {
            fn why(_: &$crate::Tree, _: $crate::T) -> Option<String> {
                None
            }
            $crate::rule!($name, $propose, why = why, lacks = $lacks);
        };
    };
    ($name:literal, $propose:path, why = $why:path, lacks = $lacks:expr) => {
        const _: () = {
            static FAST: $crate::rule::FastRule = $crate::rule::FastRule {
                propose: $propose,
                why_not: $why,
                lacks: $lacks,
            };
            $crate::rule::register! {
                [$crate::rule::RULES]: All<$crate::rule::Rule>,
                $name => $crate::rule::Rule {
                    name: $name,
                    propose: &FAST,
                    module: module_path!(),
                }
            }
        };
    };
}

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub fn plan_target<'a>(tree: &'a crate::Tree<'_>, fallback: usize) -> crate::module::Target<'a> {
    crate::module::Target {
        rows: tree
            .size(tessera_graph::DimName::Rows)
            .unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

/// Every registered rule, in name order.
pub fn rules() -> Vec<&'static Rule> {
    rules_with(&[])
}

/// The registered rules and `made`, in name order.
pub(crate) fn rules_with(made: &[&'static Rule]) -> Vec<&'static Rule> {
    let mut all: Vec<&'static Rule> = RULES.iter().map(|r| &r.value).collect();
    all.extend_from_slice(made);
    all.sort_by_key(|r| r.name);
    all
}

/// Fails when `rules` holds only this crate's own rules.
pub fn linked(rules: &[&Rule]) -> Result<(), Error> {
    // Module path, so a merged crate still tells rules apart.
    let ours = module_path!().trim_end_matches("::rule");
    let own = |m: &str| {
        m.strip_prefix(ours)
            .is_some_and(|r| r.is_empty() || r.starts_with("::"))
    };
    if rules.iter().any(|r| !own(r.module)) {
        return Ok(());
    }
    Err(Unsupported::Unlinked.into())
}

/// Registers a kernel file, its values and rule.
#[macro_export]
macro_rules! kernel_module {
    (
        @build $file:literal, [$($base:tt)+], $rule:literal, [$($flag:ident)*],
        [$($oname:ident = $ovalue:expr $(, rows $orows:expr)? $(, chip $ochip:expr)? ;)*],
        $($key:ident = $value:expr),* $(,)?
    ) => {
        const OVERS: &[$crate::module::Entry<'static>] = &[$(
            $crate::knob_table!(@entry $oname = $ovalue, [$($orows)?], [$($ochip)?])
        ),*];

        const _: () = assert!(
            $crate::module::in_src(file!()),
            concat!(
                "rule \"", $rule, "\": put the file directly in the src ",
                "directory of its crate",
            ),
        );

        pub(crate) static MODULE: $crate::module::Module = $crate::module::Module {
            krate: $crate::module::home(file!()),
            file: $file,
            rule: $rule,
            raw: include_str!($file),
            // The crate root names its text function.
            flat: super::kernel_text,
            needs: $crate::Needs {
                $($flag: true,)*
                ..$crate::Needs::NONE
            },
            defines: &PORT.defines,
            entries: [$($base)+::ENTRIES, OVERS],
        };

        pub(crate) static PORT: $($base)+::Port =
            $($base)+::Builder::new(&MODULE)
                $(.$key($value))*
                .over(OVERS)
                .build();

        const _: () = {
            use $crate::{Draft, T, Tree};

            $crate::rule::register! {
                [$crate::module::MODULES]: ByName<$crate::module::Module>,
                $rule => MODULE
            }

            fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
                $($base)+::check(tree, at, &PORT)?.ok()
            }

            fn why(tree: &Tree, at: T) -> Option<String> {
                $($base)+::check(tree, at, &PORT)?.err()
            }

            $crate::rule!(
                $rule,
                propose,
                why = why,
                lacks = $crate::module::lacks($crate::module::home(file!()))
            );
        };
    };
    (@opt $head:tt [$($flag:ident)*] $over:tt needs = [$($new:ident),* $(,)?], $($rest:tt)*) => {
        $crate::kernel_module!(@opt $head [$($new)*] $over $($rest)*);
    };
    (@opt $head:tt $flags:tt [] over = [$($over:tt)*], $($rest:tt)*) => {
        $crate::kernel_module!(@opt $head $flags [$($over)*] $($rest)*);
    };
    (@opt [$file:literal, $base:tt, $rule:literal] $flags:tt $over:tt $($rest:tt)*) => {
        $crate::kernel_module!(@build $file, $base, $rule, $flags, $over, $($rest)*);
    };
    (
        file = $file:literal,
        base = $($base:ident)::+,
        rule = $rule:literal,
        $($rest:tt)*
    ) => {
        $crate::kernel_module!(@opt [$file, [$($base)::+], $rule] [] [] $($rest)*);
    };
}

/// Registers a Metal kernel base and module with one define.
#[macro_export]
macro_rules! metal_module {
    (
        kernel = $kernel:literal,
        file = $file:literal,
        rule = $rule:literal,
        check = $check:ident,
        define = $name:ident : $define:ident = $value:expr $(, knob $range:expr)? $(, entries { $($entries:tt)* })? $(,)?
    ) => {
        mod base {
            use $crate::{Draft, T, Tree};

            $crate::kernel_base! {
                kernel $kernel;
                abstract {}
                concrete {
                    $name: $define = $value $(, knob $range)?;
                    $($($entries)*)?
                }
            }

            const fn required(_: &Port) -> &'static [&'static str] {
                &[stringify!($name)]
            }

            pub fn check(
                tree: &Tree,
                at: T,
                port: &'static Port,
            ) -> Option<Result<Vec<Draft>, String>> {
                super::$check(tree, at, port).map(Ok)
            }
        }

        $crate::kernel_module! {
            file = $file,
            base = base,
            rule = $rule,
        }
    };
}
