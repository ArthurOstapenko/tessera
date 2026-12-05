// Built-in auto-tuning and profiling driver for `tesserax tune`.
// Runs inside QuickJS over host(name, args): schema, recipe, explain, apply, measure, save, say, note, record.

const MIN_GAIN = 0.005;
const FILLER =
  "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ";
const PARITY_TEXT = "parity check: " + FILLER;

let measureNonce = 0;

function isSyntheticKey(name) {
  return /^(engine|gpu|plan):/.test(name);
}

function kernelFamily(name) {
  const idx = name.indexOf(" ");
  return idx >= 0 ? name.slice(0, idx) : name;
}

function collectSpills(spent) {
  const byFamily = {};
  const details = new Map();
  for (const [name, row] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !row || !row.attrs || !(row.attrs.local > 0)) continue;
    const fam = kernelFamily(name);
    const local = row.attrs.local;
    if (!byFamily[fam] || local > byFamily[fam]) byFamily[fam] = local;
    const cur = details.get(fam) || {
      name: fam,
      local: 0,
      regs: 0,
      shared: 0,
      ctas: 0,
      sites: 0,
      ms: 0,
    };
    cur.sites += 1;
    cur.ms += (row.seconds || 0) * 1000;
    if (local >= cur.local) {
      cur.local = local;
      cur.regs = row.attrs.regs || 0;
      cur.shared = row.attrs.shared || 0;
      cur.ctas = row.attrs.ctas || 0;
    }
    details.set(fam, cur);
  }
  const list = Array.from(details.values()).sort((a, b) => b.local - a.local || b.ms - a.ms);
  return { byFamily, list };
}

function hasNewSpills(baseMap, candMap) {
  for (const [fam, local] of Object.entries(candMap || {})) {
    if (local > (baseMap[fam] || 0)) return true;
  }
  return false;
}

function parseMetric(m) {
  const streams = m.streams || [];
  let decodeTokens = 0;
  let decodeSecs = 0;
  let firstSum = 0;
  let firstCount = 0;
  let cachedTokens = 0;
  for (const s of streams) {
    cachedTokens += s.cached || 0;
    if (s.first != null) {
      firstSum += s.first;
      firstCount += 1;
    }
    if (s.tokens > 1 && s.first != null && s.last != null && s.last > s.first) {
      decodeTokens += s.tokens - 1;
      decodeSecs += s.last - s.first;
    }
  }
  const totalSecs = m.seconds > 0 ? m.seconds : 1e-9;
  const decodeTps = decodeSecs > 0 ? decodeTokens / decodeSecs : m.tokens / totalSecs;
  const ttftMs = firstCount > 0 ? (firstSum / firstCount) * 1000 : 0;
  const prefillTps = ttftMs > 0 ? m.prompt_tokens / (ttftMs / 1000) : 0;
  const spent = m.spent || {};
  const spills = collectSpills(spent);
  return {
    decode_tps: decodeTps,
    prefill_tps: prefillTps,
    ttft_ms: ttftMs,
    seconds: m.seconds,
    tokens: m.tokens,
    prompt_tokens: m.prompt_tokens,
    cached_tokens: cachedTokens,
    launches: m.launches,
    spill_kernels: spills.list.reduce((acc, r) => acc + r.sites, 0),
    spills_by_family: spills.byFamily,
    spills_list: spills.list,
    spent,
  };
}

function rankSpent(spent, limit) {
  const byFamily = new Map();
  for (const [name, s] of Object.entries(spent || {})) {
    if (isSyntheticKey(name) || !s) continue;
    const fam = kernelFamily(name);
    const cur = byFamily.get(fam) || {
      name: fam,
      seconds: 0,
      count: 0,
      sites: 0,
      attrs: null,
    };
    cur.seconds += s.seconds || 0;
    cur.count += s.count || 0;
    cur.sites += 1;
    if (s.attrs) {
      if (!cur.attrs || (s.attrs.local || 0) > (cur.attrs.local || 0)) {
        cur.attrs = s.attrs;
      }
    }
    byFamily.set(fam, cur);
  }
  const rows = Array.from(byFamily.values());
  rows.sort((a, b) => b.seconds - a.seconds);
  const total = rows.reduce((acc, r) => acc + r.seconds, 0) || 1e-9;
  return rows.slice(0, limit).map((r) => ({
    name: r.name,
    ms: r.seconds * 1000,
    pct: (r.seconds / total) * 100,
    count: r.count,
    sites: r.sites,
    attrs: r.attrs,
  }));
}

function formatAttrs(a) {
  if (!a) return "";
  const spill = a.local > 0 ? ` lmem=${a.local} SPILL` : "";
  return ` [regs=${a.regs} smem=${a.shared} ctas=${a.ctas}${spill}]`;
}

function knobKey(kernel, name) {
  return `${kernel}:${name}`;
}

function targetReports(explained, target) {
  const reports = [];
  if (!explained) return reports;
  if (target === "prefill") {
    if (explained.prefill) reports.push(explained.prefill);
    return reports;
  }
  if (explained.decode) {
    if (Array.isArray(explained.decode)) reports.push(...explained.decode);
    else reports.push(explained.decode);
  }
  if (reports.length === 0 && explained.prefill) reports.push(explained.prefill);
  return reports;
}

function activeKnobs(schema, explained, filters, target) {
  const byKey = new Map();
  for (const k of schema.knobs || []) {
    byKey.set(knobKey(k.kernel, k.name), k);
  }
  const found = new Map();
  for (const rep of targetReports(explained, target)) {
    for (const v of rep.values || []) {
      if (v.chosen === false) continue;
      const key = knobKey(v.kernel, v.name);
      const meta = byKey.get(key);
      if (!meta || found.has(key)) continue;
      if (filters && filters.length > 0) {
        const matched = filters.some((f) => key === f || key.startsWith(`${f}:`) || v.kernel === f);
        if (!matched) continue;
      }
      found.set(key, {
        key,
        kernel: v.kernel,
        name: v.name,
        rule: v.rule || "",
        current: v.value,
        from: v.from || "default",
        least: meta.least,
        most: meta.most,
        default: meta.default != null ? meta.default : meta.base,
        entries: meta.entries || [],
      });
    }
  }
  return Array.from(found.values());
}

function knobPriority(knob, ranked) {
  let score = 0;
  for (const r of ranked) {
    if (r.name.includes(knob.kernel) || (knob.rule && r.name.includes(knob.rule))) {
      score += r.ms;
    }
  }
  return score;
}

function candidateValues(knob) {
  const vals = new Set();
  const span = knob.most - knob.least;
  if (span <= 16) {
    for (let v = knob.least; v <= knob.most; v++) vals.add(v);
  } else {
    vals.add(knob.least);
    vals.add(knob.most);
    for (let p = 1; p <= knob.most; p *= 2) {
      if (p >= knob.least) vals.add(p);
      if ((p * 3) / 2 <= knob.most && (p * 3) / 2 >= knob.least && Number.isInteger((p * 3) / 2)) {
        vals.add((p * 3) / 2);
      }
    }
    for (const e of knob.entries || []) {
      if (e.value >= knob.least && e.value <= knob.most) vals.add(e.value);
    }
    if (typeof knob.current === "number") {
      for (const mult of [0.5, 0.75, 1.25, 1.5, 2]) {
        const v = Math.round(knob.current * mult);
        if (v >= knob.least && v <= knob.most) vals.add(v);
      }
    }
  }
  if (typeof knob.current === "number") vals.delete(knob.current);
  return Array.from(vals).sort((a, b) => a - b);
}

function spotKey(key, config) {
  if (!config.scope_rows) return key;
  const rows = config.target === "prefill" ? config.prompt_tokens : config.streams;
  return `${key},rows=${rows}..${rows}`;
}

function withKnob(shape, spot, value) {
  const next = shape.filter(([k]) => k !== spot);
  next.push([spot, value]);
  return next;
}

function planSignature(explained) {
  const strip = (rep) => ({
    fallbacks: rep ? Boolean(rep.fallbacks) : false,
    kernels: rep ? rep.kernels : null,
    values: rep ? rep.values : null,
  });
  const dec = Array.isArray(explained.decode)
    ? explained.decode.map(strip)
    : strip(explained.decode);
  return JSON.stringify({ decode: dec, prefill: strip(explained.prefill) });
}

function fallbackInfo(explained) {
  const items = [];
  let count = 0;
  const add = (rep) => {
    if (!rep) return;
    if (Array.isArray(rep.findings) && rep.findings.length > 0) {
      for (const f of rep.findings) {
        const c = f.count || 1;
        count += c;
        items.push({ rule: f.rule, kernel: f.kernel, count: c, ms: f.ms || 0, site: f.site || "" });
      }
    } else if (rep.fallbacks) {
      count += 1;
    }
  };
  if (explained) {
    if (Array.isArray(explained.decode)) explained.decode.forEach(add);
    else add(explained.decode);
    add(explained.prefill);
  }
  return { count, items };
}

function makeMeasureAsk(config, tokensOverride) {
  const ask = {
    prompt_tokens: config.prompt_tokens,
    tokens: tokensOverride != null ? tokensOverride : config.tokens,
    streams: config.streams,
  };
  const reuse = Boolean(config.args && config.args.reuse_prefix);
  if (!reuse) {
    measureNonce += 1;
    ask.text = `t${measureNonce} ${FILLER}`;
  }
  return ask;
}

function parityIds(config) {
  const ask = {
    prompt_tokens: Math.min(32, config.prompt_tokens),
    tokens: Math.min(16, config.tokens),
    streams: 1,
    text: PARITY_TEXT,
  };
  const res = host("measure", ask);
  const s = res && res.streams && res.streams[0];
  if (!s || !Array.isArray(s.token_ids) || s.token_ids.length === 0) return null;
  return s.token_ids;
}

function idsEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function scoreOf(metrics, target) {
  return target === "prefill" ? metrics.prefill_tps : metrics.decode_tps;
}

function applyAndWarm(shape, config, extra) {
  const ask = Object.assign({ recipe: { shape } }, extra || {});
  const applied = host("apply", ask);
  if (applied && applied.error) return applied;
  host("measure", makeMeasureAsk(config, Math.min(2, config.tokens)));
  return applied;
}

function emitProfile(schema, metrics, explained, knobs, config) {
  if (config.json) return;
  const top = rankSpent(metrics.spent, 15);
  const fb = fallbackInfo(explained);
  host("say", `Model: ${schema.model} (${schema.device})\n`);
  host(
    "say",
    `Measure: ${metrics.decode_tps.toFixed(1)} tok/s decode, ` +
      `${metrics.prefill_tps.toFixed(1)} tok/s prefill, ` +
      `TTFT ${metrics.ttft_ms.toFixed(1)} ms ` +
      `(${metrics.launches} launches, ${metrics.cached_tokens} cached, ${metrics.spill_kernels} spilling)\n`,
  );
  if (top.length > 0) {
    host("say", "Top kernel families:\n");
    for (const r of top) {
      host(
        "say",
        `  ${r.pct.toFixed(1).padStart(5)}%  ${r.ms.toFixed(2).padStart(8)} ms  x${String(r.count).padEnd(5)} (${String(r.sites).padStart(3)} sites) ${r.name}${formatAttrs(r.attrs)}\n`,
      );
    }
  }
  if (metrics.spills_list.length > 0) {
    host("say", `Spilling kernel families (${metrics.spills_list.length}):\n`);
    for (const s of metrics.spills_list.slice(0, 10)) {
      host(
        "say",
        `  lmem=${s.local} regs=${s.regs} smem=${s.shared} ctas=${s.ctas} (${s.sites} sites, ${s.ms.toFixed(2)} ms) ${s.name}\n`,
      );
    }
  }
  if (fb.items.length > 0) {
    host("say", `Lowering fallbacks (${fb.count} sites):\n`);
    for (const f of fb.items.slice(0, 10)) {
      host("say", `  ${f.count}x ${f.rule}/${f.kernel} (${f.ms.toFixed(2)} ms) ${f.site}\n`);
    }
  }
  if (knobs.length > 0) {
    host("say", `Active chosen knobs (${knobs.length}):\n`);
    for (const k of knobs) {
      host("say", `  ${k.key} = ${k.current} (${k.from}, range ${k.least}..=${k.most})\n`);
    }
  }
}

export function run(config) {
  const target = config.target || "decode";
  const schema = host("schema", null);
  const current = host("recipe", null);
  const baseShape = ((current && current.recipe && current.recipe.shape) || []).map((e) => [e[0], e[1]]);
  const explainAsk = {
    recipe: {},
    rows: [config.streams],
    prefill_rows: config.prompt_tokens,
  };
  const baseExplain = host("explain", explainAsk);
  const knobs = activeKnobs(schema, baseExplain, config.knobs || [], target);

  // Warm up once, then measure the baseline with a fresh prompt.
  host("measure", makeMeasureAsk(config, Math.min(2, config.tokens)));
  const baseMetrics = parseMetric(host("measure", makeMeasureAsk(config)));
  const ranked = rankSpent(baseMetrics.spent, 40);
  knobs.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));

  emitProfile(schema, baseMetrics, baseExplain, knobs, config);

  if (config.profile_only) {
    return {
      mode: "profile",
      target,
      model: schema.model,
      device: schema.device,
      metrics: {
        decode_tps: baseMetrics.decode_tps,
        prefill_tps: baseMetrics.prefill_tps,
        ttft_ms: baseMetrics.ttft_ms,
        seconds: baseMetrics.seconds,
        cached_tokens: baseMetrics.cached_tokens,
        launches: baseMetrics.launches,
        spill_kernels: baseMetrics.spill_kernels,
      },
      top_kernels: rankSpent(baseMetrics.spent, 20),
      spills: baseMetrics.spills_list,
      fallbacks: fallbackInfo(baseExplain),
      knobs,
    };
  }

  const baseParity = parityIds(config);
  let bestShape = baseShape.slice();
  let bestExplain = baseExplain;
  let bestSig = planSignature(baseExplain);
  let bestMetrics = baseMetrics;
  let bestFallbacks = fallbackInfo(baseExplain).count;
  const baseSpills = baseMetrics.spills_by_family;
  const trials = [];
  const accepted = [];
  let evaluated = 0;
  const maxTrials = config.max_trials;
  const unit = target === "prefill" ? "tok/s prefill" : "tok/s decode";

  for (const knob of knobs) {
    const candidates = candidateValues(knob);
    const spot = spotKey(knob.key, config);
    let currentVal = knob.current;
    for (const val of candidates) {
      if (maxTrials != null && evaluated >= maxTrials) break;
      if (val === currentVal) continue;
      const shape = withKnob(bestShape, spot, val);
      let explained;
      try {
        explained = host("explain", {
          recipe: { shape },
          rows: [config.streams],
          prefill_rows: config.prompt_tokens,
        });
      } catch (e) {
        trials.push({ knob: spot, value: val, status: "invalid", error: e.message });
        continue;
      }
      const candFallbacks = fallbackInfo(explained).count;
      if (candFallbacks > bestFallbacks) {
        trials.push({ knob: spot, value: val, status: "fallback" });
        continue;
      }
      const sig = planSignature(explained);
      if (sig === bestSig) {
        trials.push({ knob: spot, value: val, status: "noop" });
        continue;
      }

      evaluated += 1;
      const applied = applyAndWarm(shape, config, {
        rows: [config.streams],
        prefill_rows: config.prompt_tokens,
      });
      if (applied && applied.error) {
        trials.push({ knob: spot, value: val, status: "error", error: applied.error });
        continue;
      }

      const b1 = parseMetric(host("measure", makeMeasureAsk(config)));
      if (hasNewSpills(baseSpills, b1.spills_by_family)) {
        applyAndWarm(bestShape, config);
        trials.push({
          knob: spot,
          value: val,
          status: "spill",
          spill_kernels: b1.spill_kernels,
        });
        continue;
      }

      let candScore = scoreOf(b1, target);
      let refScore = scoreOf(bestMetrics, target);
      let kept = false;
      let status = "rejected";
      if (candScore > refScore * (1 + MIN_GAIN)) {
        if (baseParity != null) {
          const gotParity = parityIds(config);
          if (!idsEqual(baseParity, gotParity)) {
            applyAndWarm(bestShape, config);
            trials.push({ knob: spot, value: val, status: "parity" });
            continue;
          }
        }
        if (config.abba) {
          const b2 = parseMetric(host("measure", makeMeasureAsk(config)));
          applyAndWarm(bestShape, config);
          const a2 = parseMetric(host("measure", makeMeasureAsk(config)));
          candScore = (scoreOf(b1, target) + scoreOf(b2, target)) / 2;
          refScore = (scoreOf(bestMetrics, target) + scoreOf(a2, target)) / 2;
          kept = candScore > refScore * (1 + MIN_GAIN);
          if (kept) {
            applyAndWarm(shape, config);
            bestMetrics = b2;
          } else {
            bestMetrics = a2;
          }
        } else {
          kept = true;
          bestMetrics = b1;
        }
      } else {
        applyAndWarm(bestShape, config);
      }

      if (kept) status = "accepted";
      const gain = refScore > 0 ? (candScore - refScore) / refScore : 0;
      const record = {
        knob: spot,
        value: val,
        status,
        score: candScore,
        decode_tps: b1.decode_tps,
        prefill_tps: b1.prefill_tps,
        ref_tps: refScore,
        gain_pct: gain * 100,
      };
      trials.push(record);
      if (!config.json) {
        host("record", record);
      }
      if (kept) {
        bestShape = shape;
        bestExplain = explained;
        bestSig = sig;
        bestFallbacks = candFallbacks;
        currentVal = val;
        accepted.push({ knob: spot, value: val, gain_pct: gain * 100 });
        if (!config.json) {
          host(
            "note",
            `accepted ${spot}=${val}: ${refScore.toFixed(1)} -> ${candScore.toFixed(1)} ${unit} (+${(gain * 100).toFixed(2)}%)`,
          );
        }
      }
    }
    if (maxTrials != null && evaluated >= maxTrials) break;
  }

  const saved = host("save", { shape: bestShape });
  const baseScore = scoreOf(baseMetrics, target);
  const bestScore = scoreOf(bestMetrics, target);
  const totalGain = baseScore > 0 ? ((bestScore - baseScore) / baseScore) * 100 : 0;
  if (!config.json) {
    host(
      "say",
      `\nSummary (${target}): ${baseScore.toFixed(1)} -> ${bestScore.toFixed(1)} ${unit} (${totalGain >= 0 ? "+" : ""}${totalGain.toFixed(2)}%), ${accepted.length} accepted of ${evaluated} measured\n`,
    );
    if (bestShape.length > 0 && saved && saved.text) {
      host("say", `\n${saved.text}`);
    }
    if (saved && saved.path) {
      host("note", `saved overlay to ${saved.path}`);
    }
  }

  return {
    mode: "tune",
    target,
    scope_rows: Boolean(config.scope_rows),
    model: schema.model,
    device: schema.device,
    baseline: {
      decode_tps: baseMetrics.decode_tps,
      prefill_tps: baseMetrics.prefill_tps,
      ttft_ms: baseMetrics.ttft_ms,
    },
    best: {
      decode_tps: bestMetrics.decode_tps,
      prefill_tps: bestMetrics.prefill_tps,
      ttft_ms: bestMetrics.ttft_ms,
      gain_pct: totalGain,
    },
    shape: bestShape,
    accepted,
    trials,
    saved: saved ? saved.path : null,
    toml: saved ? saved.text : null,
    top_kernels: rankSpent(bestMetrics.spent, 20),
    spills: bestMetrics.spills_list,
    fallbacks: fallbackInfo(bestExplain).count > 0,
  };
}
