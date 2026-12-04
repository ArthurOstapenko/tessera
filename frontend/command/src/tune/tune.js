// Built-in auto-tuning and profiling driver for `tesserax tune`.
// Runs inside QuickJS over host(name, args): schema, recipe, explain, apply, measure, save, say, note, record.

const MIN_GAIN = 0.005;

function parseMetric(m) {
  const streams = m.streams || [];
  let decodeTokens = 0;
  let decodeSecs = 0;
  let firstSum = 0;
  let firstCount = 0;
  for (const s of streams) {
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
  let spillKernels = 0;
  for (const row of Object.values(spent)) {
    if (row && row.attrs && row.attrs.local > 0) spillKernels += 1;
  }
  return {
    decode_tps: decodeTps,
    prefill_tps: prefillTps,
    ttft_ms: ttftMs,
    seconds: m.seconds,
    tokens: m.tokens,
    prompt_tokens: m.prompt_tokens,
    launches: m.launches,
    spill_kernels: spillKernels,
    spent,
  };
}

function rankSpent(spent, limit) {
  const rows = Object.entries(spent || {}).map(([name, s]) => ({
    name,
    seconds: s.seconds || 0,
    ms: (s.seconds || 0) * 1000,
    count: s.count || 0,
    attrs: s.attrs || null,
  }));
  rows.sort((a, b) => b.seconds - a.seconds);
  const total = rows.reduce((acc, r) => acc + r.seconds, 0) || 1e-9;
  return rows.slice(0, limit).map((r) => ({
    name: r.name,
    ms: r.ms,
    pct: (r.seconds / total) * 100,
    count: r.count,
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

function activeKnobs(schema, explained, filters) {
  const byKey = new Map();
  for (const k of schema.knobs || []) {
    byKey.set(knobKey(k.kernel, k.name), k);
  }
  const found = new Map();
  const reports = [];
  if (explained && explained.decode) {
    if (Array.isArray(explained.decode)) reports.push(...explained.decode);
    else reports.push(explained.decode);
  }
  if (explained && explained.prefill) reports.push(explained.prefill);
  for (const rep of reports) {
    for (const v of rep.values || []) {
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
      if (p * 3 / 2 <= knob.most && p * 3 / 2 >= knob.least && Number.isInteger(p * 3 / 2)) {
        vals.add(p * 3 / 2);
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

function withKnob(shape, key, value) {
  const next = shape.filter(([k]) => k !== key);
  next.push([key, value]);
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

function hasFallbacks(explained) {
  if (!explained) return false;
  if (explained.prefill && explained.prefill.fallbacks) return true;
  if (Array.isArray(explained.decode)) return explained.decode.some((r) => r && r.fallbacks);
  return Boolean(explained.decode && explained.decode.fallbacks);
}

function emitProfile(schema, metrics, knobs, config) {
  if (config.json) return;
  const top = rankSpent(metrics.spent, 15);
  host("say", `Model: ${schema.model} (${schema.device})\n`);
  host(
    "say",
    `Measure: ${metrics.decode_tps.toFixed(1)} tok/s decode, ` +
      `${metrics.prefill_tps.toFixed(1)} tok/s prefill, ` +
      `TTFT ${metrics.ttft_ms.toFixed(1)} ms (${metrics.launches} launches, ${metrics.spill_kernels} spilling)\n`,
  );
  if (top.length > 0) {
    host("say", "Top kernels:\n");
    for (const r of top) {
      host(
        "say",
        `  ${r.pct.toFixed(1).padStart(5)}%  ${r.ms.toFixed(2).padStart(8)} ms  x${String(r.count).padEnd(4)} ${r.name}${formatAttrs(r.attrs)}\n`,
      );
    }
  }
  if (knobs.length > 0) {
    host("say", `Active knobs (${knobs.length}):\n`);
    for (const k of knobs) {
      host("say", `  ${k.key} = ${k.current} (${k.from}, range ${k.least}..=${k.most})\n`);
    }
  }
}

export function run(config) {
  const schema = host("schema", null);
  const current = host("recipe", null);
  const baseShape = ((current && current.recipe && current.recipe.shape) || []).map((e) => [e[0], e[1]]);
  const explainAsk = {
    recipe: {},
    rows: [config.streams],
    prefill_rows: config.prompt_tokens,
  };
  const baseExplain = host("explain", explainAsk);
  const measureAsk = {
    prompt_tokens: config.prompt_tokens,
    tokens: config.tokens,
    streams: config.streams,
  };
  const knobs = activeKnobs(schema, baseExplain, config.knobs || []);

  // Warm up once, then measure the baseline.
  host("measure", measureAsk);
  const baseMetrics = parseMetric(host("measure", measureAsk));
  const ranked = rankSpent(baseMetrics.spent, 40);
  knobs.sort((a, b) => knobPriority(b, ranked) - knobPriority(a, ranked));

  emitProfile(schema, baseMetrics, knobs, config);

  if (config.profile_only) {
    return {
      mode: "profile",
      model: schema.model,
      device: schema.device,
      metrics: {
        decode_tps: baseMetrics.decode_tps,
        prefill_tps: baseMetrics.prefill_tps,
        ttft_ms: baseMetrics.ttft_ms,
        seconds: baseMetrics.seconds,
        launches: baseMetrics.launches,
        spill_kernels: baseMetrics.spill_kernels,
      },
      top_kernels: rankSpent(baseMetrics.spent, 20),
      knobs,
    };
  }

  let bestShape = baseShape.slice();
  let bestExplain = baseExplain;
  let bestSig = planSignature(baseExplain);
  let bestMetrics = baseMetrics;
  const baseFallbacks = hasFallbacks(baseExplain);
  const baseSpills = baseMetrics.spill_kernels;
  const trials = [];
  const accepted = [];
  let evaluated = 0;
  const maxTrials = config.max_trials;

  for (const knob of knobs) {
    const candidates = candidateValues(knob);
    let currentVal = knob.current;
    for (const val of candidates) {
      if (maxTrials != null && evaluated >= maxTrials) break;
      if (val === currentVal) continue;
      const shape = withKnob(bestShape, knob.key, val);
      let explained;
      try {
        explained = host("explain", {
          recipe: { shape },
          rows: [config.streams],
          prefill_rows: config.prompt_tokens,
        });
      } catch (e) {
        trials.push({ knob: knob.key, value: val, status: "invalid", error: e.message });
        continue;
      }
      if (!baseFallbacks && hasFallbacks(explained)) {
        trials.push({ knob: knob.key, value: val, status: "fallback" });
        continue;
      }
      const sig = planSignature(explained);
      if (sig === bestSig) {
        trials.push({ knob: knob.key, value: val, status: "noop" });
        continue;
      }

      evaluated += 1;
      const applied = host("apply", {
        recipe: { shape },
        rows: [config.streams],
        prefill_rows: config.prompt_tokens,
      });
      if (applied && applied.error) {
        trials.push({ knob: knob.key, value: val, status: "error", error: applied.error });
        continue;
      }

      const b1 = parseMetric(host("measure", measureAsk));
      if (baseSpills === 0 && b1.spill_kernels > 0) {
        host("apply", { recipe: { shape: bestShape } });
        trials.push({
          knob: knob.key,
          value: val,
          status: "spill",
          spill_kernels: b1.spill_kernels,
        });
        continue;
      }

      let candTps = b1.decode_tps;
      let refTps = bestMetrics.decode_tps;
      let kept = false;
      if (config.abba && b1.decode_tps > bestMetrics.decode_tps * (1 + MIN_GAIN)) {
        // Complete ABBA pair (B2, then restore A2) to cancel thermal drift.
        const b2 = parseMetric(host("measure", measureAsk));
        host("apply", { recipe: { shape: bestShape } });
        const a2 = parseMetric(host("measure", measureAsk));
        candTps = (b1.decode_tps + b2.decode_tps) / 2;
        refTps = (bestMetrics.decode_tps + a2.decode_tps) / 2;
        kept = candTps > refTps * (1 + MIN_GAIN);
        if (kept) {
          host("apply", { recipe: { shape } });
          bestMetrics = b2;
        } else {
          bestMetrics = a2;
        }
      } else if (!config.abba && b1.decode_tps > bestMetrics.decode_tps * (1 + MIN_GAIN)) {
        kept = true;
        bestMetrics = b1;
      } else {
        host("apply", { recipe: { shape: bestShape } });
      }

      const gain = refTps > 0 ? (candTps - refTps) / refTps : 0;
      const record = {
        knob: knob.key,
        value: val,
        status: kept ? "accepted" : "rejected",
        decode_tps: candTps,
        ref_tps: refTps,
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
        currentVal = val;
        accepted.push({ knob: knob.key, value: val, gain_pct: gain * 100 });
        if (!config.json) {
          host(
            "note",
            `accepted ${knob.key}=${val}: ${refTps.toFixed(1)} -> ${candTps.toFixed(1)} tok/s (+${(gain * 100).toFixed(2)}%)`,
          );
        }
      }
    }
    if (maxTrials != null && evaluated >= maxTrials) break;
  }

  const saved = host("save", { shape: bestShape });
  const totalGain =
    baseMetrics.decode_tps > 0
      ? ((bestMetrics.decode_tps - baseMetrics.decode_tps) / baseMetrics.decode_tps) * 100
      : 0;
  if (!config.json) {
    host(
      "say",
      `\nSummary: ${baseMetrics.decode_tps.toFixed(1)} -> ${bestMetrics.decode_tps.toFixed(1)} tok/s (${totalGain >= 0 ? "+" : ""}${totalGain.toFixed(2)}%), ${accepted.length} accepted of ${evaluated} measured\n`,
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
    fallbacks: hasFallbacks(bestExplain),
  };
}
