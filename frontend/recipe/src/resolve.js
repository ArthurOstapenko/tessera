// Recipe v2 resolver (schema 2.0.1).
// Dependency-free ES module for QuickJS and JS runtimes.

export const SCHEMA_VERSION = "2.0.1";
const SCHEMA_MAJOR = 2;
const SCHEMA_MINOR = 0;

export const RAM_STEPS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512];
export const KV_STEP = 131072;
export const KV_POOL_STEP = 32768;
export const SMALL_KV_STEPS = [98304, 65536, 32768];
export const DEFAULT_MAX_SLOTS = 16;

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;
// `module`, `script` and `names` are local file paths: the host refuses them from remote documents.
const PATCH_KEYS = ["weights", "lower", "draft", "serve", "config", "module", "script", "names"];
const UNIFIED_ARCHES = ["sm_121", "gfx1151"];
const SCHEMA_RE = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/;
const SEMVER_RE =
  /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$/;

const PROTO_KEYS = new Set(["__proto__", "constructor", "prototype"]);
const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const SIZE_FIELDS = ["device_bytes", "host_bytes", "disk_bytes"];

function setOwn(obj, key, value) {
  Object.defineProperty(obj, key, {
    value,
    enumerable: true,
    configurable: true,
    writable: true,
  });
}

function sizeValue(value, label) {
  if (value === undefined) return 0;
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${label}: expected a finite nonnegative number`);
  }
  return value;
}

function safeKey(k) {
  if (PROTO_KEYS.has(k)) throw new Error(`disallowed key ${JSON.stringify(k)}`);
  return k;
}

function assertSafeKeys(v) {
  if (Array.isArray(v)) { for (const x of v) assertSafeKeys(x); return; }
  if (isObj(v)) for (const k of Object.keys(v)) { safeKey(k); assertSafeKeys(v[k]); }
}

function isObj(v) {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

function deepClone(v) {
  if (Array.isArray(v)) return v.map(deepClone);
  if (isObj(v)) {
    const out = {};
    for (const k of Object.keys(v)) { safeKey(k); setOwn(out, k, deepClone(v[k])); }
    return out;
  }
  return v;
}

// Merges patch into base: objects recurse, null removes keys.
export function mergePatch(base, patch) {
  if (!isObj(patch)) return deepClone(patch);
  const out = isObj(base) ? deepClone(base) : {};
  for (const k of Object.keys(patch)) {
    safeKey(k);
    const v = patch[k];
    if (v === null) {
      delete out[k];
    } else if (isObj(v) && hasOwn(out, k) && isObj(out[k])) {
      setOwn(out, k, mergePatch(out[k], v));
    } else {
      setOwn(out, k, deepClone(v));
    }
  }
  return out;
}

// Case-insensitive wildcard matcher supporting `*`.
export function globMatch(pattern, text) {
  const p = String(pattern ?? "").toLowerCase();
  const t = String(text ?? "").toLowerCase();
  let pi = 0;
  let ti = 0;
  let starP = -1;
  let starT = 0;
  while (ti < t.length) {
    if (pi < p.length && p[pi] === t[ti]) {
      pi++;
      ti++;
    } else if (pi < p.length && p[pi] === "*") {
      starP = pi++;
      starT = ti;
    } else if (starP !== -1) {
      pi = starP + 1;
      ti = ++starT;
    } else {
      return false;
    }
  }
  while (pi < p.length && p[pi] === "*") pi++;
  return pi === p.length;
}

function parseSemver(v) {
  const m = SEMVER_RE.exec(String(v ?? "").trim());
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] ? m[4].split(".") : []];
}

export function compareSemver(a, b) {
  const pa = parseSemver(a);
  const pb = parseSemver(b);
  if (!pa || !pb) return null;
  const core = pa[0] - pb[0] || pa[1] - pb[1] || pa[2] - pb[2];
  if (core !== 0) return core;
  const [preA, preB] = [pa[3], pb[3]];
  if (preA.length === 0 && preB.length === 0) return 0;
  if (preA.length === 0) return 1;
  if (preB.length === 0) return -1;
  const n = Math.min(preA.length, preB.length);
  for (let i = 0; i < n; i++) {
    if (preA[i] === preB[i]) continue;
    const na = /^\d+$/.test(preA[i]);
    const nb = /^\d+$/.test(preB[i]);
    if (na && nb) return preA[i].length - preB[i].length || (preA[i] < preB[i] ? -1 : 1);
    if (na !== nb) return na ? -1 : 1;
    return preA[i] < preB[i] ? -1 : 1;
  }
  return preA.length - preB.length;
}

// Checks whether version satisfies a `>=X.Y.Z` gate.
export function satisfiesGate(version, gate) {
  if (!gate || version == null || version === "") return true;
  const g = String(gate).trim();
  if (!g.startsWith(">=") || /^\s/.test(g.slice(2))) return false;
  const c = compareSemver(version, g.slice(2));
  return c !== null && c >= 0;
}

function assertSchemaVersion(doc, label) {
  if (!isObj(doc)) throw new Error(`${label}: expected an object`);
  const m = typeof doc.schema === "string" ? SCHEMA_RE.exec(doc.schema) : null;
  if (!m) throw new Error(`${label}: invalid schema version ${JSON.stringify(doc.schema)}`);
  if (Number(m[1]) !== SCHEMA_MAJOR || Number(m[2]) > SCHEMA_MINOR) {
    throw new Error(
      `${label}: schema ${doc.schema} requires a newer resolver (supports ${SCHEMA_MAJOR}.${SCHEMA_MINOR}.x)`,
    );
  }
}

// Builds a synthetic machine from backend and memory in GiB.
export function syntheticMachine(spec) {
  if (!isObj(spec) || typeof spec.backend !== "string" || !spec.backend) {
    throw new Error("machine: backend is required");
  }
  const gib = spec.memory_gib;
  if (typeof gib !== "number" || !Number.isFinite(gib) || gib < 0) {
    throw new Error(`machine: invalid memory_gib ${JSON.stringify(gib)}`);
  }
  const hasHost = spec.host_memory_gib !== undefined && spec.host_memory_gib !== null;
  if (hasHost && (typeof spec.host_memory_gib !== "number" || !Number.isFinite(spec.host_memory_gib) || spec.host_memory_gib < 0)) {
    throw new Error(`machine: invalid host_memory_gib ${JSON.stringify(spec.host_memory_gib)}`);
  }
  const backend = spec.backend;
  const shares = typeof spec.shares_host_memory === "boolean"
    ? spec.shares_host_memory
    : backend === "metal" || backend === "host" || UNIFIED_ARCHES.includes(spec.device_arch);
  const hostGib = hasHost ? spec.host_memory_gib : shares ? gib : Math.max(64, gib * 2);
  return {
    backend,
    device_arch: spec.device_arch ?? "",
    device: "",
    nodes: Number.isInteger(spec.nodes) && spec.nodes >= 1 ? spec.nodes : 1,
    fabric: typeof spec.fabric === "string" && spec.fabric ? spec.fabric : null,
    shares_host_memory: shares,
    device_memory_bytes: Math.round(gib * GIB),
    host_memory_bytes: Math.round(hostGib * GIB),
    tesserax: typeof spec.tesserax === "string" && spec.tesserax ? spec.tesserax : null,
  };
}

// Computes nearest ram_step and canonical class for a machine.
export function classifyMachine(machine) {
  if (!isObj(machine) || typeof machine.backend !== "string" || !machine.backend) {
    throw new Error("machine: backend is required");
  }
  const backend = machine.backend;
  const deviceArch = machine.device_arch ?? "";
  const nodes = Number.isInteger(machine.nodes) && machine.nodes >= 1 ? machine.nodes : 1;
  const fabric = typeof machine.fabric === "string" && machine.fabric ? machine.fabric : null;
  const sharesHost = machine.shares_host_memory === true || backend === "host";
  const deviceMem = Number(machine.device_memory_bytes ?? 0);
  const hostMem = Number(machine.host_memory_bytes ?? 0);
  const installed = sharesHost ? hostMem || deviceMem : deviceMem || hostMem;

  let ramStep = RAM_STEPS[0];
  for (const step of RAM_STEPS) {
    if (Math.abs(installed / GIB - step) < Math.abs(installed / GIB - ramStep)) ramStep = step;
  }
  const cls =
    `${backend}.${deviceArch || "unknown"}.${ramStep}g.${nodes}x` +
    (nodes > 1 && fabric ? `.${fabric}` : "");

  return {
    backend,
    device_arch: deviceArch,
    device: machine.device ?? "",
    nodes,
    fabric,
    shares_host_memory: sharesHost,
    device_memory_bytes: deviceMem,
    host_memory_bytes: hostMem,
    installed_bytes: installed,
    tesserax: machine.tesserax ?? null,
    ram_step: ramStep,
    class: cls,
  };
}

function matchesNames(spec, value) {
  if (spec === undefined) return true;
  return Array.isArray(spec) ? spec.includes(value) : spec === value;
}

// A node's scoped entries for `m`, largest memory_gb last.
function machineScoped(node, path, m) {
  if (!Array.isArray(node.scoped)) return [];
  return node.scoped
    .map((patch, i) => ({ patch, path: `${path}/scoped[${i}]` }))
    .filter(({ patch }) => {
      const scope = patch?.for;
      return isObj(scope) && matchesNames(scope.nodes, m.nodes) &&
        matchesNames(scope.fabric, m.fabric) && m.ram_step >= (scope.memory_gb ?? 0);
    })
    .sort((a, b) => (a.patch.for.memory_gb ?? 0) - (b.patch.for.memory_gb ?? 0));
}

function applyRecipePatch(recipe, patch) {
  let changed = false;
  for (const k of PATCH_KEYS) {
    if (!hasOwn(patch, k) || patch[k] === undefined) continue;
    changed = true;
    if (patch[k] === null) { delete recipe[k]; continue; }
    recipe[k] = mergePatch(hasOwn(recipe, k) ? recipe[k] : undefined, patch[k]);
    if (k === "weights") {
      for (const ek of ["extra", "extra_magnets"]) {
        if (hasOwn(recipe.weights, ek) && isObj(recipe.weights[ek]) && Object.keys(recipe.weights[ek]).length === 0) {
          delete recipe.weights[ek];
        }
      }
    }
    if (isObj(recipe[k]) && Object.keys(recipe[k]).length === 0) delete recipe[k];
  }
  return changed;
}

function applySizePatch(size, patch) {
  if (!isObj(patch)) return size;
  const out = { ...size };
  for (const k of SIZE_FIELDS) {
    if (hasOwn(patch, k) && patch[k] !== undefined) out[k] = sizeValue(patch[k], `size.${k}`);
  }
  return out;
}

function applyComponentOverrides(components, compMap, origin, overrideLog) {
  for (const compName of Object.keys(compMap)) {
    safeKey(compName);
    const comp = components.find((c) => c.name === compName);
    const rungMap = compMap[compName];
    if (!comp || !isObj(rungMap)) continue;
    for (const rungName of Object.keys(rungMap)) {
      safeKey(rungName);
      const rung = comp.ladder.find((r) => r.name === rungName);
      const patch = rungMap[rungName];
      if (!rung || !isObj(patch)) continue;
      if (hasOwn(patch, "size") && isObj(patch.size)) rung.size = applySizePatch(rung.size ?? {}, patch.size);
      if (applyRecipePatch(rung, patch) && origin && overrideLog) {
        (overrideLog.get(rung) ?? overrideLog.set(rung, []).get(rung)).push(origin);
      }
    }
  }
}

function globSpecificity(pattern) {
  let literal = 0;
  for (let i = 0; i < pattern.length; i++) {
    if (pattern[i] !== "*") literal++;
  }
  return literal;
}

// Notes names in an overlay entry that the model lacks.
function checkNames(entry, where, modelDoc, notes) {
  if (!isObj(entry)) return;
  const named = [entry.for?.variant ?? [], entry.default_variant ?? []].flat();
  for (const variant of new Set(named)) {
    if (!(modelDoc.variants ?? []).some((v) => v.name === variant)) {
      notes.push({ kind: "unknown_variant_in_overlay", ...where, variant });
    }
  }
  for (const [component, rung] of Object.entries(entry.rungs ?? {})) {
    const comp = (modelDoc.components ?? []).find((c) => c.name === component);
    if (!comp?.ladder?.some((r) => r.name === rung)) {
      notes.push({ kind: "unknown_rung_in_overlay", ...where, component, rung });
    }
  }
}

// Walks each overlay document along the nodes matching `m`.
function collectOverlayPaths(overlayDocs, modelDoc, m, notes) {
  const modelId = modelDoc.model?.id;
  const paths = [];
  for (let i = 0; i < overlayDocs.length; i++) {
    const doc = overlayDocs[i];
    if (!doc) continue;
    const docLabel = doc._label ?? doc.source ?? (i === 0 ? "overlays" : `overlays[${i}]`);
    assertSchemaVersion(doc, docLabel);
    if (doc.kind !== "overlays") {
      throw new Error(`${docLabel}: expected kind "overlays", got ${JSON.stringify(doc.kind)}`);
    }
    if (doc.model_id && modelId && doc.model_id !== modelId) {
      notes.push({ kind: "overlay_model_mismatch", doc: docLabel, expected: modelId, got: doc.model_id });
      continue;
    }
    let current = isObj(doc.overlays) && hasOwn(doc.overlays, m.backend) ? doc.overlays[m.backend] : null;
    let currentPath = m.backend;
    const nodes = [];
    while (isObj(current)) {
      const where = { doc: docLabel, path: currentPath };
      if (current.status === "retired") {
        notes.push({ kind: "overlay_skipped_retired", ...where });
        break;
      }
      if (!satisfiesGate(m.tesserax, current.min_tesserax)) {
        notes.push({ kind: "overlay_skipped_tesserax", ...where, min_tesserax: current.min_tesserax });
        break;
      }
      checkNames(current, where, modelDoc, notes);
      if (Array.isArray(current.scoped)) {
        current.scoped.forEach((entry, si) =>
          checkNames(entry, { doc: docLabel, path: `${currentPath}/scoped[${si}]` }, modelDoc, notes));
      }
      nodes.push({
        source: current.source ?? doc.source ?? "hand",
        entries: [{ patch: current, path: currentPath }, ...machineScoped(current, currentPath, m)],
      });

      const children = current.overlays;
      if (!isObj(children) || !m.device_arch) break;
      const matched = Object.keys(children).filter((k) => globMatch(k, m.device_arch));
      if (matched.length === 0) break;
      if (matched.length > 1) {
        notes.push({ kind: "overlapping_overlays", ...where, keys: matched });
        matched.sort((a, b) => globSpecificity(b) - globSpecificity(a) || a.localeCompare(b));
      }
      currentPath = `${currentPath}/${matched[0]}`;
      current = children[matched[0]];
    }
    for (const node of nodes) paths.push({ doc: docLabel, ...node });
  }
  return paths;
}

// Reserve bytes kept spare under Memory::Device (matches engine/plan/run/src/run/budget.rs).
function deviceReserve(installedBytes, sharesHost) {
  if (!(installedBytes > 0) || !Number.isFinite(installedBytes)) return 0;
  const fivePct = Math.floor(installedBytes / 20);
  if (sharesHost) {
    const threePct = Math.floor((installedBytes * 3) / 100);
    return Math.min(2 * GIB, Math.max(Math.min(512 * MIB, fivePct), threePct));
  }
  return Math.min(2560 * MIB, fivePct);
}

// Rounds tokens down to a 32K pool step, or the maximum.
function stepDown(tokens, max) {
  if (tokens >= max) return max;
  return Math.floor(tokens / KV_POOL_STEP) * KV_POOL_STEP;
}

// Powers of two up to `limit`, the published count, and `limit`.
function sliderSlots(published, limit) {
  const out = new Set([published, limit]);
  for (let slots = 1; slots <= limit; slots *= 2) out.add(slots);
  return [...out].sort((a, b) => a - b);
}

// KV dtypes to try in order, or null for a bad ask.
function kvDtypes(variant, serve, kv, asked, notes) {
  if (asked === null && serve.kv_dtype !== undefined) return [serve.kv_dtype];
  let ladder = kv.ladder;
  if (variant.min_kv) {
    const last = ladder.indexOf(variant.min_kv);
    if (last < 0) {
      notes.push({ kind: "min_kv_not_in_ladder", variant: variant.name, min_kv: variant.min_kv });
      return null;
    }
    ladder = ladder.slice(0, last + 1);
  }
  if (asked === null) return ladder.length > 0 ? ladder : [null];
  if (kv.ladder.length === 0 || [...ladder, ...kv.opt_in, serve.kv_dtype].includes(asked)) return [asked];
  notes.push(
    kv.ladder.includes(asked)
      ? { kind: "asked_kv_below_min_kv", variant: variant.name, kv_dtype: asked, min_kv: variant.min_kv }
      : { kind: "unknown_kv_dtype_in_ask", variant: variant.name, kv_dtype: asked },
  );
  return null;
}

// A stated pool split over `slots`, never above that pool.
function tunedStop(slots, serve, longest, kvDtype) {
  const pool = serve.kv_cache_tokens;
  const share = Math.min(Math.floor(pool / slots), longest);
  const context = stepDown(share, longest) || share;
  if (slots === serve.slots) {
    return { slots, context, kv_dtype: kvDtype, kv_cache_tokens: pool, max_model_len: serve.max_model_len };
  }
  const tokens = Math.min(pool, slots * longest);
  return { slots, context, kv_dtype: kvDtype, kv_cache_tokens: tokens, max_model_len: Math.min(longest, tokens) };
}

// Sizes an untuned stop from installed memory minus reserve, or falls back to 128K when unsized.
function untunedStop(slots, longest, target, floor, dtypes, memory) {
  const knownDtypes = dtypes.filter((d) => memory.poolFor(d) !== null);
  if (knownDtypes.length === 0) {
    const context = Math.min(KV_STEP, longest);
    const tokens = slots * context;
    return { slots, context, kv_dtype: dtypes[0], kv_cache_tokens: tokens, max_model_len: Math.min(longest, tokens) };
  }

  const poolAt = (d) => {
    const raw = memory.poolFor(d);
    if (raw === null || raw <= 0) return 0;
    const cap = slots * longest;
    let pool = raw >= cap ? cap : Math.floor(raw / KV_POOL_STEP) * KV_POOL_STEP;
    while (pool > 0 && memory.need(pool, d) > memory.budget) {
      pool = pool > KV_POOL_STEP ? Math.floor((pool - 1) / KV_POOL_STEP) * KV_POOL_STEP : 0;
    }
    return pool;
  };

  const lowest = knownDtypes.at(-1);
  const bestPool = poolAt(lowest);
  if (bestPool <= 0) return null;

  const bestShare = Math.min(Math.floor(bestPool / slots), longest);
  const bar = bestShare >= target ? target : bestShare >= floor ? floor : 0;

  let kvDtype;
  let tokens;
  if (bar > 0) {
    kvDtype = knownDtypes.find((d) => poolAt(d) >= slots * bar);
    tokens = kvDtype !== undefined ? poolAt(kvDtype) : 0;
  } else if (slots === 1) {
    for (const step of SMALL_KV_STEPS.filter((c) => c < floor)) {
      const hit = knownDtypes.find((d) => poolAt(d) >= step);
      if (hit !== undefined) {
        kvDtype = hit;
        tokens = poolAt(hit);
        break;
      }
    }
  } else {
    // Shared paged pool: one session still reaches `floor`, with at least one 32K step per slot.
    const minPool = Math.max(floor, slots * KV_POOL_STEP);
    if (bestPool < minPool) return null;
    kvDtype = knownDtypes.find((d) => poolAt(d) >= bestPool);
    tokens = kvDtype !== undefined ? poolAt(kvDtype) : 0;
  }

  if (kvDtype === undefined || !(tokens > 0)) return null;
  const share = Math.min(Math.floor(tokens / slots), longest);
  const context = stepDown(share, longest) || share;
  return { slots, context, kv_dtype: kvDtype, kv_cache_tokens: tokens, max_model_len: Math.min(longest, tokens) };
}

// Lists the session stops and picks the one to serve.
function planKv(variant, serve, kv, model, ask, memory, notes) {
  const tuned = serve.kv_cache_tokens !== undefined;
  if (tuned) {
    const bad = ["slots", "kv_cache_tokens", "max_model_len"].filter((k) => !(Number.isInteger(serve[k]) && serve[k] > 0));
    if (typeof serve.kv_dtype !== "string") bad.push("kv_dtype");
    if (bad.length > 0) {
      throw new Error(`variant ${variant.name}: serve states kv_cache_tokens without a valid ${bad.join(", ")}`);
    }
  }
  const dtypes = kvDtypes(variant, serve, kv, ask.kv_dtype ?? null, notes);
  if (!dtypes) return null;

  const longest = Math.min(model.native_max_model_len ?? Infinity, serve.max_model_len ?? Infinity);
  const floor = Math.min(model.min_context ?? KV_STEP, longest);
  const target = Math.max(floor, Math.min(model.target_context ?? 2 * KV_STEP, longest));
  const published = tuned ? serve.slots : 1;
  // Each spoken reply holds a speech slot. Without a free one, the reply fails.
  const untunedLimit = Math.min(model.max_slots ?? DEFAULT_MAX_SLOTS, serve.tts_slots ?? Infinity);
  const limit = tuned ? Math.max(published, kv.max_slots ?? 0) : untunedLimit;
  const stopAt = (slots) => tuned
    ? tunedStop(slots, serve, longest, dtypes[0])
    : untunedStop(slots, longest, target, floor, dtypes, memory);
  const stops = sliderSlots(published, limit).map(stopAt).filter((s) => s !== null);
  if (stops.length === 0) {
    const least = Math.min(SMALL_KV_STEPS.at(-1), longest);
    notes.push({ kind: "does_not_fit", variant: variant.name, need_bytes: memory.need(least, dtypes.at(-1)), installed_bytes: memory.installed });
    return null;
  }

  const asked = ask.slots ?? null;
  if (asked === null) {
    if (tuned || !memory.sized || dtypes.every((d) => memory.poolFor(d) === null)) {
      return { tuned, stops, stop: stops.find((s) => s.slots === published) ?? stops[0] };
    }
    const atTarget = stops.filter((s) => s.context >= target);
    const atFloor = stops.filter((s) => s.context >= floor);
    const stop = atTarget.at(-1) ?? atFloor.at(-1) ?? stops[0];
    return { tuned, stops, stop };
  }
  const stop = Number.isInteger(asked) && asked >= 1 && asked <= limit ? stopAt(asked) : null;
  if (stop) return { tuned, stops, stop };
  notes.push({ kind: "asked_slots_unavailable", variant: variant.name, slots: asked, offered: stops.map((s) => s.slots) });
  return null;
}

// Picks each component's rung: the ask, the overlay, the first.
function selectRungs(components, rungs, askInput, vName, notes) {
  const ask = isObj(askInput) ? askInput : {};
  for (const name of Object.keys(ask)) {
    if (!components.some((c) => c.name === name)) {
      notes.push({ kind: "unknown_component_in_ask", variant: vName, component: name });
    }
  }
  const selection = new Map();
  for (const comp of components) {
    const find = (name) => comp.ladder.find((r) => r.name === name);
    let rung = find(rungs[comp.name]) ?? comp.ladder[0];
    const asked = hasOwn(ask, comp.name) ? ask[comp.name] : undefined;
    if (asked === "none" || asked === null) {
      if (comp.required) notes.push({ kind: "required_component_cannot_be_none", variant: vName, component: comp.name });
      else rung = null;
    } else if (asked !== undefined) {
      if (find(asked)) rung = find(asked);
      else notes.push({ kind: "unknown_component_rung_in_ask", variant: vName, component: comp.name, rung: asked });
    }
    selection.set(comp.name, rung);
  }
  return selection;
}

function resolveVariant(modelDoc, variant, overlayPaths, m, ask, notes, tierTuned) {
  const vName = variant.name;
  if (variant.status === "retired") return null;

  if (isObj(variant.requires)) {
    if (variant.requires.backend && variant.requires.backend !== m.backend) return null;
    if (variant.requires.arch && !globMatch(variant.requires.arch, m.device_arch)) return null;
  }

  for (const gate of [modelDoc.base?.min_tesserax, variant.min_tesserax]) {
    if (gate && !satisfiesGate(m.tesserax, gate)) {
      notes.push({ kind: "upgrade_tesserax", variant: vName, min_tesserax: gate, have: m.tesserax });
      return null;
    }
  }

  let size = applySizePatch({ device_bytes: 0, host_bytes: 0, disk_bytes: 0 }, variant.size);
  let kv = mergePatch({}, modelDoc.kv ?? {});
  const components = (modelDoc.components ?? [])
    .filter((c) => !c.for || matchesNames(c.for.variant, vName))
    .map((c) => ({ ...c, ladder: (c.ladder ?? []).map((r) => deepClone(r)) }));
  const rungs = {};
  const patches = [];
  const smallerMemEntries = [];
  const rungLayers = new Map();
  // Without per-rank numbers, the ranks share the whole.
  let [sizeRanks, kvRanks] = [m.nodes, m.nodes];
  for (const { doc, source, entries } of overlayPaths) {
    for (const { patch, path } of entries) {
      if (!matchesNames(patch.for?.variant, vName)) continue;
      const origin = { doc, path, source };
      for (const [name, rung] of Object.entries(patch.rungs ?? {})) {
        const known = components.find((c) => c.name === name)?.ladder.some((r) => r.name === rung);
        if (known) rungs[name] = rung;
      }
      const smallerMem = patch.for?.memory_gb !== undefined && patch.for.memory_gb < m.ram_step;
      if (smallerMem) {
        if (hasOwn(patch, "kv") || PATCH_KEYS.some((k) => hasOwn(patch, k) && patch[k] !== undefined)) {
          smallerMemEntries.push({ ...origin, patch });
        }
        continue;
      }
      kv = mergePatch(kv, patch.kv ?? {});
      if (isObj(patch.components)) applyComponentOverrides(components, patch.components, origin, rungLayers);
      size = applySizePatch(size, patch.size);
      if (patch.for?.nodes !== undefined) {
        if (patch.size?.device_bytes > 0) sizeRanks = kvRanks = 1;
        if (isObj(patch.kv?.bytes_per_token)) kvRanks = 1;
      }
      if (PATCH_KEYS.some((k) => hasOwn(patch, k) && patch[k] !== undefined)) patches.push({ ...origin, patch });
    }
  }
  kv = { ladder: [], opt_in: [], bytes_per_token: {}, ...kv };
  const selection = selectRungs(components, rungs, ask.components, vName, notes);
  const total = { ...size };
  for (const rung of selection.values()) {
    for (const k of SIZE_FIELDS) total[k] += sizeValue(rung?.size?.[k], `size.${k}`);
  }
  const weights = total.device_bytes + (m.shares_host_memory ? total.host_bytes : 0);
  const sized = weights > 0 && m.installed_bytes > 0;
  const hasKnownBpt = Object.values(kv.bytes_per_token).some((v) => typeof v === "number" && v > 0);
  let { recipe, layers } = buildFlatRecipe(modelDoc, variant, components, selection, patches, rungLayers);
  if (smallerMemEntries.some((e) => e.patch.serve?.kv_cache_tokens !== undefined)) {
    tierTuned?.add(vName);
  }
  if (recipe.serve?.kv_cache_tokens === undefined && !(sized && hasKnownBpt) && smallerMemEntries.length > 0) {
    // Without measured sizes to auto-size from, inherit the largest smaller memory_gb tier as a safe floor.
    const bestMem = Math.max(...smallerMemEntries.map((e) => e.patch.for.memory_gb));
    for (const entry of smallerMemEntries) {
      if (entry.patch.for.memory_gb !== bestMem) continue;
      kv = mergePatch(kv, entry.patch.kv ?? {});
      if (PATCH_KEYS.some((k) => hasOwn(entry.patch, k) && entry.patch[k] !== undefined)) patches.push(entry);
    }
    ({ recipe, layers } = buildFlatRecipe(modelDoc, variant, components, selection, patches, rungLayers));
  }

  // The engine budgets device memory, the working set on Metal.
  const base = Math.min(m.installed_bytes, m.device_memory_bytes || Infinity);
  const reserve = sized ? deviceReserve(base, m.shares_host_memory) : 0;
  const budget = sized ? Math.max(0, base - reserve) : Infinity;
  const memory = {
    installed: sized ? base : Infinity,
    budget,
    sized,
    need: (tokens, dtype) => Math.ceil(weights / sizeRanks + (tokens * (kv.bytes_per_token[dtype] ?? 0)) / kvRanks),
    poolFor: (dtype) => {
      if (!sized) return null;
      const bpt = (kv.bytes_per_token[dtype] ?? 0) / kvRanks;
      if (!(bpt > 0)) return null;
      const room = budget - weights / sizeRanks;
      return room > 0 ? Math.floor(room / bpt) : 0;
    },
  };
  const hostNeed = m.shares_host_memory ? 0 : Math.ceil(total.host_bytes / sizeRanks);
  const hostShort = m.host_memory_bytes > 0 && hostNeed > m.host_memory_bytes;
  if (hostShort || memory.need(0) > memory.installed) {
    const [need_bytes, installed_bytes] = hostShort
      ? [hostNeed, m.host_memory_bytes]
      : [memory.need(0), memory.installed];
    notes.push({ kind: "does_not_fit", variant: vName, need_bytes, installed_bytes });
    return null;
  }

  const serve = recipe.serve ?? {};
  const modelMeta = modelDoc.model ?? {};
  let plan = { tuned: null, stops: [], stop: null };
  if (serve.kv_cache_tokens !== undefined || modelMeta.native_max_model_len > 0) {
    plan = planKv(variant, serve, kv, modelMeta, ask, memory, notes);
    if (!plan) return null;
    const { context: _, kv_dtype, ...settings } = plan.stop;
    recipe.serve = { ...serve, ...settings, ...(kv_dtype === null ? {} : { kv_dtype }) };
  } else {
    // Without a context length, the engine's KV defaults apply.
    const { slots = null, kv_dtype = null } = ask;
    if (slots !== null && (!Number.isInteger(slots) || slots < 1 || slots > (modelMeta.max_slots ?? Infinity))) {
      notes.push({ kind: "asked_slots_unavailable", variant: vName, slots, offered: sliderSlots(1, modelMeta.max_slots ?? 1) });
      return null;
    }
    if (slots !== null) recipe.serve = { ...recipe.serve, slots };
    if (kv_dtype !== null) recipe.serve = { ...recipe.serve, kv_dtype };
  }

  const { stop } = plan;
  const measured = size.device_bytes > 0 && sizeRanks === 1;
  const known = measured && (stop === null || hasOwn(kv.bytes_per_token, stop.kv_dtype));
  return {
    variant: vName,
    label: variant.label ?? vName,
    default: variant.default === true,
    role: null,
    tuned: plan.tuned,
    components: summarizeComponents(components, selection),
    stops: plan.stops,
    kv_dtype: stop?.kv_dtype ?? null,
    slots: recipe.serve?.slots ?? null,
    kv_cache_tokens: stop?.kv_cache_tokens ?? null,
    max_model_len: stop?.max_model_len ?? null,
    need_bytes: known ? memory.need(stop?.kv_cache_tokens ?? 0, stop?.kv_dtype) : null,
    host_bytes: measured ? total.host_bytes : null,
    disk_bytes: size.device_bytes > 0 ? total.disk_bytes : null,
    recipe,
    layers,
  };
}

function buildFlatRecipe(modelDoc, variant, applicableComponents, selection, matchedOverlayEntries, compOverrideLog) {
  const recipe = { name: modelDoc.model.id };
  const layers = [];
  const seen = new Set();
  const push = (e) => { const k = `${e.doc}\0${e.path}`; if (!seen.has(k)) { seen.add(k); layers.push(e); } };
  if (isObj(modelDoc.base) && applyRecipePatch(recipe, modelDoc.base)) push({ doc: "model", path: "base", source: "model" });
  if (applyRecipePatch(recipe, variant)) push({ doc: "model", path: `variants/${variant.name}`, source: "model" });
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    if (rung && applyRecipePatch(recipe, rung)) {
      push({ doc: "model", path: `components/${comp.name}/${rung.name}`, source: "model" });
      for (const ov of compOverrideLog?.get(rung) ?? []) push(ov);
    }
  }
  for (const entry of matchedOverlayEntries) {
    if (applyRecipePatch(recipe, entry.patch)) push({ doc: entry.doc, path: entry.path, source: entry.source });
  }
  return { recipe, layers };
}

function summarizeComponents(applicableComponents, selection) {
  const out = {};
  for (const comp of applicableComponents) {
    const rung = selection.get(comp.name);
    const value = rung ? { rung: rung.name, ...(rung.note ? { note: rung.note } : {}) } : { rung: null };
    setOwn(out, comp.name, value);
  }
  return out;
}

function resolveImpl(modelDoc, overlaysInput, machine, askInput) {
  assertSafeKeys(modelDoc);
  assertSchemaVersion(modelDoc, "model");
  if (modelDoc.kind !== "model") {
    throw new Error(`model: expected kind "model", got ${JSON.stringify(modelDoc.kind)}`);
  }
  const m = classifyMachine(machine);
  const ask = isObj(askInput) ? askInput : {};
  const overlayDocs = Array.isArray(overlaysInput) ? overlaysInput : overlaysInput ? [overlaysInput] : [];
  assertSafeKeys(overlayDocs);
  assertSafeKeys(ask);
  const notes = [];
  const variants = modelDoc.variants ?? [];
  const overlayPaths = collectOverlayPaths(overlayDocs, modelDoc, m, notes);

  const offered = [];
  const tierTuned = new Set();
  for (const variant of variants) {
    const res = resolveVariant(modelDoc, variant, overlayPaths, m, ask, notes, tierTuned);
    if (res) offered.push(res);
  }
  if (offered.length === 0) {
    return { machine: m, options: [], all_options: [], chosen: null, notes };
  }

  // The last overlay entry naming an offered variant wins.
  let picked = null;
  for (const { entries } of overlayPaths) {
    for (const { patch } of entries) {
      if (patch.for?.variant !== undefined) continue;
      picked = offered.find((v) => v.variant === patch.default_variant) ?? picked;
    }
  }
  picked ??= offered.find((v) => v.tuned) ?? offered.find((v) => tierTuned.has(v.variant)) ?? offered.find((v) => v.default) ?? offered[0];
  for (const v of offered) v.default = v === picked;

  const at = offered.indexOf(picked);
  if (at > 0) {
    offered[0].role = "quality";
    picked.role = "fast";
  } else if (offered.length > 1) {
    picked.role = "quality";
    offered[1].role = "fast";
  }
  const options = offered.length > 1 ? [offered[0], at > 0 ? picked : offered[1]] : [picked];

  let chosen = picked;
  if (ask.variant !== undefined && ask.variant !== null) {
    chosen = offered.find((v) => v.variant === ask.variant) ?? null;
    if (!chosen) notes.push({ kind: "asked_variant_unavailable", variant: ask.variant });
  }
  return { machine: m, options, all_options: offered, chosen, notes };
}

// Resolves a model and overlays for a machine and ask.
export function resolve(modelOrInput, overlays, machine, ask) {
  if (
    arguments.length === 1 &&
    isObj(modelOrInput) &&
    modelOrInput.kind !== "model" &&
    hasOwn(modelOrInput, "model") &&
    hasOwn(modelOrInput, "machine")
  ) {
    return resolveImpl(
      modelOrInput.model,
      modelOrInput.overlays ?? [],
      modelOrInput.machine,
      modelOrInput.ask ?? {},
    );
  }
  return resolveImpl(modelOrInput, overlays ?? [], machine, ask ?? {});
}
