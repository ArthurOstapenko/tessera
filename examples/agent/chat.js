// A chat loop for `tesserax task chat --script`.
// Each turn may run up to three tasks before the answer.

const history = [];
const MAX_TASKS = 3;
const RESULT = 2000;

function routing(catalog, request, done) {
  let p = "Turn the request into one tesserax command, as JSON.\nTools:\n";
  p += "- reply: answer in text. Use it for questions and chat, and when the tasks done answer the request.\n";
  for (const t of catalog.tools) {
    const args = ["model or hub", ...Object.keys(t.args.properties || {})];
    p += `- ${t.name} (${args.join(", ")}): ${t.about}\n`;
  }
  p += "Models:\n";
  for (const m of catalog.models) p += `- ${m.name} (${m.kind}): ${m.about || ""}\n`;
  p += 'Request: what is the capital of France?\n{"tool":"reply"}\n';
  for (const t of catalog.tools) {
    p += `Request: ${t.example.request}\n${JSON.stringify(t.example.pick)}\n`;
  }
  p += `Request: ${request}\n`;
  if (done.length === 0) return p;
  p += "Commands done so far for this request:\n";
  for (const d of done) p += `- ${JSON.stringify(d.pick)}\n`;
  return p + "Give the next command the request still needs, or reply when all are done.\n";
}

function pick(catalog, request, done) {
  const prompt = routing(catalog, request, done);
  const messages = [{ role: "user", content: prompt }];
  const text = host("generate", { messages, format: catalog.pick });
  try {
    return JSON.parse(text);
  } catch {
    return { tool: "reply" };
  }
}

export function turn({ request }) {
  const catalog = host("tasks", null);
  history.push({ role: "user", content: request });
  const done = [];
  while (done.length < MAX_TASKS) {
    const chosen = pick(catalog, request, done);
    const seen = done.some((d) => JSON.stringify(d.pick) === JSON.stringify(chosen));
    if (chosen.tool === "reply" || seen) break;
    let result;
    try {
      result = host("run", chosen);
    } catch (e) {
      result = { error: e.message };
    }
    if (result === null) {
      host("say", { text: "(declined)" });
      break;
    }
    const text = JSON.stringify(result).slice(0, RESULT);
    done.push({ pick: chosen, result: text });
    const id = `call_${history.length}`;
    const { tool, ...args } = chosen;
    const call = { id, type: "function", function: { name: tool, arguments: args } };
    history.push({ role: "assistant", content: null, tool_calls: [call] });
    history.push({ role: "tool", content: text, tool_call_id: id, name: tool });
  }
  if (done.length > 0) {
    history.push({ role: "user", content: "Tell me the result of those tasks in a sentence or two." });
  }
  const answer = host("generate", { messages: history, show: true });
  history.push({ role: "assistant", content: answer.trim() });
}
