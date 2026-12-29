//! Chat completions request handler for AX8860P HTTP server.

use super::engine::{Engine, MASK_TOKEN_ID};
use super::gguf::{BOS_TOKEN_ID, EOS_TOKEN_ID, IM_END_ID, Vocab, encode_chat_prompt};
use super::http::write_http;
use crate::bpe::drain_utf8;
use crate::stage::finish_reason;
use std::io::Write;
use std::net::TcpStream;
use std::time::Instant;

pub(super) struct ChatStats {
    pub(super) n_gen: usize,
    pub(super) round_ms: f64,
    pub(super) tps: f64,
}

#[derive(Default)]
struct RoundProfile {
    rounds: usize,
    ver_wait_ms: f64,
    kv_ovl_ms: f64,
    dfl_prep_ms: f64,
    commit_ovl_ms: f64,
    dfl_wait_ms: f64,
    sel_ms: f64,
    tail_prep_ms: f64,
}

pub(super) fn send_error_json(stream: &mut TcpStream, headers_sent: bool, message: &str) {
    let payload = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error"
        }
    })
    .to_string();
    if headers_sent {
        let _ = stream.write_all(format!("data: {payload}\n\ndata: [DONE]\n\n").as_bytes());
        let _ = stream.flush();
    } else {
        let _ = write_http(
            stream,
            "500 Internal Server Error",
            "application/json",
            &payload,
        );
    }
}

fn emit_sse_tokens(
    stream: &mut TcpStream,
    vocab: &Vocab,
    stream_buf: &mut Vec<u8>,
    toks: &[u32],
) -> bool {
    let vocab_size = vocab.len();
    let mut combined = String::new();
    for &tok in toks {
        if vocab_size > 0 {
            vocab.decode_bytes(tok, stream_buf);
            let piece = drain_utf8(stream_buf);
            if !piece.is_empty() {
                combined.push_str(&piece);
            }
        } else {
            combined.push_str(&format!(" {tok}"));
        }
    }
    if combined.is_empty() {
        return true;
    }
    let chunk = serde_json::json!({
        "id": "chatcmpl-ax8860",
        "object": "chat.completion.chunk",
        "model": "qwen4-35b-a3b-nvfp4",
        "choices": [{"index": 0, "delta": {"content": combined}, "finish_reason": null}]
    })
    .to_string();
    if stream
        .write_all(format!("data: {chunk}\n\n").as_bytes())
        .is_err()
    {
        return false;
    }
    let _ = stream.flush();
    true
}

pub(super) fn handle_chat(
    engine: &mut Engine,
    vocab: &Vocab,
    stream: &mut TcpStream,
    body: &[u8],
    prefill_chunk: usize,
    headers_sent: &mut bool,
) -> Result<ChatStats, Box<dyn std::error::Error>> {
    let req: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .max(1) as usize;
    let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let prompt_ids = encode_chat_prompt(&req, vocab);
    let vocab_size = vocab.len();
    let dflash = engine.dflash;
    let async_pipe = dflash && engine.is_async();
    let mode = if dflash { "dflash" } else { "decode" };

    let t_reset = Instant::now();
    engine.reset_state()?;
    let reset_ms = t_reset.elapsed().as_secs_f64() * 1e3;

    let mut pos = 0i32;
    let mut cur_tok = BOS_TOKEN_ID;
    let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens + 16);
    let mut prev_accepted = 0usize;
    let mut next_draft = [MASK_TOKEN_ID; 7];
    let mut pending_kv: Option<(i32, usize)> = None;

    let t_prefill = Instant::now();
    if prompt_ids.len() > 1 {
        let pre = &prompt_ids[..prompt_ids.len() - 1];
        cur_tok = *prompt_ids.last().unwrap_or(&BOS_TOKEN_ID);
        if async_pipe {
            let chunks: Vec<&[u32]> = pre.chunks(prefill_chunk).collect();
            let n_chunks = chunks.len();
            if n_chunks > 0 {
                let use_inject = engine.has_dfl_inject() && n_chunks > 1;
                let mut inj_base_pos = 0i32;
                let mut inj_rows = 0usize;
                history.extend_from_slice(chunks[0]);
                engine.write_step_state(0, 1, chunks[0], &history, 0)?;
                for ci in 0..n_chunks {
                    let chunk = chunks[ci];
                    let q = chunk.len();
                    let is_last = ci + 1 == n_chunks;
                    engine.launch_loop_async()?;
                    if let Some((kv_pos, kv_len)) = pending_kv.take() {
                        engine.copy_dfl_kv(kv_pos, kv_len)?;
                    }
                    engine.wait_verify_async()?;
                    let next_pos = pos + q as i32;
                    if use_inject && !is_last {
                        if inj_rows + q > 256 {
                            engine.run_dfl_inject(inj_base_pos, inj_rows)?;
                            inj_base_pos = pos;
                            inj_rows = 0;
                        }
                        if inj_rows == 0 {
                            inj_base_pos = pos;
                        }
                        engine.stage_dfl_inject(inj_rows, q)?;
                        inj_rows += q;
                        engine.commit_verify_state(pos, q)?;
                        let next_chunk = chunks[ci + 1];
                        history.extend_from_slice(next_chunk);
                        engine.write_step_state(next_pos, next_pos + 1, next_chunk, &history, q)?;
                    } else {
                        if use_inject && inj_rows > 0 {
                            engine.run_dfl_inject(inj_base_pos, inj_rows)?;
                            inj_rows = 0;
                        }
                        let anchor = if is_last { cur_tok } else { chunks[ci + 1][0] };
                        engine.prepare_dfl_inputs(pos, q, anchor, false)?;
                        engine.launch_dfl_async()?;
                        engine.commit_verify_state(pos, q)?;
                        if !is_last {
                            let next_chunk = chunks[ci + 1];
                            history.extend_from_slice(next_chunk);
                            engine.write_step_state(
                                next_pos,
                                next_pos + 1,
                                next_chunk,
                                &history,
                                q,
                            )?;
                        } else {
                            // Pre-write Round 0 row 0 during final prefill dfl.
                            history.push(cur_tok);
                            engine.write_token_embds_range(0, &[cur_tok], 0)?;
                            engine.write_ple_embds_range(&history, 1, 0, 1, 0)?;
                            engine.write_step_scalars(next_pos, next_pos + 1, 8, q)?;
                            history.pop();
                        }
                        engine.wait_dfl_async()?;
                        pending_kv = Some((pos, q));
                        if is_last {
                            next_draft = engine.read_draft_tokens(cur_tok, MASK_TOKEN_ID);
                        }
                    }
                    pos = next_pos;
                    prev_accepted = q;
                }
            }
        } else if dflash {
            let n_chunks = pre.len().div_ceil(prefill_chunk);
            for (ci, chunk) in pre.chunks(prefill_chunk).enumerate() {
                let is_last = ci + 1 == n_chunks;
                history.extend_from_slice(chunk);
                let q = chunk.len();
                engine.prefill_batch(pos, pos + 1, chunk, &history, prev_accepted)?;
                engine.commit_verify_state(pos, q)?;
                let anchor = if is_last {
                    cur_tok
                } else {
                    pre[(ci + 1) * prefill_chunk]
                };
                let draft = engine.run_dflash_draft(pos, q, anchor, MASK_TOKEN_ID)?;
                if is_last {
                    next_draft = draft;
                }
                pos += q as i32;
                prev_accepted = q;
            }
        } else {
            for &pt in pre {
                history.push(pt);
                engine.prefill_batch(pos, pos + 1, &[pt], &history, prev_accepted)?;
                pos += 1;
                prev_accepted = 1;
            }
        }
    } else if let Some(&first) = prompt_ids.first() {
        cur_tok = first;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    if stream_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.flush();
        *headers_sent = true;
    }

    let t_decode_wall = Instant::now();
    let mut total_ms = 0.0f64;
    let mut ids = Vec::with_capacity(max_tokens);
    let mut stream_buf = Vec::new();
    let mut pending_sse: Vec<u32> = Vec::with_capacity(8);
    let mut hit_eos = false;
    let mut client_closed = false;
    let mut prof = RoundProfile::default();

    if async_pipe {
        // Complete Round 0 verify8 input preparation.
        let mut draft = [MASK_TOKEN_ID; 8];
        draft[0] = cur_tok;
        draft[1..8].copy_from_slice(&next_draft);
        let base_hist_len = history.len();
        if prompt_ids.len() > 1 {
            // Write rows 1..8 after prefill overlap.
            history.extend_from_slice(&draft);
            engine.write_token_embds_range(1, &draft[1..8], 0)?;
            engine.write_ple_embds_range(&history, 8, 1, 8, 0)?;
            history.truncate(base_hist_len);
        } else {
            history.extend_from_slice(&draft);
            engine.write_step_state(pos, pos + 1, &draft, &history, prev_accepted)?;
            history.truncate(base_hist_len);
        }

        while ids.len() < max_tokens && !hit_eos && !client_closed {
            let t_round = Instant::now();
            // 1. Submit verify8 + ver_head_2stage chained back-to-back on NpuStream.
            engine.launch_verify_chain_async()?;

            // Overlap previous DFlash KV copy behind verify8.
            if let Some((kv_pos, kv_len)) = pending_kv.take() {
                let t_kv = Instant::now();
                engine.copy_dfl_kv(kv_pos, kv_len)?;
                prof.kv_ovl_ms += t_kv.elapsed().as_secs_f64() * 1e3;
            }
            if stream_mode && !pending_sse.is_empty() {
                if !emit_sse_tokens(stream, vocab, &mut stream_buf, &pending_sse) {
                    client_closed = true;
                }
                pending_sse.clear();
            }

            // Pre-transpose features behind ver_head_2stage when enabled.
            let t_vw = Instant::now();
            let feats_pretransposed = if engine.wait_loop_async()? {
                engine.pretranspose_feat_all8(pos)?;
                true
            } else {
                false
            };
            engine.wait_verify_async()?;
            let verify_ids = engine.decode_head_output()?;
            prof.ver_wait_ms += t_vw.elapsed().as_secs_f64() * 1e3;

            let mut accepted = Vec::with_capacity(8);
            let first = verify_ids[0].max(0) as u32;
            accepted.push(first);
            for k in 1..verify_ids.len().min(8) {
                if draft[k] == verify_ids[k - 1].max(0) as u32 {
                    accepted.push(verify_ids[k].max(0) as u32);
                } else {
                    break;
                }
            }
            let n_acc = accepted.len();
            let new_anchor = accepted[n_acc - 1];

            // Record emitted tokens & advance history.
            for (idx, &next_u) in accepted.iter().enumerate() {
                if ids.len() >= max_tokens {
                    break;
                }
                if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                    hit_eos = true;
                    break;
                }
                if idx == 0 {
                    history.push(cur_tok);
                }
                if idx + 1 < n_acc {
                    history.push(next_u);
                }
                ids.push(next_u);
                if stream_mode {
                    pending_sse.push(next_u);
                }
            }

            let done_now = ids.len() >= max_tokens || hit_eos || client_closed;
            let next_pos = pos + n_acc as i32;
            prev_accepted = n_acc;

            if !done_now {
                // 4. Prepare and launch dfl_step_fused_2stage async on NpuStream!
                let t_dp = Instant::now();
                engine.prepare_dfl_inputs(pos, n_acc, new_anchor, feats_pretransposed)?;
                engine.launch_dfl_async()?;
                prof.dfl_prep_ms += t_dp.elapsed().as_secs_f64() * 1e3;

                // 5. Overlap commit_verify_state + next round's row 0 & scalars behind dfl_step!
                let t_co = Instant::now();
                engine.commit_verify_state(pos, n_acc)?;
                history.push(new_anchor);
                engine.write_token_embds_range(0, &[new_anchor], 0)?;
                engine.write_ple_embds_range(&history, 1, 0, 1, 0)?;
                engine.write_step_scalars(next_pos, next_pos + 1, 8, prev_accepted)?;
                history.pop();
                prof.commit_ovl_ms += t_co.elapsed().as_secs_f64() * 1e3;

                // 6. Wait for dfl_step_fused_2stage, run bilinear selector, write rows 1..8!
                let t_dw = Instant::now();
                engine.wait_dfl_async()?;
                prof.dfl_wait_ms += t_dw.elapsed().as_secs_f64() * 1e3;
                pending_kv = Some((pos, n_acc));

                let t_sel = Instant::now();
                next_draft = engine.read_draft_tokens(new_anchor, MASK_TOKEN_ID);
                prof.sel_ms += t_sel.elapsed().as_secs_f64() * 1e3;

                let t_tp = Instant::now();
                draft[0] = new_anchor;
                draft[1..8].copy_from_slice(&next_draft);
                let hlen = history.len();
                history.extend_from_slice(&draft);
                engine.write_token_embds_range(1, &draft[1..8], 0)?;
                engine.write_ple_embds_range(&history, 8, 1, 8, 0)?;
                history.truncate(hlen);
                prof.tail_prep_ms += t_tp.elapsed().as_secs_f64() * 1e3;
            }

            let round_elapsed = t_round.elapsed().as_secs_f64() * 1e3;
            total_ms += round_elapsed;
            if engine.dflash_trace {
                let s0 = engine.read_draft_score0();
                let v4: Vec<i32> = verify_ids.iter().copied().take(4).collect();
                let d4: &[u32] = &draft[..4];
                eprintln!(
                    "  [trace] round={} pos={pos} acc={n_acc}/8 tok={new_anchor} score={s0:.2} ver={v4:?} draft={d4:?} ms={round_elapsed:.2}",
                    prof.rounds
                );
            }
            prof.rounds += 1;
            cur_tok = new_anchor;
            pos = next_pos;
        }
        if stream_mode && !pending_sse.is_empty() && !client_closed {
            if !emit_sse_tokens(stream, vocab, &mut stream_buf, &pending_sse) {
                client_closed = true;
            }
            pending_sse.clear();
        }
    } else {
        while ids.len() < max_tokens && !hit_eos && !client_closed {
            let (ms, accepted_toks) = if dflash {
                let mut draft = [MASK_TOKEN_ID; 8];
                draft[0] = cur_tok;
                draft[1..8].copy_from_slice(&next_draft);
                history.extend_from_slice(&draft);
                engine.write_step_state(pos, pos + 1, &draft, &history, prev_accepted)?;
                let t0 = Instant::now();
                engine.launch_verify_chain_async()?;
                engine.wait_verify_async()?;
                let ver_ms = t0.elapsed().as_secs_f64() * 1e3;
                let verify_ids = engine.decode_head_output()?;
                history.truncate(history.len().saturating_sub(8));
                let mut accepted = Vec::with_capacity(8);
                let first = verify_ids[0].max(0) as u32;
                accepted.push(first);
                for k in 1..verify_ids.len().min(8) {
                    if draft[k] == verify_ids[k - 1].max(0) as u32 {
                        accepted.push(verify_ids[k].max(0) as u32);
                    } else {
                        break;
                    }
                }
                let n_acc = accepted.len();
                let new_anchor = accepted[n_acc - 1];
                prev_accepted = n_acc;
                engine.commit_verify_state(pos, n_acc)?;
                let t_dfl = Instant::now();
                next_draft = engine.run_dflash_draft(pos, n_acc, new_anchor, MASK_TOKEN_ID)?;
                let ms = ver_ms + t_dfl.elapsed().as_secs_f64() * 1e3;
                prof.rounds += 1;
                (ms, accepted)
            } else {
                history.push(cur_tok);
                let (ms, next_id) = engine.step(pos, pos + 1, cur_tok, &history)?;
                prof.rounds += 1;
                (ms, vec![next_id.max(0) as u32])
            };
            total_ms += ms;
            let n_acc = accepted_toks.len();
            for (idx, next_u) in accepted_toks.into_iter().enumerate() {
                if ids.len() >= max_tokens {
                    break;
                }
                if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                    hit_eos = true;
                    break;
                }
                if dflash {
                    if idx == 0 {
                        history.push(cur_tok);
                    }
                    if idx + 1 < n_acc {
                        history.push(next_u);
                    }
                }
                ids.push(next_u);
                if stream_mode && !emit_sse_tokens(stream, vocab, &mut stream_buf, &[next_u]) {
                    client_closed = true;
                    break;
                }
                cur_tok = next_u;
            }
            pos += if dflash { n_acc as i32 } else { 1 };
        }
    }

    let wall_ms = t_decode_wall.elapsed().as_secs_f64() * 1e3;
    let n_gen = ids.len();
    let denom = n_gen.max(1) as f64;
    let tps = denom * 1e3 / total_ms.max(0.001);
    let wall_tps = denom * 1e3 / wall_ms.max(0.001);
    let wall_ms_per_tok = wall_ms / denom;
    let reason = finish_reason(hit_eos);
    let r_den = prof.rounds.max(1) as f64;
    if async_pipe {
        eprintln!(
            "  [wall] mode={mode} async=true prompt={} reset_ms={reset_ms:.2} prefill_ms={prefill_ms:.2} gen={n_gen} rounds={} avg_acc={:.2} finish={reason} wall_ms={wall_ms:.2} tok/s={wall_tps:.2} ms/tok={wall_ms_per_tok:.2} per_round=(ms={:.2} ver_wait={:.2} kv_ovl={:.2} dfl_prep={:.2} commit_ovl={:.2} dfl_wait={:.2} sel={:.2} tail={:.2})",
            prompt_ids.len(),
            prof.rounds,
            n_gen as f64 / r_den,
            wall_ms / r_den,
            prof.ver_wait_ms / r_den,
            prof.kv_ovl_ms / r_den,
            prof.dfl_prep_ms / r_den,
            prof.commit_ovl_ms / r_den,
            prof.dfl_wait_ms / r_den,
            prof.sel_ms / r_den,
            prof.tail_prep_ms / r_den,
        );
    } else {
        eprintln!(
            "  [wall] mode={mode} async={} prompt={} reset_ms={reset_ms:.2} prefill_ms={prefill_ms:.2} gen={n_gen} rounds={} avg_acc={:.2} finish={reason} wall_ms={wall_ms:.2} tok/s={wall_tps:.2} ms/tok={wall_ms_per_tok:.2} npu_ms={total_ms:.2} npu_tok/s={tps:.2}",
            engine.is_async(),
            prompt_ids.len(),
            prof.rounds,
            n_gen as f64 / r_den,
        );
    }

    if stream_mode {
        if !client_closed {
            if !stream_buf.is_empty() {
                let tail = String::from_utf8_lossy(&stream_buf).into_owned();
                let chunk = serde_json::json!({
                    "id": "chatcmpl-ax8860",
                    "object": "chat.completion.chunk",
                    "model": "qwen4-35b-a3b-nvfp4",
                    "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                })
                .to_string();
                let _ = stream.write_all(format!("data: {chunk}\n\n").as_bytes());
            }
            let done_chunk = serde_json::json!({
                "id": "chatcmpl-ax8860",
                "object": "chat.completion.chunk",
                "model": "qwen4-35b-a3b-nvfp4",
                "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                "timings": {
                    "prompt_n": prompt_ids.len(),
                    "prompt_ms": prefill_ms,
                    "prompt_per_second": (prompt_ids.len() as f64) * 1e3 / prefill_ms.max(0.001),
                    "predicted_n": n_gen,
                    "predicted_ms": wall_ms,
                    "predicted_per_second": wall_tps,
                    "round_ms": wall_ms / r_den,
                    "rounds": prof.rounds,
                    "avg_accept": n_gen as f64 / r_den,
                }
            })
            .to_string();
            let _ = stream.write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
            let _ = stream.flush();
        }
    } else {
        let text = if vocab_size > 0 {
            vocab.decode(&ids)
        } else {
            format!(
                "ax8860:{mode}:tokens={n_gen}:last_id={}",
                ids.last().copied().unwrap_or(0)
            )
        };
        let resp = serde_json::json!({
            "id": "chatcmpl-ax8860",
            "object": "chat.completion",
            "model": "qwen4-35b-a3b-nvfp4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
            "token_ids": ids,
            "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
            "timings": {
                "prompt_n": prompt_ids.len(),
                "prompt_ms": prefill_ms,
                "prompt_per_second": (prompt_ids.len() as f64) * 1e3 / prefill_ms.max(0.001),
                "predicted_n": n_gen,
                "predicted_ms": wall_ms,
                "predicted_per_second": wall_tps,
                "round_ms": wall_ms / r_den,
                "rounds": prof.rounds,
                "avg_accept": n_gen as f64 / r_den,
            }
        })
        .to_string();
        let _ = write_http(stream, "200 OK", "application/json", &resp);
    }
    Ok(ChatStats {
        n_gen,
        round_ms: wall_ms_per_tok,
        tps: wall_tps,
    })
}
