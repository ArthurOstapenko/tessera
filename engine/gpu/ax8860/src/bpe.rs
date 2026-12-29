//! GPT-2 byte-level BPE tokenizer loaded from a GGUF v3 header.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const BOS_TOKEN_ID: u32 = 248_044;
const QWEN_SPECIALS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
];

const fn byte_tables() -> ([char; 256], [u16; 324]) {
    let mut b2u = ['\0'; 256];
    let mut u2b = [u16::MAX; 324];
    let mut extra = 256u32;
    let mut b = 0usize;
    while b < 256 {
        let cp = if (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255) {
            b as u32
        } else {
            let c = extra;
            extra += 1;
            c
        };
        let Some(ch) = char::from_u32(cp) else {
            unreachable!()
        };
        b2u[b] = ch;
        u2b[cp as usize] = b as u16;
        b += 1;
    }
    (b2u, u2b)
}

const BYTE_TABLES: ([char; 256], [u16; 324]) = byte_tables();

pub(super) fn byte_to_char(b: u8) -> char {
    BYTE_TABLES.0[b as usize]
}

pub(super) fn char_to_byte(c: char) -> Option<u8> {
    let cp = c as usize;
    if cp < BYTE_TABLES.1.len() {
        let v = BYTE_TABLES.1[cp];
        if v < 256 {
            return Some(v as u8);
        }
    }
    None
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.first().copied() != Some(b'\'') || b.len() < 2 {
        return None;
    }
    match b[1].to_ascii_lowercase() {
        b's' | b't' | b'm' | b'd' => Some(2),
        b'r' if b.get(2).map(u8::to_ascii_lowercase) == Some(b'e') => Some(3),
        b'v' if b.get(2).map(u8::to_ascii_lowercase) == Some(b'e') => Some(3),
        b'l' if b.get(2).map(u8::to_ascii_lowercase) == Some(b'l') => Some(3),
        _ => None,
    }
}

fn next_piece(s: &str) -> usize {
    if let Some(n) = match_contraction(s) {
        return n;
    }
    let mut chars = s.char_indices();
    let Some((_, first)) = chars.next() else {
        return 0;
    };
    let first_len = first.len_utf8();

    if first.is_alphabetic() {
        let mut end = first_len;
        for (idx, ch) in chars {
            if ch.is_alphabetic() {
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if first != '\r' && first != '\n' && !first.is_numeric() {
        let mut peek = chars.clone();
        if let Some((idx, second)) = peek.next()
            && second.is_alphabetic()
        {
            let mut end = idx + second.len_utf8();
            for (i, ch) in peek {
                if ch.is_alphabetic() {
                    end = i + ch.len_utf8();
                } else {
                    break;
                }
            }
            return end;
        }
    }
    if first.is_numeric() {
        return first_len;
    }

    let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let punct_start = if first == ' ' {
        let mut peek = chars.clone();
        match peek.next() {
            Some((idx, ch)) if is_punct(ch) => Some((idx + ch.len_utf8(), peek)),
            _ => None,
        }
    } else if is_punct(first) {
        Some((first_len, chars.clone()))
    } else {
        None
    };
    if let Some((mut end, rest)) = punct_start {
        let mut in_nl = false;
        for (idx, ch) in rest {
            if !in_nl && is_punct(ch) {
                end = idx + ch.len_utf8();
            } else if ch == '\r' || ch == '\n' {
                in_nl = true;
                end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    let mut ws_end = first_len;
    let mut prev_ws = 0usize;
    let mut last_nl = if first == '\r' || first == '\n' {
        first_len
    } else {
        0
    };
    for (idx, ch) in chars {
        if !ch.is_whitespace() {
            break;
        }
        prev_ws = idx;
        ws_end = idx + ch.len_utf8();
        if ch == '\r' || ch == '\n' {
            last_nl = ws_end;
        }
    }
    if last_nl > 0 {
        return last_nl;
    }
    if ws_end < s.len() && prev_ws > 0 {
        return prev_ws;
    }
    ws_end
}

/// Drains valid UTF-8 prefix bytes, leaving trailing incomplete sequences buffered.
pub(crate) fn drain_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !buf.is_empty() {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&buf[..valid]).unwrap_or(""));
                    buf.drain(..valid);
                    continue;
                }
                if let Some(len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..len);
                } else {
                    break;
                }
            }
        }
    }
    out
}

struct GgufReader<R> {
    inner: R,
}

impl<R: Read> GgufReader<R> {
    fn new(inner: R) -> Self {
        Self { inner }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Option<()> {
        self.inner.read_exact(buf).ok()
    }

    fn skip_bytes(&mut self, mut n: usize) -> Option<()> {
        let mut scratch = [0u8; 4096];
        while n > 0 {
            let take = n.min(scratch.len());
            self.read_exact(&mut scratch[..take])?;
            n -= take;
        }
        Some(())
    }

    fn u32_le(&mut self) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Some(u32::from_le_bytes(b))
    }

    fn u64_le(&mut self) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Some(u64::from_le_bytes(b))
    }

    fn string(&mut self) -> Option<String> {
        let len = usize::try_from(self.u64_le()?).ok()?;
        let mut bytes = vec![0u8; len];
        self.read_exact(&mut bytes)?;
        Some(
            String::from_utf8(bytes)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
        )
    }

    fn scalar_size(ty: u32) -> Option<usize> {
        match ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn skip_array(&mut self, elem_ty: u32, count: usize) -> Option<()> {
        if let Some(sz) = Self::scalar_size(elem_ty) {
            self.skip_bytes(count.checked_mul(sz)?)
        } else {
            for _ in 0..count {
                self.skip_value(elem_ty)?;
            }
            Some(())
        }
    }

    fn skip_value(&mut self, ty: u32) -> Option<()> {
        if ty == 9 {
            let elem_ty = self.u32_le()?;
            let count = usize::try_from(self.u64_le()?).ok()?;
            self.skip_array(elem_ty, count)
        } else if ty == 8 {
            let len = usize::try_from(self.u64_le()?).ok()?;
            self.skip_bytes(len)
        } else {
            self.skip_bytes(Self::scalar_size(ty)?)
        }
    }
}

/// Byte-level BPE vocabulary parsed from GGUF metadata.
pub(crate) struct Vocab {
    tokens: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_ids: [Option<u32>; 256],
    specials: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    special_lead: [bool; 256],
}

impl Vocab {
    pub(crate) fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            merges: HashMap::new(),
            byte_ids: [None; 256],
            specials: Vec::new(),
            special_ids: HashSet::new(),
            special_lead: [false; 256],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn from_parts(
        tokens: Vec<String>,
        merge_strs: &[String],
        token_types: &[u32],
    ) -> Self {
        let mut to_id: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            to_id.entry(t.as_str()).or_insert(i as u32);
        }

        let mut byte_ids = [None; 256];
        let mut cbuf = [0u8; 4];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            let s = byte_to_char(b as u8).encode_utf8(&mut cbuf);
            *slot = to_id.get(s).copied();
        }

        let mut merges = HashMap::with_capacity(merge_strs.len());
        let mut merged_buf = String::with_capacity(64);
        for (rank, entry) in merge_strs.iter().enumerate() {
            let Some((left, right)) = entry.split_once(' ') else {
                continue;
            };
            let (Some(&lid), Some(&rid)) = (to_id.get(left), to_id.get(right)) else {
                continue;
            };
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            if let Some(&mid) = to_id.get(merged_buf.as_str()) {
                merges.entry((lid, rid)).or_insert((rank as u32, mid));
            }
        }

        let mut specials = Vec::new();
        let mut special_ids = HashSet::new();
        for (i, &ty) in token_types.iter().enumerate() {
            if (ty == 3 || ty == 4)
                && let Some(tok) = tokens.get(i)
                && !tok.is_empty()
                && special_ids.insert(i as u32)
            {
                specials.push((tok.clone(), i as u32));
            }
        }
        for &sp in QWEN_SPECIALS {
            if let Some(&id) = to_id.get(sp)
                && special_ids.insert(id)
            {
                specials.push((sp.to_string(), id));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let mut special_lead = [false; 256];
        for (sp, _) in &specials {
            if let Some(&first) = sp.as_bytes().first() {
                special_lead[first as usize] = true;
            }
        }

        Self {
            tokens,
            merges,
            byte_ids,
            specials,
            special_ids,
            special_lead,
        }
    }

    pub(crate) fn from_reader<R: Read>(reader: R) -> Result<Self, Box<dyn std::error::Error>> {
        let mut r = GgufReader::new(reader);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).ok_or("truncated GGUF magic")?;
        if &magic != b"GGUF" {
            return Err("invalid GGUF magic".into());
        }
        let _version = r.u32_le().ok_or("truncated GGUF version")?;
        let _n_tensors = r.u64_le().ok_or("truncated GGUF tensor count")?;
        let n_kv = r.u64_le().ok_or("truncated GGUF kv count")?;

        let mut tokens = Vec::new();
        let mut merge_strs = Vec::new();
        let mut token_types = Vec::new();
        for _ in 0..n_kv {
            let key = r.string().ok_or("truncated GGUF key")?;
            let ty = r.u32_le().ok_or("truncated GGUF type")?;
            if ty == 9
                && (key == "tokenizer.ggml.tokens"
                    || key == "tokenizer.ggml.merges"
                    || key == "tokenizer.ggml.token_type")
            {
                let elem_ty = r.u32_le().ok_or("truncated array elem_ty")?;
                let count = usize::try_from(r.u64_le().ok_or("truncated array count")?)?;
                if key == "tokenizer.ggml.tokens" && elem_ty == 8 {
                    tokens.reserve(count);
                    for _ in 0..count {
                        tokens.push(r.string().ok_or("truncated token string")?);
                    }
                } else if key == "tokenizer.ggml.merges" && elem_ty == 8 {
                    merge_strs.reserve(count);
                    for _ in 0..count {
                        merge_strs.push(r.string().ok_or("truncated merge string")?);
                    }
                } else if key == "tokenizer.ggml.token_type" && (elem_ty == 4 || elem_ty == 5) {
                    token_types.reserve(count);
                    for _ in 0..count {
                        token_types.push(r.u32_le().ok_or("truncated token type")?);
                    }
                } else {
                    r.skip_array(elem_ty, count)
                        .ok_or("failed skipping GGUF array")?;
                }
            } else {
                r.skip_value(ty).ok_or("failed skipping GGUF value")?;
            }
        }
        Ok(Self::from_parts(tokens, &merge_strs, &token_types))
    }

    pub(crate) fn from_gguf(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_reader(reader)
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        for &b in piece.as_bytes() {
            if let Some(id) = self.byte_ids[b as usize] {
                ids.push(id);
            }
        }
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = None;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some((ids[i], ids[i + 1], merged));
                }
            }
            let Some((left, right, merged)) = best_pair else {
                break;
            };
            let mut write = 0usize;
            let mut read = 0usize;
            while read < ids.len() {
                if read + 1 < ids.len() && ids[read] == left && ids[read + 1] == right {
                    ids[write] = merged;
                    read += 2;
                } else {
                    ids[write] = ids[read];
                    read += 1;
                }
                write += 1;
            }
            ids.truncate(write);
        }
        out.extend(ids);
    }

    fn encode_plain(&self, mut text: &str, out: &mut Vec<u32>) {
        while !text.is_empty() {
            let len = next_piece(text);
            if len == 0 {
                break;
            }
            self.bpe_piece(&text[..len], out);
            text = &text[len..];
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        if self.tokens.is_empty() {
            return vec![BOS_TOKEN_ID];
        }
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if self.special_lead[bytes[i] as usize] && text.is_char_boundary(i) {
                let mut hit = None;
                for (sp, id) in &self.specials {
                    if text[i..].starts_with(sp.as_str()) {
                        hit = Some((sp.len(), *id));
                        break;
                    }
                }
                if let Some((len, id)) = hit {
                    self.encode_plain(&text[plain_start..i], &mut out);
                    out.push(id);
                    i += len;
                    plain_start = i;
                    continue;
                }
            }
            i += 1;
        }
        self.encode_plain(&text[plain_start..], &mut out);
        out
    }

    pub(crate) fn decode_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.tokens.get(id as usize) else {
            return;
        };
        if self.special_ids.contains(&id) {
            out.extend_from_slice(tok.as_bytes());
            return;
        }
        let mut cbuf = [0u8; 4];
        for ch in tok.chars() {
            if let Some(b) = char_to_byte(ch) {
                out.push(b);
            } else {
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
            }
        }
    }

    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
