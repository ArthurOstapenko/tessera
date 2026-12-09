//! Pure-Rust audio decoding, resampling, log-mel features, and packing.

mod diarize;
pub mod tower;

#[cfg(test)]
mod audio_test;

use crate::Error;
use std::f64::consts::PI;
use std::io::Cursor;
use std::sync::OnceLock;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tessera_engine::Tensor;
use tessera_engine::nemotron_transcribe::dsp::{hz_to_mel, mel_to_hz};

pub use diarize::{
    AudioBody, AudioForm, AudioOutcome, DiarizeMode, format_diarize, format_plain, handle_diarize,
    run_audio,
};
use diarize::{parse_form, run_diarize};
pub use tower::AudioTower;

const SAMPLE_RATE: u32 = 16_000;
const MAX_CHUNK_SECS: usize = 30;

const N_FFT: usize = 400;
const HOP_LEN: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const N_MELS: usize = 128;

#[derive(Clone, Debug)]
struct AudioClip {
    samples: Vec<f32>,
    sample_rate: u32,
}

fn decode_audio(
    bytes: &[u8],
    ext: Option<&str>,
    max_secs: Option<f64>,
) -> Result<AudioClip, Error> {
    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("audio probe failed: {e}"))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or("audio is missing a default track")?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or("audio missing sample rate")?;
    if sample_rate == 0 {
        return Err("audio has zero sample rate".into());
    }
    if let (Some(limit), Some(n_frames)) = (max_secs, track.codec_params.n_frames) {
        let dur = n_frames as f64 / sample_rate as f64;
        if dur > limit + 1e-6 {
            return Err(format!("audio duration {dur:.2}s exceeds maximum of {limit:.0}s").into());
        }
    }
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("audio codec unsupported: {e}"))?;

    let mut samples = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("audio read error: {e}").into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("audio decode error: {e}").into()),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        let sb =
            buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if sb.capacity() < frames * channels {
            *sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        sb.copy_interleaved_ref(decoded);
        let interleaved = sb.samples();
        if channels == 1 {
            samples.extend_from_slice(&interleaved[..frames]);
        } else {
            let inv = 1.0 / channels as f32;
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..channels {
                    sum += interleaved[f * channels + c];
                }
                samples.push(sum * inv);
            }
        }
    }
    if samples.is_empty() {
        return Err("audio decoded zero samples".into());
    }
    Ok(AudioClip {
        samples,
        sample_rate,
    })
}

fn resample(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = (16.0 / cutoff).ceil() as isize;
    let n = samples.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let lo = (center.floor() as isize - half_taps).max(0);
        let hi = (center.ceil() as isize + half_taps).min(n - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let x = center - j as f64;
            let t = x * cutoff;
            let sinc = if t.abs() < 1e-9 {
                1.0
            } else {
                let px = PI * t;
                px.sin() / px
            };
            let u = x / (half_taps as f64);
            let win = if u.abs() < 1.0 {
                0.5 * (1.0 + (PI * u).cos())
            } else {
                0.0
            };
            let w = sinc * win;
            acc += samples[j as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Decodes audio bytes to `target_sr` mono PCM and duration.
pub fn decode_pcm_rate(
    bytes: &[u8],
    ext: Option<&str>,
    target_sr: u32,
    max_secs: Option<f64>,
) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, max_secs)?;
    let duration = clip.samples.len() as f64 / clip.sample_rate as f64;
    if let Some(limit) = max_secs
        && duration > limit + 1e-6
    {
        return Err(format!("audio duration {duration:.2}s exceeds maximum of {limit:.0}s").into());
    }
    let mut pcm = resample(&clip.samples, clip.sample_rate, target_sr);
    for s in &mut pcm {
        *s = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    let out_dur = pcm.len() as f64 / target_sr as f64;
    Ok((pcm, out_dur))
}

/// Decodes audio bytes to 16 kHz mono PCM and duration.
pub(crate) fn decode_pcm(bytes: &[u8], ext: Option<&str>) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, None)?;
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
    Ok((pcm, duration))
}

fn split_chunks(samples: &[f32], max_samples: usize) -> Vec<&[f32]> {
    if samples.len() <= max_samples || max_samples == 0 {
        return vec![samples];
    }
    let search = (SAMPLE_RATE as usize * 5).min(max_samples / 3);
    let win = (SAMPLE_RATE as usize / 5).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let rem = samples.len() - start;
        if rem <= max_samples {
            chunks.push(&samples[start..]);
            break;
        }
        let hi = start + max_samples;
        let lo = hi.saturating_sub(search);
        let mut best_pos = hi;
        let mut best_energy = f64::INFINITY;
        let mut pos = lo;
        while pos + win <= hi {
            let mut energy = 0.0f64;
            for &s in &samples[pos..pos + win] {
                energy += (s as f64) * (s as f64);
            }
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + win / 2;
            }
            pos += win / 2;
        }
        chunks.push(&samples[start..best_pos]);
        start = best_pos;
    }
    chunks
}

struct MelTables {
    window: [f64; N_FFT],
    filters: Vec<f64>,
    ranges: [(usize, usize); N_MELS],
    dft_cos: Vec<f64>,
    dft_sin: Vec<f64>,
}

fn build_tables() -> MelTables {
    let mut window = [0.0f64; N_FFT];
    for (n, w) in window.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * n as f64 / N_FFT as f64).cos());
    }
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(8000.0);
    let mut mel_hz = [0.0f64; N_MELS + 2];
    for (i, h) in mel_hz.iter_mut().enumerate() {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((N_MELS + 1) as f64);
        *h = mel_to_hz(m);
    }
    let mut filters = vec![0.0f64; N_MELS * N_BINS];
    let mut ranges = [(0usize, 0usize); N_MELS];
    for m in 0..N_MELS {
        let f_left = mel_hz[m];
        let f_center = mel_hz[m + 1];
        let f_right = mel_hz[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..N_BINS {
            let f = (k as f64) * (16_000.0 / N_FFT as f64);
            let lower = (f - f_left) / (f_center - f_left);
            let upper = (f_right - f) / (f_right - f_center);
            filters[m * N_BINS + k] = lower.min(upper).max(0.0) * enorm;
        }
        let row = &filters[m * N_BINS..(m + 1) * N_BINS];
        let lo = row.iter().position(|&v| v > 0.0).unwrap_or(0);
        let hi = row.iter().rposition(|&v| v > 0.0).map_or(lo, |p| p + 1);
        ranges[m] = (lo, hi);
    }
    let mut dft_cos = vec![0.0f64; N_BINS * N_FFT];
    let mut dft_sin = vec![0.0f64; N_BINS * N_FFT];
    for k in 0..N_BINS {
        let base = -2.0 * PI * (k as f64) / (N_FFT as f64);
        for n in 0..N_FFT {
            let a = base * (n as f64);
            dft_cos[k * N_FFT + n] = a.cos();
            dft_sin[k * N_FFT + n] = a.sin();
        }
    }
    MelTables {
        window,
        filters,
        ranges,
        dft_cos,
        dft_sin,
    }
}

fn tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

/// Computes Whisper log-mel features shaped `[N_MELS, n_frames]`.
pub(crate) fn log_mel(samples: &[f32]) -> (Vec<f32>, usize) {
    let t = tables();
    let n_frames = samples.len() / HOP_LEN;
    if n_frames == 0 {
        return (Vec::new(), 0);
    }
    let pad = N_FFT / 2;
    let mut out = vec![0.0f32; N_MELS * n_frames];
    let mut max_val = f64::NEG_INFINITY;
    let mut raw = vec![0.0f64; N_MELS * n_frames];
    let mut frame = [0.0f64; N_FFT];
    let mut power = [0.0f64; N_BINS];

    for f in 0..n_frames {
        let center = (f * HOP_LEN) as isize;
        for (i, slot) in frame.iter_mut().enumerate() {
            let idx = reflect_index(center + i as isize - pad as isize, samples.len());
            *slot = samples[idx] as f64 * t.window[i];
        }
        for (k, p_out) in power.iter_mut().enumerate() {
            let c_row = &t.dft_cos[k * N_FFT..(k + 1) * N_FFT];
            let s_row = &t.dft_sin[k * N_FFT..(k + 1) * N_FFT];
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for n in 0..N_FFT {
                let x = frame[n];
                re += x * c_row[n];
                im += x * s_row[n];
            }
            *p_out = re * re + im * im;
        }
        for (m, &(lo, hi)) in t.ranges.iter().enumerate() {
            let row = &t.filters[m * N_BINS..(m + 1) * N_BINS];
            let mut sum = 0.0f64;
            for k in lo..hi {
                sum += power[k] * row[k];
            }
            let log_v = sum.max(1e-10).log10();
            if log_v > max_val {
                max_val = log_v;
            }
            raw[m * n_frames + f] = log_v;
        }
    }
    let floor = max_val - 8.0;
    for (dst, &v) in out.iter_mut().zip(&raw) {
        *dst = ((v.max(floor) + 4.0) / 4.0) as f32;
    }
    (out, n_frames)
}

fn step_len(len: usize) -> usize {
    (len.saturating_sub(1)) / 2 + 1
}

/// Output length along one axis after three stride-2 convolutions.
pub(crate) fn cnn_len(len: usize) -> usize {
    step_len(step_len(step_len(len)))
}

/// Packed Qwen3-ASR audio tower input arrays.
pub(crate) struct PackedAudio {
    pub real_frames: usize,
    pub frames: usize,
    pub in_pix: usize,
    pub p1: usize,
    pub p2: usize,
    pub f3: usize,
    pub d_model: usize,
    pub mel_buf: Vec<f32>,
    pub c1_ids: Vec<u32>,
    pub c2_ids: Vec<u32>,
    pub c2_mask: Vec<f32>,
    pub c3_ids: Vec<u32>,
    pub c3_mask: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub bounds: Vec<u32>,
}

impl PackedAudio {
    pub(crate) fn into_tensors(self) -> Vec<Tensor> {
        vec![
            Tensor::f32(vec![self.in_pix, 1], self.mel_buf),
            Tensor::u32(vec![self.p1, 9], self.c1_ids),
            Tensor::u32(vec![self.p2, 9], self.c2_ids),
            Tensor::f32(vec![self.p2, 9, 1], self.c2_mask),
            Tensor::u32(vec![self.frames, self.f3, 9], self.c3_ids),
            Tensor::f32(vec![self.frames, self.f3, 9, 1], self.c3_mask),
            Tensor::f32(vec![self.frames, self.d_model], self.pos_embed),
            Tensor::u32(vec![self.frames, 2], self.bounds),
        ]
    }
}

fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = (10_000.0f64).ln() / (half - 1) as f64;
    let inv: Vec<f64> = (0..half).map(|i| (-log_inc * i as f64).exp()).collect();
    let mut out = vec![0.0f32; length * channels];
    for pos in 0..length {
        for i in 0..half {
            let angle = (pos as f64) * inv[i];
            out[pos * channels + i] = angle.sin() as f32;
            out[pos * channels + half + i] = angle.cos() as f32;
        }
    }
    out
}

/// Encoder inputs for the longest chunk that `transcribe_audio` sends.
pub(crate) fn longest_chunk(
    n_window: usize,
    n_window_infer: usize,
    d_model: usize,
    max_frames: usize,
) -> Vec<Tensor> {
    let pcm = vec![0.0; SAMPLE_RATE as usize * MAX_CHUNK_SECS];
    let (mel, frames) = log_mel(&pcm);
    pack_audio(&mel, frames, n_window, n_window_infer, d_model, max_frames).into_tensors()
}

/// Packs `[N_MELS, mel_frames]` into Qwen3-ASR audio encoder inputs.
pub(crate) fn pack_audio(
    mel: &[f32],
    mel_frames: usize,
    n_window: usize,
    n_window_infer: usize,
    d_model: usize,
    max_frames: usize,
) -> PackedAudio {
    let chunk_t = 2 * n_window;
    let real_chunks = mel_frames.div_ceil(chunk_t);
    let mut chunk_lens = Vec::with_capacity(real_chunks);
    for c in 0..real_chunks {
        let start = c * chunk_t;
        chunk_lens.push((mel_frames - start).min(chunk_t));
    }
    let max_t = chunk_lens.iter().copied().max().unwrap_or(0);
    let (f0, t0) = (N_MELS, max_t);
    let (f1, t1) = (step_len(f0), step_len(t0));
    let (f2, t2) = (step_len(f1), step_len(t1));
    let (f3, t3) = (step_len(f2), step_len(t2));
    // Bucket multi-chunk clips to avoid per-length JIT stalls.
    let n_chunks = if real_chunks > 1 {
        let max_chunks = (max_frames / t3.max(1)).max(real_chunks);
        let b = real_chunks.next_power_of_two().min(max_chunks);
        b.max(real_chunks)
    } else {
        real_chunks
    };

    let in_pix = 1 + n_chunks * f0 * t0;
    let mut mel_buf = vec![0.0f32; in_pix];
    for (c, &clen) in chunk_lens.iter().enumerate() {
        let src_off = c * chunk_t;
        for f in 0..f0 {
            for t in 0..clen {
                mel_buf[1 + (c * f0 + f) * t0 + t] = mel[f * mel_frames + src_off + t];
            }
        }
    }

    let p1 = n_chunks * f1 * t1;
    let mut c1_ids = Vec::with_capacity(p1 * 9);
    for c in 0..n_chunks {
        let base = 1 + c * f0 * t0;
        for of in 0..f1 {
            for ot in 0..t1 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        let id = if inf >= 0 && inf < f0 as isize && int >= 0 && int < t0 as isize {
                            (base + (inf as usize) * t0 + (int as usize)) as u32
                        } else {
                            0
                        };
                        c1_ids.push(id);
                    }
                }
            }
        }
    }

    let p2 = n_chunks * f2 * t2;
    let mut c2_ids = Vec::with_capacity(p2 * 9);
    let mut c2_mask = Vec::with_capacity(p2 * 9);
    for c in 0..n_chunks {
        let base = c * f1 * t1;
        for of in 0..f2 {
            for ot in 0..t2 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        if inf >= 0 && inf < f1 as isize && int >= 0 && int < t1 as isize {
                            c2_ids.push((base + (inf as usize) * t1 + (int as usize)) as u32);
                            c2_mask.push(1.0f32);
                        } else {
                            c2_ids.push(0);
                            c2_mask.push(0.0f32);
                        }
                    }
                }
            }
        }
    }

    let valid_t: Vec<usize> = chunk_lens.iter().map(|&l| cnn_len(l)).collect();
    let real_frames: usize = valid_t.iter().sum();
    let total_frames = if real_chunks > 1 {
        (n_chunks * t3).min(max_frames).max(real_frames)
    } else {
        real_frames
    };
    let mut c3_ids = Vec::with_capacity(total_frames * f3 * 9);
    let mut c3_mask = Vec::with_capacity(total_frames * f3 * 9);
    let sin_tab = sinusoids(t3, d_model);
    let mut pos_embed = Vec::with_capacity(total_frames * d_model);
    for (c, &vt) in valid_t.iter().enumerate() {
        let base = c * f2 * t2;
        for ot in 0..vt {
            pos_embed.extend_from_slice(&sin_tab[ot * d_model..(ot + 1) * d_model]);
            for of in 0..f3 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        if inf >= 0 && inf < f2 as isize && int >= 0 && int < t2 as isize {
                            c3_ids.push((base + (inf as usize) * t2 + (int as usize)) as u32);
                            c3_mask.push(1.0f32);
                        } else {
                            c3_ids.push(0);
                            c3_mask.push(0.0f32);
                        }
                    }
                }
            }
        }
    }
    let pad_frames = total_frames - real_frames;
    c3_ids.resize(c3_ids.len() + pad_frames * f3 * 9, 0);
    c3_mask.resize(c3_mask.len() + pad_frames * f3 * 9, 0.0f32);
    pos_embed.resize(pos_embed.len() + pad_frames * d_model, 0.0f32);

    let window = t3 * (n_window_infer / chunk_t).max(1);
    let mut bounds = Vec::with_capacity(total_frames * 2);
    let mut start = 0usize;
    while start < real_frames {
        let end = (start + window).min(real_frames);
        for _ in start..end {
            bounds.push(start as u32);
            bounds.push(end as u32);
        }
        start = end;
    }
    for _ in real_frames..total_frames {
        bounds.push(real_frames as u32);
        bounds.push(total_frames as u32);
    }

    PackedAudio {
        real_frames,
        frames: total_frames,
        in_pix,
        p1,
        p2,
        f3,
        d_model,
        mel_buf,
        c1_ids,
        c2_ids,
        c2_mask,
        c3_ids,
        c3_mask,
        pos_embed,
        bounds,
    }
}

const LANGUAGES: &[(&str, &str)] = &[
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("tl", "Filipino"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

fn normalize_language(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase();
    for &(code, name) in LANGUAGES {
        if key == code || key == name.to_ascii_lowercase() {
            return Some(name);
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_param<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    for line in header.lines() {
        let Some((hdr, val)) = line.split_once(':') else {
            continue;
        };
        if !hdr.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for part in val.split(';') {
            let Some((k, v)) = part.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim().trim_matches('"'));
            }
        }
    }
    None
}

/// One named field from a multipart form body.
pub(crate) struct FormPart<'a> {
    pub name: &'a str,
    pub filename: Option<&'a str>,
    pub data: &'a [u8],
}

/// Lowercase file extension extracted from an upload filename.
pub fn file_ext(filename: Option<&str>) -> Option<String> {
    let (_, ext) = filename?.rsplit_once('.')?;
    (!ext.is_empty()).then(|| ext.to_ascii_lowercase())
}

/// Splits a `multipart/form-data` body into named parts.
pub(crate) fn multipart_parts<'a>(
    content_type: &str,
    body: &'a [u8],
) -> Result<Vec<FormPart<'a>>, &'static str> {
    let boundary = content_type
        .split(';')
        .find_map(|p| {
            let (k, v) = p.split_once('=')?;
            k.trim().eq_ignore_ascii_case("boundary").then_some(v)
        })
        .map(|v| v.trim().trim_matches('"'))
        .filter(|v| !v.is_empty())
        .ok_or("missing multipart boundary")?;
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let mut pos = find_bytes(body, &delim).ok_or("malformed multipart body")?;
    while pos < body.len() {
        pos += delim.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let next = find_bytes(&body[pos..], &delim).unwrap_or(body.len() - pos);
        let mut part = &body[pos..pos + next];
        pos += next;
        part = part
            .strip_suffix(b"\r\n")
            .or_else(|| part.strip_suffix(b"\n"))
            .unwrap_or(part);
        let Some((hdr_end, sep_len)) = find_bytes(part, b"\r\n\r\n")
            .map(|i| (i, 4))
            .or_else(|| find_bytes(part, b"\n\n").map(|i| (i, 2)))
        else {
            continue;
        };
        let hdr = std::str::from_utf8(&part[..hdr_end]).unwrap_or_default();
        let data = &part[hdr_end + sep_len..];
        let Some(name) = parse_param(hdr, "name") else {
            continue;
        };
        parts.push(FormPart {
            name,
            filename: parse_param(hdr, "filename"),
            data,
        });
    }
    Ok(parts)
}

/// Trimmed non-empty UTF-8 form field value.
pub(crate) fn trim_field(data: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(data).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn build_nemotron_prompt(prompt: Option<&str>, language: Option<&str>) -> String {
    let clean = |s: &str| s.replace("<|im_start|>", "").replace("<|im_end|>", "");
    let instr = match prompt.map(clean).filter(|s| !s.is_empty()) {
        Some(p) => p,
        None => {
            let lang = language.unwrap_or("as spoken");
            format!(
                "Audio transcription. Language: {lang}. Wording: verbatim, including fillers \
                 and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
            )
        }
    };
    format!(
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{instr} <|audio|><|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    )
}

fn build_asr_prompt(prompt: Option<&str>, language: Option<&str>) -> String {
    let sys = prompt
        .map(|p| p.replace("<|im_start|>", "").replace("<|im_end|>", ""))
        .unwrap_or_default();
    let mut out = format!(
        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    );
    if let Some(lang) = language {
        out.push_str("language ");
        out.push_str(lang);
        out.push_str("<asr_text>");
    }
    out
}

fn parse_asr_output(raw: &str, forced: Option<&str>) -> (Option<String>, String) {
    if let Some(lang) = forced {
        let text = raw
            .split_once("<asr_text>")
            .map_or(raw, |(_, rest)| rest)
            .trim()
            .to_string();
        return (Some(lang.to_string()), text);
    }
    if let Some((meta, rest)) = raw.split_once("<asr_text>") {
        let lang = meta
            .trim()
            .strip_prefix("language ")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
        return (lang, rest.trim().to_string());
    }
    (None, raw.trim().to_string())
}

/// Result of transcribing an audio clip.
pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    pub duration: f64,
    pub words: Option<Vec<crate::api::WordTimestamp>>,
}

/// Transcription failure mapped to HTTP status, message, and optional field.
#[derive(Debug)]
pub struct TranscribeError {
    pub status: u16,
    pub message: String,
    pub field: Option<&'static str>,
}

impl std::fmt::Display for TranscribeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TranscribeError {}

impl TranscribeError {
    pub(crate) fn bad(message: impl Into<String>, field: &'static str) -> Self {
        Self {
            status: 400,
            message: message.into(),
            field: Some(field),
        }
    }

    pub(crate) fn err(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            field: None,
        }
    }
}

/// Decodes, chunks, and transcribes an audio upload.
pub(crate) fn transcribe_audio(
    model: &crate::api::Model,
    form: &AudioForm,
) -> Result<Transcription, TranscribeError> {
    if let Some(asr) = model.stream_asr.as_ref()
        && model
            .generator
            .as_ref()
            .and_then(|g| g.audio_model())
            .is_none()
    {
        let (pcm, duration) = decode_pcm(&form.file, form.ext.as_deref())
            .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
        let cfg = crate::api::StreamAsrConfig {
            language: form.language.clone(),
            prompt: form.prompt.clone(),
            lookahead: None,
        };
        let (text, words) = asr.transcribe_words(&pcm, &cfg).map_err(|e| {
            if let Some(r) = e.downcast_ref::<crate::api::Refused>() {
                TranscribeError::bad(r.0.clone(), r.1)
            } else {
                TranscribeError::err(500, e.to_string())
            }
        })?;
        return Ok(Transcription {
            text,
            language: form.language.clone(),
            duration,
            words: (!words.is_empty()).then_some(words),
        });
    }
    let generator = model.generator.as_ref().ok_or_else(|| {
        TranscribeError::err(400, "this model does not support audio transcription")
    })?;
    let audio_kind = generator
        .audio_model()
        .ok_or_else(|| TranscribeError::err(400, "this model has no audio encoder"))?;
    let is_nemotron = audio_kind == "nemotron_transcribe";
    let forced_lang = match form.language.as_deref() {
        Some(raw) => Some(normalize_language(raw).ok_or_else(|| {
            TranscribeError::bad(format!("unsupported language: {raw}"), "language")
        })?),
        None => None,
    };
    let (pcm, duration) = decode_pcm(&form.file, form.ext.as_deref())
        .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
    let prompt_str = if is_nemotron {
        build_nemotron_prompt(form.prompt.as_deref(), forced_lang)
    } else {
        build_asr_prompt(form.prompt.as_deref(), forced_lang)
    };
    let prompt_ids = model
        .tokens
        .encode(&prompt_str)
        .map_err(|e| TranscribeError::err(500, format!("encode prompt: {e}")))?;

    let chunks = if is_nemotron {
        vec![pcm.as_slice()]
    } else {
        split_chunks(&pcm, SAMPLE_RATE as usize * MAX_CHUNK_SECS)
    };
    let mut parts = Vec::with_capacity(chunks.len());
    let mut detected_lang = forced_lang.map(str::to_string);
    for chunk in chunks {
        let (expanded, visual) = generator
            .prepare_audio(prompt_ids.clone(), chunk)
            .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
        let rem = model.info.context.saturating_sub(expanded.len());
        let max_tokens = if is_nemotron { rem } else { rem.min(1024) };
        let params = crate::api::Params {
            max_tokens,
            sampling: tessera_engine::Sampling {
                temperature: form.temperature,
                ..tessera_engine::Sampling::default()
            },
            ..crate::api::Params::default()
        };
        let (tx, rx) = std::sync::mpsc::channel();
        generator
            .generate_visual(
                expanded,
                Some(visual),
                params,
                Box::new(move |s| tx.send(s).is_ok()),
            )
            .map_err(|e| TranscribeError::err(500, e.to_string()))?;
        let mut raw = String::new();
        for step in rx {
            match step {
                crate::api::Step::Token { text, .. } | crate::api::Step::Text { text, .. } => {
                    raw.push_str(&text);
                }
                crate::api::Step::Done { text, .. } => {
                    raw.push_str(&text);
                    break;
                }
                crate::api::Step::Logprob(_) | crate::api::Step::Spec(_) => {}
            }
        }
        let (lang, text) = parse_asr_output(&raw, forced_lang);
        if detected_lang.is_none() {
            detected_lang = lang;
        }
        if !text.is_empty() {
            parts.push(text);
        }
    }
    Ok(Transcription {
        text: parts.join(" "),
        language: detected_lang,
        duration,
        words: None,
    })
}

/// Parses, transcribes or diarizes, and formats `/v1/audio/transcriptions`.
pub fn handle_transcribe(
    model: &crate::api::Model,
    content_type: Option<&str>,
    body: &[u8],
) -> Result<AudioBody, TranscribeError> {
    let ct = content_type.ok_or_else(|| TranscribeError::bad("missing Content-Type", "file"))?;
    let form = parse_form(ct, body)?;
    let wants_diarize = form.diarize || form.response_format.as_deref() == Some("diarized_json");
    if wants_diarize {
        let fmt = form.response_format.as_deref().unwrap_or("diarized_json");
        return run_diarize(model, &form, fmt);
    }
    let out = transcribe_audio(model, &form)?;
    let fmt = form.response_format.as_deref().unwrap_or("json");
    format_plain(&out, fmt)
}
