//! Crate-internal fixtures that checkpoint format tests share.

use crate::testing::bf16_bytes;
use std::path::Path;

pub(crate) const READ_MODES: &[tessera_engine::Reads] = &[
    tessera_engine::Reads::Cached,
    tessera_engine::Reads::Direct,
    #[cfg(unix)]
    tessera_engine::Reads::Mmap,
];

pub(crate) type PklSpec<'a> = (&'a str, &'a str, u32, u32, &'a [u32], &'a [u32]);

fn pkl_text(s: &str) -> Vec<u8> {
    let mut out = vec![b'X'];
    out.extend((s.len() as u32).to_le_bytes());
    out.extend(s.as_bytes());
    out
}

/// Pickles a dict of tensors backed by numbered storages.
pub(crate) fn torch_pickle(items: &[PklSpec<'_>]) -> Vec<u8> {
    let int = |p: &mut Vec<u8>, v: u32| (p.push(b'J'), p.extend(v.to_le_bytes()));
    let tup = |p: &mut Vec<u8>, vs: &[u32]| {
        p.push(b'(');
        vs.iter().for_each(|&v| _ = int(p, v));
        p.push(b't');
    };
    let mut p = b"\x80\x02}".to_vec();
    for (i, &(name, st, count, offset, shape, stride)) in items.iter().enumerate() {
        p.extend(pkl_text(name));
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        p.extend(pkl_text("storage"));
        p.extend(format!("ctorch\n{st}\n").as_bytes());
        p.extend(pkl_text(&i.to_string()));
        p.extend(pkl_text("cpu"));
        int(&mut p, count);
        p.extend(b"tQ");
        int(&mut p, offset);
        tup(&mut p, shape);
        tup(&mut p, stride);
        p.extend(b"\x89ccollections\nOrderedDict\n)RtRs");
    }
    p.push(b'.');
    p
}

/// Stored zip bytes of `files`, as `torch.save` lays one out.
pub(crate) fn torch_zip(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for (file, body) in files {
        let at = out.len() as u32;
        let name = format!("archive/{file}");
        let fixed = |sig: u32, len: usize| {
            let mut h = sig.to_le_bytes().to_vec();
            h.extend([0u8; 14]);
            h.extend((body.len() as u32).to_le_bytes().repeat(2));
            h.extend((name.len() as u16).to_le_bytes());
            h.resize(len, 0);
            h
        };
        out.extend(fixed(0x0403_4b50, 30));
        out.extend(name.as_bytes());
        out.extend(body);
        let mut central = fixed(0x0201_4b50, 46);
        central.copy_within(4..28, 6);
        central[42..46].copy_from_slice(&at.to_le_bytes());
        dir.extend(central);
        dir.extend(name.as_bytes());
    }
    let mut end = 0x0605_4b50u32.to_le_bytes().to_vec();
    end.extend([0u8; 4]);
    end.extend((files.len() as u16).to_le_bytes().repeat(2));
    end.extend((dir.len() as u32).to_le_bytes());
    end.extend((out.len() as u32).to_le_bytes());
    end.extend([0u8; 2]);
    out.extend(dir);
    out.extend(end);
    out
}

pub(crate) const GGUF_IDS: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12];

pub(crate) fn gguf_scalars() -> [crate::Meta; 11] {
    use crate::Meta;
    [
        Meta::U8(255),
        Meta::I8(-2),
        Meta::U16(9),
        Meta::I16(-10),
        Meta::U32(11),
        Meta::I32(-12),
        Meta::F32(1.5),
        Meta::Bool(true),
        Meta::U64(13),
        Meta::I64(-14),
        Meta::F64(2.5),
    ]
}

pub(crate) fn gguf_nested() -> crate::Meta {
    use crate::Meta;
    let inner = [vec![Meta::U16(7), Meta::U16(9)], vec![Meta::U16(11)]];
    Meta::Array(inner.map(Meta::Array).to_vec())
}

/// Sample GGUF bytes with every supported metadata and tensor type.
pub(crate) fn gguf_sample(alignment: u64) -> Vec<u8> {
    use crate::{GgufTensor, GgufType, Meta, write_gguf};
    let mut meta: Vec<(String, Meta)> = GGUF_IDS
        .iter()
        .zip(gguf_scalars())
        .map(|(ty, v)| (format!("t{ty}"), v))
        .collect();
    let hello = Meta::Str("hello".into());
    let ints = Meta::Array(vec![Meta::I32(1), Meta::I32(2)]);
    let align = match alignment {
        32 => Meta::U32(32),
        n => Meta::U64(n),
    };
    meta.extend([
        ("t8".into(), hello.clone()),
        ("strings".into(), Meta::Array(vec![hello])),
        ("integers".into(), ints),
        ("positive".into(), Meta::I64(3)),
        ("general.alignment".into(), align),
        ("empty".into(), Meta::Array(vec![])),
        ("nested".into(), gguf_nested()),
    ]);
    let floats = [1.25f32, -2.5].iter().flat_map(|f| f.to_le_bytes());
    let tensor = |name: &str, ty, count, bytes: Vec<u8>| GgufTensor {
        name: name.into(),
        ty,
        dims: vec![count],
        bytes,
    };
    let bf16 = bf16_bytes(&[1.5, -2.25]);
    let tensors = [
        tensor("f", GgufType::F32, 2, floats.collect()),
        tensor("h", GgufType::F16, 2, vec![0, 0x3c, 0, 0xc0]),
        tensor("b", GgufType::BF16, 2, bf16),
        tensor("q8", GgufType::Q8_0, 32, vec![23; 34]),
        tensor("q4", GgufType::Q4_0, 32, vec![45; 18]),
        tensor("rfp4", GgufType::Q4_0RocmFp4, 32, vec![12; 18]),
        tensor("rfp4f", GgufType::Q4_0RocmFp4Fast, 32, vec![34; 17]),
        tensor("rfp2", GgufType::Q2_0RocmFpX, 32, vec![56; 10]),
    ];
    write_gguf(&meta, &tensors)
}

/// Expected reader thread cap for `path`.
pub(crate) fn check_readers(path: &Path) -> usize {
    let file = std::fs::File::open(path).unwrap();
    let local = tessera_pagecache::is_local(&file);
    let want = tessera_pagecache::Disk::new(path, file).max_readers();
    assert!(!local || tessera_frontend_settings::read_threads().is_some() || want > 1);
    want
}

/// Over 8 MiB of deterministic f32 values for multi-threaded reads.
pub(crate) fn big_f32() -> Vec<f32> {
    (0..(2 << 20) + 17)
        .map(|i| (i % 1021) as f32 * 0.25)
        .collect()
}
