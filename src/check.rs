//! Structural check of a CRFsuite model file.
//!
//! `crfs` indexes into the model with offsets read from the file and does not check most of them, so a
//! truncated or damaged model can make it panic or loop forever. [`check`] verifies every offset, index
//! and hash table that `crfs` follows while loading and tagging.

/// Size of the file header.
const HEADER: usize = 48;
/// Size of a CQDB header plus its 256 table references.
const CQDB_MIN: usize = 24 + 256 * 8;
/// Upper bound on the number of labels; far above the number [`crate::Label`] has.
const MAX_LABELS: usize = 256;

type Result<T> = std::result::Result<T, String>;

fn u32_at(buf: &[u8], at: usize) -> Result<usize> {
    at.checked_add(4)
        .and_then(|end| buf.get(at..end))
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map(|b| u32::from_le_bytes(b) as usize)
        .ok_or_else(|| "offset out of range (truncated model?)".to_owned())
}

/// `count` records of `size` bytes starting at `start` must lie inside the buffer.
fn region(buf: &[u8], start: usize, count: usize, size: usize) -> Result<()> {
    count
        .checked_mul(size)
        .and_then(|n| n.checked_add(start))
        .filter(|&end| end <= buf.len())
        .map(|_| ())
        .ok_or_else(|| "section out of range (truncated model?)".to_owned())
}

/// A string-to-id database starting at `start`; every id a lookup can return must be below `ids`.
fn cqdb(buf: &[u8], start: usize, ids: usize) -> Result<()> {
    let db = buf
        .get(start..)
        .filter(|db| db.len() >= CQDB_MIN && db.starts_with(b"CQDB"))
        .ok_or("bad string table")?;
    let mut total = 0usize;
    for i in 0..256 {
        let offset = u32_at(db, 24 + i * 8)?;
        let num = u32_at(db, 28 + i * 8)?;
        if offset == 0 {
            if num != 0 {
                return Err("bad string table".to_owned());
            }
            continue;
        }
        region(db, offset, num, 8)?;
        total = total.saturating_add(num.saturating_mul(8));
        if total > db.len() {
            return Err("string table buckets overlap".to_owned());
        }
        let mut empty = num == 0;
        for k in 0..num {
            let record = u32_at(db, offset + k * 8 + 4)?;
            if record == 0 {
                empty = true;
            } else if u32_at(db, record).is_ok_and(|id| id >= ids) {
                return Err("string table id out of range".to_owned());
            }
        }
        // A lookup probes until it finds an empty bucket.
        if !empty {
            return Err("string table without an empty bucket".to_owned());
        }
    }
    Ok(())
}

/// The per-label or per-attribute lists of feature ids.
fn refs(
    buf: &[u8],
    start: usize,
    entries: usize,
    num_features: usize,
    mut ok: impl FnMut(usize) -> Result<bool>,
) -> Result<()> {
    region(buf, start, 1, 12)?;
    region(buf, start + 12, entries, 4)?;
    let mut total = 0usize;
    for i in 0..entries {
        let offset = u32_at(buf, start + 12 + i * 4)?;
        let n = u32_at(buf, offset)?;
        // Each feature is listed once, which also bounds the work spent here.
        total = total.saturating_add(n);
        if total > num_features {
            return Err("more feature references than features".to_owned());
        }
        region(buf, offset + 4, n, 4)?;
        for k in 0..n {
            let fid = u32_at(buf, offset + 4 + k * 4)?;
            if fid >= num_features || !ok(fid)? {
                return Err("bad feature reference".to_owned());
            }
        }
    }
    Ok(())
}

pub(crate) fn check(buf: &[u8]) -> Result<()> {
    if buf.len() <= HEADER {
        return Err("too short".to_owned());
    }
    if !buf.starts_with(b"lCRF") || buf.get(8..12) != Some(b"FOMC") || u32_at(buf, 12)? != 100 {
        return Err("not a CRFsuite model".to_owned());
    }
    if u32_at(buf, 4)? != buf.len() {
        return Err("file size differs from the size in the header (truncated model?)".to_owned());
    }
    let num_labels = u32_at(buf, 20)?;
    let num_attrs = u32_at(buf, 24)?;
    let off_features = u32_at(buf, 28)?;
    let off_labels = u32_at(buf, 32)?;
    let off_attrs = u32_at(buf, 36)?;
    let off_label_refs = u32_at(buf, 40)?;
    let off_attr_refs = u32_at(buf, 44)?;
    if num_labels == 0 || num_labels > MAX_LABELS {
        return Err("bad number of labels".to_owned());
    }

    region(buf, off_features, 1, 12)?;
    let num_features = u32_at(buf, off_features + 8)?;
    region(buf, off_features + 12, num_features, 20)?;
    // (type, source, target) of a feature already known to be in range.
    let feature = |fid: usize| -> Result<(usize, usize, usize)> {
        let at = off_features + 12 + fid * 20;
        Ok((u32_at(buf, at)?, u32_at(buf, at + 4)?, u32_at(buf, at + 8)?))
    };
    for fid in 0..num_features {
        let (kind, source, target) = feature(fid)?;
        let sources = match kind {
            0 => num_attrs,
            1 => num_labels,
            _ => return Err("bad feature type".to_owned()),
        };
        let at = off_features + 12 + fid * 20 + 12;
        let weight = buf
            .get(at..at + 8)
            .and_then(|b| <[u8; 8]>::try_from(b).ok())
            .map(f64::from_le_bytes);
        if source >= sources || target >= num_labels || !weight.is_some_and(f64::is_finite) {
            return Err("bad feature".to_owned());
        }
    }

    cqdb(buf, off_labels, num_labels)?;
    cqdb(buf, off_attrs, num_attrs)?;
    refs(buf, off_label_refs, num_labels, num_features, |fid| {
        Ok(feature(fid)?.0 == 1)
    })?;
    refs(buf, off_attr_refs, num_attrs, num_features, |fid| {
        Ok(feature(fid)?.0 == 0)
    })
}
