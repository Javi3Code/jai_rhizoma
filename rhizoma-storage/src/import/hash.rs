//! Deterministic hashing for the import layer.
//!
//! BLAKE2b (RFC 7693) is implemented here so the import layer derives record
//! ids exactly like the audited Python adapter
//! (`hashlib.blake2b(content.encode("utf-8"), digest_size=8).hexdigest()`)
//! without pulling in a dependency outside the allowed edit surfaces, and
//! source fingerprints use the same stable hash.

const IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

/// BLAKE2b of `data` with an unkeyed digest of `out_len` bytes (1..=64).
pub(crate) fn blake2b(data: &[u8], out_len: usize) -> Vec<u8> {
    let out_len = out_len.clamp(1, 64);
    let mut state = IV;
    state[0] ^= 0x0101_0000 ^ (out_len as u64);

    let mut offset = 0usize;
    let mut counter = 0u64;
    while offset + 128 < data.len() {
        counter += 128;
        let block = &data[offset..offset + 128];
        compress(&mut state, block, counter, false);
        offset += 128;
    }
    // Final block: whatever remains (possibly empty), zero-padded.
    let mut last = [0u8; 128];
    let remaining = data.len().saturating_sub(offset);
    last[..remaining].copy_from_slice(&data[offset..]);
    counter += remaining as u64;
    compress(&mut state, &last, counter, true);

    let mut digest = Vec::with_capacity(out_len);
    for word in state {
        digest.extend_from_slice(&word.to_le_bytes());
        if digest.len() >= out_len {
            break;
        }
    }
    digest.truncate(out_len);
    digest
}

fn compress(state: &mut [u64; 8], block: &[u8], counter: u64, last: bool) {
    let mut message = [0u64; 16];
    for (index, chunk) in block.chunks_exact(8).enumerate() {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(chunk);
        message[index] = u64::from_le_bytes(bytes);
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(state);
    v[8..].copy_from_slice(&IV);
    v[12] ^= counter;
    if last {
        v[14] = !v[14];
    }

    for s in SIGMA {
        mix(&mut v, 0, 4, 8, 12, message[s[0]], message[s[1]]);
        mix(&mut v, 1, 5, 9, 13, message[s[2]], message[s[3]]);
        mix(&mut v, 2, 6, 10, 14, message[s[4]], message[s[5]]);
        mix(&mut v, 3, 7, 11, 15, message[s[6]], message[s[7]]);
        mix(&mut v, 0, 5, 10, 15, message[s[8]], message[s[9]]);
        mix(&mut v, 1, 6, 11, 12, message[s[10]], message[s[11]]);
        mix(&mut v, 2, 7, 8, 13, message[s[12]], message[s[13]]);
        mix(&mut v, 3, 4, 9, 14, message[s[14]], message[s[15]]);
    }

    for index in 0..8 {
        state[index] ^= v[index] ^ v[index + 8];
    }
}

fn mix(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

/// Lowercase hexadecimal encoding.
pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Stable 128-bit hex fingerprint of arbitrary bytes.
pub(crate) fn fingerprint_bytes(data: &[u8]) -> String {
    hex(&blake2b(data, 16))
}

/// The audited derived-id rule: `migration-<blake2b(content, digest_size=8)>`.
pub(crate) fn derive_id(content: &str) -> String {
    format!("migration-{}", hex(&blake2b(content.as_bytes(), 8)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b_matches_python_hashlib_vectors() {
        // hashlib.blake2b(b"hello", digest_size=8).hexdigest()
        assert_eq!(hex(&blake2b(b"hello", 8)), "a7b6eda801e5347d");
        // hashlib.blake2b(b"", digest_size=8).hexdigest()
        assert_eq!(hex(&blake2b(b"", 8)), "e4a6a0577479b2b4");
        assert_eq!(derive_id("alias body"), "migration-9caffc01a22bef18");
    }

    #[test]
    fn blake2b_handles_multi_block_inputs() {
        let data: Vec<u8> = (0..=255u8).cycle().take(1_000).collect();
        let digest = blake2b(&data, 16);
        assert_eq!(digest.len(), 16);
        assert_eq!(fingerprint_bytes(b"same"), fingerprint_bytes(b"same"));
        assert_ne!(fingerprint_bytes(b"same"), fingerprint_bytes(b"other"));
    }
}
