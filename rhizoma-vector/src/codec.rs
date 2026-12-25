//! Versioned, checksummed and compressed sidecar blobs (ADR-007: sidecar
//! formats refuse unknown versions loudly and verify their integrity).
//!
//! Layout: `magic (4 bytes) | version (u32 LE) | crc32 (u32 LE) | zlib payload`.
//! The CRC covers the compressed payload, so any bit flip is detected before
//! decompression. The crate stays pure: encode/decode operate on byte buffers
//! supplied by the caller, never on files.

use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};

use crate::error::{VectorError, VectorResult};

/// Size of the sidecar header (`magic` + `version` + `crc32`).
const HEADER_LEN: usize = 12;

/// CRC-32 (IEEE) checksum of a byte slice.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(bytes);
    crc.sum()
}

/// Wraps `payload` in a versioned header and a zlib-compressed body.
pub(crate) fn encode_blob(
    magic: &[u8; 4],
    version: u32,
    payload: &[u8],
) -> VectorResult<Vec<u8>> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(payload)
        .map_err(|error| VectorError::Compression(error.to_string()))?;
    let compressed = encoder
        .finish()
        .map_err(|error| VectorError::Compression(error.to_string()))?;
    let checksum = crc32(&compressed);
    let mut blob = Vec::with_capacity(HEADER_LEN + compressed.len());
    blob.extend_from_slice(magic);
    blob.extend_from_slice(&version.to_le_bytes());
    blob.extend_from_slice(&checksum.to_le_bytes());
    blob.extend_from_slice(&compressed);
    Ok(blob)
}

/// Validates header, version and checksum, then decompresses the payload.
pub(crate) fn decode_blob(
    magic: &[u8; 4],
    kind: &'static str,
    expected_version: u32,
    bytes: &[u8],
) -> VectorResult<Vec<u8>> {
    if bytes.len() < HEADER_LEN {
        return Err(VectorError::Corrupt {
            kind,
            reason: format!("truncated header: {} bytes", bytes.len()),
        });
    }
    if bytes.get(..4) != Some(magic.as_slice()) {
        return Err(VectorError::Corrupt {
            kind,
            reason: "bad magic".to_string(),
        });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != expected_version {
        return Err(VectorError::UnsupportedVersion {
            kind,
            found: version,
        });
    }
    let stored = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let compressed = &bytes[HEADER_LEN..];
    let actual = crc32(compressed);
    if actual != stored {
        return Err(VectorError::Corrupt {
            kind,
            reason: format!("checksum mismatch: stored {stored:#010x}, computed {actual:#010x}"),
        });
    }
    let mut decoder = ZlibDecoder::new(compressed);
    let mut payload = Vec::new();
    decoder
        .read_to_end(&mut payload)
        .map_err(|error| VectorError::Corrupt {
            kind,
            reason: format!("decompression failed: {error}"),
        })?;
    Ok(payload)
}

/// Serializes a payload to JSON bytes for a versioned sidecar.
pub(crate) fn to_json<T: serde::Serialize>(
    value: &T,
    kind: &'static str,
) -> VectorResult<Vec<u8>> {
    serde_json::to_vec(value)
        .map_err(|error| VectorError::InvalidInput(format!("cannot serialize {kind}: {error}")))
}

/// Parses a JSON payload, mapping syntax and shape errors to [`VectorError::Corrupt`].
pub(crate) fn from_json<T: serde::de::DeserializeOwned>(
    payload: &[u8],
    kind: &'static str,
) -> VectorResult<T> {
    serde_json::from_slice(payload).map_err(|error| VectorError::Corrupt {
        kind,
        reason: format!("invalid JSON payload: {error}"),
    })
}
