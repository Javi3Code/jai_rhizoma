//! Minimal deterministic zlib/DEFLATE decoder (RFC 1950 + RFC 1951).
//!
//! The audited `LocalStore` v2 format stores compressed content as a
//! `RZC1`-prefixed `zlib.compress` stream. The import layer must decode those
//! rows without adding a dependency outside the allowed edit surfaces, so this
//! module implements the full inflate algorithm (stored, fixed Huffman and
//! dynamic Huffman blocks) plus the Adler-32 trailer check. It never writes to,
//! and never depends on, the source file.

/// Decodes a zlib stream, verifying its header and Adler-32 checksum.
pub(crate) fn inflate_zlib(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("zlib stream is shorter than its header and trailer".to_string());
    }
    let cmf = input[0];
    let flg = input[1];
    if cmf & 0x0f != 8 {
        return Err(format!(
            "unsupported zlib compression method {}",
            cmf & 0x0f
        ));
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("invalid zlib header check bits".to_string());
    }
    if flg & 0x20 != 0 {
        return Err("preset-dictionary zlib streams are not supported".to_string());
    }

    let mut reader = BitReader::new(&input[2..]);
    let mut output: Vec<u8> = Vec::new();
    loop {
        let final_block = reader.read_bits(1)? == 1;
        let block_type = reader.read_bits(2)?;
        match block_type {
            0 => read_stored_block(&mut reader, &mut output)?,
            1 => {
                let (lit, dist) = fixed_tables();
                read_compressed_block(&mut reader, &lit, &dist, &mut output)?;
            }
            2 => {
                let (lit, dist) = read_dynamic_tables(&mut reader)?;
                read_compressed_block(&mut reader, &lit, &dist, &mut output)?;
            }
            _ => return Err("reserved DEFLATE block type".to_string()),
        }
        if final_block {
            break;
        }
    }

    // The stream ends at the next byte boundary followed by the 4-byte Adler-32.
    let remaining = reader.remaining();
    if remaining.len() != 4 {
        return Err("zlib trailer is not exactly four bytes".to_string());
    }
    let expected = u32::from_be_bytes([remaining[0], remaining[1], remaining[2], remaining[3]]);
    let actual = adler32(&output);
    if expected != actual {
        return Err(format!(
            "zlib checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
        ));
    }
    Ok(output)
}

struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
    bit_buffer: u32,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            position: 0,
            bit_buffer: 0,
            bit_count: 0,
        }
    }

    fn read_bits(&mut self, count: u32) -> Result<u32, String> {
        while self.bit_count < count {
            if self.position >= self.data.len() {
                return Err("unexpected end of DEFLATE stream".to_string());
            }
            self.bit_buffer |= u32::from(self.data[self.position]) << self.bit_count;
            self.position += 1;
            self.bit_count += 8;
        }
        let value = self.bit_buffer & ((1u32 << count) - 1);
        self.bit_buffer >>= count;
        self.bit_count -= count;
        Ok(value)
    }

    fn align_to_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buffer >>= drop;
        self.bit_count -= drop;
    }

    fn read_byte(&mut self) -> Result<u8, String> {
        if self.bit_count >= 8 {
            let value = (self.bit_buffer & 0xff) as u8;
            self.bit_buffer >>= 8;
            self.bit_count -= 8;
            Ok(value)
        } else {
            if self.position >= self.data.len() {
                return Err("unexpected end of DEFLATE stream".to_string());
            }
            let value = self.data[self.position];
            self.position += 1;
            Ok(value)
        }
    }

    /// Bytes still unread after the current stream position, byte-aligned.
    fn remaining(&mut self) -> &'a [u8] {
        self.align_to_byte();
        // Any whole bytes still buffered come first.
        debug_assert_eq!(self.bit_count, 0, "byte alignment leaves whole bits");
        &self.data[self.position..]
    }
}

fn read_stored_block(reader: &mut BitReader<'_>, output: &mut Vec<u8>) -> Result<(), String> {
    reader.align_to_byte();
    let low = u32::from(reader.read_byte()?);
    let high = u32::from(reader.read_byte()?);
    let length = low | (high << 8);
    let low_inv = u32::from(reader.read_byte()?);
    let high_inv = u32::from(reader.read_byte()?);
    let length_inv = low_inv | (high_inv << 8);
    if length != (!length_inv & 0xffff) {
        return Err("stored block length check failed".to_string());
    }
    for _ in 0..length {
        output.push(reader.read_byte()?);
    }
    Ok(())
}

struct Huffman {
    entries: Vec<(u16, u8, u16)>, // (code, length, symbol)
    max_length: u8,
}

impl Huffman {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let max_length = lengths.iter().copied().max().unwrap_or(0);
        if max_length == 0 {
            return Ok(Self {
                entries: Vec::new(),
                max_length: 0,
            });
        }
        if max_length > 15 {
            return Err("Huffman code length exceeds 15 bits".to_string());
        }
        let mut count = [0u32; 16];
        for &length in lengths {
            if length > 0 {
                count[length as usize] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let mut entries = Vec::new();
        for (symbol, &length) in lengths.iter().enumerate() {
            if length == 0 {
                continue;
            }
            let assigned = next_code[length as usize];
            next_code[length as usize] += 1;
            entries.push((assigned as u16, length, symbol as u16));
        }
        Ok(Self {
            entries,
            max_length,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        if self.max_length == 0 {
            return Err("attempt to decode from an empty Huffman table".to_string());
        }
        let mut code = 0u32;
        for length in 1..=self.max_length {
            code = (code << 1) | reader.read_bits(1)?;
            for &(entry_code, entry_length, symbol) in &self.entries {
                if entry_length == length && u32::from(entry_code) == code {
                    return Ok(symbol);
                }
            }
        }
        Err("invalid Huffman code in DEFLATE stream".to_string())
    }
}

fn fixed_tables() -> (Huffman, Huffman) {
    let mut lit_lengths = [0u8; 288];
    lit_lengths[0..144].fill(8);
    lit_lengths[144..256].fill(9);
    lit_lengths[256..280].fill(7);
    lit_lengths[280..288].fill(8);
    let dist_lengths = [5u8; 32];
    (
        Huffman::from_lengths(&lit_lengths).unwrap_or(Huffman {
            entries: Vec::new(),
            max_length: 0,
        }),
        Huffman::from_lengths(&dist_lengths).unwrap_or(Huffman {
            entries: Vec::new(),
            max_length: 0,
        }),
    )
}

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn read_dynamic_tables(reader: &mut BitReader<'_>) -> Result<(Huffman, Huffman), String> {
    let literal_count = reader.read_bits(5)? as usize + 257;
    let distance_count = reader.read_bits(5)? as usize + 1;
    let code_length_count = reader.read_bits(4)? as usize + 4;
    if literal_count > 286 || distance_count > 30 {
        return Err("dynamic Huffman table declares too many symbols".to_string());
    }

    let mut code_lengths = [0u8; 19];
    for &index in CODE_LENGTH_ORDER.iter().take(code_length_count) {
        code_lengths[index] = reader.read_bits(3)? as u8;
    }
    let code_length_table = Huffman::from_lengths(&code_lengths)?;

    let total = literal_count + distance_count;
    let mut lengths: Vec<u8> = Vec::with_capacity(total);
    while lengths.len() < total {
        let symbol = code_length_table.decode(reader)?;
        match symbol {
            0..=15 => lengths.push(symbol as u8),
            16 => {
                let previous = *lengths
                    .last()
                    .ok_or_else(|| "repeat code without a previous length".to_string())?;
                let repeat = reader.read_bits(2)? as usize + 3;
                lengths.extend(std::iter::repeat_n(previous, repeat));
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            other => return Err(format!("invalid code-length symbol {other}")),
        }
        if lengths.len() > total {
            return Err("code-length repeat overruns the table".to_string());
        }
    }

    let literal_table = Huffman::from_lengths(&lengths[..literal_count])?;
    let distance_table = Huffman::from_lengths(&lengths[literal_count..])?;
    Ok((literal_table, distance_table))
}

fn read_compressed_block(
    reader: &mut BitReader<'_>,
    literal_table: &Huffman,
    distance_table: &Huffman,
    output: &mut Vec<u8>,
) -> Result<(), String> {
    loop {
        let symbol = literal_table.decode(reader)?;
        match symbol {
            0..=255 => output.push(symbol as u8),
            256 => return Ok(()),
            257..=285 => {
                let index = (symbol - 257) as usize;
                let length =
                    u32::from(LENGTH_BASE[index]) + reader.read_bits(LENGTH_EXTRA[index])?;
                let distance_symbol = distance_table.decode(reader)? as usize;
                if distance_symbol >= DIST_BASE.len() {
                    return Err(format!("invalid distance code {distance_symbol}"));
                }
                let distance = u32::from(DIST_BASE[distance_symbol])
                    + reader.read_bits(DIST_EXTRA[distance_symbol])?;
                copy_match(output, length as usize, distance as usize)?;
            }
            other => return Err(format!("invalid literal/length symbol {other}")),
        }
    }
}

fn copy_match(output: &mut Vec<u8>, length: usize, distance: usize) -> Result<(), String> {
    if distance == 0 || distance > output.len() {
        return Err("DEFLATE back-reference points before the output start".to_string());
    }
    for _ in 0..length {
        let index = output.len() - distance;
        let byte = output[index];
        output.push(byte);
    }
    Ok(())
}

fn adler32(data: &[u8]) -> u32 {
    const MODULO: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MODULO;
        b = (b + a) % MODULO;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `zlib.compress(b"compressed v2 memory about deployments")`.
    const SAMPLE: &[u8] = &[
        120, 156, 75, 206, 207, 45, 40, 74, 45, 46, 78, 77, 81, 40, 51, 82, 200, 77, 205, 205, 47,
        170, 84, 72, 76, 202, 47, 45, 81, 72, 73, 45, 200, 201, 175, 204, 77, 205, 43, 41, 6, 0,
        27, 230, 14, 198,
    ];

    #[test]
    fn inflates_a_zlib_stream_written_by_python() {
        let decoded = inflate_zlib(SAMPLE).expect("inflate sample");
        assert_eq!(decoded, b"compressed v2 memory about deployments");
    }

    #[test]
    fn rejects_a_damaged_stream() {
        let mut damaged = SAMPLE.to_vec();
        let last = damaged.len() - 1;
        damaged[last] ^= 0xff;
        let error = inflate_zlib(&damaged).expect_err("checksum mismatch must fail");
        assert!(
            error.contains("checksum mismatch"),
            "unexpected error: {error}"
        );

        let error = inflate_zlib(&[1, 2]).expect_err("short stream must fail");
        assert!(
            error.contains("shorter than its header"),
            "unexpected error: {error}"
        );
    }
}
