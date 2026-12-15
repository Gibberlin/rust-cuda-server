/// Supported tensor storage types matching ggml_type in ggml/include/ggml.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q4K => 144,
        }
    }

    pub fn row_bytes(self, n_elem: usize) -> usize {
        let bs = self.block_size();
        assert!(n_elem % bs == 0, "element count {n_elem} not divisible by block size {bs}");
        (n_elem / bs) * self.type_size()
    }
}

pub const QK4_0: usize = 32;
pub const QK8_0: usize = 32;

/// Matches block_q4_0 in ggml/src/ggml-common.h (2 + 16 = 18 bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; QK4_0 / 2],
}

/// Matches block_q8_0 in ggml/src/ggml-common.h (2 + 32 = 34 bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 18);
const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

/// IEEE 754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa.
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << (shift + 1)) & 0x03FF;
            let norm_exp = (127 - 14 - shift) << 23;
            sign | norm_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let f_exp = ((exp as u32) + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(bits)
}

/// IEEE 754 binary32 -> binary16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - half_exp + 13);
        return sign | (shifted as u16);
    }
    let rounded = (mant + 0x1000) >> 13;
    if rounded == 0x0400 {
        return sign | (((half_exp as u16) + 1) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded as u16)
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) {
    assert_eq!(dst.len() % QK4_0, 0);
    let n_blocks = dst.len() / QK4_0;
    assert!(src.len() >= n_blocks * 18);

    for b in 0..n_blocks {
        let block_ptr = unsafe { &*(src.as_ptr().add(b * 18) as *const BlockQ4_0) };
        let d = f16_to_f32(block_ptr.d);
        let out = &mut dst[b * QK4_0..(b + 1) * QK4_0];
        for j in 0..16 {
            let byte = block_ptr.qs[j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            out[j] = (lo as f32) * d;
            out[j + 16] = (hi as f32) * d;
        }
    }
}

pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    assert_eq!(dst.len() % QK8_0, 0);
    let n_blocks = dst.len() / QK8_0;
    assert!(src.len() >= n_blocks * 34);

    for b in 0..n_blocks {
        let block_ptr = unsafe { &*(src.as_ptr().add(b * 34) as *const BlockQ8_0) };
        let d = f16_to_f32(block_ptr.d);
        let out = &mut dst[b * QK8_0..(b + 1) * QK8_0];
        for j in 0..QK8_0 {
            out[j] = (block_ptr.qs[j] as f32) * d;
        }
    }
}
