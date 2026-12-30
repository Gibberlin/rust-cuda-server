use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::Path;

use crate::mmap::MmapFile;
use crate::quant::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    Array(Vec<MetadataValue>),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::Uint32(v) => Some(v),
            Self::Int32(v) if v >= 0 => Some(v as u32),
            Self::Uint64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u32().map(|v| v as usize)
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float32(v) => Some(v),
            Self::Float64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::Uint8(v) => Some(v != 0),
            Self::Int8(v) => Some(v != 0),
            Self::Uint32(v) => Some(v != 0),
            Self::Int32(v) => Some(v != 0),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: usize,
    pub n_bytes: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().copied().product()
    }
}

#[derive(Debug)]
pub struct GgufError(pub String);

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GGUF error: {}", self.0)
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self(e.to_string())
    }
}

pub struct GgufFile {
    mmap: MmapFile,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_bytes();
        let mut cursor = Cursor::new(bytes);

        let magic = cursor.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError("invalid GGUF magic".into()));
        }
        let version = cursor.read_u32()?;
        if version != 3 {
            return Err(GgufError(format!("unsupported GGUF version {version} (expected 3)")));
        }

        let n_tensors_u64 = cursor.read_u64()?;
        let n_kv_u64 = cursor.read_u64()?;
        let n_tensors = usize::try_from(n_tensors_u64)
            .map_err(|_| GgufError("tensor count overflows usize".into()))?;
        let n_kv = usize::try_from(n_kv_u64)
            .map_err(|_| GgufError("metadata count overflows usize".into()))?;
        if n_tensors > 1_000_000 || n_kv > 1_000_000 {
            return Err(GgufError("GGUF header count exceeds safety limit".into()));
        }

        let mut metadata = HashMap::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let key = cursor.read_string()?;
            let val_type = cursor.read_u32()?;
            let val = read_metadata_value(&mut cursor, val_type, 0)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 65536 {
            return Err(GgufError(format!("invalid GGUF alignment {alignment}")));
        }

        let mut tensors = HashMap::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            if n_dims > 8 {
                return Err(GgufError(format!("too many dimensions ({n_dims}) for tensor {name}")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(cursor.read_u64()?)
                    .map_err(|_| GgufError(format!("dimension overflows usize for {name}")))?;
                dims.push(d);
            }
            let type_id = cursor.read_u32()?;
            let ggml_type = GgmlType::from_u32(type_id)
                .ok_or_else(|| GgufError(format!("unsupported tensor type {type_id} for {name}")))?;
            let offset = usize::try_from(cursor.read_u64()?)
                .map_err(|_| GgufError(format!("tensor offset overflows usize for {name}")))?;

            let mut n_elem: usize = 1;
            for &d in &dims {
                n_elem = n_elem
                    .checked_mul(d)
                    .ok_or_else(|| GgufError(format!("element count overflow for {name}")))?;
            }
            let n_bytes = if dims.is_empty() {
                0
            } else {
                let ne0 = dims[0];
                if ne0 == 0 {
                    0
                } else {
                    let rows = n_elem / ne0;
                    let rb = ggml_type.row_bytes(ne0).map_err(GgufError)?;
                    rows.checked_mul(rb)
                        .ok_or_else(|| GgufError(format!("tensor byte size overflow for {name}")))?
                }
            };

            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    n_bytes,
                },
            );
        }

        let pos = cursor.pos;
        let data_offset = align_up(pos, alignment)?;
        if data_offset > bytes.len() && n_tensors > 0 {
            return Err(GgufError("GGUF truncated before tensor data".into()));
        }

        Ok(Self {
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8], GgufError> {
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| GgufError(format!("tensor {} offset overflow", info.name)))?;
        let end = start
            .checked_add(info.n_bytes)
            .ok_or_else(|| GgufError(format!("tensor {} end offset overflow", info.name)))?;
        let bytes = self.mmap.as_bytes();
        bytes
            .get(start..end)
            .ok_or_else(|| GgufError(format!("tensor {} out of file bounds", info.name)))
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }
}

#[inline]
fn align_up(offset: usize, alignment: usize) -> Result<usize, GgufError> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| GgufError("alignment offset overflow".into()))
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or_else(|| GgufError("offset overflow".into()))?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| GgufError("unexpected EOF".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| GgufError("string length overflows usize".into()))?;
        let bytes = self.read_exact(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| GgufError("invalid UTF-8 string".into()))
    }
}

fn read_metadata_value(c: &mut Cursor<'_>, ty: u32, depth: usize) -> Result<MetadataValue, GgufError> {
    if depth > 16 {
        return Err(GgufError("GGUF metadata nesting depth exceeded".into()));
    }
    match ty {
        0 => Ok(MetadataValue::Uint8(c.read_u8()?)),
        1 => Ok(MetadataValue::Int8(c.read_u8()? as i8)),
        2 => Ok(MetadataValue::Uint16(c.read_u16()?)),
        3 => Ok(MetadataValue::Int16(c.read_u16()? as i16)),
        4 => Ok(MetadataValue::Uint32(c.read_u32()?)),
        5 => Ok(MetadataValue::Int32(c.read_u32()? as i32)),
        6 => Ok(MetadataValue::Float32(f32::from_bits(c.read_u32()?))),
        7 => Ok(MetadataValue::Bool(c.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(c.read_string()?)),
        9 => {
            let elem_ty = c.read_u32()?;
            let len_u64 = c.read_u64()?;
            let len = usize::try_from(len_u64)
                .map_err(|_| GgufError("array length overflows usize".into()))?;
            if len > 10_000_000 {
                return Err(GgufError(format!("GGUF array length {len} exceeds safety limit")));
            }
            let mut items = Vec::with_capacity(len.min(65536));
            for _ in 0..len {
                items.push(read_metadata_value(c, elem_ty, depth + 1)?);
            }
            Ok(MetadataValue::Array(items))
        }
        10 => Ok(MetadataValue::Uint64(c.read_u64()?)),
        11 => Ok(MetadataValue::Int64(c.read_u64()? as i64)),
        12 => Ok(MetadataValue::Float64(f64::from_bits(c.read_u64()?))),
        _ => Err(GgufError(format!("unknown GGUF metadata type {ty}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    #[test]
    fn gguf_guards_and_quant_row_bytes() {
        assert_eq!(align_up(33, 32).unwrap(), 64);
        assert!(align_up(usize::MAX, 32).is_err());

        let mut c = Cursor::new(&[0u8; 8]);
        assert!(read_metadata_value(&mut c, 0, 17).is_err());

        assert_eq!(GgmlType::Q4_0.row_bytes(32).unwrap(), 18);
        assert!(GgmlType::Q4_0.row_bytes(33).is_err());
    }
}
