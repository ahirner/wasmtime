use super::{Type, Val};
use crate::prelude::*;
use alloc::sync::Arc;
use bytes::{Buf, Bytes};

/// An immutable buffer representing a component list in canonical ABI layout.
///
/// Elements may be integers, floats or padding-free records, tuples and
/// fixed-length lists of these types. All bit patterns must be valid. This
/// excludes, for example, booleans, characters, pointers and handles.
///
/// A packed list can be passed anywhere a [`Val::List`] of the same element
/// type is accepted, including inside other values. Lowering copies its bytes
/// into guest memory in one operation. Cloning shares the host buffer.
///
/// To also receive packed lists, enable
/// [`Config::component_model_packed_lists`](crate::Config::component_model_packed_lists).
///
/// ```
/// use wasmtime::component::{PackedList, Type, Val};
///
/// let buffer = vec![1u8, 2, 3, 4];
/// let list = PackedList::new(Type::U16, buffer)?;
/// assert_eq!(list.iter().collect::<Vec<_>>(), [Val::U16(513), Val::U16(1027)]);
/// # Ok::<(), wasmtime::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PackedList {
    element: Arc<Type>,
    bytes: Bytes,
}

impl PackedList {
    /// Takes ownership of little-endian canonical ABI bytes.
    ///
    /// A `Vec<u8>` moves its allocation into the list. Use [`Bytes::from_owner`]
    /// to share another allocation with a stable owner. Returns an error for
    /// unsupported element types or a partial element.
    pub fn new(element: Type, bytes: impl Into<Bytes>) -> Result<Self> {
        let Some(size) = element.packed_size() else {
            bail!("unsupported packed list element type: {element:?}")
        };
        let bytes = bytes.into();
        ensure!(
            bytes.len().is_multiple_of(size),
            "incomplete packed list element"
        );
        Ok(Self::from_validated(element, bytes))
    }

    pub(super) fn from_validated(element: Type, bytes: Bytes) -> Self {
        Self {
            element: Arc::new(element),
            bytes,
        }
    }

    /// The component type of each element.
    pub fn element_type(&self) -> &Type {
        &self.element
    }

    /// Returns the canonical ABI bytes without expanding the elements.
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// Moves out the backing buffer.
    pub fn into_bytes(self) -> Bytes {
        self.bytes
    }

    /// Expands individual elements on demand, without building a `Vec<Val>`.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Val> + Clone + '_ {
        let size = self.element.packed_size().unwrap();
        self.bytes
            .chunks_exact(size)
            .map(|mut bytes| unpack(&self.element, &mut bytes))
    }
}

// Validation excludes padding and partial elements, so fields are adjacent.
fn unpack(ty: &Type, bytes: &mut &[u8]) -> Val {
    match ty {
        Type::S8 => Val::S8(bytes.get_i8()),
        Type::U8 => Val::U8(bytes.get_u8()),
        Type::S16 => Val::S16(bytes.get_i16_le()),
        Type::U16 => Val::U16(bytes.get_u16_le()),
        Type::S32 => Val::S32(bytes.get_i32_le()),
        Type::U32 => Val::U32(bytes.get_u32_le()),
        Type::S64 => Val::S64(bytes.get_i64_le()),
        Type::U64 => Val::U64(bytes.get_u64_le()),
        Type::Float32 => Val::Float32(bytes.get_f32_le()),
        Type::Float64 => Val::Float64(bytes.get_f64_le()),
        Type::Tuple(t) => Val::Tuple(t.types().map(|ty| unpack(&ty, bytes)).collect()),
        Type::Record(r) => Val::Record(
            r.fields()
                .map(|f| (f.name.to_string(), unpack(&f.ty, bytes)))
                .collect(),
        ),
        Type::FixedLengthList(l) => {
            Val::FixedLengthList((0..l.len()).map(|_| unpack(&l.ty(), bytes)).collect())
        }
        _ => unreachable!(),
    }
}
