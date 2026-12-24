//! A few numbers computed at once. For WASM the compiler does so by itself only in long loops, not in the short ones
//! over four neighbouring values, and those take most of the time where pictures are resized.
//!
//! Each operation is that of the single numbers, so the results are the same with and without SIMD.
use std::ops::{Add, Mul, Sub};

#[cfg(target_arch = "wasm32")]
mod lanes {
    use core::arch::wasm32::*;
    use std::mem::transmute;

    pub type F32s = v128;
    pub type I32s = v128;

    // The transmutes only see 16 or 4 plain bytes as another type of the same size.
    pub fn floats(v: [f32; 4]) -> F32s {
        unsafe { transmute(v) }
    }
    pub fn to_floats(v: F32s) -> [f32; 4] {
        unsafe { transmute(v) }
    }
    pub fn ints(v: [i32; 4]) -> I32s {
        unsafe { transmute(v) }
    }
    pub fn to_ints(v: I32s) -> [i32; 4] {
        unsafe { transmute(v) }
    }
    pub fn widen(v: [u8; 4]) -> I32s {
        let bytes = u32x4(u32::from_le_bytes(v), 0, 0, 0);
        u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(bytes))
    }
    pub use core::arch::wasm32::{
        f32x4_add as add_floats, f32x4_convert_i32x4 as to_float, f32x4_mul as multiply_floats,
        f32x4_sub as subtract_floats, i32x4_add as add_ints, i32x4_mul as multiply_ints,
    };
}

#[cfg(not(target_arch = "wasm32"))]
mod lanes {
    use std::array::from_fn;

    pub type F32s = [f32; 4];
    pub type I32s = [i32; 4];

    pub fn floats(v: [f32; 4]) -> F32s {
        v
    }
    pub fn to_floats(v: F32s) -> [f32; 4] {
        v
    }
    pub fn ints(v: [i32; 4]) -> I32s {
        v
    }
    pub fn to_ints(v: I32s) -> [i32; 4] {
        v
    }
    pub fn widen(v: [u8; 4]) -> I32s {
        v.map(|v| v as i32)
    }
    pub fn to_float(v: I32s) -> F32s {
        v.map(|v| v as f32)
    }
    pub fn add_floats(a: F32s, b: F32s) -> F32s {
        from_fn(|i| a[i] + b[i])
    }
    pub fn subtract_floats(a: F32s, b: F32s) -> F32s {
        from_fn(|i| a[i] - b[i])
    }
    pub fn multiply_floats(a: F32s, b: F32s) -> F32s {
        from_fn(|i| a[i] * b[i])
    }
    pub fn add_ints(a: I32s, b: I32s) -> I32s {
        from_fn(|i| a[i].wrapping_add(b[i]))
    }
    pub fn multiply_ints(a: I32s, b: I32s) -> I32s {
        from_fn(|i| a[i].wrapping_mul(b[i]))
    }
}

/// Four numbers in single precision.
#[derive(Clone, Copy)]
pub(crate) struct F32x4(lanes::F32s);

/// Four whole numbers. Sums and products must fit 32 bits.
#[derive(Clone, Copy)]
pub(crate) struct I32x4(lanes::I32s);

impl F32x4 {
    pub fn all(v: f32) -> Self {
        Self::new([v; 4])
    }
    pub fn new(v: [f32; 4]) -> Self {
        F32x4(lanes::floats(v))
    }
    pub fn from_bytes(v: [u8; 4]) -> Self {
        F32x4(lanes::to_float(lanes::widen(v)))
    }
    pub fn values(self) -> [f32; 4] {
        lanes::to_floats(self.0)
    }
}

impl I32x4 {
    pub fn new(v: [i32; 4]) -> Self {
        I32x4(lanes::ints(v))
    }
    pub fn all(v: i32) -> Self {
        Self::new([v; 4])
    }
    pub fn from_bytes(v: [u8; 4]) -> Self {
        I32x4(lanes::widen(v))
    }
    pub fn values(self) -> [i32; 4] {
        lanes::to_ints(self.0)
    }
}

impl Add for F32x4 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        F32x4(lanes::add_floats(self.0, other.0))
    }
}

impl Sub for F32x4 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        F32x4(lanes::subtract_floats(self.0, other.0))
    }
}

impl Mul for F32x4 {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        F32x4(lanes::multiply_floats(self.0, other.0))
    }
}

impl Add for I32x4 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        I32x4(lanes::add_ints(self.0, other.0))
    }
}

impl Mul for I32x4 {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        I32x4(lanes::multiply_ints(self.0, other.0))
    }
}

/// `N` values of a slice from `at` on.
pub(crate) fn load<T: Copy, const N: usize>(values: &[T], at: usize) -> [T; N] {
    *values[at..].first_chunk().unwrap()
}
