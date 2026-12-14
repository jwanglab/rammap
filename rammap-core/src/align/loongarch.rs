//! LoongArch LSX (128-bit) / LASX (256-bit) compatibility layer.
//!
//! Maps the SSE and AVX2 intrinsic names used by the DP and chaining kernels to
//! LSX and LASX, so those kernels are instantiated for LoongArch without touching
//! their bodies (the WASM layer in `dp/common.rs` does the same for SIMD128).
//!
//! Only what the kernels use is provided, and some operations are narrower than on
//! x86; each such case is documented on the function.

#![allow(non_camel_case_types)]

use core::arch::loongarch64::*;

pub type __m128i = m128i;
pub type __m128 = m128;
pub type __m256i = m256i;
pub type __m256 = m256;

/// Defines `#[target_feature]` wrappers, so they inline into the kernels. As in
/// `core::arch`, only those that access memory are `unsafe`.
macro_rules! wrap {
    ($feat:tt:) => {};
    ($feat:tt: $(#[$attr:meta])* fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block $($rest:tt)*) => {
        $(#[$attr])*
        #[target_feature(enable = $feat)]
        #[inline]
        pub fn $name($($arg: $ty),*) $(-> $ret)? $body
        wrap! { $feat: $($rest)* }
    };
    ($feat:tt: $(#[$attr:meta])* unsafe fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block $($rest:tt)*) => {
        $(#[$attr])*
        #[target_feature(enable = $feat)]
        #[inline]
        pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? { unsafe { $body } }
        wrap! { $feat: $($rest)* }
    };
}

// ============================================================================
// LSX (SSE names)
// ============================================================================

wrap! { "lsx":
    // --- Load / Store (LSX has no alignment requirement) ---
    unsafe fn _mm_loadu_si128(p: *const __m128i) -> __m128i { lsx_vld::<0>(p.cast()) }
    unsafe fn _mm_load_si128(p: *const __m128i) -> __m128i { lsx_vld::<0>(p.cast()) }
    unsafe fn _mm_storeu_si128(p: *mut __m128i, v: __m128i) { lsx_vst::<0>(v, p.cast()) }
    unsafe fn _mm_store_si128(p: *mut __m128i, v: __m128i) { lsx_vst::<0>(v, p.cast()) }

    // --- Broadcast / Init ---
    fn _mm_setzero_si128() -> __m128i { lsx_vldi::<0>() }
    fn _mm_set1_epi8(v: i8) -> __m128i { lsx_vreplgr2vr_b(v as i32) }
    fn _mm_set1_epi16(v: i16) -> __m128i { lsx_vreplgr2vr_h(v as i32) }
    fn _mm_set1_epi32(v: i32) -> __m128i { lsx_vreplgr2vr_w(v) }
    fn _mm_set1_ps(v: f32) -> __m128 { _mm_castsi128_ps(_mm_set1_epi32(v.to_bits() as i32)) }
    fn _mm_setr_epi32(e0: i32, e1: i32, e2: i32, e3: i32) -> __m128i {
        unsafe { core::mem::transmute::<[i32; 4], __m128i>([e0, e1, e2, e3]) }
    }
    fn sse2_insert_byte0(vec: __m128i, val: u8) -> __m128i { lsx_vinsgr2vr_b::<0>(vec, val as i32) }

    // --- i8 / u8 ---
    fn _mm_add_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vadd_b(a, b) }
    fn _mm_sub_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vsub_b(a, b) }
    fn _mm_cmpeq_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vseq_b(a, b) }
    fn _mm_cmpgt_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vslt_b(b, a) }
    fn _mm_max_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vmax_b(a, b) }
    fn _mm_min_epi8(a: __m128i, b: __m128i) -> __m128i { lsx_vmin_b(a, b) }
    fn _mm_max_epu8(a: __m128i, b: __m128i) -> __m128i { lsx_vmax_bu(a, b) }
    fn _mm_min_epu8(a: __m128i, b: __m128i) -> __m128i { lsx_vmin_bu(a, b) }
    fn _mm_movemask_epi8(a: __m128i) -> i32 { lsx_vpickve2gr_hu::<0>(lsx_vmskltz_b(a)) as i32 }

    // --- i16 ---
    fn _mm_adds_epi16(a: __m128i, b: __m128i) -> __m128i { lsx_vsadd_h(a, b) }
    fn _mm_subs_epu16(a: __m128i, b: __m128i) -> __m128i { lsx_vssub_hu(a, b) }
    fn _mm_max_epi16(a: __m128i, b: __m128i) -> __m128i { lsx_vmax_h(a, b) }
    fn _mm_cmpgt_epi16(a: __m128i, b: __m128i) -> __m128i { lsx_vslt_h(b, a) }
    /// Lane 0 only.
    fn _mm_extract_epi16(a: __m128i, imm8: i32) -> i32 {
        debug_assert_eq!(imm8, 0);
        lsx_vpickve2gr_hu::<0>(a) as i32
    }

    // --- i32 ---
    fn _mm_add_epi32(a: __m128i, b: __m128i) -> __m128i { lsx_vadd_w(a, b) }
    fn _mm_sub_epi32(a: __m128i, b: __m128i) -> __m128i { lsx_vsub_w(a, b) }
    fn _mm_cmpeq_epi32(a: __m128i, b: __m128i) -> __m128i { lsx_vseq_w(a, b) }
    fn _mm_cmpgt_epi32(a: __m128i, b: __m128i) -> __m128i { lsx_vslt_w(b, a) }
    fn _mm_srli_epi32(a: __m128i, imm8: i32) -> __m128i { lsx_vsrl_w(a, _mm_set1_epi32(imm8)) }
    fn sse2_min_epi32(a: __m128i, b: __m128i) -> __m128i { lsx_vmin_w(a, b) }
    /// Wraps on `i32::MIN`, like x86.
    fn sse2_abs_epi32(a: __m128i) -> __m128i { lsx_vsigncov_w(a, a) }

    // --- f32 ---
    fn _mm_add_ps(a: __m128, b: __m128) -> __m128 { lsx_vfadd_s(a, b) }
    fn _mm_mul_ps(a: __m128, b: __m128) -> __m128 { lsx_vfmul_s(a, b) }
    fn _mm_and_ps(a: __m128, b: __m128) -> __m128 {
        _mm_castsi128_ps(lsx_vand_v(_mm_castps_si128(a), _mm_castps_si128(b)))
    }
    fn _mm_cvtepi32_ps(a: __m128i) -> __m128 { lsx_vffint_s_w(a) }
    /// Saturates out-of-range lanes, like scalar `as i32` (x86 yields `i32::MIN`).
    fn _mm_cvttps_epi32(a: __m128) -> __m128i { lsx_vftintrz_w_s(a) }
    fn _mm_castps_si128(a: __m128) -> __m128i { unsafe { core::mem::transmute::<__m128, __m128i>(a) } }
    fn _mm_castsi128_ps(a: __m128i) -> __m128 { unsafe { core::mem::transmute::<__m128i, __m128>(a) } }

    // --- Bitwise ---
    fn _mm_and_si128(a: __m128i, b: __m128i) -> __m128i { lsx_vand_v(a, b) }
    fn _mm_or_si128(a: __m128i, b: __m128i) -> __m128i { lsx_vor_v(a, b) }
    fn _mm_andnot_si128(a: __m128i, b: __m128i) -> __m128i { lsx_vandn_v(a, b) }
    /// `mask` lanes must be all-ones or all-zeros (the kernels only pass comparison
    /// results): `vbitsel` selects per bit, x86 by the top bit of each byte.
    fn _mm_blendv_epi8(a: __m128i, b: __m128i, mask: __m128i) -> __m128i { lsx_vbitsel_v(a, b, mask) }

    // --- Byte shifts by the constants the kernels use ---
    fn _mm_slli_si128(a: __m128i, imm8: i32) -> __m128i {
        match imm8 {
            1 => lsx_vbsll_v::<1>(a),
            2 => lsx_vbsll_v::<2>(a),
            _ => unreachable!(),
        }
    }
    fn _mm_srli_si128(a: __m128i, imm8: i32) -> __m128i {
        match imm8 {
            2 => lsx_vbsrl_v::<2>(a),
            4 => lsx_vbsrl_v::<4>(a),
            8 => lsx_vbsrl_v::<8>(a),
            15 => lsx_vbsrl_v::<15>(a),
            _ => unreachable!(),
        }
    }
}

// ============================================================================
// LASX (AVX2 names)
// ============================================================================

wrap! { "lasx":
    // --- Load / Store (LASX has no alignment requirement) ---
    unsafe fn _mm256_loadu_si256(p: *const __m256i) -> __m256i { lasx_xvld::<0>(p.cast()) }
    unsafe fn _mm256_storeu_si256(p: *mut __m256i, v: __m256i) { lasx_xvst::<0>(v, p.cast()) }

    // --- Broadcast / Init / Lanes ---
    fn _mm256_setzero_si256() -> __m256i { lasx_xvldi::<0>() }
    fn _mm256_set1_epi8(v: i8) -> __m256i { lasx_xvreplgr2vr_b(v as i32) }
    fn _mm256_set1_epi32(v: i32) -> __m256i { lasx_xvreplgr2vr_w(v) }
    fn _mm256_set1_ps(v: f32) -> __m256 { _mm256_castsi256_ps(_mm256_set1_epi32(v.to_bits() as i32)) }
    fn _mm256_castsi256_si128(a: __m256i) -> __m128i { lasx_extract_128_lo(a) }
    /// High lane only.
    fn _mm256_extracti128_si256(a: __m256i, imm8: i32) -> __m128i {
        debug_assert_eq!(imm8, 1);
        lasx_extract_128_hi(a)
    }

    // --- i8 / u8 ---
    fn _mm256_add_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvadd_b(a, b) }
    fn _mm256_sub_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvsub_b(a, b) }
    fn _mm256_cmpeq_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvseq_b(a, b) }
    fn _mm256_cmpgt_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvslt_b(b, a) }
    fn _mm256_max_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvmax_b(a, b) }
    fn _mm256_min_epi8(a: __m256i, b: __m256i) -> __m256i { lasx_xvmin_b(a, b) }
    fn _mm256_max_epu8(a: __m256i, b: __m256i) -> __m256i { lasx_xvmax_bu(a, b) }
    fn _mm256_min_epu8(a: __m256i, b: __m256i) -> __m256i { lasx_xvmin_bu(a, b) }

    // --- i32 ---
    fn _mm256_add_epi32(a: __m256i, b: __m256i) -> __m256i { lasx_xvadd_w(a, b) }
    fn _mm256_sub_epi32(a: __m256i, b: __m256i) -> __m256i { lasx_xvsub_w(a, b) }
    fn _mm256_cmpeq_epi32(a: __m256i, b: __m256i) -> __m256i { lasx_xvseq_w(a, b) }
    fn _mm256_cmpgt_epi32(a: __m256i, b: __m256i) -> __m256i { lasx_xvslt_w(b, a) }
    fn _mm256_min_epi32(a: __m256i, b: __m256i) -> __m256i { lasx_xvmin_w(a, b) }
    /// Wraps on `i32::MIN`, like x86.
    fn _mm256_abs_epi32(a: __m256i) -> __m256i { lasx_xvsigncov_w(a, a) }
    fn _mm256_srli_epi32(a: __m256i, imm8: i32) -> __m256i { lasx_xvsrl_w(a, _mm256_set1_epi32(imm8)) }

    // --- f32 ---
    fn _mm256_add_ps(a: __m256, b: __m256) -> __m256 { lasx_xvfadd_s(a, b) }
    fn _mm256_mul_ps(a: __m256, b: __m256) -> __m256 { lasx_xvfmul_s(a, b) }
    fn _mm256_and_ps(a: __m256, b: __m256) -> __m256 {
        _mm256_castsi256_ps(lasx_xvand_v(_mm256_castps_si256(a), _mm256_castps_si256(b)))
    }
    fn _mm256_cvtepi32_ps(a: __m256i) -> __m256 { lasx_xvffint_s_w(a) }
    /// Saturates out-of-range lanes, like scalar `as i32` (x86 yields `i32::MIN`).
    fn _mm256_cvttps_epi32(a: __m256) -> __m256i { lasx_xvftintrz_w_s(a) }
    fn _mm256_castps_si256(a: __m256) -> __m256i { unsafe { core::mem::transmute::<__m256, __m256i>(a) } }
    fn _mm256_castsi256_ps(a: __m256i) -> __m256 { unsafe { core::mem::transmute::<__m256i, __m256>(a) } }

    // --- Bitwise ---
    fn _mm256_and_si256(a: __m256i, b: __m256i) -> __m256i { lasx_xvand_v(a, b) }
    fn _mm256_or_si256(a: __m256i, b: __m256i) -> __m256i { lasx_xvor_v(a, b) }
    fn _mm256_andnot_si256(a: __m256i, b: __m256i) -> __m256i { lasx_xvandn_v(a, b) }
    /// `mask` lanes must be all-ones or all-zeros, see [`_mm_blendv_epi8`].
    fn _mm256_blendv_epi8(a: __m256i, b: __m256i, mask: __m256i) -> __m256i { lasx_xvbitsel_v(a, b, mask) }

    /// Insert a byte at position 0, preserving bytes 1-31.
    fn avx2_insert_byte0(vec: __m256i, val: u8) -> __m256i {
        let w = lasx_xvpickve2gr_wu::<0>(vec) & !0xff | val as u32;
        lasx_xvinsgr2vr_w::<0>(vec, w as i32)
    }

    /// 256-bit shift left by 1 byte, inserting `carry` at byte 0 and returning the
    /// displaced byte 31 as the next carry.
    ///
    /// Only the low 32 bits of a carry are meaningful (byte value, zero-extended): the
    /// returned one keeps unrelated data in its upper lane.
    fn avx2_shift_left_1(v: __m256i, carry: __m256i) -> (__m256i, __m256i) {
        // last byte of each lane, moved to byte 0 of the other lane
        let carry_out = lasx_xvbsrl_v::<15>(lasx_xvpermi_d::<0b01_00_11_10>(v));
        let carry_in = lasx_xvinsve0_w::<0>(carry_out, carry);
        (lasx_xvor_v(lasx_xvbsll_v::<1>(v), carry_in), carry_out)
    }
}

#[cfg(test)]
wrap! { "lasx":
    unsafe fn _mm256_loadu_ps(p: *const f32) -> __m256 { _mm256_castsi256_ps(lasx_xvld::<0>(p.cast())) }
    unsafe fn _mm256_storeu_ps(p: *mut f32, v: __m256) { lasx_xvst::<0>(_mm256_castps_si256(v), p.cast()) }
}
