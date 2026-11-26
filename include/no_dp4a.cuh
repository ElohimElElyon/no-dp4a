// MIT
// Copyright (c) 2026 ElohimElElyon
//
// 8-bit dot-product primitives via PTx vmad + prmt for GP100 (sm_60) and
//  MAYBE
//    just
//      MAYBE 
// pre-GP100? I hope so
//      no_dp4a_gemv : 1 PRMT/word (2x VMAD.S8 + 2x VMAD.S16) for GEMV / decode 
//      no_dp4a_gemm : 3:1 pipe-balanced (6x VMAD.S16 + 2x VMAD.S8) for GEMM / prefill 
//      no_dp4a_sum4 : 1-instruction VABSDIFF4 horizontal 4-byte sum

#pragma once

namespace no_dp4a_detail {

__device__ __forceinline__ int prmt_s16_lo(int x) {
    int r;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ int prmt_s16_hi(int x) {
    int r;
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(r) : "r"(x));
    return r;
}

template <int B>
__device__ __forceinline__ int vmad_s8s8(int a, int b, int c) {
    int r;
    if constexpr (B == 0)      asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else if constexpr (B == 1) asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else if constexpr (B == 2) asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else                       asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <int H>
__device__ __forceinline__ int vmad_s16(int a, int b, int c) {
    int r;
    if constexpr (H == 0) asm("vmad.s32.s32.s32 %0, %1.h0, %2.h0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    else                  asm("vmad.s32.s32.s32 %0, %1.h1, %2.h1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

} // namespace no_dp4a_detail

// ----------------------------------------------------------------------------
// Pre-unpacked int8x4 operand (unused fields are eliminated at compile time)
// ----------------------------------------------------------------------------

struct no_dp4a_vec { int raw, lo, hi; };

__device__ __forceinline__ no_dp4a_vec no_dp4a_unpack(int x) {
    return { x, no_dp4a_detail::prmt_s16_lo(x), no_dp4a_detail::prmt_s16_hi(x) };
}

// ----------------------------------------------------------------------------
// GEMV path (lightweight 1 PRMT/word: 4-byte 1-word & 8-byte 2-word overloads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_vec a, no_dp4a_vec b, int c = 0) {
    c = no_dp4a_detail::vmad_s8s8<0>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<0>(a.hi, b.hi, c);
    c = no_dp4a_detail::vmad_s8s8<1>(a.raw, b.raw, c);
    c = no_dp4a_detail::vmad_s16<1>(a.hi, b.hi, c);
    return c;
}

__device__ __forceinline__ int no_dp4a_gemv(int a, no_dp4a_vec b, int c = 0) {
    return no_dp4a_gemv(no_dp4a_unpack(a), b, c);
}

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_vec a, int b, int c = 0) {
    return no_dp4a_gemv(a, no_dp4a_unpack(b), c);
}

__device__ __forceinline__ int no_dp4a_gemv(int a, int b, int c = 0) {
    return no_dp4a_gemv(no_dp4a_unpack(a), no_dp4a_unpack(b), c);
}

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_vec a0, no_dp4a_vec b0,
                                            no_dp4a_vec a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

__device__ __forceinline__ int no_dp4a_gemv(int a0, no_dp4a_vec b0,
                                            int a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

__device__ __forceinline__ int no_dp4a_gemv(no_dp4a_vec a0, int b0,
                                            no_dp4a_vec a1, int b1,
                                            int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

__device__ __forceinline__ int no_dp4a_gemv(int a0, int b0, int a1, int b1, int c = 0) {
    return no_dp4a_gemv(a1, b1, no_dp4a_gemv(a0, b0, c));
}

// ----------------------------------------------------------------------------
// GEMM path (3:1 pipe-balanced: 8-byte 2-word overloads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int no_dp4a_gemm(no_dp4a_vec a0, no_dp4a_vec b0,
                                            no_dp4a_vec a1, no_dp4a_vec b1,
                                            int c = 0) {
    c = no_dp4a_detail::vmad_s16<0>(a0.lo, b0.lo, c);
    c = no_dp4a_detail::vmad_s16<1>(a0.lo, b0.lo, c);
    c = no_dp4a_detail::vmad_s8s8<0>(a1.raw, b1.raw, c);
    c = no_dp4a_detail::vmad_s16<0>(a0.hi, b0.hi, c);
    c = no_dp4a_detail::vmad_s16<1>(a0.hi, b0.hi, c);
    c = no_dp4a_detail::vmad_s8s8<1>(a1.raw, b1.raw, c);
    c = no_dp4a_detail::vmad_s16<0>(a1.hi, b1.hi, c);
    c = no_dp4a_detail::vmad_s16<1>(a1.hi, b1.hi, c);
    return c;
}

__device__ __forceinline__ int no_dp4a_gemm(int a0, no_dp4a_vec b0,
                                            int a1, no_dp4a_vec b1,
                                            int c = 0) {
    return no_dp4a_gemm(no_dp4a_unpack(a0), b0, no_dp4a_unpack(a1), b1, c);
}

__device__ __forceinline__ int no_dp4a_gemm(no_dp4a_vec a0, int b0,
                                            no_dp4a_vec a1, int b1,
                                            int c = 0) {
    return no_dp4a_gemm(a0, no_dp4a_unpack(b0), a1, no_dp4a_unpack(b1), c);
}

__device__ __forceinline__ int no_dp4a_gemm(int a0, int b0, int a1, int b1, int c = 0) {
    return no_dp4a_gemm(no_dp4a_unpack(a0), no_dp4a_unpack(b0),
                        no_dp4a_unpack(a1), no_dp4a_unpack(b1), c);
}

// ----------------------------------------------------------------------------
// 1-instruction horizontal 4-byte sum (VABSDIFF4.U8.U8.ACC)
// ----------------------------------------------------------------------------

__device__ __forceinline__ unsigned int no_dp4a_sum4_u8(unsigned int a, unsigned int c = 0) {
    unsigned int r, zero = 0u;
    asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(zero), "r"(c));
    return r;
}

__device__ __forceinline__ int no_dp4a_sum4_s8(int a, int c = 0) {
    return (int)(no_dp4a_sum4_u8((unsigned int)a ^ 0x80808080u, (unsigned int)c) - 512u);
}
