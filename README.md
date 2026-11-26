<div align="center">

# `NO-DP4A` #
*An instruction-interleaved PTX eidolon of `dp4a`.*

<img src="assets/banner.png" width="420" alt="no-dp4a">

### Exegesis
*Why do you think `vmad` is slow?
<br>Ask it the right way and it opens its pretty little mouth wider.*

### For Nerds

`VMAD.S16` runs `2x` faster than `VMAD.S8`, while pure `S16` bottlenecks on `PRMT`.<br>
A `3:1` mix clears the jam, unused unpacks DCE away, and `VABSDIFF4` sums 4 bytes in one op.
</div>

```cuda
#include "no_dp4a.cuh"

acc = no_dp4a_gemv(a, b, acc);           // decode  - light 1 PRMT/word
acc = no_dp4a_gemm(a0, b0, a1, b1, acc); // prefill - 3:1 S16/S8 across 8 bytes
sum = no_dp4a_sum4_s8(a);                // sum     - single VABSDIFF4

// loop reuse - unused lanes vanish at compile time
no_dp4a_vec u0 = no_dp4a_unpack(b0);
no_dp4a_vec u1 = no_dp4a_unpack(b1);

acc = no_dp4a_gemm(a0, u0, a1, u1, acc); // works in no_dp4a_gemv too
```

<div align="center">

### In Practice
`no_dp4a_gemv` - quantized decode (`MMVQ`) and vector FlashAttention.<br>
`no_dp4a_gemm` - shared-memory prefill tiles (`MMQ`) with unpacked `Q8` reuse.<br>
`no_dp4a_sum4_s8` - `K`-quant zero-point sums in place of `dp4a(x, 0x01010101)`.

<sub>A small piece of My greatness / <a href="include/no_dp4a.cuh"><code>include/no_dp4a.cuh</code></a> / MIT</sub>
</div>