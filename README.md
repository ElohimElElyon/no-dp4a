<div align="center">

# `no-dp4a`

Single-header CUDA primitives for 8-bit dot products and horizontal byte sums on GPUs without native `dp4a` (`sm_60` / GP100).

<img src="assets/banner.png" width="420" alt="no-dp4a">

</div>

## How It Works

- On `sm_60`, `VMAD.S16` runs at 2x the throughput of `VMAD.S8`, while pure `S16` unpacking bottlenecks on `PRMT`.
- `no_dp4a_gemv` uses 1 `PRMT`/word (`2x VMAD.S8 + 2x VMAD.S16`) for decode; `no_dp4a_gemm` balances 8 bytes `3:1` (`6x VMAD.S16 + 2x VMAD.S8`) for tiled prefill.
- `no_dp4a_unpack` pre-unpacks operands into `no_dp4a_vec`; unused fields are eliminated at compile time.
- Horizontal byte sums use `VABSDIFF4` (`+512` bias per signed 4-byte word, cancelled once at the end).

## Usage

```cuda
#include "no_dp4a.cuh"

int acc = no_dp4a_gemv(a, b, acc);           // decode  - 1 PRMT/word
acc     = no_dp4a_gemm(a0, b0, a1, b1, acc); // prefill - 3:1 S16/S8 over 8 bytes

// Pre-unpack once for inner-loop reuse (unused lanes DCE away)
no_dp4a_vec u0 = no_dp4a_unpack(b0);
no_dp4a_vec u1 = no_dp4a_unpack(b1);
acc = no_dp4a_gemm(a0, u0, a1, u1, acc);     // also supported by no_dp4a_gemv

// Horizontal byte sums (replace dp4a(x, 0x01010101) zero-point sums)
int s8  = no_dp4a_sum8_s8(a0, a1);
int s16 = no_dp4a_sum16_s8(a0, a1, a2, a3);
```

## API

| Function | Description |
| --- | --- |
| `no_dp4a_unpack` | Pre-unpack `int8x4` into `no_dp4a_vec` (`raw`, `lo`, `hi`) for loop reuse |
| `no_dp4a_gemv` | 4-byte / 8-byte signed dot-accumulate (`2x VMAD.S8 + 2x VMAD.S16` per word) |
| `no_dp4a_gemm` | 8-byte signed dot-accumulate (`6x VMAD.S16 + 2x VMAD.S8`, `3:1` pipe balance) |
| `no_dp4a_sum4_u8` | 1-instruction `VABSDIFF4` unsigned 4-byte horizontal sum |
| `no_dp4a_sum4_s8_acc` | Biased signed 4-byte accumulate (`+512` bias per call via `XOR 0x80808080`) |
| `no_dp4a_sum8_s8` | Signed 8-byte horizontal sum (`2x VABSDIFF4 - 1024`) |
| `no_dp4a_sum16_s8` | Signed 16-byte horizontal sum (`4x VABSDIFF4 - 2048`) |

Header: [include/no_dp4a.cuh](include/no_dp4a.cuh) | License: [MIT](LICENSE)
