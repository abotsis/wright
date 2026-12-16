// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DSA top-k threshold per query column (Mistral-Large-4): over the column's visible keys
// 0 .. vis[c] - 1 of the score scratch (ix_slot_acc), the KS-th largest score as a monotone
// u32 key (exact ties may keep a few more). Columns that see at most KS keys keep every key
// (threshold 1: every float maps to a key >= 1). A key is kept when mkey(score) >= thr;
// mla_slot_pk applies it.
// tensors: 0 score (K, T) f32  1 vis (T) i32 | 2 thr (64, T) i32 (every lane holds the column's
//          threshold)
// params: KS. index space: [T]
// A column that sees at most NV * 64 keys reads its scores once, as keys in VLM (0 past vis[c]: every mid is
// >= 1, so they never count), and bisects there. One that sees more re-reads the scratch each pass, so it
// takes two bits a pass: three thresholds lo + {1, 2, 3} * 2^sh counted together, 16 passes. The first
// vis[c] & ~127 scores are compared as floats against the unkeyed thresholds; the rest are keyed and masked
// by vis. A threshold above 0xFF800000 (+inf) unkeys to a NaN, which would count every score, so its count
// is taken as 0.
#include "common.h"

#define NV 320  // 20480 keys

__local__ uint64 KEYS[NV];

static inline uint64 mkey(float64 v)
{
    const uint64 b = as_uint64(v);
    return as_uint64(v_f32_sel_less_f32_b(v, 0.0f, as_float64(~b), as_float64(b | (uint64)0x80000000u)));
}

void main(tensor score, tensor vis, tensor thr, int KS)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int c = off[0]; c < end[0]; c++) {
        int5 vc = {c, 0, 0, 0, 0};
        const int lim = s_i32_ld_g(gen_addr(vc, vis));
        const float limf = (float)lim;
        uint64 lo = 1;
        if (lim > KS && lim <= NV * 64) {
            // vectors in VLM: whole groups of eight (the count chains)
            const int nv = ((lim + 511) >> 9) << 3;
            #pragma unroll 4
            for (int j = 0; j < nv; j++) {
                int5 sc = {64 * j, c, 0, 0, 0};
                const uint64 k = mkey(v_f32_ld_tnsr_b(sc, score));
                KEYS[j] = as_uint64(v_f32_sel_less_f32_b(lanef + (float)(64 * j), limf, as_float64(k), as_float64((uint64)0)));
            }
            uint64 hi = (uint64)0xFFFFFFFFu;
            for (int it = 0; it < 32; it++) {
                const uint64 d = hi - lo;
                const uint64 mid = lo + v_u32_shr_b(d, (int64)1) + (d & (uint64)1);
                uint64 n[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // integer counts (exact), eight chains
                for (int j = 0; j < nv; j += 8) {
                    #pragma unroll
                    for (int u = 0; u < 8; u++)
                        n[u] += v_u32_sel_less_u32_b(KEYS[j + u], mid, (uint64)0, (uint64)1);
                }
                const uint64 all = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));
                float64 tot;
                NL_REDUCE_ADD(v_convert_i32_to_f32_b(as_int64(all), SW_RHNE, 0, 1, 0), IDX, tot);
                const float64 ok = v_f32_sel_less_f32_b(tot, (float)KS, 0.0f, 1.0f);  // >= KS at or above mid
                lo = as_uint64(v_f32_sel_eq_f32_b(ok, 1.0f, as_float64(mid), as_float64(lo)));
                hi = as_uint64(v_f32_sel_eq_f32_b(ok, 1.0f, as_float64(hi), as_float64(mid - (uint64)1)));
            }
        } else if (lim > KS) {
            const int full128 = lim & ~127;
            const uint64 one = (uint64)1;
            const uint64 zero = (uint64)0;
            lo = 0;
            for (int sh = 30; sh >= 0; sh -= 2) {
                const uint64 step = (uint64)(1u << sh);
                const uint64 t1 = lo + step;
                const uint64 t2 = lo + (step << 1);
                const uint64 t3 = t2 + step;
                const uint64 sgn = (uint64)0x80000000u;
                const float64 f1 = as_float64(v_u32_sel_less_u32_b(t1, sgn, ~t1, t1 ^ sgn));
                const float64 f2 = as_float64(v_u32_sel_less_u32_b(t2, sgn, ~t2, t2 ^ sgn));
                const float64 f3 = as_float64(v_u32_sel_less_u32_b(t3, sgn, ~t3, t3 ^ sgn));
                uint64 a1 = 0, a2 = 0, a3 = 0, b1 = 0, b2 = 0, b3 = 0;
                for (int j = 0; j < full128; j += 128) {
                    int5 sc = {j, c, 0, 0, 0};
                    const float64 v0 = v_f32_ld_tnsr_b(sc, score);
                    sc[0] = j + 64;
                    const float64 v1 = v_f32_ld_tnsr_b(sc, score);
                    a1 += as_uint64(v_f32_sel_less_f32_b(v0, f1, as_float64(zero), as_float64(one)));
                    a2 += as_uint64(v_f32_sel_less_f32_b(v0, f2, as_float64(zero), as_float64(one)));
                    a3 += as_uint64(v_f32_sel_less_f32_b(v0, f3, as_float64(zero), as_float64(one)));
                    b1 += as_uint64(v_f32_sel_less_f32_b(v1, f1, as_float64(zero), as_float64(one)));
                    b2 += as_uint64(v_f32_sel_less_f32_b(v1, f2, as_float64(zero), as_float64(one)));
                    b3 += as_uint64(v_f32_sel_less_f32_b(v1, f3, as_float64(zero), as_float64(one)));
                }
                for (int j = full128; j < lim; j += 64) {
                    int5 sc = {j, c, 0, 0, 0};
                    uint64 k = mkey(v_f32_ld_tnsr_b(sc, score));
                    k = as_uint64(v_f32_sel_less_f32_b(lanef + (float)j, limf, as_float64(k), as_float64(zero)));
                    a1 += v_u32_sel_less_u32_b(k, t1, zero, one);
                    a2 += v_u32_sel_less_u32_b(k, t2, zero, one);
                    a3 += v_u32_sel_less_u32_b(k, t3, zero, one);
                }
                float64 c1, c2, c3, cdum;
                NL_REDUCE4_ADD(
                    v_convert_i32_to_f32_b(as_int64(a1 + b1), SW_RHNE, 0, 1, 0),
                    v_convert_i32_to_f32_b(as_int64(a2 + b2), SW_RHNE, 0, 1, 0),
                    v_convert_i32_to_f32_b(as_int64(a3 + b3), SW_RHNE, 0, 1, 0),
                    0.0f, IDX, c1, c2, c3, cdum);
                // a threshold past +inf counts nothing (its float is a NaN)
                const uint64 inf_lim = (uint64)0xFF800001u;
                c1 = as_float64(v_u32_sel_less_u32_b(t1, inf_lim, as_uint64(c1), zero));
                c2 = as_float64(v_u32_sel_less_u32_b(t2, inf_lim, as_uint64(c2), zero));
                c3 = as_float64(v_u32_sel_less_u32_b(t3, inf_lim, as_uint64(c3), zero));
                // counts fall as the threshold rises: lo moves up one step for each that still keeps KS
                lo += as_uint64(v_f32_sel_less_f32_b(c1, (float)KS, as_float64(zero), as_float64(step)));
                lo += as_uint64(v_f32_sel_less_f32_b(c2, (float)KS, as_float64(zero), as_float64(step)));
                lo += as_uint64(v_f32_sel_less_f32_b(c3, (float)KS, as_float64(zero), as_float64(step)));
            }
        }
        int5 oc = {0, c, 0, 0, 0};
        v_i32_st_tnsr(oc, thr, __builtin_bit_cast(int64, lo));
    }
}
