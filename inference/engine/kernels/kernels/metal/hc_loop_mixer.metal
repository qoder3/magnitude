// hc_loop_mixer (contract and portable body in streams.seismic):
// Pre-folded per-layer cross-pass mixer for looped hyper-connection cores:
//   Launch 1 (`hc_loop_mixer_norm`): per (row, stream) RMSNorm of m_prev into scratch `u`.
//   Launch 2 (`hc_loop_mixer_down`): per (row, r) dot product `mid[row, r] = u[row] . mix_a[r]`.
//   Launch 3 (`hc_loop_mixer_up`): 1 simdgroup per output channel `i` in `0..S*H`,
//     coalesced dot `delta = mix_b[i] . mid[row]` + `x + dk_eff * x + g_eff * delta`.
#include <seismic/element.h>

kernel void hc_loop_mixer_norm(
    device const float *m_prev [[buffer(SEISMIC_BUFFER_M_PREV)]],
    device const float *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    device float *u [[buffer(SEISMIC_BUFFER_SCRATCH_U)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong stream = group.x;
    const ulong row = group.y;
    const ulong S = SEISMIC_DIM_S;
    const ulong H = SEISMIC_DIM_H;
    const ulong D = S * H;
    const float eps = as_type<float>(uint(SEISMIC_PARAM_EPSILON));

    const ulong m_base = row * SEISMIC_M_PREV_STRIDE_0 + stream * SEISMIC_M_PREV_STRIDE_1;
    const ulong n_base = stream * SEISMIC_NORM_STRIDE_0;

    float sq = 0.0f;
    for (ulong c = tid; c < H; c += 256ul) {
        const float v = m_prev[m_base + c * SEISMIC_M_PREV_STRIDE_2];
        sq = metal::fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) {
        sg_sq[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint w = 0u; w < 8u; ++w) {
        total += sg_sq[w];
    }
    const float inv = metal::rsqrt(total / float(H) + eps);

    device float *u_out = u + row * D + stream * H;
    for (ulong c = tid; c < H; c += 256ul) {
        const float v = m_prev[m_base + c * SEISMIC_M_PREV_STRIDE_2];
        const float w = norm[n_base + c * SEISMIC_NORM_STRIDE_1];
        u_out[c] = v * inv * w;
    }
}

kernel void hc_loop_mixer_down(
    device const float *mix_a [[buffer(SEISMIC_BUFFER_MIX_A)]],
    device const float *u [[buffer(SEISMIC_BUFFER_SCRATCH_U)]],
    device float *mid [[buffer(SEISMIC_BUFFER_SCRATCH_MID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong r = group.x;
    const ulong row = group.y;
    const ulong R = SEISMIC_DIM_R;
    const ulong width = SEISMIC_DIM_S * SEISMIC_DIM_H;

    device const float *u_row = u + row * width;
    device const float *a_row = mix_a + r * SEISMIC_MIX_A_STRIDE_0;

    float acc = 0.0f;
    if (SEISMIC_MIX_A_STRIDE_1 == 1ul && ((width & 3ul) == 0ul)
        && ((ulong(a_row) & 15ul) == 0ul) && ((ulong(u_row) & 15ul) == 0ul)) {
        const ulong vecs = width >> 2;
        device const float4 *u4 = reinterpret_cast<device const float4 *>(u_row);
        device const float4 *a4 = reinterpret_cast<device const float4 *>(a_row);
        for (ulong k = tid; k < vecs; k += 256ul) {
            const float4 uv = u4[k];
            const float4 av = a4[k];
            acc = metal::fma(uv.x, av.x, acc);
            acc = metal::fma(uv.y, av.y, acc);
            acc = metal::fma(uv.z, av.z, acc);
            acc = metal::fma(uv.w, av.w, acc);
        }
    } else {
        for (ulong k = tid; k < width; k += 256ul) {
            acc = metal::fma(u_row[k], a_row[k * SEISMIC_MIX_A_STRIDE_1], acc);
        }
    }

    acc = simd_sum(acc);
    threadgroup float sg_acc[8];
    if (lane == 0u) {
        sg_acc[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) {
            total += sg_acc[w];
        }
        mid[row * R + r] = total;
    }
}

kernel void hc_loop_mixer_up(
    device const float *x [[buffer(SEISMIC_BUFFER_X)]],
    device const float *mix_b [[buffer(SEISMIC_BUFFER_MIX_B)]],
    device const float *g_eff [[buffer(SEISMIC_BUFFER_G_EFF)]],
    device const float *dk_eff [[buffer(SEISMIC_BUFFER_DK_EFF)]],
    device const float *mid [[buffer(SEISMIC_BUFFER_SCRATCH_MID)]],
    SEISMIC_RESULT_0_PARAM(result),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup float *mid_tg [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong row = group.y;
    const ulong S = SEISMIC_DIM_S;
    const ulong H = SEISMIC_DIM_H;
    const ulong R = SEISMIC_DIM_R;
    const ulong D = S * H;

    device const float *mid_row = mid + row * R;
    for (ulong r = tid; r < R; r += 256ul) {
        mid_tg[r] = mid_row[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong i = ulong(group.x) * 8ul + ulong(sg);
    if (i >= D) return;

    device const float *b_row = mix_b + i * SEISMIC_MIX_B_STRIDE_0;
    float acc = 0.0f;
    for (ulong r = lane; r < R; r += 32ul) {
        acc = metal::fma(b_row[r * SEISMIC_MIX_B_STRIDE_1], mid_tg[r], acc);
    }
    const float delta = simd_sum(acc);
    if (lane == 0u) {
        const ulong s = i / H;
        const ulong c = i - s * H;
        const float xv = x[row * SEISMIC_X_STRIDE_0 + s * SEISMIC_X_STRIDE_1 + c * SEISMIC_X_STRIDE_2];
        const float dk = dk_eff[i * SEISMIC_DK_EFF_STRIDE_0];
        const float g = g_eff[i * SEISMIC_G_EFF_STRIDE_0];
        const float y = xv + dk * xv + g * delta;
        const element::Out<element::F32> out = element::Out<element::F32>(result);
        out.put(row * SEISMIC_RESULT_0_STRIDE_0 + i * SEISMIC_RESULT_0_STRIDE_1, y);
    }
}
