// hc_loop_entry (contract and portable body in streams.seismic):
// Pre-folded gated-workspace entry transition for looped hyper-connection cores:
//   Launch 1 (`hc_loop_entry_norm`): per (row, stream) RMSNorm of s_prev and anchor
//     into scratch `cat` ([M, 2*S*H]) and `rms_a` ([M, S]).
//   Launch 2 (`hc_loop_entry_down`): per (row, r) dot product `mid[row, r] = cat[row] . entry_a[r]`.
//   Launch 3 (`hc_loop_entry_up`): 1 simdgroup per output channel `i` in `0..S*H`,
//     coalesced dot `delta = entry_b[i] . mid[row]` + workspace gating residual blend.
#include <seismic/element.h>

kernel void hc_loop_entry_norm(
    device const float *anchor [[buffer(SEISMIC_BUFFER_ANCHOR)]],
    device const float *s_prev [[buffer(SEISMIC_BUFFER_S_PREV)]],
    device const float *norm_s [[buffer(SEISMIC_BUFFER_NORM_S)]],
    device const float *norm_a [[buffer(SEISMIC_BUFFER_NORM_A)]],
    device float *cat [[buffer(SEISMIC_BUFFER_SCRATCH_CAT)]],
    device float *rms_a [[buffer(SEISMIC_BUFFER_SCRATCH_RMS_A)]],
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

    const ulong a_base = row * SEISMIC_ANCHOR_STRIDE_0 + stream * SEISMIC_ANCHOR_STRIDE_1;
    const ulong s_base = row * SEISMIC_S_PREV_STRIDE_0 + stream * SEISMIC_S_PREV_STRIDE_1;
    const ulong ns_base = stream * SEISMIC_NORM_S_STRIDE_0;
    const ulong na_base = stream * SEISMIC_NORM_A_STRIDE_0;

    float sq_s = 0.0f;
    float sq_a = 0.0f;
    for (ulong c = tid; c < H; c += 256ul) {
        const float vs = s_prev[s_base + c * SEISMIC_S_PREV_STRIDE_2];
        const float va = anchor[a_base + c * SEISMIC_ANCHOR_STRIDE_2];
        sq_s = metal::fma(vs, vs, sq_s);
        sq_a = metal::fma(va, va, sq_a);
    }
    sq_s = simd_sum(sq_s);
    sq_a = simd_sum(sq_a);
    threadgroup float sg_s[8];
    threadgroup float sg_a[8];
    if (lane == 0u) {
        sg_s[sg] = sq_s;
        sg_a[sg] = sq_a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_s = 0.0f;
    float tot_a = 0.0f;
    for (uint w = 0u; w < 8u; ++w) {
        tot_s += sg_s[w];
        tot_a += sg_a[w];
    }
    const float inv_h = 1.0f / float(H);
    const float inv_s = metal::rsqrt(tot_s * inv_h + eps);
    const float var_a = tot_a * inv_h + eps;
    const float inv_a = metal::rsqrt(var_a);
    if (tid == 0u) {
        rms_a[row * S + stream] = metal::sqrt(var_a);
    }

    device float *cat_ns = cat + row * (2ul * D) + stream * H;
    device float *cat_na = cat + row * (2ul * D) + D + stream * H;
    for (ulong c = tid; c < H; c += 256ul) {
        const float vs = s_prev[s_base + c * SEISMIC_S_PREV_STRIDE_2];
        const float va = anchor[a_base + c * SEISMIC_ANCHOR_STRIDE_2];
        const float ws = norm_s[ns_base + c * SEISMIC_NORM_S_STRIDE_1];
        const float wa = norm_a[na_base + c * SEISMIC_NORM_A_STRIDE_1];
        cat_ns[c] = vs * inv_s * ws;
        cat_na[c] = va * inv_a * wa;
    }
}

kernel void hc_loop_entry_down(
    device const float *entry_a [[buffer(SEISMIC_BUFFER_ENTRY_A)]],
    device const float *cat [[buffer(SEISMIC_BUFFER_SCRATCH_CAT)]],
    device float *mid [[buffer(SEISMIC_BUFFER_SCRATCH_MID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong r = group.x;
    const ulong row = group.y;
    const ulong R = SEISMIC_DIM_R;
    const ulong width = 2ul * SEISMIC_DIM_S * SEISMIC_DIM_H;

    device const float *cat_row = cat + row * width;
    device const float *a_row = entry_a + r * SEISMIC_ENTRY_A_STRIDE_0;

    float acc = 0.0f;
    if (SEISMIC_ENTRY_A_STRIDE_1 == 1ul && ((width & 3ul) == 0ul)
        && ((ulong(a_row) & 15ul) == 0ul) && ((ulong(cat_row) & 15ul) == 0ul)) {
        const ulong vecs = width >> 2;
        device const float4 *c4 = reinterpret_cast<device const float4 *>(cat_row);
        device const float4 *a4 = reinterpret_cast<device const float4 *>(a_row);
        for (ulong k = tid; k < vecs; k += 256ul) {
            const float4 cv = c4[k];
            const float4 av = a4[k];
            acc = metal::fma(cv.x, av.x, acc);
            acc = metal::fma(cv.y, av.y, acc);
            acc = metal::fma(cv.z, av.z, acc);
            acc = metal::fma(cv.w, av.w, acc);
        }
    } else {
        for (ulong k = tid; k < width; k += 256ul) {
            acc = metal::fma(cat_row[k], a_row[k * SEISMIC_ENTRY_A_STRIDE_1], acc);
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

kernel void hc_loop_entry_up(
    device const float *anchor [[buffer(SEISMIC_BUFFER_ANCHOR)]],
    device const float *entry_b [[buffer(SEISMIC_BUFFER_ENTRY_B)]],
    device const float *gs_eff [[buffer(SEISMIC_BUFFER_GS_EFF)]],
    device const float *gm_eff [[buffer(SEISMIC_BUFFER_GM_EFF)]],
    device const float *cat [[buffer(SEISMIC_BUFFER_SCRATCH_CAT)]],
    device const float *rms_a [[buffer(SEISMIC_BUFFER_SCRATCH_RMS_A)]],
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

    device const float *b_row = entry_b + i * SEISMIC_ENTRY_B_STRIDE_0;
    float acc = 0.0f;
    for (ulong r = lane; r < R; r += 32ul) {
        acc = metal::fma(b_row[r * SEISMIC_ENTRY_B_STRIDE_1], mid_tg[r], acc);
    }
    const float delta = simd_sum(acc);
    if (lane == 0u) {
        const ulong s = i / H;
        const ulong c = i - s * H;
        const float a_val = anchor[row * SEISMIC_ANCHOR_STRIDE_0 + s * SEISMIC_ANCHOR_STRIDE_1 + c * SEISMIC_ANCHOR_STRIDE_2];
        const float ns_val = cat[row * (2ul * D) + i];
        const float s_hat = ns_val * rms_a[row * S + s];
        const float gs = gs_eff[i * SEISMIC_GS_EFF_STRIDE_0];
        const float gm = gm_eff[i * SEISMIC_GM_EFF_STRIDE_0];
        const float y = a_val + gs * (s_hat - a_val) + gm * delta;
        const element::Out<element::F32> out = element::Out<element::F32>(result);
        out.put(row * SEISMIC_RESULT_0_STRIDE_0 + i * SEISMIC_RESULT_0_STRIDE_1, y);
    }
}
