// hc_loop_mixer on CPU (contract and portable body in streams.seismic):
// one work item per row.

#[inline(always)]
fn hc_loop_mixer<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let s_count = cx.dim_s() as usize;
    let h = cx.dim_h() as usize;
    let r_dim = cx.dim_r() as usize;
    let d = s_count * h;
    let eps = cx.arg_epsilon();

    let buf = seismic::cpu::tensor::floats(shared, d + r_dim);
    let (u, mid) = buf.split_at_mut(d);

    let x = cx.arg_x();
    let m_prev = cx.arg_m_prev();
    let norm = cx.arg_norm();

    for s in 0..s_count {
        let mp = m_prev.row([row, s, 0]);
        let w = norm.row([s, 0]);
        let mut sq = 0.0f32;
        for c in 0..h {
            sq = mp[c].mul_add(mp[c], sq);
        }
        let inv = 1.0f32 / (sq / (h as f32) + eps).sqrt();
        let base = s * h;
        for c in 0..h {
            u[base + c] = mp[c] * inv * w[c];
        }
    }

    let mix_a = cx.arg_mix_a();
    for r in 0..r_dim {
        let ar = mix_a.row([r, 0]);
        let mut acc = 0.0f32;
        for k in 0..d {
            acc = u[k].mul_add(ar[k], acc);
        }
        mid[r] = acc;
    }

    let mix_b = cx.arg_mix_b();
    let g_eff = cx.arg_g_eff().row([0]);
    let dk_eff = cx.arg_dk_eff().row([0]);
    // SAFETY: each work item owns its unique row of `result_0`.
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    out.compute(|dst| {
        for s in 0..s_count {
            let x_row = x.row([row, s, 0]);
            let base = s * h;
            for c in 0..h {
                let i = base + c;
                let br = mix_b.row([i, 0]);
                let mut delta = 0.0f32;
                for r in 0..r_dim {
                    delta = br[r].mul_add(mid[r], delta);
                }
                let xv = x_row[c];
                dst[i] = xv + dk_eff[i] * xv + g_eff[i] * delta;
            }
        }
    });
}
