// hc_loop_entry on CPU (contract and portable body in streams.seismic):
// one work item per row.

#[inline(always)]
fn hc_loop_entry<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let s_count = cx.dim_s() as usize;
    let h = cx.dim_h() as usize;
    let r_dim = cx.dim_r() as usize;
    let d = s_count * h;
    let eps = cx.arg_epsilon();

    let buf = seismic::cpu::tensor::floats(shared, 2 * d + s_count + r_dim);
    let (cat, rest) = buf.split_at_mut(2 * d);
    let (rms_a, mid) = rest.split_at_mut(s_count);

    let anchor = cx.arg_anchor();
    let s_prev = cx.arg_s_prev();
    let norm_s = cx.arg_norm_s();
    let norm_a = cx.arg_norm_a();

    for s in 0..s_count {
        let a_row = anchor.row([row, s, 0]);
        let sp_row = s_prev.row([row, s, 0]);
        let ws = norm_s.row([s, 0]);
        let wa = norm_a.row([s, 0]);
        let mut sq_s = 0.0f32;
        let mut sq_a = 0.0f32;
        for c in 0..h {
            sq_s = sp_row[c].mul_add(sp_row[c], sq_s);
            sq_a = a_row[c].mul_add(a_row[c], sq_a);
        }
        let inv_s = 1.0f32 / (sq_s / (h as f32) + eps).sqrt();
        let var_a = sq_a / (h as f32) + eps;
        let ra = var_a.sqrt();
        let inv_a = 1.0f32 / ra;
        rms_a[s] = ra;
        let base = s * h;
        for c in 0..h {
            cat[base + c] = sp_row[c] * inv_s * ws[c];
            cat[d + base + c] = a_row[c] * inv_a * wa[c];
        }
    }

    let entry_a = cx.arg_entry_a();
    for r in 0..r_dim {
        let ar = entry_a.row([r, 0]);
        let mut acc = 0.0f32;
        for k in 0..(2 * d) {
            acc = cat[k].mul_add(ar[k], acc);
        }
        mid[r] = acc;
    }

    let entry_b = cx.arg_entry_b();
    let gs_eff = cx.arg_gs_eff().row([0]);
    let gm_eff = cx.arg_gm_eff().row([0]);
    // SAFETY: each work item owns its unique row of `result_0`.
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    out.compute(|dst| {
        for s in 0..s_count {
            let a_row = anchor.row([row, s, 0]);
            let ra = rms_a[s];
            let base = s * h;
            for c in 0..h {
                let i = base + c;
                let br = entry_b.row([i, 0]);
                let mut delta = 0.0f32;
                for r in 0..r_dim {
                    delta = br[r].mul_add(mid[r], delta);
                }
                let a = a_row[c];
                let s_hat = cat[i] * ra;
                dst[i] = a + gs_eff[i] * (s_hat - a) + gm_eff[i] * delta;
            }
        }
    });
}
