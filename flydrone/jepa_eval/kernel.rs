// Only called by the simulator with contiguous, owned arrays of verified size.
use std::slice::{from_raw_parts as slice, from_raw_parts_mut as mutable};

// CSR transpose ordered by presynaptic id. Skip zero spikes, accumulate f64.
#[no_mangle]
pub unsafe extern "C" fn step(
    n: usize,
    ptr: *const i32,
    row: *const i32,
    w: *const f32,
    inp: *const i64,
    drive: *const f32,
    state: *mut f32,
    acc: *mut f64,
) {
    let ptr = slice(ptr, n + 1);
    let row = slice(row, ptr[n] as usize);
    let w = slice(w, row.len());
    let inp = slice(inp, 544);
    let drive = slice(drive, 34);
    let (v, st) = mutable(state, n * 3).split_at_mut(n);
    let (s, t) = st.split_at_mut(n);
    let acc = mutable(acc, n);
    for _ in 0..4 {
        for (i, &sp) in s.iter().enumerate() {
            if sp == 0. {
                continue;
            }
            for j in ptr[i] as usize..ptr[i + 1] as usize {
                acc[row[j] as usize] += w[j] as f64;
            }
        }
        for ((v, a), _) in v.iter_mut().zip(acc.iter_mut()).zip(0..n) {
            *v = (*v * 0.818730753f32 + *a as f32) + 0.14;
            *a = 0.;
        }
        for (k, &i) in inp.iter().enumerate() {
            v[i as usize] += 0.8 * drive[k / 16];
        }
        for i in 0..n {
            let flag = v[i] >= 1.;
            s[i] = if flag { 1. } else { 0. };
            if flag {
                v[i] = 0.;
            }
            t[i] = t[i] * 0.8 + s[i] * 0.2;
        }
    }
}

// SI. p, v, roll/pitch/yaw, body rates, four filtered virtual rotor forces.
type State = [f64; 16];
const ARM: f64 = 0.12020815;
const K: f64 = 0.016;
const MASS: f64 = 1.3;
fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}
fn autopilot(x: &State, g: &[f64]) -> [f64; 4] {
    let (s, c) = x[8].sin_cos();
    let ax = (7.0 * (g[0] - x[0]) - 4.3 * x[3]).clamp(-1.6, 1.6);
    let ay = (7.0 * (g[1] - x[1]) - 4.3 * x[4]).clamp(-1.6, 1.6);
    let az = (8.0 * (g[2] - x[2]) - 4.4 * x[5]).clamp(-2., 2.);
    let f = MASS * (9.81 + az) / (4. * (x[6].cos() * x[7].cos()).max(0.8));
    let r = (95. * ((s * ax - c * ay) / 9.81 - x[6]) - 14. * x[9]) * 0.011 / (4. * ARM);
    let p = (95. * ((c * ax + s * ay) / 9.81 - x[7]) - 14. * x[10]) * 0.011 / (4. * ARM);
    let y = (15. * wrap(g[3] - x[8]) - 6. * x[11]) * 0.021 / (4. * K);
    [f + r - p - y, f - r + p - y, f - r - p + y, f + r + p + y].map(|a| a.clamp(0., 12.753))
}
fn tick(x: &mut State, u: &[f64], wind: f64, mass: f64) {
    let dt = 1. / 120.;
    for i in 0..4 {
        x[12 + i] += (u[i] - x[12 + i]) * (1. - (-dt / 0.03f64).exp());
    }
    let [a, b, c, d] = [x[12], x[13], x[14], x[15]];
    let (sr, cr) = x[6].sin_cos();
    let (sp, cp) = x[7].sin_cos();
    let (sy, cy) = x[8].sin_cos();
    let z = [cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr];
    let (p, q, r) = (x[9], x[10], x[11]);
    let yawrate = (q * sr + r * cr) / cp.max(0.1);
    for i in 0..3 {
        let acc = ((a + b + c + d) * z[i] - 0.2 * x[i + 3]) / mass + [0., wind, -9.81][i];
        x[i] += dt * (x[i + 3] + 0.5 * dt * acc);
        x[i + 3] += dt * acc;
    }
    x[6] += dt * (p + sp * yawrate);
    x[7] += dt * (q * cr - r * sr);
    x[8] = wrap(x[8] + dt * yawrate);
    x[9] += dt * (ARM * (a - b - c + d) - 0.010 * q * r) / 0.011;
    x[10] += dt * (ARM * (-a + b - c + d) + 0.010 * p * r) / 0.011;
    x[11] += dt * K * (-a - b + c + d) / 0.021;
}
#[no_mangle]
pub unsafe extern "C" fn plans(x: *const State, g: *const f64, m: usize, out: *mut f64) {
    for (goal, plan) in slice(g, m * 4)
        .chunks_exact(4)
        .zip(mutable(out, m * 60).chunks_exact_mut(60))
    {
        let mut y = *x;
        for u in plan.chunks_exact_mut(4) {
            u.copy_from_slice(&autopilot(&y, goal));
            for _ in 0..6 {
                tick(&mut y, u, 0., MASS);
            }
        }
    }
}
#[no_mangle]
pub unsafe extern "C" fn execute(
    x: *const State,
    u: *const f64,
    k: usize,
    wind: f64,
    mass: f64,
    out: *mut State,
) {
    let mut y = *x;
    for (i, r) in mutable(out, k * 6).iter_mut().enumerate() {
        tick(&mut y, slice(u.add(4 * (i / 6)), 4), wind, mass);
        *r = y;
    }
}
