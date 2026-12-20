//! Clipper DSP: quadratic soft knee. No framework types.
//!
//! The curve runs at twice the host rate between two linear-phase halfband filters. First-order
//! ADAA is applied only to what the knee removes, `rho(x) = s(x) - x`, and the ceiling clamp sits
//! inside the doubled stage. The dry signal is the input held back by the filters' latency, so it
//! lines up with the wet one, and a host that compensates the reported latency lines it up with
//! anything else in parallel.
//!
//! Math runs in f64: in f32 the `F(d) - F(d1)` difference cancels badly once the drive is high.
//! ponytail: scalar, no SIMD. The benchmark is far under budget; vectorize if that changes.

/// Samples over which parameter changes are ramped.
const BLOCK: usize = 64;

/// Input at or below this (-140 dBFS) counts as silence.
const SILENCE: f32 = 1e-7;

/// Knee tightening per unit of |x - x1| (measured at 48 kHz).
/// ponytail: tuned by ear later; raise for more crack on transients.
const BETA: f64 = 4.0;

/// Bound on what the feedback and de-emphasis states carry. Above any musical level; it stops one
/// absurd input sample from ringing on.
const MAX_STATE: f64 = 64.0;

/// Halfband filter length and Kaiser beta. `(taps - 1) / 2` must be odd so the centre tap sits on
/// the odd phase and every other tap is at an even index.
/// Live: short, for low latency. Offline: 3.5 dB less aliasing, and latency costs nothing.
const LIVE: (usize, f64) = (23, 4.0);
const OFFLINE: (usize, f64) = (47, 7.0);
/// Taps at even index.
const LIVE_LEN: usize = LIVE.0 / 2 + 1;
const MAX_EVEN: usize = OFFLINE.0 / 2 + 1;

/// History length, a power of two so an index wraps with a mask.
const RING: usize = 64;
const MASK: usize = RING - 1;

fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
    }
    sum
}

/// A Kaiser-windowed halfband: flat to 15 kHz at 48 kHz.
struct Filter {
    /// Taps at even index, gain 1 per phase. The centre tap is exactly 1 and not stored.
    even: [f64; MAX_EVEN],
    len: usize,
    /// Host-rate samples through the up and down filters together: the latency.
    centre: usize,
}

impl Filter {
    // The lengths are fixed so the compiler unrolls the loops; a runtime length cost 15%.
    fn up(&self, z: &Channel) -> f64 {
        let sum = |taps: &[f64]| taps.iter().enumerate().map(|(j, t)| t * z.x_at(j)).sum();
        if self.len == LIVE_LEN {
            sum(&self.even[..LIVE_LEN])
        } else {
            sum(&self.even[..MAX_EVEN])
        }
    }

    fn down(&self, z: &Channel) -> f64 {
        let sum = |taps: &[f64]| -> f64 {
            taps.iter()
                .enumerate()
                .map(|(j, t)| t * z.v_at(2 * j))
                .sum()
        };
        let taps = if self.len == LIVE_LEN {
            sum(&self.even[..LIVE_LEN])
        } else {
            sum(&self.even[..MAX_EVEN])
        };
        taps + z.v_at(self.centre)
    }
}

fn halfband((taps, beta): (usize, f64)) -> Filter {
    let centre = (taps - 1) / 2;
    let len = taps / 2 + 1;
    let m = centre as f64;
    let mut even = [0.0; MAX_EVEN];
    for (j, tap) in even[..len].iter_mut().enumerate() {
        let t = (2 * j) as f64 - m;
        let r = t / m;
        let window = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta);
        *tap = 2.0 * (std::f64::consts::FRAC_PI_2 * t).sin() / (std::f64::consts::PI * t) * window;
    }
    let sum: f64 = even[..len].iter().sum();
    even[..len].iter_mut().for_each(|t| *t /= sum);
    Filter { even, len, centre }
}

/// How long the level that scales Asym takes to fall by 1/e after a peak.
const BIAS_SECONDS: f64 = 0.05;

/// 1/k for this sample: `k_eff = k / (1 + beta * delta)`, never below the 0.01 floor.
fn knee_inverse(inv_k: f64, delta: f64) -> f64 {
    (inv_k * (1.0 + BETA * delta)).min(100.0)
}

/// Transfer curve and its antiderivative for one knee width.
///
/// Across the knee the slope falls from 1 to 0 as a quintic smootherstep, so the curve and its
/// first two derivatives are continuous: no corner for the harmonics to come from.
/// With `tau = (|x| - (1 - k)) / 2k` on 0..1: `rho = -2k * (tau^6 - 3 tau^5 + 2.5 tau^4)`.
#[derive(Clone, Copy)]
struct Curve {
    k: f64,
    inv_k: f64,
    c: f64,
}

impl Curve {
    fn new(inv_k: f64) -> Self {
        let k = 1.0 / inv_k;
        Self {
            k,
            inv_k,
            c: -0.5 - k * k * (1.0 / 14.0),
        }
    }

    /// `s(x) - x`: the part the curve removes. Exactly zero below the knee.
    fn rho(&self, x: f64) -> f64 {
        let u = x.abs();
        let t = u - (1.0 - self.k);
        let y = if t <= 0.0 {
            0.0
        } else if u < 1.0 + self.k {
            let tau = 0.5 * t * self.inv_k;
            -2.0 * self.k * tau * tau * tau * tau * (tau * (tau - 3.0) + 2.5)
        } else {
            1.0 - u
        };
        if x < 0.0 { -y } else { y }
    }

    /// Antiderivative of `rho`: `F(x) - x^2 / 2`. Even in x.
    fn r(&self, x: f64) -> f64 {
        let u = x.abs();
        let t = u - (1.0 - self.k);
        if t <= 0.0 {
            0.0
        } else if u < 1.0 + self.k {
            let tau = 0.5 * t * self.inv_k;
            let tau2 = tau * tau;
            -4.0 * self.k * self.k * tau2 * tau2 * tau * (tau2 * (1.0 / 7.0) - 0.5 * tau + 0.5)
        } else {
            u + self.c - 0.5 * u * u
        }
    }
}

/// The default is transparent: every knob at zero, fully wet.
impl Default for Settings {
    fn default() -> Self {
        Self {
            input_db: 0.0,
            slam_db: 0.0,
            bright: 0.0,
            asym: 0.0,
            ceiling_db: 0.0,
            warmth: 0.0,
            mix: 1.0,
            delta: false,
            output_db: 0.0,
            oversample: true,
            low_cut_hz: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Settings {
    /// Gain ahead of everything, dry path included, so it pushes the signal into the clipper.
    pub input_db: f32,
    pub slam_db: f32,
    pub bright: f32,
    pub asym: f32,
    pub ceiling_db: f32,
    /// Tilts the distortion toward the lows: it comes out filtered by (1 + warmth z^-1).
    pub warmth: f32,
    /// Dry/wet, 0 to 1. The wet path is scaled by 1/g, so below the knee it equals the dry.
    pub mix: f32,
    /// Play only what the clipper removed (dry minus wet), whatever Mix says.
    pub delta: bool,
    /// Gain after everything, the ceiling clamp included, so it can pass the ceiling.
    pub output_db: f32,
    /// Run the curve at twice the host rate between linear-phase filters: far less aliasing, at
    /// `LATENCY` samples. Off is zero latency.
    pub oversample: bool,
    /// First-order low cut on the wet signal, in Hz. 0 is off and skips the filter entirely.
    pub low_cut_hz: f32,
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Consts {
    input: f64,
    output: f64,
    /// g / c: the shaper works in units of the ceiling.
    drive: f64,
    b: f64,
    a: f64,
    c: f64,
    warmth: f64,
    /// 1 / g: takes the wet path back to the input's level.
    inv_g: f64,
    /// Output is `dry * x + wet * clipped`.
    dry: f64,
    wet: f64,
    /// Per-sample decay of the level follower that scales Asym.
    env_decay: f64,
    /// Low cut: tan(pi * cutoff / sample rate), or 0 for off. Set by `Clipper::process`, which
    /// knows the host rate.
    hp_k: f64,
    /// Below this |d| nothing is removed: 1 - k.
    linear: f64,
    /// 1/k before transient tightening.
    inv_k: f64,
}

fn db_to_gain(db: f32) -> f64 {
    10f64.powf(db as f64 / 20.0)
}

pub fn ceiling_gain(db: f32) -> f32 {
    db_to_gain(db) as f32
}

impl Settings {
    /// `rate` is sample_rate / 48000.
    /// Low-cut coefficient for a host rate of `host_rate * 48000`.
    fn low_cut_k(&self, host_rate: f64) -> f64 {
        if self.low_cut_hz > 0.0 {
            (std::f64::consts::PI * self.low_cut_hz as f64 / (48_000.0 * host_rate)).tan()
        } else {
            0.0
        }
    }

    fn derive(&self, rate: f64) -> Consts {
        let g = db_to_gain(self.slam_db);
        let c = ceiling_gain(self.ceiling_db) as f64;
        // Nearly hard at Slam 0 so an insert is transparent; softest around +6 dB, then
        // hardening again as 0.5 / g.
        let k = (self.slam_db as f64 / 24.0).min(0.5 / g).max(0.01);
        Consts {
            input: db_to_gain(self.input_db),
            output: db_to_gain(self.output_db),
            drive: g / c,
            // The first difference shrinks as the sample rate rises, so b grows with it.
            b: self.bright as f64 * rate,
            a: self.asym as f64,
            c,
            warmth: self.warmth as f64,
            inv_g: 1.0 / g,
            dry: if self.delta {
                1.0
            } else {
                1.0 - self.mix as f64
            },
            wet: if self.delta { -1.0 } else { self.mix as f64 },
            env_decay: (-1.0 / (BIAS_SECONDS * 48_000.0 * rate)).exp(),
            hp_k: 0.0,
            linear: 1.0 - k,
            inv_k: 1.0 / k,
        }
    }
}

/// The static curve for drawing: no ADAA, filters or feedback. Build it once per frame.
pub struct Transfer {
    p: Consts,
    curve: Curve,
}

impl Transfer {
    pub fn new(settings: &Settings) -> Self {
        let p = settings.derive(1.0);
        Self {
            curve: Curve::new(p.inv_k),
            p,
        }
    }

    /// Output for one input level.
    pub fn at(&self, x: f32) -> f32 {
        let (p, x) = (&self.p, x as f64);
        // The bias grows with level, up to the knob's value at the ceiling.
        let a = p.a * (p.drive * x.abs()).min(1.0);
        let d = p.drive * x + a;
        let wet = ((d + self.curve.rho(d) - a) * p.c).clamp(-p.c, p.c) * p.inv_g;
        (p.dry * x + p.wet * wet) as f32
    }
}

/// Peak between samples, for a meter. Interpolates the signal 4x with three windowed-sinc
/// fractional delays of 12 taps each. It reads the finished output and adds no latency to it.
/// Reads low for content near Nyquist, where 12 taps roll off.
pub struct TruePeak {
    taps: [[f32; 12]; 3],
    /// The last 12 samples. The interpolation runs between `window[5]` and `window[6]`.
    window: [f32; 12],
}

impl Default for TruePeak {
    fn default() -> Self {
        let mut taps = [[0.0; 12]; 3];
        for (p, row) in taps.iter_mut().enumerate() {
            let delay = (p + 1) as f64 / 4.0;
            for (k, tap) in row.iter_mut().enumerate() {
                let t = 5.0 + delay - k as f64;
                let sinc = (std::f64::consts::PI * t).sin() / (std::f64::consts::PI * t);
                let hann = 0.5 + 0.5 * (std::f64::consts::PI * t / 6.0).cos();
                *tap = (sinc * hann) as f32;
            }
        }
        Self {
            taps,
            window: [0.0; 12],
        }
    }
}

impl TruePeak {
    /// Highest absolute value, between samples included, over `samples`.
    pub fn process(&mut self, samples: &[f32]) -> f32 {
        let mut peak = 0.0f32;
        for &x in samples {
            self.window.rotate_left(1);
            self.window[11] = x;
            peak = peak.max(self.window[5].abs());
            for row in &self.taps {
                let v: f32 = row.iter().zip(&self.window).map(|(a, b)| a * b).sum();
                peak = peak.max(v.abs());
            }
        }
        peak
    }
}

#[derive(Clone, Copy)]
struct Channel {
    /// Previous sample at the doubled rate.
    u1: f64,
    d1: f64,
    /// What the clipper removed from the previous doubled-rate sample.
    r1: f64,
    /// Peak follower of the drive level, scaling the bias.
    env: f64,
    /// Low cut: last wet input and output.
    hp_x1: f64,
    hp_y1: f64,
    /// Input after Input gain, host rate. Newest at `xp`.
    xs: [f64; RING],
    xp: usize,
    /// Wet signal at the doubled rate. Newest at `vp`.
    vs: [f64; RING],
    vp: usize,
}

impl Channel {
    fn rest() -> Self {
        Self {
            u1: 0.0,
            d1: 0.0,
            r1: 0.0,
            env: 0.0,
            hp_x1: 0.0,
            hp_y1: 0.0,
            xs: [0.0; RING],
            xp: 0,
            vs: [0.0; RING],
            vp: 0,
        }
    }

    fn push_x(&mut self, x: f64) {
        self.xp = (self.xp + 1) & MASK;
        self.xs[self.xp] = x;
    }

    fn x_at(&self, lag: usize) -> f64 {
        self.xs[self.xp.wrapping_sub(lag) & MASK]
    }

    fn push_v(&mut self, v: f64) {
        self.vp = (self.vp + 1) & MASK;
        self.vs[self.vp] = v;
    }

    fn v_at(&self, lag: usize) -> f64 {
        self.vs[self.vp.wrapping_sub(lag) & MASK]
    }

    /// True when silence in would give silence out: every stored sample is inaudible.
    fn quiet(&self) -> bool {
        let silent = |v: &f64| v.abs() <= SILENCE as f64;
        self.u1.abs() <= SILENCE as f64
            && self.hp_y1.abs() <= SILENCE as f64
            && self.r1 == 0.0
            && self.xs.iter().all(silent)
            && self.vs.iter().all(silent)
    }
}

/// The curve for one doubled-rate sample `u`: the wet signal before downsampling.
fn shape(z: &mut Channel, u: f64, p: &Consts, rate: f64, limit: f64) -> f64 {
    // Dynamic bias: Asym scales with how hard the signal is driven, so quiet passages stay
    // symmetric and only the peaks lean. The bias cancels below the knee, so it can move every
    // sample without a click. It is at most 0.6, under the knee start (>= 0.75).
    z.env = (p.drive * u.abs()).min(MAX_STATE).max(z.env * p.env_decay);
    let a = p.a * z.env.min(1.0);
    let du = u - z.u1;
    let d = p.drive * (u + p.b * du) + a;
    // Most samples stay below the knee: then nothing is removed and the curve is skipped.
    // Transient tightening only narrows the knee, so `linear` is a safe bound.
    let removed = if d.abs() <= p.linear && z.d1.abs() <= p.linear {
        0.0
    } else {
        let curve = Curve::new(knee_inverse(p.inv_k, du.abs() * rate));
        let diff = d - z.d1;
        // Both ends use this sample's knee, so this is the exact mean of that curve.
        if diff.abs() > 1e-5 {
            (curve.r(d) - curve.r(z.d1)) / diff
        } else {
            curve.rho(0.5 * (d + z.d1))
        }
    };
    // The emphasis comes back off the clean part only; what was removed keeps its highs, so
    // below the knee nothing changes and clipped peaks get brighter distortion. s(a) == a
    // (a <= 0.6 is always below the knee), so the bias cancels.
    let out = p.drive * u + removed + p.warmth * z.r1;
    z.u1 = u;
    z.d1 = d;
    z.r1 = removed.clamp(-MAX_STATE, MAX_STATE);
    (out * p.c).clamp(-limit, limit) * p.inv_g
}

/// One channel over at most `BLOCK` samples. `RAMP` is false when no parameter is moving.
/// `rate` is the sample rate the curve runs at, over 48000. `filter` is the halfband, or `None`
/// to run at the host rate with no latency.
fn run<const RAMP: bool>(
    channel: &mut Channel,
    samples: &mut [f32],
    mut p: Consts,
    step: Consts,
    rate: f64,
    ceiling: f32,
    filter: Option<&Filter>,
) {
    let mut z = *channel;
    for sample in samples {
        if RAMP {
            p.input += step.input;
            p.output += step.output;
            p.drive += step.drive;
            p.b += step.b;
            p.a += step.a;
            p.c += step.c;
            p.warmth += step.warmth;
            p.hp_k += step.hp_k;
            p.inv_g += step.inv_g;
            p.dry += step.dry;
            p.wet += step.wet;
            p.linear += step.linear;
            p.inv_k += step.inv_k;
        }

        let mut x = *sample as f64;
        if !x.is_finite() {
            x = 0.0;
            z = Channel::rest();
        }
        z.push_x(x * p.input);

        // A falling ceiling applies at once.
        let limit = (p.c as f32).min(ceiling) as f64;
        let (wet, dry) = if let Some(f) = filter {
            // Up: the even phase is the filter, the odd phase is the input held back.
            let even = f.up(&z);
            let odd = z.x_at((f.centre - 1) / 2);
            let first = shape(&mut z, even, &p, rate, limit);
            z.push_v(first);
            // Down: one output per pair, on the even sample.
            let filtered = f.down(&z);
            let second = shape(&mut z, odd, &p, rate, limit);
            z.push_v(second);
            // Gibbs ripple from the filter can pass the ceiling a little: trim it. Only the wet
            // path is clamped, since clamping the sum would hard clip the dry signal.
            let bound = limit * p.inv_g;
            ((0.5 * filtered).clamp(-bound, bound), z.x_at(f.centre))
        } else {
            let x = z.x_at(0);
            (shape(&mut z, x, &p, rate, limit), x)
        };
        // First-order low cut on the wet signal only. Off skips it, and keeps its state on the
        // signal so turning it on starts smoothly. Its overshoot is trimmed to the ceiling.
        let wet = if p.hp_k > 0.0 {
            let b = 1.0 / (1.0 + p.hp_k);
            let y = b * (wet - z.hp_x1) + (1.0 - p.hp_k) * b * z.hp_y1;
            z.hp_x1 = wet;
            z.hp_y1 = y;
            let bound = limit * p.inv_g;
            y.clamp(-bound, bound)
        } else {
            z.hp_x1 = wet;
            z.hp_y1 = wet;
            wet
        };
        *sample = (p.output * (p.dry * dry + p.wet * wet)) as f32;
    }
    *channel = z;
}

pub struct Clipper {
    /// sample_rate / 48000.
    rate: f64,
    current: Consts,
    /// False after a reset: the next block snaps to its parameters and sets d1 = a.
    primed: bool,
    channels: [Channel; 2],
    filter: Filter,
    oversample: bool,
}

impl Default for Clipper {
    fn default() -> Self {
        Self {
            rate: 1.0,
            current: Consts::default(),
            primed: false,
            channels: [Channel::rest(); 2],
            filter: halfband(LIVE),
            oversample: true,
        }
    }
}

impl Clipper {
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.rate = sample_rate as f64 / 48_000.0;
        self.reset();
    }

    /// Offline renders get the longer filter: its extra latency is compensated like any other.
    pub fn set_offline(&mut self, offline: bool) {
        self.filter = halfband(if offline { OFFLINE } else { LIVE });
        self.reset();
    }

    /// Samples the host should compensate for.
    pub fn latency(&self, oversample: bool) -> u32 {
        if oversample {
            self.filter.centre as u32
        } else {
            0
        }
    }

    pub fn reset(&mut self) {
        self.primed = false;
    }

    /// True when silence in would now give silence out.
    fn settled(&self) -> bool {
        !self.primed || self.channels.iter().all(Channel::quiet)
    }

    /// Processes up to two channels in place.
    pub fn process(&mut self, io: &mut [&mut [f32]], settings: Settings) {
        // Asleep: write zeros and skip. The next audible block restarts from rest.
        // NaN fails the comparison, so it is never mistaken for silence.
        if self.settled() && io.iter().all(|c| c.iter().all(|x| x.abs() <= SILENCE)) {
            io.iter_mut().for_each(|c| c.fill(0.0));
            self.primed = false;
            return;
        }
        let len = io.first().map_or(0, |c| c.len());
        // Switching changes the latency, so start over rather than mix the two paths.
        if settings.oversample != self.oversample {
            self.oversample = settings.oversample;
            self.primed = false;
        }
        let rate = if self.oversample { 2.0 } else { 1.0 } * self.rate;
        let mut target = settings.derive(rate);
        target.hp_k = settings.low_cut_k(self.rate);
        let ceiling = target.c as f32;
        // No filters, no latency: the curve runs at the host rate.
        let filter = self.oversample.then_some(&self.filter);

        for start in (0..len).step_by(BLOCK) {
            let n = BLOCK.min(len - start);
            if !self.primed {
                self.primed = true;
                self.current = target;
                self.channels = [Channel::rest(); 2];
            }
            let from = self.current;
            let inv_n = 1.0 / n as f64;
            let step = Consts {
                input: (target.input - from.input) * inv_n,
                output: (target.output - from.output) * inv_n,
                drive: (target.drive - from.drive) * inv_n,
                b: (target.b - from.b) * inv_n,
                a: (target.a - from.a) * inv_n,
                // Set by the sample rate, which snaps on reset, so it never ramps.
                env_decay: 0.0,
                c: (target.c - from.c) * inv_n,
                warmth: (target.warmth - from.warmth) * inv_n,
                hp_k: (target.hp_k - from.hp_k) * inv_n,
                inv_g: (target.inv_g - from.inv_g) * inv_n,
                dry: (target.dry - from.dry) * inv_n,
                wet: (target.wet - from.wet) * inv_n,
                linear: (target.linear - from.linear) * inv_n,
                inv_k: (target.inv_k - from.inv_k) * inv_n,
            };

            // Knobs are almost always still: that path has no per-sample ramp arithmetic.
            let moving = from != target;
            for (channel, samples) in self.channels.iter_mut().zip(io.iter_mut()) {
                let samples = &mut samples[start..start + n];
                if moving {
                    run::<true>(channel, samples, from, step, rate, ceiling, filter);
                } else {
                    run::<false>(channel, samples, from, step, rate, ceiling, filter);
                }
            }
            self.current = target;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const SR: f64 = 48_000.0;
    const DEFAULT: Settings = Settings {
        input_db: 0.0,
        output_db: 0.0,
        slam_db: 6.0,
        bright: 0.3,
        asym: 0.08,
        ceiling_db: -1.0,
        warmth: 0.0,
        mix: 1.0,
        delta: false,
        oversample: true,
        low_cut_hz: 0.0,
    };

    fn sine(freq: f64, amp: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (amp * (TAU * freq * i as f64 / SR).sin()) as f32)
            .collect()
    }

    fn noise(amp: f32, n: usize) -> Vec<f32> {
        let mut state = 0x2545_f491_u32;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                amp * (state as f32 / u32::MAX as f32 * 2.0 - 1.0)
            })
            .collect()
    }

    fn run(clipper: &mut Clipper, input: &[f32], settings: Settings) -> Vec<f32> {
        let mut out = input.to_vec();
        clipper.process(&mut [&mut out], settings);
        out
    }

    /// Output lined up with the input: what a host does after compensating the latency.
    fn aligned(clipper: &mut Clipper, input: &[f32], settings: Settings) -> Vec<f32> {
        let latency = clipper.latency(settings.oversample) as usize;
        let mut padded = input.to_vec();
        padded.resize(input.len() + latency, 0.0);
        run(clipper, &padded, settings)[latency..].to_vec()
    }

    /// The filters' passband ripple, and what that costs below the knee.
    const RIPPLE: f32 = 1e-3;

    #[test]
    fn latency_is_what_we_report_and_clean_audio_is_flat() {
        for offline in [false, true] {
            let mut clipper = Clipper::default();
            clipper.set_offline(offline);
            let latency = clipper.latency(true) as usize;
            assert_eq!(latency, if offline { 23 } else { 11 });
            let mut impulse = vec![0.0; 256];
            impulse[100] = 0.05;
            let out = run(&mut clipper, &impulse, DEFAULT);
            let peak = (0..out.len())
                .max_by(|&a, &b| out[a].abs().total_cmp(&out[b].abs()))
                .unwrap();
            assert_eq!(peak, 100 + latency);
            // Linear phase: the response mirrors around the peak.
            for k in 1..=20 {
                assert!((out[peak - k] - out[peak + k]).abs() < 1e-7, "tap {k}");
            }
            // Flat to 15 kHz.
            for freq in [100.0, 1000.0, 8000.0, 15_000.0] {
                clipper.reset();
                let y = aligned(&mut clipper, &sine(freq, 0.1, 4800), DEFAULT);
                // 4320 samples is a whole number of cycles at each of these.
                let gain = amplitude(&y[240..4560], freq, SR) / 0.1;
                assert!((gain - 1.0).abs() < 1e-3, "{freq} Hz: {gain}");
            }
        }
    }

    #[test]
    fn oversampling_off_has_no_latency_and_leaves_clean_audio_alone() {
        let off = Settings {
            oversample: false,
            ..Settings::default()
        };
        assert_eq!(Clipper::default().latency(off.oversample), 0);
        let mut impulse = vec![0.0; 64];
        impulse[10] = 0.05;
        let out = run(&mut Clipper::default(), &impulse, off);
        assert_eq!(out, impulse);
        let amp = 10f64.powf(-0.1 / 20.0);
        for freq in [50.0, 1000.0, 20_000.0] {
            let input = sine(freq, amp, 4800);
            let out = run(&mut Clipper::default(), &input, off);
            for (x, y) in input.iter().zip(out) {
                assert!((x - y).abs() < 1e-6, "{freq} Hz");
            }
        }
    }

    #[test]
    fn the_offline_filter_aliases_less_than_the_live_one() {
        let mut total = 0.0;
        for slam_db in [12.0, 18.0] {
            for freq in [1010.0, 4990.0, 8990.0] {
                let input = sine(freq, 0.8, 49_000);
                let at = |offline| {
                    let s = Settings {
                        slam_db,
                        asym: 0.0,
                        ..DEFAULT
                    };
                    let mut clipper = Clipper::default();
                    clipper.set_offline(offline);
                    let y = run(&mut clipper, &input, s);
                    inharmonic_energy(&y[1000..], freq)
                };
                total += 10.0 * (at(true) / at(false)).log10();
            }
        }
        let db = total / 6.0;
        println!("aliased energy, offline vs live filter, mean of 6: {db:.2} dB");
        assert!(db < -2.0, "{db} dB");
    }

    #[test]
    fn oversampling_aliases_less_than_off() {
        let mut total = 0.0;
        for freq in [1010.0, 4990.0, 8990.0] {
            let input = sine(freq, 0.8, 49_000);
            let at = |oversample| {
                let s = Settings {
                    slam_db: 18.0,
                    oversample,
                    ..DEFAULT
                };
                let y = run(&mut Clipper::default(), &input, s);
                inharmonic_energy(&y[1000..], freq)
            };
            total += 10.0 * (at(true) / at(false)).log10();
        }
        let db = total / 3.0;
        println!("aliased energy, 2x vs off, mean of 3: {db:.2} dB");
        assert!(db < -3.0, "{db} dB");
    }

    #[test]
    fn true_peak_finds_the_peak_between_samples() {
        // A full-scale sine a quarter of the sample rate, 45 degrees off the samples: every
        // sample is 0.707 and the waveform reaches 1.0 between them.
        let sine: Vec<f32> = (0..400)
            .map(|i| {
                (std::f64::consts::FRAC_PI_2 * i as f64 + std::f64::consts::FRAC_PI_4).sin() as f32
            })
            .collect();
        let sample_peak = sine.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((sample_peak - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        let mut meter = TruePeak::default();
        let (first, second) = sine.split_at(137);
        let peak = meter.process(first).max(meter.process(second));
        assert!((0.97..1.03).contains(&peak), "{peak}");
        // Never below the sample peak, and silent stays silent.
        let mut meter = TruePeak::default();
        assert_eq!(meter.process(&[0.0; 64]), 0.0);
        assert!(meter.process(&[0.3, -0.5, 0.2, 0.1]) >= 0.0);
    }

    #[test]
    fn low_cut_removes_the_wet_lows_and_never_cancels_against_the_dry() {
        let amp = 0.2;
        let level = |freq: f64, mix: f32, low_cut_hz: f32| {
            let s = Settings {
                mix,
                low_cut_hz,
                ..Settings::default()
            };
            let mut clipper = Clipper::default();
            let y = aligned(&mut clipper, &sine(freq, amp, 9600), s);
            // A whole number of cycles at every frequency used.
            amplitude(&y[2400..7200], freq, SR) / amp
        };
        // Fully wet: first order, so a quarter of the level an octave below the corner... and
        // flat well above it.
        assert!(
            (level(50.0, 1.0, 200.0) - 0.2425).abs() < 0.01,
            "{}",
            level(50.0, 1.0, 200.0)
        );
        assert!((level(200.0, 1.0, 200.0) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01);
        assert!((level(4000.0, 1.0, 200.0) - 1.0).abs() < 0.01);
        // Off is the plain signal.
        assert!((level(50.0, 1.0, 0.0) - 1.0).abs() < 0.01);
        // Half dry: the wet share can lose its lows but never subtracts from the dry.
        for freq in [30.0, 100.0, 200.0, 400.0, 1000.0] {
            let g = level(freq, 0.5, 200.0);
            assert!((0.49..=1.01).contains(&g), "{freq} Hz: {g}");
        }
    }

    #[test]
    fn bias_follows_level() {
        // Slam 12: g = 3.98, knee from 0.874. A drive level of 0.62 plus the full bias of 0.3
        // would reach 0.92 and clip; scaled by the level it reaches 0.81 and does not.
        let off = Settings {
            slam_db: 12.0,
            asym: 0.3,
            oversample: false,
            ..Settings::default()
        };
        let g = db_to_gain(12.0);
        let error = |level: f64| {
            let input = sine(300.0, level / g, 4800);
            let out = run(&mut Clipper::default(), &input, off);
            input
                .iter()
                .zip(out)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max)
        };
        assert!(error(0.62) < 1e-6, "{}", error(0.62));
        assert!(error(0.95) > 1e-3, "{}", error(0.95));
    }

    #[test]
    fn ceiling_is_never_exceeded() {
        let loud = 10f32.powf(24.0 / 20.0);
        let mut signals = vec![noise(loud, 4800)];
        for freq in [20.0, 100.0, 1000.0, 5000.0, 11_999.0, 20_000.0] {
            signals.push(sine(freq, 1.0, 4800));
        }
        let mut impulses = vec![0.0; 4800];
        impulses[100] = 100.0;
        impulses[200] = -100.0;
        signals.push(impulses);
        let mut bad = sine(440.0, 1.0, 4800);
        for (i, v) in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
        ]
        .into_iter()
        .enumerate()
        {
            bad[10 + i * 97] = v;
        }
        signals.push(bad);

        // One clipper across the whole sweep, so parameter ramps are covered too.
        let mut clipper = Clipper::default();
        for slam_db in [0.0, 6.0, 12.0, 24.0] {
            for bright in [0.0, 0.5, 2.0] {
                for asym in [0.0, 0.08, 0.6] {
                    for ceiling_db in [0.0, -12.0, -1.0] {
                        let warmth = [1.5, 0.0, 0.45][(slam_db as usize / 6) % 3];
                        let mix = 1.0;
                        let s = Settings {
                            input_db: 0.0,
                            output_db: 0.0,
                            slam_db,
                            bright,
                            asym,
                            ceiling_db,
                            warmth,
                            mix,
                            delta: false,
                            oversample: true,
                            low_cut_hz: 0.0,
                        };
                        let c = ceiling_gain(ceiling_db);
                        // Alternating modes on one clipper also covers switching.
                        for (oversample, low_cut_hz) in
                            [(true, 0.0), (false, 150.0), (true, 40.0), (false, 0.0)]
                        {
                            let s = Settings {
                                oversample,
                                low_cut_hz,
                                ..s
                            };
                            for signal in &signals {
                                for y in run(&mut clipper, signal, s) {
                                    assert!(y.abs() <= c, "{y} > {c}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn curve_is_continuous_and_f_prime_is_s() {
        for k in [0.01, 0.1, 0.5] {
            let curve = Curve::new(1.0 / k);
            let s = |x: f64| x + curve.rho(x);
            let f = |x: f64| curve.r(x) + 0.5 * x * x;
            for edge in [1.0 - k, 1.0 + k] {
                let (lo, hi) = (edge - 1e-9, edge + 1e-9);
                assert!((s(hi) - s(lo)).abs() < 1e-8);
                assert!((f(hi) - f(lo)).abs() < 1e-8);
                // Quintic: the slope and its rate of change are continuous too.
                let h = 1e-4 * k;
                let slope = |x: f64| (s(x + h) - s(x - h)) / (2.0 * h);
                let bend = |x: f64| (slope(x + h) - slope(x - h)) / (2.0 * h);
                assert!((slope(edge + 3.0 * h) - slope(edge - 3.0 * h)).abs() < 1e-3);
                assert!((bend(edge + 3.0 * h) - bend(edge - 3.0 * h)).abs() * k < 1e-2);
            }
            for i in -3000..3000 {
                let x = i as f64 * 0.001 + 0.000_37;
                let h = 1e-6;
                let slope = (f(x + h) - f(x - h)) / (2.0 * h);
                assert!((slope - s(x)).abs() < 1e-4, "k={k} x={x}");
            }
        }
    }

    /// Energy that is neither DC nor a harmonic of `freq` below Nyquist.
    fn inharmonic_energy(y: &[f32], freq: f64) -> f64 {
        let n = y.len() as f64;
        let total: f64 = y.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / n;
        let dc = y.iter().map(|&v| v as f64).sum::<f64>() / n;
        let harmonics: f64 = (1..)
            .take_while(|&h| freq * (h as f64) < SR / 2.0)
            .map(|h| {
                let w = TAU * freq * h as f64 / SR;
                let (mut re, mut im) = (0.0, 0.0);
                for (i, &v) in y.iter().enumerate() {
                    re += v as f64 * (w * i as f64).cos();
                    im += v as f64 * (w * i as f64).sin();
                }
                2.0 * (re * re + im * im) / (n * n)
            })
            .sum();
        (total - dc * dc - harmonics).max(1e-12)
    }

    #[test]
    fn adaa_aliases_less_than_a_hard_clip() {
        // Single cases vary by several dB, so average a spread of them.
        let mut total = 0.0;
        let mut cases = 0.0;
        for slam_db in [12.0, 18.0] {
            for freq in [1010.0, 4990.0, 8990.0] {
                // No bias: the reference below is a plain clip.
                let s = Settings {
                    slam_db,
                    asym: 0.0,
                    ..DEFAULT
                };
                let p = s.derive(1.0);
                let input = sine(freq, 0.8, 49_000);
                let adaa = run(&mut Clipper::default(), &input, s);
                let mut x1 = 0.0;
                let naive: Vec<f32> = input
                    .iter()
                    .map(|&x| {
                        let x = x as f64;
                        let d = p.drive * (x + p.b * (x - x1)) + p.a;
                        let out = d.clamp(-1.0, 1.0) - p.a - p.drive * p.b * (x - x1);
                        x1 = x;
                        (((out * p.c) as f32).clamp(-p.c as f32, p.c as f32)) * p.inv_g as f32
                    })
                    .collect();
                total += 10.0
                    * (inharmonic_energy(&adaa[1000..], freq)
                        / inharmonic_energy(&naive[1000..], freq))
                    .log10();
                cases += 1.0;
            }
        }
        let db = total / cases;
        println!("aliased energy, ADAA vs naive hard clip, mean of {cases}: {db:.2} dB");
        assert!(db < -8.0, "{db} dB");
    }

    #[test]
    fn silence_stays_silent() {
        let mut clipper = Clipper::default();
        for asym in [0.0, 0.08, 0.3, 0.6] {
            let s = Settings {
                asym,
                slam_db: 24.0,
                ..DEFAULT
            };
            clipper.reset();
            assert!(run(&mut clipper, &[0.0; 512], s).iter().all(|&y| y == 0.0));
        }
        // While Asym ramps, the residual stays under -120 dBFS.
        let s = Settings {
            asym: 0.0,
            ..DEFAULT
        };
        assert!(
            run(&mut clipper, &[0.0; 512], s)
                .iter()
                .all(|&y| y.abs() < 1e-6)
        );
    }

    fn max_step(y: &[f32]) -> f32 {
        y.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn parameter_sweeps_do_not_click() {
        let input = sine(200.0, 0.8, 48_000);
        let at = |param: usize, t: f32| {
            let mut s = DEFAULT;
            match param {
                0 => s.slam_db = 24.0 * t,
                1 => s.bright = 2.0 * t,
                2 => s.asym = 0.6 * t,
                3 => s.ceiling_db = -12.0 + 12.0 * t,
                4 => s.warmth = 1.5 * t,
                _ => s.mix = t,
            }
            s
        };
        for param in 0..6 {
            // Largest step the signal makes anywhere in the range with the knob held still.
            let normal = (0..=20)
                .map(|i| {
                    max_step(&run(
                        &mut Clipper::default(),
                        &input,
                        at(param, i as f32 / 20.0),
                    ))
                })
                .fold(0.0, f32::max);
            for down in [false, true] {
                let mut clipper = Clipper::default();
                let mut out = input.clone();
                let blocks = out.len() / BLOCK;
                for (i, block) in out.chunks_mut(BLOCK).enumerate() {
                    let t = i as f32 / (blocks - 1) as f32;
                    let s = at(param, if down { 1.0 - t } else { t });
                    clipper.process(&mut [block], s);
                }
                let swept = max_step(&out);
                assert!(swept <= normal * 1.05, "param {param}: {swept} > {normal}");
            }
        }
    }

    fn amplitude(y: &[f32], freq: f64, sr: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in y.iter().enumerate() {
            let w = TAU * freq * i as f64 / sr;
            re += v as f64 * w.cos();
            im += v as f64 * w.sin();
        }
        2.0 * re.hypot(im) / y.len() as f64
    }

    #[test]
    fn warmth_adds_low_distortion_and_leaves_clean_signal_alone() {
        // Dense tones on a 10 Hz grid, lows loudest.
        let tones = [
            50.0, 80.0, 130.0, 210.0, 340.0, 550.0, 890.0, 1440.0, 2330.0, 3770.0,
        ];
        let mut input = vec![0.0f32; 5800];
        for (n, &f) in tones.iter().enumerate() {
            for (i, v) in input.iter_mut().enumerate() {
                let phase = TAU * f * i as f64 / SR + (n * n) as f64;
                *v += (0.15 * (50.0 / f).sqrt() * phase.sin()) as f32;
            }
        }
        let low_distortion = |warmth| {
            let s = Settings {
                slam_db: 12.0,
                warmth,
                ..Settings::default()
            };

            let error: Vec<f32> = aligned(&mut Clipper::default(), &input, s)
                .iter()
                .zip(&input)
                .map(|(y, x)| y - x)
                .collect();
            (1..=50)
                .map(|k| amplitude(&error[1000..], k as f64 * 10.0, SR).powi(2))
                .sum::<f64>()
        };
        let db = 10.0 * (low_distortion(0.7) / low_distortion(0.0)).log10();
        println!("distortion below 500 Hz at warmth 0.7: {db:+.1} dB");
        assert!(db > 2.0);

        let quiet = sine(1000.0, 0.05, 4800);
        let at = |warmth| {
            let s = Settings { warmth, ..DEFAULT };
            run(&mut Clipper::default(), &quiet, s)
        };
        assert_eq!(at(0.9), at(0.0));
    }

    #[test]
    fn below_the_knee_the_track_is_untouched() {
        for freq in [100.0, 10_000.0, 15_000.0] {
            let input = sine(freq, 0.1, 4800);
            for bright in [0.0, 0.5, 2.0] {
                let s = Settings {
                    slam_db: 0.0,
                    bright,
                    ceiling_db: 0.0,
                    warmth: 0.9,
                    ..DEFAULT
                };
                let out = aligned(&mut Clipper::default(), &input, s);
                for (x, y) in input.iter().zip(out).skip(100).take(input.len() - 200) {
                    assert!((x - y).abs() < RIPPLE, "{freq} Hz, bright {bright}");
                }
            }
        }
    }

    #[test]
    fn pre_emphasis_is_the_same_at_any_sample_rate() {
        let gain_db = |sr: f64| {
            let s = Settings {
                bright: 1.0,
                ..DEFAULT
            };
            let b = s.derive(sr / 48_000.0).b;
            let w = TAU * 1000.0 / sr;
            20.0 * (1.0 + b - b * w.cos()).hypot(b * w.sin()).log10()
        };
        for sr in [44_100.0, 96_000.0, 192_000.0] {
            assert!((gain_db(sr) - gain_db(48_000.0)).abs() < 0.1, "{sr}");
        }
    }

    #[test]
    fn sleeps_after_silence_and_wakes_clean() {
        let loud = sine(1000.0, 1.0, 4800);
        let s = Settings {
            slam_db: 24.0,
            bright: 1.0,
            warmth: 0.9,
            ..DEFAULT
        };
        let mut clipper = Clipper::default();
        run(&mut clipper, &loud, s);
        run(&mut clipper, &[1e-8; 512], s);
        assert!(run(&mut clipper, &[1e-8; 512], s).iter().all(|&y| y == 0.0));
        assert!(!clipper.primed, "should be asleep");
        assert_eq!(
            run(&mut clipper, &loud, s),
            run(&mut Clipper::default(), &loud, s)
        );
    }

    #[test]
    fn insert_is_transparent() {
        // The narrowest knee starts at 0.99 (-0.09 dBFS).
        let amp = 10f64.powf(-0.1 / 20.0);
        for freq in [50.0, 1000.0, 15_000.0] {
            let input = sine(freq, amp, 4800);
            let out = aligned(&mut Clipper::default(), &input, Settings::default());
            for (x, y) in input.iter().zip(out).skip(100).take(input.len() - 200) {
                assert!((x - y).abs() < RIPPLE, "{freq} Hz: {x} -> {y}");
            }
        }
    }

    #[test]
    fn ceiling_does_not_change_level_below_the_knee() {
        let input = sine(1000.0, 0.1, 4800);
        for ceiling_db in [-12.0, -6.0, 0.0] {
            let s = Settings {
                ceiling_db,
                ..Settings::default()
            };
            for (x, y) in input
                .iter()
                .zip(aligned(&mut Clipper::default(), &input, s))
                .skip(100)
                .take(input.len() - 200)
            {
                assert!((x - y).abs() < RIPPLE, "{ceiling_db} dB");
            }
        }
    }

    #[test]
    fn below_the_threshold_wet_equals_dry_at_any_slam_and_mix() {
        // Quiet enough to stay under the knee after 24 dB of drive.
        let input = sine(1000.0, 0.02, 4800);
        for slam_db in [0.0, 6.0, 12.0, 24.0] {
            for mix in [0.0, 0.5, 1.0] {
                let s = Settings {
                    slam_db,
                    mix,
                    ..Settings::default()
                };
                let out = aligned(&mut Clipper::default(), &input, s);
                for (x, y) in input.iter().zip(out).skip(100).take(input.len() - 200) {
                    assert!((x - y).abs() < RIPPLE, "slam {slam_db} mix {mix}");
                }
            }
        }
    }

    #[test]
    fn mix_blends_dry_and_wet() {
        let input = sine(1000.0, 0.9, 4800);
        let at = |mix| {
            let s = Settings {
                slam_db: 12.0,
                mix,
                ..Settings::default()
            };
            aligned(&mut Clipper::default(), &input, s)
        };
        let (dry, half, wet) = (at(0.0), at(0.5), at(1.0));
        for i in 0..input.len() {
            assert!((dry[i] - input[i]).abs() < 1e-6);
            assert!((half[i] - 0.5 * (input[i] + wet[i])).abs() < 1e-6);
        }
    }

    #[test]
    fn in_parallel_only_the_wet_share_is_bounded() {
        let input = sine(1000.0, 4.0, 4800);
        let s = Settings {
            slam_db: 12.0,
            ceiling_db: -6.0,
            mix: 0.5,
            ..Settings::default()
        };
        let c = ceiling_gain(s.ceiling_db);
        for (x, y) in input
            .iter()
            .zip(aligned(&mut Clipper::default(), &input, s))
        {
            assert!((y - 0.5 * x).abs() <= 0.5 * c + 1e-6);
        }
    }

    #[test]
    fn delta_is_exactly_what_was_removed() {
        let input = sine(1000.0, 0.9, 4800);
        let s = Settings {
            slam_db: 12.0,
            mix: 0.3,
            ..Settings::default()
        };
        let at = |s| aligned(&mut Clipper::default(), &input, s);
        let wet = at(Settings { mix: 1.0, ..s });
        let delta = at(Settings { delta: true, ..s });
        for i in 0..input.len() {
            assert!((delta[i] - (input[i] - wet[i])).abs() < 1e-6);
        }
        // Nothing removed, nothing heard.
        let quiet = sine(1000.0, 0.02, 4800);
        let s = Settings { delta: true, ..s };
        let out = aligned(&mut Clipper::default(), &quiet, s);
        assert!(
            out.iter()
                .skip(100)
                .take(quiet.len() - 200)
                .all(|y| y.abs() < 0.02 * RIPPLE)
        );
    }

    #[test]
    fn input_gain_scales_everything_before_the_clipper() {
        let input = sine(1000.0, 0.1, 4800);
        let at = |input_db, mix| {
            let s = Settings {
                input_db,
                mix,
                ..Settings::default()
            };
            aligned(&mut Clipper::default(), &input, s)
        };
        let gain = db_to_gain(6.0) as f32;
        for mix in [0.0, 1.0] {
            for (x, y) in input
                .iter()
                .zip(at(6.0, mix))
                .skip(100)
                .take(input.len() - 200)
            {
                assert!((x * gain - y).abs() < RIPPLE, "mix {mix}");
            }
        }
        // Pushed into the knee, it clips: the output stops tracking the input.
        let loud = sine(1000.0, 0.5, 4800);
        let s = Settings {
            input_db: 12.0,
            ..Settings::default()
        };
        let out = run(&mut Clipper::default(), &loud, s);
        assert!(out.iter().all(|y| y.abs() <= 1.0));
        assert!(out.iter().any(|y| y.abs() > 0.95));
    }

    #[test]
    fn output_gain_comes_last() {
        let input = sine(1000.0, 0.1, 4800);
        let at = |output_db, mix| {
            let s = Settings {
                output_db,
                mix,
                ..Settings::default()
            };
            aligned(&mut Clipper::default(), &input, s)
        };
        let gain = db_to_gain(-6.0) as f32;
        for mix in [0.0, 1.0] {
            for (x, y) in input
                .iter()
                .zip(at(-6.0, mix))
                .skip(100)
                .take(input.len() - 200)
            {
                assert!((x * gain - y).abs() < RIPPLE, "mix {mix}");
            }
        }
        // After the clamp, so a hot output can pass the ceiling.
        let loud = sine(1000.0, 2.0, 4800);
        let s = Settings {
            output_db: 6.0,
            ..Settings::default()
        };
        let peak = run(&mut Clipper::default(), &loud, s)
            .iter()
            .fold(0.0f32, |m, y| m.max(y.abs()));
        assert!(peak > 1.5, "{peak}");
    }

    #[test]
    fn transients_tighten_the_knee() {
        assert_eq!(knee_inverse(2.0, 0.0), 2.0);
        assert!(knee_inverse(2.0, 0.5) > knee_inverse(2.0, 0.01));
        assert_eq!(knee_inverse(2.0, 1e9), 100.0);
    }

    /// `cargo test --release bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench() {
        for oversample in [true, false] {
            bench_at("clipping all the time", 1.0, oversample);
            bench_at("below the knee", 0.2, oversample);
        }
    }

    fn bench_at(label: &str, amp: f32, oversample: bool) {
        let mut left = noise(amp, 48_000);
        let mut right = noise(amp, 48_000);
        let (l0, r0) = (left.clone(), right.clone());
        let mut clipper = Clipper::default();
        let seconds = 600;
        let start = std::time::Instant::now();
        for _ in 0..seconds {
            left.copy_from_slice(&l0);
            right.copy_from_slice(&r0);
            for (l, r) in left.chunks_mut(512).zip(right.chunks_mut(512)) {
                clipper.process(
                    &mut [l, r],
                    std::hint::black_box(Settings {
                        oversample,
                        ..DEFAULT
                    }),
                );
            }
            std::hint::black_box((&left, &right));
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{label}, 2x {}: {:.2} ns per sample per channel, {:.4}% of one core at 48 kHz stereo",
            if oversample { "on" } else { "off" },
            elapsed * 1e9 / (seconds as f64 * SR * 2.0),
            elapsed / seconds as f64 * 100.0
        );
    }
}
