//! Tool models: the stylus follower, comb geometry, macro paths, and the
//! slow air drafts that drift across an open water bath.

use super::TineMove;
use super::geom::V2;

/// A tine dragged through a viscous bath cannot keep up with a fast mouse:
/// it chases the cursor at a bounded speed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Follower {
    pub pos: V2,
}

impl Follower {
    pub fn new(pos: V2) -> Self {
        Follower { pos }
    }

    /// Moves toward `target`; returns (start, end) positions for this frame.
    pub fn chase(&mut self, target: V2, max_speed: f32, dt: f32) -> (V2, V2) {
        let p0 = self.pos;
        let d = target - p0;
        let step = max_speed * dt;
        let l = d.len();
        self.pos = if l <= step { target } else { p0 + d * (step / l) };
        (p0, self.pos)
    }
}

/// A comb as wide as the tray: teeth every `spacing` all the way across,
/// none closer than half a spacing to a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CombSpec {
    /// Distance between teeth, cm.
    pub spacing: f32,
    /// Tooth radius, cm.
    pub radius: f32,
    /// Side-to-side wave while combing, cm. Zero for a straight pass.
    pub wave_amp: f32,
    /// Wavelength of that wave along the pass, cm.
    pub wave_len: f32,
}

impl Default for CombSpec {
    fn default() -> Self {
        CombSpec { spacing: 1.5, radius: 0.08, wave_amp: 0.0, wave_len: 6.0 }
    }
}

impl CombSpec {
    /// Teeth of a comb centred across a tray `width` wide.
    pub fn teeth_across(&self, width: f32) -> usize {
        ((width / self.spacing).floor() as usize).max(1)
    }
}

/// Offsets of the comb's teeth along `axis` from `anchor` (before any wave):
/// one tooth on the anchor and one every spacing from it, out to half a
/// spacing from the walls. `axis` is the unit direction the teeth are lined
/// up along (perpendicular to travel).
pub fn comb_offsets(spec: &CombSpec, anchor: V2, axis: V2, tray: V2) -> Vec<f32> {
    let s = spec.spacing.max(0.05);
    // The tray's extent along the axis, from the anchor.
    let corners = [V2::ZERO, V2::new(tray.x, 0.0), V2::new(0.0, tray.y), tray];
    let ts = corners.map(|c| (c - anchor).dot(axis));
    let lo = ts.iter().copied().fold(f32::INFINITY, f32::min) + 0.5 * s;
    let hi = ts.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 0.5 * s;
    // A little slack so a tooth exactly half a spacing from a wall stays.
    let eps = 1e-3 * s;
    let first = ((lo - eps) / s).ceil() as i64;
    let last = ((hi + eps) / s).floor() as i64;
    (first..=last).map(|k| k as f32 * s).collect()
}

fn wave(spec: &CombSpec, travelled: f32) -> f32 {
    if spec.wave_amp > 0.0 && spec.wave_len > 0.0 { spec.wave_amp * (std::f32::consts::TAU * travelled / spec.wave_len).sin() } else { 0.0 }
}

fn inside(p: V2, tray: V2) -> bool {
    p.x > 0.0 && p.y > 0.0 && p.x < tray.x && p.y < tray.y
}

/// The teeth's moves while the comb's anchor goes from `a0` to `a1`. Each
/// tooth keeps its place on the comb; teeth outside the tray are dropped.
pub fn comb_moves(spec: &CombSpec, a0: V2, a1: V2, axis: V2, trav0: f32, trav1: f32, tray: V2) -> Vec<TineMove> {
    let (w0, w1) = (wave(spec, trav0), wave(spec, trav1));
    comb_offsets(spec, a0, axis, tray)
        .into_iter()
        .map(|t| TineMove { p0: a0 + axis * (t + w0), p1: a1 + axis * (t + w1), radius: spec.radius })
        .filter(|m| inside(m.p0, tray) && inside(m.p1, tray))
        .collect()
}

/// A flick of the ebru brush: a spray of drops with log-normal sizes,
/// scattered around `center` with standard deviation `spread` (cm).
/// Returns (position, volume in microlitres).
pub fn sprinkle(rng: &mut fastrand::Rng, center: V2, spread: f32, count: usize, mean_ul: f32) -> Vec<(V2, f32)> {
    let mut gauss = || {
        let u = rng.f32().max(1e-7);
        let v = rng.f32();
        let r = (-2.0 * u.ln()).sqrt();
        let a = std::f32::consts::TAU * v;
        (r * a.cos(), r * a.sin())
    };
    (0..count)
        .map(|_| {
            let (gx, gy) = gauss();
            let (gs, _) = gauss();
            // Log-normal with sigma 0.5 and the given mean.
            let vol = mean_ul * (0.5 * gs - 0.125).exp();
            (center + V2::new(gx, gy) * spread, vol)
        })
        .collect()
}

/// Which way a pattern pass travels, as seen on screen (tray y points down).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heading {
    Right,
    Left,
    Down,
    Up,
}

impl Heading {
    pub const ALL: [Heading; 4] = [Heading::Right, Heading::Left, Heading::Down, Heading::Up];

    pub fn dir(self) -> V2 {
        match self {
            Heading::Right => V2::new(1.0, 0.0),
            Heading::Left => V2::new(-1.0, 0.0),
            Heading::Down => V2::new(0.0, 1.0),
            Heading::Up => V2::new(0.0, -1.0),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Heading::Right => "right",
            Heading::Left => "left",
            Heading::Down => "down",
            Heading::Up => "up",
        }
    }

    /// Unit vector across the travel, pointing right or down.
    fn side(self) -> V2 {
        match self {
            Heading::Right | Heading::Left => V2::new(0.0, 1.0),
            Heading::Down | Heading::Up => V2::new(1.0, 0.0),
        }
    }

    /// The tray's (length along, width across) the travel.
    fn extent(self, tray: V2) -> (f32, f32) {
        match self {
            Heading::Right | Heading::Left => (tray.x, tray.y),
            Heading::Down | Heading::Up => (tray.y, tray.x),
        }
    }

    /// Start and end of a run along the travel, `margin` in from each wall.
    fn run(self, len: f32, margin: f32) -> (f32, f32) {
        match self {
            Heading::Right | Heading::Down => (margin, len - margin),
            Heading::Left | Heading::Up => (len - margin, margin),
        }
    }

    /// The point `along` the travel and `across` it.
    fn at(self, along: f32, across: f32) -> V2 {
        let a = match self {
            Heading::Right | Heading::Left => V2::new(1.0, 0.0),
            Heading::Down | Heading::Up => V2::new(0.0, 1.0),
        };
        a * along + self.side() * across
    }
}

/// Gel-git ("come-go"): lines `pitch` apart across the tray, each pulled
/// once, every other one the opposite way, as a stylus zig-zagging down the
/// tray would. A rake with a pin on every other line pulls them all
/// `heading`, steps one line over and pulls back, so it takes two sweeps.
pub fn gelgit(tray: V2, pitch: f32, margin: f32, heading: Heading, speed: f32, radius: f32) -> ToolRun {
    let (len, width) = heading.extent(tray);
    // An even number of lines, so the pins fill them all on the way back.
    let pins = ((((width - 2.0 * margin) / pitch + 1.0) / 2.0).floor() as usize).max(1);
    let first = 0.5 * (width - (2 * pins - 1) as f32 * pitch);
    let (a, b) = heading.run(len, margin);
    let path = vec![heading.at(a, first), heading.at(b, first), heading.at(b, first + pitch), heading.at(a, first + pitch)];
    let offsets = (0..pins).map(|k| 2.0 * pitch * k as f32).collect();
    ToolRun::new(path, speed, Teeth::Pins { offsets, radius }, heading.side())
}

/// How the pipettes of a multi-pipette are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Row,
    Ring,
}

/// Pipettes dripping at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pipettes {
    pub count: usize,
    pub layout: Layout,
    /// cm between neighbours in a row.
    pub gap: f32,
    /// cm from the middle of a ring to each of its pipettes.
    pub radius: f32,
    /// Degrees the set is turned, clockwise on screen as the tray's y runs
    /// down: at 0 a row lies left to right and a ring has a pipette to the
    /// right of its middle.
    pub angle: f32,
    /// One more pipette in the middle of a ring.
    pub middle: bool,
}

impl Default for Pipettes {
    fn default() -> Self {
        Pipettes { count: 1, layout: Layout::Row, gap: 4.0, radius: 5.0, angle: 0.0, middle: false }
    }
}

impl Pipettes {
    /// Where the tips hang with the set centred on `center`; a single
    /// pipette hangs there.
    pub fn tips(&self, center: V2) -> Vec<V2> {
        let n = self.count.max(1);
        if n == 1 {
            return vec![center];
        }
        let turn = self.angle.to_radians();
        match self.layout {
            Layout::Row => {
                let along = V2::new(turn.cos(), turn.sin());
                let mid = 0.5 * (n - 1) as f32;
                (0..n).map(|k| center + along * ((k as f32 - mid) * self.gap)).collect()
            }
            Layout::Ring => {
                let ring = (0..n).map(|k| {
                    let a = turn + k as f32 / n as f32 * std::f32::consts::TAU;
                    center + V2::new(a.cos(), a.sin()) * self.radius
                });
                self.middle.then_some(center).into_iter().chain(ring).collect()
            }
        }
    }
}

/// An outward Archimedean spiral from the tray's centre (şal and bülbül
/// yuvası patterns), its turns `pitch` apart. `size` 1 takes it out to the
/// tray's corners, `margin` in from the walls. Where it would pass a wall
/// the stylus lifts and comes down again where it comes back in, so it is a
/// list of strokes.
pub fn spiral_path(tray: V2, pitch: f32, margin: f32, size: f32) -> Vec<Vec<V2>> {
    const PER_TURN: f32 = 360.0;
    let c = tray * 0.5;
    let half = c - V2::new(margin, margin);
    let r_max = half.len() * size.clamp(0.02, 1.0);
    let turns = (r_max / pitch).max(1.0);
    let steps = (turns * PER_TURN).ceil() as usize;
    let points = (0..=steps).map(|i| {
        let t = i as f32 / steps as f32;
        let a = t * turns * std::f32::consts::TAU;
        c + V2::new(a.cos(), a.sin()) * (t * r_max)
    });
    clip_strokes(points, c - half, c + half)
}

/// The parts of a polyline inside the box `lo`..`hi`.
fn clip_strokes(points: impl IntoIterator<Item = V2>, lo: V2, hi: V2) -> Vec<Vec<V2>> {
    let mut strokes = Vec::new();
    let mut cur: Vec<V2> = Vec::new();
    let mut prev: Option<V2> = None;
    for p in points {
        if let Some(q) = prev {
            match clip_segment(q, p, lo, hi) {
                Some((t0, t1)) => {
                    if cur.is_empty() {
                        cur.push(q.lerp(p, t0));
                    }
                    cur.push(q.lerp(p, t1));
                    if t1 < 1.0 {
                        strokes.push(std::mem::take(&mut cur));
                    }
                }
                None if !cur.is_empty() => strokes.push(std::mem::take(&mut cur)),
                None => {}
            }
        }
        prev = Some(p);
    }
    strokes.push(cur);
    strokes.retain(|s| s.windows(2).map(|w| w[0].dist(w[1])).sum::<f32>() > 1e-3);
    strokes
}

/// The part of segment `a`-`b` inside the box `lo`..`hi`, as fractions
/// along it (Liang–Barsky).
fn clip_segment(a: V2, b: V2, lo: V2, hi: V2) -> Option<(f32, f32)> {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d.x, a.x - lo.x), (d.x, hi.x - a.x), (-d.y, a.y - lo.y), (d.y, hi.y - a.y)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// Rings from the tray's centre, one running into the next, `pitch` apart
/// across the tray's short side. `size` is how far out they go: at 1 they
/// grow from round at the centre to a rounded rectangle `margin` in from
/// every wall, wider apart along the long side; smaller ones are smaller and
/// rounder. It ends with a lap around its outer edge, as rings left open
/// would stop short of it on some sides.
pub fn round_rect_path(tray: V2, pitch: f32, margin: f32, size: f32) -> Vec<V2> {
    const PER_TURN: usize = 360;
    let size = size.clamp(0.02, 1.0);
    let c = tray * 0.5;
    let half = c - V2::new(margin, margin);
    let short = half.x.min(half.y);
    // Round when small, stretching to the tray's shape at full size.
    let reach = |h: f32| short * size + (h - short) * size * size;
    let outer = V2::new(reach(half.x), reach(half.y));
    let square = 6.0 * size * size;
    let turns = (short * size / pitch).max(1.0);
    let steps = (turns * PER_TURN as f32) as usize;
    (0..=steps + PER_TURN)
        .map(|i| {
            let along = i as f32 / steps as f32;
            let t = along.min(1.0);
            let a = along * turns * std::f32::consts::TAU;
            // A superellipse, 2 an ellipse, squarer as it rises.
            let e = 2.0 / (2.0 + square * t);
            let s = |u: f32| u.signum() * u.abs().powf(e);
            c + V2::new(outer.x * s(a.cos()), outer.y * s(a.sin())) * t
        })
        .collect()
}

/// One pass of the comb from wall to wall, heading `heading`, its teeth
/// centred across the tray.
pub fn comb_pass(tray: V2, margin: f32, heading: Heading, speed: f32, spec: CombSpec) -> ToolRun {
    let (len, width) = heading.extent(tray);
    let n = spec.teeth_across(width);
    // The comb's anchor rides on its first tooth.
    let first = 0.5 * (width - (n - 1) as f32 * spec.spacing);
    let (a, b) = heading.run(len, margin);
    let path = vec![heading.at(a, first), heading.at(b, first)];
    ToolRun::new(path, speed, Teeth::Comb(spec), heading.side())
}

/// Walks a polyline at a fixed speed.
#[derive(Clone, Debug)]
pub struct PathPlayer {
    pub path: Vec<V2>,
    seg: usize,
    along: f32,
    pub travelled: f32,
}

impl PathPlayer {
    pub fn new(path: Vec<V2>) -> Self {
        PathPlayer { path, seg: 0, along: 0.0, travelled: 0.0 }
    }

    pub fn done(&self) -> bool {
        self.seg + 1 >= self.path.len()
    }

    /// Advances by `dist`; returns the new position.
    pub fn advance(&mut self, mut dist: f32) -> V2 {
        while !self.done() && dist > 0.0 {
            let a = self.path[self.seg];
            let b = self.path[self.seg + 1];
            let l = a.dist(b);
            let left = l - self.along;
            if dist < left {
                self.along += dist;
                self.travelled += dist;
                dist = 0.0;
            } else {
                dist -= left;
                self.travelled += left;
                self.seg += 1;
                self.along = 0.0;
            }
        }
        self.pos()
    }

    pub fn pos(&self) -> V2 {
        if self.done() {
            return self.path.last().copied().unwrap_or(V2::ZERO);
        }
        let a = self.path[self.seg];
        let b = self.path[self.seg + 1];
        let l = a.dist(b).max(1e-9);
        a.lerp(b, self.along / l)
    }
}

/// What a [`ToolRun`] drags through the bath.
#[derive(Clone, Debug)]
enum Teeth {
    /// A comb as wide as the tray.
    Comb(CombSpec),
    /// Pins at fixed offsets along the axis from the anchor.
    Pins { offsets: Vec<f32>, radius: f32 },
}

/// A tool travelling along a path on its own: the macros, and scripted
/// scenarios.
#[derive(Clone, Debug)]
pub struct ToolRun {
    player: PathPlayer,
    /// Strokes still to come, last first; the tool lifts between them.
    rest: Vec<Vec<V2>>,
    /// cm/s
    pub speed: f32,
    teeth: Teeth,
    /// Direction the teeth are lined up along; fixed for the whole run.
    axis: V2,
}

impl ToolRun {
    fn new(path: Vec<V2>, speed: f32, teeth: Teeth, axis: V2) -> Self {
        ToolRun { player: PathPlayer::new(path), rest: Vec::new(), speed, teeth, axis }
    }

    /// A single stylus following `path`.
    pub fn stylus(path: Vec<V2>, speed: f32, radius: f32) -> Self {
        Self::strokes(vec![path], speed, radius)
    }

    /// A single stylus drawing `strokes` in turn, lifted between them.
    pub fn strokes(mut strokes: Vec<Vec<V2>>, speed: f32, radius: f32) -> Self {
        strokes.reverse();
        let first = strokes.pop().unwrap_or_default();
        let mut run = Self::new(first, speed, Teeth::Pins { offsets: vec![0.0], radius }, V2::new(0.0, 1.0));
        run.rest = strokes;
        run
    }

    pub fn done(&self) -> bool {
        self.player.done() && self.rest.is_empty()
    }

    /// The tines' moves over the next `dt` seconds.
    pub fn frame(&mut self, dt: f32, tray: V2) -> Vec<TineMove> {
        if self.player.done()
            && let Some(next) = self.rest.pop()
        {
            // Lift, and come down at the start of the next stroke.
            self.player = PathPlayer::new(next);
        }
        let a0 = self.player.pos();
        let t0 = self.player.travelled;
        let a1 = self.player.advance(self.speed * dt);
        let t1 = self.player.travelled;
        match &self.teeth {
            Teeth::Comb(spec) => comb_moves(spec, a0, a1, self.axis, t0, t1, tray),
            Teeth::Pins { offsets, radius } => offsets
                .iter()
                .map(|&t| TineMove { p0: a0 + self.axis * t, p1: a1 + self.axis * t, radius: *radius })
                .filter(|m| inside(m.p0, tray) && inside(m.p1, tray))
                .collect(),
        }
    }
}

/// Slowly wandering air currents: a divergence-free force from a few drifting
/// Fourier modes of a stream function.
#[derive(Clone, Debug)]
pub struct Drafts {
    modes: Vec<(V2, f32, f32, f32)>, // wavevector, amplitude, phase, phase speed
}

impl Drafts {
    pub fn new(seed: u64) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let modes = (0..6)
            .map(|_| {
                let wl = 10.0 + 25.0 * rng.f32();
                let ang = rng.f32() * std::f32::consts::TAU;
                let k = V2::new(ang.cos(), ang.sin()) * (std::f32::consts::TAU / wl);
                let amp = 0.5 + rng.f32();
                let phase = rng.f32() * std::f32::consts::TAU;
                let speed = 0.05 + 0.25 * rng.f32();
                (k, amp, phase, speed)
            })
            .collect();
        Drafts { modes }
    }

    /// Acceleration at `p` and time `t`, cm/s^2, for unit strength.
    pub fn accel(&self, p: V2, t: f32) -> V2 {
        // psi = sum a sin(k.p + phi); force = (dpsi/dy, -dpsi/dx).
        let mut f = V2::ZERO;
        for &(k, a, ph, w) in &self.modes {
            let c = (k.dot(p) + ph + w * t).cos() * a / k.len();
            f += V2::new(k.y, -k.x) * c;
        }
        f * 0.35
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRAY: V2 = V2::new(50.0, 35.0);

    /// Each tooth's position across the travel, from the first frame.
    fn teeth(run: &mut ToolRun, heading: Heading) -> Vec<f32> {
        let side = heading.side();
        let mut t: Vec<f32> = run.frame(1e-3, TRAY).iter().map(|m| m.p0.dot(side)).collect();
        t.sort_by(f32::total_cmp);
        t
    }

    #[test]
    fn a_comb_pass_spans_the_tray_centred() {
        for spacing in [0.4, 1.5, 2.2, 3.3, 6.0, 10.0, 15.0] {
            for h in Heading::ALL {
                let spec = CombSpec { spacing, ..Default::default() };
                let width = h.extent(TRAY).1;
                let ts = teeth(&mut comb_pass(TRAY, 0.8, h, 10.0, spec), h);
                assert_eq!(ts.len(), spec.teeth_across(width), "{h:?} {spacing}");
                let (lo, hi) = (ts[0], width - ts[ts.len() - 1]);
                assert!((lo - hi).abs() < 1e-3, "{h:?} {spacing}: margins {lo} and {hi}");
                assert!(lo >= 0.5 * spacing - 1e-3 && lo < spacing, "{h:?} {spacing}: margin {lo}");
                for w in ts.windows(2) {
                    assert!((w[1] - w[0] - spacing).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn a_hand_comb_has_a_tooth_where_it_starts() {
        let spec = CombSpec { spacing: 2.0, ..Default::default() };
        let anchor = V2::new(20.0, 3.3);
        let ts: Vec<f32> = comb_offsets(&spec, anchor, V2::new(0.0, 1.0), TRAY).iter().map(|t| anchor.y + t).collect();
        assert!(ts.iter().any(|&y| (y - anchor.y).abs() < 1e-4));
        assert!(ts[0] >= 1.0 - 1e-3 && ts[0] < 3.0, "{ts:?}");
        assert!(*ts.last().unwrap() <= TRAY.y - 1.0 + 1e-3, "{ts:?}");
        assert_eq!(ts.len(), 17);
    }

    #[test]
    fn pipettes_hang_in_a_row_centred_on_the_cursor() {
        let c = V2::new(20.0, 15.0);
        let row = |count, gap, angle| Pipettes { count, gap, angle, ..Default::default() }.tips(c);
        assert_eq!(row(1, 5.0, 33.0), vec![c]);
        for (n, gap, angle) in [(2, 1.0, 0.0), (4, 3.0, 0.0), (5, 2.5, 90.0), (7, 0.5, 135.0)] {
            let tips = row(n, gap, angle);
            assert_eq!(tips.len(), n);
            let mean = tips.iter().fold(V2::ZERO, |m, &t| m + t) / n as f32;
            assert!(mean.dist(c) < 1e-4, "{n} tips centred on {mean:?}");
            let a = angle.to_radians();
            for w in tips.windows(2) {
                let d = w[1] - w[0];
                assert!((d.len() - gap).abs() < 1e-4, "{d:?} apart");
                assert!(d.dot(V2::new(a.cos(), a.sin())) > 0.0 && d.cross(V2::new(a.cos(), a.sin())).abs() < 1e-4);
            }
        }
        // Upright, the row runs down the screen.
        let up = row(3, 4.0, 90.0);
        assert!((up[0] - V2::new(20.0, 11.0)).len() < 1e-4 && (up[2] - V2::new(20.0, 19.0)).len() < 1e-4, "{up:?}");
    }

    #[test]
    fn pipettes_hang_evenly_around_a_ring() {
        let c = V2::new(20.0, 15.0);
        for (n, radius, angle, middle) in [(2, 3.0, 0.0, false), (5, 4.0, 30.0, true), (12, 9.0, 200.0, false)] {
            let set = Pipettes { count: n, layout: Layout::Ring, radius, angle, middle, ..Default::default() };
            let tips = set.tips(c);
            assert_eq!(tips.len(), n + middle as usize);
            let (mid, ring) = tips.split_at(middle as usize);
            assert!(mid.iter().all(|&t| t == c));
            let a = angle.to_radians();
            assert!(ring[0].dist(c + V2::new(a.cos(), a.sin()) * radius) < 1e-4, "{:?} first", ring[0]);
            let chord = 2.0 * radius * (std::f32::consts::PI / n as f32).sin();
            for k in 0..n {
                assert!((ring[k].dist(c) - radius).abs() < 1e-4);
                assert!((ring[k].dist(ring[(k + 1) % n]) - chord).abs() < 1e-3, "{n}: neighbours {k}");
            }
        }
        // One pipette hangs at the cursor whatever the layout.
        let one = Pipettes { count: 1, layout: Layout::Ring, middle: true, ..Default::default() };
        assert_eq!(one.tips(c), vec![c]);
    }

    #[test]
    fn a_small_spiral_is_round_with_turns_a_pitch_apart() {
        let c = TRAY * 0.5;
        for pitch in [0.8, 2.5] {
            let strokes = spiral_path(TRAY, pitch, 1.5, 0.4);
            assert_eq!(strokes.len(), 1, "{pitch}: a spiral this small never meets a wall");
            let path = &strokes[0];
            assert!(path[0].dist(c) < 1e-4);
            // Each point a pitch further out than the one a turn before.
            let r: Vec<f32> = path.iter().map(|p| p.dist(c)).collect();
            let turn = (path.len() - 1) as f32 / (r[r.len() - 1] / pitch);
            let k = turn.round() as usize;
            for i in 0..r.len() - k {
                assert!((r[i + k] - r[i] - pitch).abs() < 0.01 * pitch, "{pitch}: {} then {}", r[i], r[i + k]);
            }
            let reach = 0.4 * (c - V2::new(1.5, 1.5)).len();
            assert!((r[r.len() - 1] - reach).abs() < 1e-3);
        }
    }

    #[test]
    fn a_full_spiral_reaches_the_corners_lifting_at_the_walls() {
        let c = TRAY * 0.5;
        let (lo, hi) = (V2::new(1.5, 1.5), TRAY - V2::new(1.5, 1.5));
        for pitch in [0.8, 2.5, 6.0] {
            let strokes = spiral_path(TRAY, pitch, 1.5, 1.0);
            assert!(strokes.len() > 2, "{pitch}: it never met a wall");
            for s in &strokes {
                for p in s {
                    assert!(p.x > lo.x - 1e-3 && p.y > lo.y - 1e-3 && p.x < hi.x + 1e-3 && p.y < hi.y + 1e-3, "{p:?}");
                }
                // Each stroke but the first starts and ends on a wall.
                for &p in [s[0], s[s.len() - 1]].iter().filter(|p| p.dist(c) > 1.0) {
                    let wall = [p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y].into_iter().fold(f32::INFINITY, f32::min);
                    assert!(wall < 1e-3 || p == strokes.last().unwrap()[strokes.last().unwrap().len() - 1], "{p:?}");
                }
            }
            for k in [lo, V2::new(hi.x, lo.y), V2::new(lo.x, hi.y), hi] {
                let near = strokes.iter().flatten().map(|p| p.dist(k)).fold(f32::INFINITY, f32::min);
                assert!(near < pitch, "{pitch}: {near} cm short of the corner {k:?}");
            }
            // The stylus lifts between strokes: the run's moves stay inside.
            let mut run = ToolRun::strokes(strokes, 30.0, 0.1);
            let mut drawn = 0.0;
            while !run.done() {
                for m in run.frame(1.0 / 60.0, TRAY) {
                    let mid = m.p0.mid(m.p1);
                    assert!(mid.x > lo.x - 0.6 && mid.y > lo.y - 0.6 && mid.x < hi.x + 0.6 && mid.y < hi.y + 0.6, "{m:?}");
                    drawn += m.p0.dist(m.p1);
                }
            }
            assert!(drawn > 0.0);
        }
    }

    #[test]
    fn the_round_rectangle_fills_the_tray_or_as_much_as_asked() {
        let c = TRAY * 0.5;
        let (half, m) = (c - V2::new(1.5, 1.5), 1.5);
        for (pitch, size) in [(0.8, 1.0), (2.5, 1.0), (6.0, 1.0), (2.5, 0.6), (1.0, 0.25)] {
            let path = round_rect_path(TRAY, pitch, m, size);
            assert!(path[0].dist(c) < 1e-4);
            // Out to its size on every side, centred, never further.
            let (mut lo, mut hi) = (TRAY, V2::ZERO);
            for p in &path {
                lo = V2::new(lo.x.min(p.x), lo.y.min(p.y));
                hi = V2::new(hi.x.max(p.x), hi.y.max(p.y));
            }
            let ry = half.y * size;
            let rx = ry + (half.x - half.y) * size * size;
            for (got, want) in [(c.x - lo.x, rx), (hi.x - c.x, rx), (c.y - lo.y, ry), (hi.y - c.y, ry)] {
                assert!((got - want).abs() < 0.05, "{pitch} {size}: reached {got}, not {want}");
            }
            // At full size, into the corners.
            if size == 1.0 {
                for k in [V2::ZERO, V2::new(TRAY.x, 0.0), V2::new(0.0, TRAY.y), TRAY] {
                    let near = path.iter().map(|p| p.dist(k)).fold(f32::INFINITY, f32::min);
                    assert!(near < 5.0, "{pitch}: {near} cm short of the corner {k:?}");
                }
            }
            // Turns a pitch apart straight down from the centre.
            let mut down: Vec<f32> = path.windows(2).filter(|w| w[0].y > c.y && w[0].x > c.x && w[1].x <= c.x).map(|w| w[0].y).collect();
            down.sort_by(f32::total_cmp);
            let gaps: Vec<f32> = down.windows(2).map(|g| g[1] - g[0]).collect();
            let (last, gaps) = gaps.split_last().unwrap();
            for g in gaps {
                assert!((g - pitch).abs() < 0.1 * pitch, "{pitch} {size}: turns {g} apart");
            }
            assert!(*last < 1.1 * pitch, "{pitch} {size}: the closing lap is {last} out");
            assert!(down.len() as f32 >= ry / pitch - 1.0, "{pitch} {size}: {} turns", down.len());
        }
    }

    #[test]
    fn gelgit_pulls_every_line_once_each_way_in_turn() {
        for (pitch, h) in [0.8, 2.5, 7.0, 15.0].into_iter().flat_map(|p| Heading::ALL.map(|h| (p, h))) {
            let mut run = gelgit(TRAY, pitch, 1.0, h, 20.0, 0.1);
            let side = h.side();
            // The way the arrow points.
            let fwd = h.dir();
            let mut moves = Vec::new();
            let mut sweeps = 0;
            while !run.done() {
                let frame = run.frame(1.0 / 60.0, TRAY);
                sweeps = sweeps.max(frame.len());
                moves.extend(frame);
            }
            // The lines are where the moves run straight along the travel.
            let mut lines: Vec<(f32, f32)> = Vec::new();
            for m in &moves {
                let c = m.p0.dot(side);
                if (m.p1 - m.p0).dot(side).abs() < 1e-6 && !lines.iter().any(|l| (l.0 - c).abs() < 1e-3) {
                    lines.push((c, 0.0));
                }
            }
            // Travel along each line; a frame that turns a corner cuts it,
            // and counts for the line it starts or ends on.
            for m in &moves {
                let on = |p: V2| lines.iter().position(|l| (l.0 - p.dot(side)).abs() < 1e-3);
                if let Some(k) = on(m.p0).or(on(m.p1)) {
                    lines[k].1 += (m.p1 - m.p0).dot(fwd);
                }
            }
            lines.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (len, width) = h.extent(TRAY);
            assert_eq!(lines.len() % 2, 0, "{h:?}");
            assert_eq!(sweeps, lines.len() / 2, "{h:?}: a pin for every other line");
            assert!(lines.len() as f32 * pitch > width - 2.0 - pitch * 2.0, "{h:?} {pitch}: {} lines", lines.len());
            for (k, &(c, along)) in lines.iter().enumerate() {
                assert!(c > 0.5 && c < width - 0.5, "{h:?}: line at {c}");
                let want = if k % 2 == 0 { 1.0 } else { -1.0 } * (len - 2.0);
                assert!((along - want).abs() < 1e-2, "{h:?} line {k}: {along} vs {want}");
            }
            let (lo, hi) = (lines[0].0, width - lines[lines.len() - 1].0);
            assert!((lo - hi).abs() < 1e-3, "{h:?}: not centred");
        }
    }
}
