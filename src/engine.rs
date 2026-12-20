//! The simulation runs on its own thread, so the window stays smooth when a
//! step takes longer than a frame (a comb through a full tray). The window
//! sends commands; the engine moves the tools itself, so a stylus travels at
//! the bath's pace however fast the window draws.

use crate::print::{Paper, Print};
use crate::render::Scene;
use crate::session::Session;
use crate::sim::bath::BathParams;
use crate::sim::geom::V2;
use crate::sim::tools::{self, CombSpec, Follower, ToolRun};
use crate::sim::{DropRequest, Planner, SimEvent, SimInput, Simulation, Snapshot, Stats, TineMove, WindBlob, tray_size};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Steps per second while anything moves.
const TICK: Duration = Duration::from_micros(16_667);
/// Steps per second while the bath is still.
const IDLE_TICK: Duration = Duration::from_millis(66);
/// Longest stretch of bath time one step may cover; beyond it the bath runs
/// slower than the clock instead of taking huge steps.
const MAX_DT: f32 = 1.0 / 20.0;
const UNDO_DEPTH: usize = 40;
const UNDO_BYTES: usize = 600 << 20;
/// A comb drags more water than a stylus and moves slower.
const COMB_PACE: f32 = 0.7;

#[derive(Clone, Copy, Debug)]
pub enum StrokeTool {
    Stylus {
        radius: f32,
    },
    /// Teeth lined up along `axis` (unit), across the direction of travel.
    Comb {
        spec: CombSpec,
        axis: V2,
    },
    /// Air blown across the surface: drag speed times `gain` gives the push.
    Breath {
        gain: f32,
        radius: f32,
    },
}

pub enum Cmd {
    /// Remember the bath as it is now, for undo.
    Checkpoint,
    Drops(Vec<DropRequest>),
    StrokeBegin {
        tool: StrokeTool,
        pos: V2,
    },
    StrokeMove(V2),
    StrokeEnd,
    Macro(ToolRun),
    /// Lift any tool out of the bath.
    Abort,
    Skim,
    /// Lay a sheet of paper on the bath and lift it off with the films.
    Lift(Paper),
    /// Send back the bath as it is now, for saving.
    Capture(Sender<Session>),
    /// Replace the bath with a saved one (undoable).
    Load(Box<Session>),
    Bath(BathParams),
    Forgiving(bool),
    Tiring(f32),
    Pause(bool),
    Undo,
    Redo,
    Quit,
}

#[derive(Clone, Debug, Default)]
pub struct Readouts {
    pub time: f64,
    pub p_star: f64,
    pub coverage: f64,
    pub films: usize,
    pub vertices: usize,
    pub stats: Stats,
    /// Wall time of the last step, ms.
    pub step_ms: f32,
    /// Bath seconds per wall second, smoothed.
    pub pace: f32,
    pub can_undo: bool,
    pub can_redo: bool,
    pub macro_running: bool,
    pub paused: bool,
}

/// What the window reads back: the picture to draw and the numbers to show.
pub struct View {
    pub scene: Scene,
    pub generation: u64,
    pub readouts: Readouts,
    pub planner: Planner,
    /// Happened since the window last took them.
    pub events: Vec<SimEvent>,
    /// Where the tool's tines are, for drawing.
    pub tines: Vec<V2>,
    pub tine_radius: f32,
    /// Sheets lifted since the window last took them.
    pub prints: Vec<Print>,
}

pub struct Engine {
    tx: Sender<Cmd>,
    pub view: Arc<Mutex<View>>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    /// Starts the simulation thread. `repaint` is called whenever there is
    /// something new to draw.
    pub fn start(bath: BathParams, seed: u64, repaint: impl Fn() + Send + 'static) -> Self {
        let sim = Simulation::new(bath, seed);
        let view = Arc::new(Mutex::new(View {
            scene: Scene::default(),
            generation: 0,
            readouts: Readouts::default(),
            planner: sim.planner(),
            events: Vec::new(),
            tines: Vec::new(),
            tine_radius: 0.0,
            prints: Vec::new(),
        }));
        let (tx, rx) = channel();
        let worker = Worker {
            sim,
            rx,
            view: view.clone(),
            repaint: Box::new(repaint),
            scene: Scene::default(),
            published: 0,
            pending: SimInput::default(),
            stroke: None,
            macro_run: None,
            undo: Vec::new(),
            redo: Vec::new(),
            paused: false,
            events: Vec::new(),
            prints: Vec::new(),
            step_ms: 0.0,
            pace: 1.0,
        };
        let thread = std::thread::Builder::new().name("bath".into()).spawn(move || worker.run()).expect("start the simulation thread");
        Engine { tx, view, thread: Some(thread) }
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Stroke {
    tool: StrokeTool,
    target: V2,
    follower: Follower,
    travelled: f32,
    /// Smoothed drag velocity, for breath.
    vel: V2,
    last_target: V2,
    /// The mouse is up: finish the stroke at the release point, then lift.
    releasing: bool,
}

struct Worker {
    sim: Simulation,
    rx: Receiver<Cmd>,
    view: Arc<Mutex<View>>,
    repaint: Box<dyn Fn() + Send>,
    /// Built here, then swapped into the view.
    scene: Scene,
    published: u64,
    pending: SimInput,
    stroke: Option<Stroke>,
    macro_run: Option<ToolRun>,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    paused: bool,
    events: Vec<SimEvent>,
    prints: Vec<Print>,
    step_ms: f32,
    pace: f32,
}

impl Worker {
    fn run(mut self) {
        let mut last = Instant::now();
        loop {
            let active = self.stroke.is_some() || self.macro_run.is_some() || !self.pending.is_empty();
            let tick = if active || !self.sim.stats.quiet { TICK } else { IDLE_TICK };
            let due = last + tick;
            loop {
                let wait = due.saturating_duration_since(Instant::now());
                match self.rx.recv_timeout(wait) {
                    Ok(Cmd::Quit) | Err(RecvTimeoutError::Disconnected) => return,
                    Ok(cmd) => {
                        let wake = matches!(cmd, Cmd::Drops(_) | Cmd::StrokeBegin { .. } | Cmd::Macro(_));
                        self.handle(cmd);
                        // Drops and new strokes should not wait out an idle tick.
                        if wake && Instant::now() >= last + TICK {
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => break,
                }
            }
            let now = Instant::now();
            let wall = (now - last).as_secs_f32();
            let dt = wall.min(MAX_DT);
            last = now;
            if self.paused {
                self.publish(Vec::new(), 0.0);
                continue;
            }
            self.tick(dt);
            self.pace += 0.1 * (dt / wall.max(1e-4) - self.pace);
        }
    }

    fn checkpoint(&mut self) {
        self.undo.push(self.sim.snapshot());
        self.redo.clear();
        let mut bytes: usize = self.undo.iter().map(Snapshot::bytes).sum();
        while self.undo.len() > UNDO_DEPTH || (bytes > UNDO_BYTES && self.undo.len() > 1) {
            bytes -= self.undo[0].bytes();
            self.undo.remove(0);
        }
    }

    fn lift_tools(&mut self) {
        self.stroke = None;
        self.macro_run = None;
    }

    fn handle(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Checkpoint => self.checkpoint(),
            Cmd::Drops(d) => self.pending.drops.extend(d),
            Cmd::StrokeBegin { tool, pos } => {
                self.stroke = Some(Stroke {
                    tool,
                    target: pos,
                    follower: Follower::new(pos),
                    travelled: 0.0,
                    vel: V2::ZERO,
                    last_target: pos,
                    releasing: false,
                });
            }
            Cmd::StrokeMove(p) => {
                if let Some(s) = &mut self.stroke {
                    s.target = p;
                }
            }
            Cmd::StrokeEnd => {
                // A tool that lags behind the cursor still finishes the stroke that was drawn.
                if let Some(s) = &mut self.stroke {
                    let caught_up = s.follower.pos.dist(s.target) < 1e-3;
                    if matches!(s.tool, StrokeTool::Breath { .. }) || caught_up {
                        self.stroke = None;
                    } else {
                        s.releasing = true;
                    }
                }
            }
            Cmd::Macro(run) => {
                self.stroke = None;
                self.macro_run = Some(run);
            }
            Cmd::Abort => self.lift_tools(),
            Cmd::Skim => {
                self.lift_tools();
                self.pending = SimInput::default();
                self.sim.skim();
            }
            Cmd::Lift(paper) => {
                self.checkpoint();
                self.lift_tools();
                self.pending = SimInput::default();
                let mut scene = Scene::default();
                scene.build(&self.sim, paper.colour);
                let seed = self.sim.time.to_bits() ^ (self.prints.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                self.prints.push(Print { scene: Arc::new(scene), paper, seed });
                self.sim.lift();
            }
            Cmd::Capture(reply) => {
                let _ = reply.send(Session::of(&self.sim));
            }
            Cmd::Load(s) => {
                self.checkpoint();
                self.lift_tools();
                self.pending = SimInput::default();
                s.install(&mut self.sim);
            }
            Cmd::Bath(b) => self.sim.bath = b,
            Cmd::Forgiving(f) => self.sim.settings.forgiving = f,
            Cmd::Tiring(t) => self.sim.settings.tiring = t,
            Cmd::Pause(p) => self.paused = p,
            Cmd::Undo => {
                if let Some(s) = self.undo.pop() {
                    self.lift_tools();
                    self.redo.push(self.sim.snapshot());
                    self.sim.restore(&s);
                }
            }
            Cmd::Redo => {
                if let Some(s) = self.redo.pop() {
                    self.lift_tools();
                    self.undo.push(self.sim.snapshot());
                    self.sim.restore(&s);
                }
            }
            Cmd::Quit => {}
        }
    }

    /// Moves the tools for `dt` and steps the bath.
    fn tick(&mut self, dt: f32) {
        let mut input = std::mem::take(&mut self.pending);
        let tray = tray_size();
        let mut shown = Vec::new();
        let mut radius = 0.0;
        if let Some(s) = &mut self.stroke {
            let speed = self.sim.bath.tool_speed;
            match s.tool {
                StrokeTool::Stylus { radius: r } => {
                    let (p0, p1) = s.follower.chase(s.target, speed, dt);
                    input.tines.push(TineMove { p0, p1, radius: r });
                    shown.push(p1);
                    radius = r;
                }
                StrokeTool::Comb { spec, axis } => {
                    let (a0, a1) = s.follower.chase(s.target, speed * COMB_PACE, dt);
                    let t0 = s.travelled;
                    s.travelled += a0.dist(a1);
                    let moves = tools::comb_moves(&spec, a0, a1, axis, t0, s.travelled, tray);
                    shown.extend(moves.iter().map(|m| m.p1));
                    input.tines.extend(moves);
                    radius = spec.radius;
                }
                StrokeTool::Breath { gain, radius: r } => {
                    let v = (s.target - s.last_target) / dt.max(1e-4);
                    s.last_target = s.target;
                    s.vel = s.vel + (v - s.vel) * 0.25;
                    let mut accel = s.vel * gain;
                    let a = accel.len();
                    if a > 150.0 {
                        accel *= 150.0 / a;
                    }
                    if a > 0.5 {
                        input.wind.push(WindBlob { pos: s.target, accel, radius: r });
                    }
                    shown.push(s.target);
                    radius = r;
                }
            }
            if s.releasing && s.follower.pos.dist(s.target) < 1e-3 {
                self.stroke = None;
            }
        }
        if let Some(run) = &mut self.macro_run {
            let moves = run.frame(dt, tray);
            shown.extend(moves.iter().map(|m| m.p1));
            radius = moves.first().map_or(0.1, |m| m.radius);
            input.tines.extend(moves);
            if run.done() {
                self.macro_run = None;
            }
        }
        let t = Instant::now();
        self.sim.step(dt, &input);
        self.step_ms = t.elapsed().as_secs_f32() * 1000.0;
        self.events.extend(self.sim.drain_events());
        self.publish(shown, radius);
    }

    fn publish(&mut self, tines: Vec<V2>, tine_radius: f32) {
        let sim = &self.sim;
        let rebuild = sim.generation != self.published;
        if rebuild {
            self.scene.build(sim, sim.bath.colour);
            self.scene.sheen = true;
        }
        let readouts = Readouts {
            time: sim.time,
            p_star: sim.p_star,
            coverage: sim.coverage(),
            films: sim.regions.len(),
            vertices: sim.stats.vertices,
            stats: sim.stats.clone(),
            step_ms: self.step_ms,
            pace: self.pace,
            can_undo: !self.undo.is_empty(),
            can_redo: !self.redo.is_empty(),
            macro_running: self.macro_run.is_some() || self.stroke.as_ref().is_some_and(|s| s.releasing),
            paused: self.paused,
        };
        let news = rebuild || !self.events.is_empty() || !tines.is_empty() || !self.prints.is_empty();
        {
            let mut v = self.view.lock().unwrap_or_else(|e| e.into_inner());
            let tools_moved = !v.tines.is_empty() || !tines.is_empty();
            if rebuild {
                std::mem::swap(&mut v.scene, &mut self.scene);
                v.generation = sim.generation;
            }
            v.readouts = readouts;
            v.planner = sim.planner();
            v.events.append(&mut self.events);
            v.prints.append(&mut self.prints);
            v.tines = tines;
            v.tine_radius = tine_radius;
            if news || tools_moved {
                (self.repaint)();
            }
        }
        self.published = sim.generation;
    }
}
