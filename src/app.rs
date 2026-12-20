//! The window: the tray in the middle, tools on the left, paints and the bath
//! on the right.

use crate::engine::{Cmd, Engine, Readouts, StrokeTool};
use crate::print::{self, PAPERS, Paper, Print};
use crate::render::{Camera, Target, TrayRenderer, pick_msaa};
use crate::session::{self, Session};
use crate::sim::bath::{BathKind, BathParams};
use crate::sim::geom::V2;
use crate::sim::paint::{
    Dispersant, H_REF, OPACITY_MAX, OPACITY_MIN, Paint, Pigment, hex_linear, linear_to_srgb, pigment_presets, srgb_to_linear,
};
use crate::sim::tools::{self, CombSpec, Heading, Layout, Pipettes, ToolRun};
use crate::sim::{DropPlan, DropRequest, Planner, SimEvent, tray_size};
use crate::wheel::{self, Hsv};
use eframe::egui::{self, Color32, Pos2, Stroke, pos2, vec2};
use eframe::egui_wgpu;
use eframe::wgpu;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

/// How long a sink mark stays on the bath, s.
const MARK_SECS: f32 = 2.0;

struct Mark {
    pos: V2,
    at: Instant,
    /// The whole drop sank (otherwise only part of it).
    whole: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tool {
    Pipette,
    Brush,
    Stylus,
    Comb,
    Breath,
}

impl Tool {
    const ALL: [Tool; 5] = [Tool::Pipette, Tool::Brush, Tool::Stylus, Tool::Comb, Tool::Breath];

    fn name(self) -> &'static str {
        match self {
            Tool::Pipette => "Pipette",
            Tool::Brush => "Brush",
            Tool::Stylus => "Stylus",
            Tool::Comb => "Comb",
            Tool::Breath => "Breath",
        }
    }

    fn key(self) -> egui::Key {
        match self {
            Tool::Pipette => egui::Key::D,
            Tool::Brush => egui::Key::B,
            Tool::Stylus => egui::Key::S,
            Tool::Comb => egui::Key::C,
            Tool::Breath => egui::Key::F,
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Tool::Pipette => {
                "Click to drop paint; hold longer for a bigger drop. Shift drops on the last drop's centre. With several \
                 pipettes the wheel turns them (Shift for fine steps) and Ctrl+wheel zooms."
            }
            Tool::Brush => "Click to flick a spray of drops from the brush (ebru fırçası); drag to keep flicking.",
            Tool::Stylus => "Drag to draw the stylus (biz) through the bath. Shift keeps it straight.",
            Tool::Comb => {
                "Drag to pull the comb (tarak). It spans the tray, a tooth where you start and one every spacing, lined up across \
                 your first movement. Shift keeps it straight."
            }
            Tool::Breath => "Drag to blow across the surface.",
        }
    }
}

struct Gpu {
    renderer: TrayRenderer,
    target: Target,
    texture: egui::TextureId,
    uploaded: u64,
    drawn_camera: Option<Camera>,
    /// Draws prints, so the bath's own scene stays uploaded.
    print_renderer: Option<TrayRenderer>,
    /// Set while the last picture of the bath is still being drawn.
    in_flight: Arc<AtomicBool>,
}

impl Gpu {
    /// Whether the last picture of the bath is still on the GPU. On a slow
    /// adapter the next frames skip uploading and drawing until it is done,
    /// rather than queue picture after picture behind it.
    fn busy(&self, rs: &egui_wgpu::RenderState) -> bool {
        if self.in_flight.load(Ordering::Acquire) {
            // Runs the callback of finished work without blocking.
            let _ = rs.device.poll(wgpu::PollType::Poll);
        }
        self.in_flight.load(Ordering::Acquire)
    }

    fn draw(&mut self, rs: &egui_wgpu::RenderState, camera: &Camera) {
        self.renderer.render(&rs.device, &rs.queue, &self.target, camera);
        self.in_flight.store(true, Ordering::Release);
        let flag = Arc::clone(&self.in_flight);
        rs.queue.on_submitted_work_done(move || flag.store(false, Ordering::Release));
        self.drawn_camera = Some(*camera);
    }
}

/// A lifted print in the gallery.
struct Sheet {
    print: Print,
    /// The preview, once drawn.
    texture: Option<egui::TextureHandle>,
}

enum Gesture {
    None,
    Pipette { start: Instant, pos: V2 },
    Brush { last_flick: Instant, last_pos: V2 },
    Stroke { start: V2, straight_dir: Option<V2> },
    CombPending { start: V2 },
    Pan,
}

pub struct App {
    engine: Engine,
    gpu: Option<Gpu>,
    /// The window's GPU, for drawing prints outside the frame loop.
    rs: Option<egui_wgpu::RenderState>,
    camera: Camera,
    user_view: bool,
    tool: Tool,
    // Tool settings.
    drop_ul: f32,
    /// The pipettes that drip at once.
    pipettes: Pipettes,
    /// Wheel notches not yet a whole step of the pipettes' turn.
    wheel_rest: f32,
    alternate: bool,
    next_clear: bool,
    brush_count: usize,
    brush_ul: f32,
    brush_spread: f32,
    stylus_radius: f32,
    comb: CombSpec,
    breath_gain: f32,
    breath_radius: f32,
    macro_pitch: f32,
    /// How far out the spiral and round rectangle go, % of the whole tray.
    pattern_size: f32,
    // Paints and bath.
    palette: Vec<Arc<Paint>>,
    selected: usize,
    /// The colour wheel's colour, kept so a grey keeps its hue.
    mix: Hsv,
    mix_opacity: f32,
    /// What the hex box shows, while it is being typed in.
    mix_hex: String,
    /// The pigment the wheel last read or mixed: when the selected paint's
    /// pigment is something else, the wheel reads it again.
    mix_for: Option<Pigment>,
    bath: BathParams,
    forgiving: bool,
    tiring: f32,
    paused: bool,
    // What the engine last told us.
    readouts: Readouts,
    planner: Planner,
    tines: Vec<V2>,
    tine_radius: f32,
    gesture: Gesture,
    last_drop: Option<V2>,
    /// Where drops recently sank (or partly sank), shown briefly.
    marks: Vec<Mark>,
    /// The next sheet to lay on the bath.
    paper: Paper,
    sheets: Vec<Sheet>,
    /// The print open in the viewer.
    viewing: Option<usize>,
    /// The session file last opened or saved.
    session_path: Option<PathBuf>,
    /// A save running in the background: its outcome, when done.
    saving: Option<Receiver<Result<String, String>>>,
    message: Option<(String, Instant)>,
    /// The message reports a problem rather than a plain note.
    message_warns: bool,
    rng: fastrand::Rng,
    fps: f32,
    last_frame: Instant,
    /// Where the tray picture sits in the window, in points.
    canvas_rect: egui::Rect,
}

fn srgb(c: [f32; 3]) -> Color32 {
    let b = |x: f32| (linear_to_srgb(x) * 255.0).round() as u8;
    Color32::from_rgb(b(c[0]), b(c[1]), b(c[2]))
}

/// Colour a paint takes when it has spread at the current pressure.
fn swatch(paint: &Paint, plan: &DropPlan, base: [f32; 3]) -> Color32 {
    srgb(paint.pigment.film_colour(film_h(paint, plan), base))
}

/// Coloured thickness of a drop's film once it has spread, cm.
fn film_h(paint: &Paint, plan: &DropPlan) -> f32 {
    let area = (PI * plan.r_settle * plan.r_settle).max(1e-6) as f64;
    (plan.volume / area) as f32 * paint.film().load
}

impl App {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        let bath = BathParams::preset(BathKind::Carrageenan);
        let ctx = cc.egui_ctx.clone();
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        let engine = Engine::start(bath.clone(), seed, move || ctx.request_repaint());
        let gpu = cc.wgpu_render_state.as_ref().map(|rs| {
            let msaa = pick_msaa(&rs.adapter, &rs.device);
            let renderer = TrayRenderer::new(&rs.device, msaa);
            let target = Target::new(&rs.device, [64, 64], msaa);
            let texture = rs.renderer.write().register_native_texture(&rs.device, &target.view, wgpu::FilterMode::Linear);
            Gpu {
                renderer,
                target,
                texture,
                uploaded: 0,
                drawn_camera: None,
                print_renderer: None,
                in_flight: Arc::new(AtomicBool::new(false)),
            }
        });
        let planner = engine.view.lock().unwrap_or_else(|e| e.into_inner()).planner.clone();
        let palette: Vec<Arc<Paint>> = Paint::presets().into_iter().map(Arc::new).collect();
        App {
            engine,
            gpu,
            rs: cc.wgpu_render_state.clone(),
            camera: Camera::fit([64, 64], 0.0),
            user_view: false,
            tool: Tool::Pipette,
            drop_ul: 12.0,
            pipettes: Pipettes::default(),
            wheel_rest: 0.0,
            alternate: false,
            next_clear: false,
            brush_count: 6,
            brush_ul: 10.0,
            brush_spread: 2.5,
            stylus_radius: 0.1,
            comb: CombSpec { spacing: 2.0, ..Default::default() },
            breath_gain: 2.0,
            breath_radius: 2.5,
            macro_pitch: 2.5,
            pattern_size: 100.0,
            palette,
            selected: 0,
            mix: Hsv { h: 0.6, s: 0.6, v: 0.7 },
            mix_opacity: 0.6,
            mix_hex: String::new(),
            mix_for: None,
            bath,
            forgiving: false,
            tiring: 1.0,
            paused: false,
            readouts: Readouts::default(),
            planner,
            tines: Vec::new(),
            tine_radius: 0.0,
            gesture: Gesture::None,
            last_drop: None,
            marks: Vec::new(),
            paper: Paper::default(),
            sheets: Vec::new(),
            viewing: None,
            session_path: None,
            saving: None,
            message: None,
            message_warns: false,
            rng: fastrand::Rng::with_seed(seed ^ 0x9e37_79b9),
            fps: 60.0,
            last_frame: Instant::now(),
            canvas_rect: egui::Rect::NOTHING,
        }
    }

    /// Window position (points) of a tray point (cm).
    pub fn tray_to_screen(&self, p: V2) -> Pos2 {
        let ppp = self.camera_ppp();
        let px = self.camera.to_px(p);
        pos2(self.canvas_rect.min.x + px.x / ppp, self.canvas_rect.min.y + px.y / ppp)
    }

    fn camera_ppp(&self) -> f32 {
        if self.canvas_rect.width() > 0.0 { self.camera.size[0] as f32 / self.canvas_rect.width() } else { 1.0 }
    }

    /// Shows a note in the status bar for a few seconds.
    fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), Instant::now()));
        self.message_warns = false;
    }

    /// Shows a problem in the status bar, in a warning colour.
    fn warn(&mut self, text: impl Into<String>) {
        self.say(text);
        self.message_warns = true;
    }

    fn report(&mut self, outcome: Result<String, String>) {
        match outcome {
            Ok(note) => self.say(note),
            Err(problem) => self.warn(problem),
        }
    }

    fn clear_paint(&self) -> Arc<Paint> {
        self.palette
            .iter()
            .find(|p| p.pigment.is_clear())
            .cloned()
            .unwrap_or_else(|| Arc::new(Paint::new(Pigment::clear(), 0.0, Dispersant::PineResin, 0.35)))
    }

    fn paint(&self) -> Arc<Paint> {
        self.palette[self.selected.min(self.palette.len() - 1)].clone()
    }

    /// The paint the pipette will drop next.
    fn pipette_paint(&self) -> Arc<Paint> {
        if self.alternate && self.next_clear { self.clear_paint() } else { self.paint() }
    }

    /// Where the pipettes' tips hang with the row centred on `center`.
    fn tips(&self, center: V2) -> Vec<V2> {
        self.pipettes.tips(center)
    }

    /// Whether the wheel turns the pipettes rather than zooming.
    fn wheel_turns(&self) -> bool {
        self.tool == Tool::Pipette && self.pipettes.count > 1
    }

    /// Turns the pipettes with the mouse wheel, 15° a notch or 1° with
    /// Shift; rolling it towards you turns them clockwise.
    fn turn_pipettes(&mut self, ctx: &egui::Context) {
        let line = ctx.options(|o| o.input_options.line_scroll_speed);
        let (notches, fine) = ctx.input(|i| {
            let mut n = 0.0;
            for e in &i.events {
                if let egui::Event::MouseWheel { unit, delta, modifiers, .. } = e
                    && !modifiers.command
                {
                    let d = delta.x + delta.y;
                    n += match unit {
                        egui::MouseWheelUnit::Line => d,
                        egui::MouseWheelUnit::Point => d / line,
                        egui::MouseWheelUnit::Page => 3.0 * d,
                    };
                }
            }
            (n, i.modifiers.shift)
        });
        self.wheel_rest += notches;
        let steps = self.wheel_rest.trunc();
        if steps != 0.0 {
            self.wheel_rest -= steps;
            let step = if fine { 1.0 } else { 15.0 };
            self.pipettes.angle = (self.pipettes.angle - steps * step).rem_euclid(360.0);
        }
    }

    fn pipette_volume(&self, held: f32) -> f32 {
        self.drop_ul * (1.0 + 2.0 * held.min(1.5))
    }

    fn set_bath(&mut self, bath: BathParams) {
        self.bath = bath.clone();
        self.engine.send(Cmd::Bath(bath));
    }

    /// Clears the bath for a new painting; undo brings it back.
    fn skim(&mut self) {
        self.checkpointed(Cmd::Skim);
        self.last_drop = None;
    }

    fn checkpointed(&self, cmd: Cmd) {
        self.engine.send(Cmd::Checkpoint);
        self.engine.send(cmd);
    }

    fn start_macro(&mut self, run: ToolRun) {
        self.checkpointed(Cmd::Macro(run));
    }

    fn pull_view(&mut self, ctx: &egui::Context, rs: Option<&egui_wgpu::RenderState>) {
        let (events, prints) = {
            let mut v = self.engine.view.lock().unwrap_or_else(|e| e.into_inner());
            if let (Some(gpu), Some(rs)) = (&mut self.gpu, rs)
                && v.generation != gpu.uploaded
            {
                if gpu.busy(rs) {
                    ctx.request_repaint();
                } else {
                    gpu.renderer.upload(&rs.device, &rs.queue, &v.scene);
                    gpu.uploaded = v.generation;
                    gpu.drawn_camera = None;
                }
            }
            self.readouts = v.readouts.clone();
            self.planner = v.planner.clone();
            self.tines.clone_from(&v.tines);
            self.tine_radius = v.tine_radius;
            (std::mem::take(&mut v.events), std::mem::take(&mut v.prints))
        };
        for p in prints {
            let texture = match self.render_print(&p, print::PREVIEW_W, rs) {
                Ok(img) => {
                    let size = [img.width() as usize, img.height() as usize];
                    let name = format!("print {}", self.sheets.len() + 1);
                    Some(ctx.load_texture(name, egui::ColorImage::from_rgba_unmultiplied(size, &img), egui::TextureOptions::LINEAR))
                }
                Err(e) => {
                    self.warn(format!("Could not draw the print: {e}"));
                    None
                }
            };
            self.sheets.push(Sheet { print: p, texture });
            self.viewing = Some(self.sheets.len() - 1);
        }
        self.marks.retain(|m| m.at.elapsed().as_secs_f32() < MARK_SECS);
        for e in events {
            match e {
                SimEvent::Sank { pos, reason } => {
                    self.marks.push(Mark { pos, at: Instant::now(), whole: true });
                    self.warn(reason.explain());
                }
                SimEvent::Landed { pos, sank_fraction } if sank_fraction > 0.05 => {
                    self.marks.push(Mark { pos, at: Instant::now(), whole: false });
                    self.warn(format!("About {:.0}% of that drop sank: it was too thick for this bath to hold up.", sank_fraction * 100.0));
                }
                SimEvent::Landed { .. } => {}
            }
        }
    }

    /// Draws a print `width` pixels wide, paper and all.
    fn render_print(&mut self, p: &Print, width: u32, rs: Option<&egui_wgpu::RenderState>) -> Result<image::RgbaImage, String> {
        let (Some(gpu), Some(rs)) = (&mut self.gpu, rs) else {
            return Err("no GPU".into());
        };
        let msaa = gpu.renderer.msaa;
        let renderer = gpu.print_renderer.get_or_insert_with(|| TrayRenderer::new(&rs.device, msaa));
        print::render(&rs.device, &rs.queue, renderer, p, width)
    }

    fn export_png(&mut self, i: usize, path: &std::path::Path) -> Result<(), String> {
        let p = self.sheets[i].print.clone();
        let rs = self.rs.clone();
        let img = self.render_print(&p, print::EXPORT_W, rs.as_ref())?;
        img.save(path).map_err(|e| e.to_string())
    }

    fn export_svg(&self, i: usize, path: &std::path::Path) -> Result<(), String> {
        std::fs::write(path, print::svg::svg(&self.sheets[i].print)).map_err(|e| e.to_string())
    }

    fn lift(&mut self) {
        self.engine.send(Cmd::Lift(self.paper));
        self.last_drop = None;
    }

    /// Writes the bath, the palette and the paper to `path`, in the background.
    fn save_session(&mut self, path: PathBuf) {
        if self.saving.is_some() {
            self.say("Still saving the last session.");
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.engine.send(Cmd::Capture(tx));
        let Ok(mut s) = rx.recv_timeout(std::time::Duration::from_secs(5)) else {
            self.warn("The bath did not answer; nothing was saved.");
            return;
        };
        s.palette = self.palette.clone();
        s.selected = self.selected;
        s.paper = self.paper;
        let (done, outcome) = std::sync::mpsc::channel();
        self.session_path = Some(path.clone());
        std::thread::spawn(move || {
            let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
            let r = s
                .save(&path)
                .map(|bytes| format!("Saved {name}: {} films, {:.1} MB.", s.regions.len(), bytes as f64 / 1e6))
                .map_err(|e| format!("Could not save {name}: {e}"));
            let _ = done.send(r);
        });
        self.saving = Some(outcome);
        self.say("Saving…");
    }

    /// Replaces the bath, palette and paper with a saved session. Undo
    /// brings the old bath back.
    fn open_session(&mut self, path: &Path) {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        match Session::load(path) {
            Ok(s) => {
                self.palette = s.palette.clone();
                self.selected = s.selected;
                self.paper = s.paper;
                self.bath = s.bath.clone();
                self.forgiving = s.forgiving;
                self.tiring = s.tiring;
                self.last_drop = None;
                self.marks.clear();
                self.gesture = Gesture::None;
                let films = s.regions.len();
                self.engine.send(Cmd::Load(Box::new(s)));
                self.session_path = Some(path.to_path_buf());
                self.say(format!("Opened {name}: {films} films."));
            }
            Err(e) => self.warn(format!("Could not open {name}: {e}")),
        }
    }

    fn session_dialog(&self) -> rfd::FileDialog {
        let mut d = rfd::FileDialog::new().add_filter("Suminagashi session", &[session::EXTENSION]);
        if let Some(p) = &self.session_path {
            if let Some(dir) = p.parent() {
                d = d.set_directory(dir);
            }
            if let Some(f) = p.file_name() {
                d = d.set_file_name(f.to_string_lossy());
            }
        } else {
            d = d.set_file_name(format!("bath.{}", session::EXTENSION));
        }
        d
    }

    fn save_dialog(&mut self) {
        if let Some(path) = self.session_dialog().set_title("Save session").save_file() {
            self.save_session(path);
        }
    }

    fn open_dialog(&mut self) {
        if let Some(path) = self.session_dialog().set_title("Open session").pick_file() {
            self.open_session(&path);
        }
    }

    /// Reports a background save once it is done.
    fn poll_saving(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.saving else { return };
        match rx.try_recv() {
            Ok(r) => {
                self.saving = None;
                self.report(r);
            }
            Err(TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
            Err(TryRecvError::Disconnected) => {
                self.saving = None;
                self.warn("Saving failed.");
            }
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> =
            ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(path) = dropped.iter().find(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case(session::EXTENSION))) {
            self.open_session(path);
        } else if !dropped.is_empty() {
            self.say(format!("Drop a .{} session file to open it.", session::EXTENSION));
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (save, open, new) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::S),
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::O),
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::N),
            )
        });
        if new {
            self.skim();
        }
        if save {
            self.save_dialog();
        }
        if open {
            self.open_dialog();
        }
        let (undo, redo, esc, home, pause) = ctx.input(|i| {
            let cmd = i.modifiers.command;
            (
                cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                cmd && (i.key_pressed(egui::Key::Y) || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::Home),
                i.key_pressed(egui::Key::P),
            )
        });
        if !ctx.input(|i| i.modifiers.command) {
            for t in Tool::ALL {
                if ctx.input(|i| i.key_pressed(t.key())) {
                    self.tool = t;
                }
            }
        }
        if undo {
            self.engine.send(Cmd::Undo);
        }
        if redo {
            self.engine.send(Cmd::Redo);
        }
        if esc {
            self.engine.send(Cmd::Abort);
            self.gesture = Gesture::None;
        }
        if home {
            self.user_view = false;
        }
        if pause {
            self.paused = !self.paused;
            self.engine.send(Cmd::Pause(self.paused));
        }
    }

    // ---------------------------------------------------------------- panels

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Suminagashi");
            ui.separator();
            if ui.button("Open…").on_hover_text("Ctrl+O: open a saved session (or drop a .sumi file on the window)").clicked() {
                self.open_dialog();
            }
            let save = egui::Button::new(if self.saving.is_some() { "Saving…" } else { "Save…" });
            if ui
                .add_enabled(self.saving.is_none(), save)
                .on_hover_text("Ctrl+S: save the bath, the palette and the paper to a session file")
                .clicked()
            {
                self.save_dialog();
            }
            ui.separator();
            if ui.add_enabled(self.readouts.can_undo, egui::Button::new("Undo")).on_hover_text("Ctrl+Z").clicked() {
                self.engine.send(Cmd::Undo);
            }
            if ui.add_enabled(self.readouts.can_redo, egui::Button::new("Redo")).on_hover_text("Ctrl+Y").clicked() {
                self.engine.send(Cmd::Redo);
            }
            ui.separator();
            let label = if self.paused { "Resume" } else { "Pause" };
            if ui.button(label).on_hover_text("P: freeze the bath").clicked() {
                self.paused = !self.paused;
                self.engine.send(Cmd::Pause(self.paused));
            }
            if ui
                .button("Skim clean")
                .on_hover_text(
                    "Ctrl+N: start a new painting. Skims the bath with a strip of newspaper, taking off all paint and \
                     contamination. Undo brings it back.",
                )
                .clicked()
            {
                self.skim();
            }
            if ui
                .button("Lift print")
                .on_hover_text("Lay a sheet of paper on the bath and lift it: it takes every film with it, mirrored. Undo puts them back.")
                .clicked()
            {
                self.lift();
            }
            if ui.button("Fit").on_hover_text("Home: show the whole tray").clicked() {
                self.user_view = false;
            }
            ui.separator();
            if self.readouts.macro_running && ui.button("Stop tool (Esc)").clicked() {
                self.engine.send(Cmd::Abort);
            }
        });
    }

    /// The comb's tooth spacing, shown with the Comb tool and with the
    /// comb pattern; one setting for both.
    fn comb_spacing(&mut self, ui: &mut egui::Ui) {
        ui.add(egui::Slider::new(&mut self.comb.spacing, 0.4..=15.0).logarithmic(true).text("tooth spacing cm"))
            .on_hover_text("The comb spans the tray, a tooth every spacing; wider spacing, fewer teeth.");
        let tray = tray_size();
        ui.label(format!("Teeth: {} pulling left or right, {} up or down", self.comb.teeth_across(tray.y), self.comb.teeth_across(tray.x)));
    }

    fn tools_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Tools");
        egui::Grid::new("tools").num_columns(2).spacing([4.0, 4.0]).show(ui, |ui| {
            for (k, t) in Tool::ALL.into_iter().enumerate() {
                let text = format!("{}  ({:?})", t.name(), t.key());
                if ui.selectable_label(self.tool == t, text).on_hover_text(t.hint()).clicked() {
                    self.tool = t;
                }
                if k % 2 == 1 {
                    ui.end_row();
                }
            }
        });
        ui.separator();
        match self.tool {
            Tool::Pipette => {
                ui.add(egui::Slider::new(&mut self.drop_ul, 0.5..=40.0).logarithmic(true).text("drop µL"));
                let set = &mut self.pipettes;
                ui.add(egui::Slider::new(&mut set.count, 1..=12).text("pipettes"))
                    .on_hover_text("Several pipettes, all dripping the chosen paint at once");
                ui.add_enabled_ui(set.count > 1, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut set.layout, Layout::Row, "Row").on_hover_text("Pipettes in a line");
                        ui.selectable_value(&mut set.layout, Layout::Ring, "Ring").on_hover_text("Pipettes around a circle");
                    });
                    match set.layout {
                        Layout::Row => {
                            ui.add(egui::Slider::new(&mut set.gap, 0.5..=15.0).logarithmic(true).text("gap cm"))
                                .on_hover_text("Distance between neighbouring pipettes");
                        }
                        Layout::Ring => {
                            ui.add(egui::Slider::new(&mut set.radius, 0.5..=15.0).logarithmic(true).text("radius cm"))
                                .on_hover_text("Distance from the ring's middle to each pipette");
                            ui.checkbox(&mut set.middle, "One in the middle");
                        }
                    }
                    ui.add(egui::Slider::new(&mut set.angle, 0.0..=360.0).fixed_decimals(0).text("angle °")).on_hover_text(
                        "How far the pipettes are turned. Over the tray the mouse wheel turns them, 15° a notch or 1° \
                         with Shift; Ctrl+wheel zooms.",
                    );
                });
                ui.checkbox(&mut self.alternate, "Alternate with clear")
                    .on_hover_text("Suminagashi: every other drop is clear dispersant, which pushes the ink into rings.");
                if self.alternate {
                    ui.label(if self.next_clear { "Next drop: clear" } else { "Next drop: ink" });
                }
            }
            Tool::Brush => {
                ui.add(egui::Slider::new(&mut self.brush_count, 1..=30).text("drops per flick"));
                ui.add(egui::Slider::new(&mut self.brush_ul, 0.5..=40.0).logarithmic(true).text("mean µL"));
                ui.add(egui::Slider::new(&mut self.brush_spread, 0.3..=8.0).text("scatter cm"));
            }
            Tool::Stylus => {
                ui.add(egui::Slider::new(&mut self.stylus_radius, 0.04..=0.5).text("tip radius cm"));
            }
            Tool::Comb => {
                self.comb_spacing(ui);
                ui.add(egui::Slider::new(&mut self.comb.radius, 0.04..=0.3).text("tooth radius cm"));
                ui.add(egui::Slider::new(&mut self.comb.wave_amp, 0.0..=3.0).text("wave cm"))
                    .on_hover_text("Wiggle the comb side to side as it travels (bouquet / gelgit wave)");
                ui.add_enabled(self.comb.wave_amp > 0.0, egui::Slider::new(&mut self.comb.wave_len, 2.0..=20.0).text("wavelength cm"));
            }
            Tool::Breath => {
                ui.add(egui::Slider::new(&mut self.breath_gain, 0.3..=6.0).text("strength"));
                ui.add(egui::Slider::new(&mut self.breath_radius, 0.8..=6.0).text("width cm"));
            }
        }
        ui.separator();
        ui.heading("Patterns");
        ui.label("Classic passes, run as tool paths. Esc stops.");
        let tray = tray_size();
        let speed = self.bath.tool_speed * 0.8;
        let busy = self.readouts.macro_running;
        if let Some(h) = pattern_row(ui, "Gel-git", !busy, |h| {
            format!(
                "Come-go: lines a pitch apart, pulled {} and back in turn. A pin on every other line pulls {}, \
                 the rake steps one line over and pulls back.",
                h.name(),
                h.name()
            )
        }) {
            self.start_macro(tools::gelgit(tray, self.macro_pitch, 1.0, h, speed, self.stylus_radius));
        }
        ui.add(egui::Slider::new(&mut self.macro_pitch, 0.8..=15.0).logarithmic(true).text("line pitch cm"))
            .on_hover_text("Distance between gel-git lines, and between the turns of the spiral and round rectangle");
        ui.add_space(4.0);
        if let Some(h) = pattern_row(ui, "Comb", !busy, |h| {
            format!(
                "One pass of the comb {} the tray, wall to wall, its teeth centred across it. \
                 Tooth size and wave are set with the Comb tool.",
                h.name()
            )
        }) {
            self.start_macro(tools::comb_pass(tray, 0.8, h, speed * 0.7, self.comb));
        }
        self.comb_spacing(ui);
        ui.add_space(4.0);
        let size = self.pattern_size / 100.0;
        ui.horizontal(|ui| {
            let tip = "Şal / bülbül yuvası: a spiral from the centre, its turns a line pitch apart. At full size it \
                       reaches the corners, the stylus lifting where it would pass a wall.";
            if ui.add_enabled(!busy, egui::Button::new("Spiral")).on_hover_text(tip).clicked() {
                let strokes = tools::spiral_path(tray, self.macro_pitch, 1.5, size);
                self.start_macro(ToolRun::strokes(strokes, speed, self.stylus_radius));
            }
            let tip = "Rings from the centre, one running into the next, rounding into the shape of the tray as they \
                       grow. A line pitch apart top to bottom, wider side to side; ends with a lap around its edge.";
            if ui.add_enabled(!busy, egui::Button::new("Round rectangle")).on_hover_text(tip).clicked() {
                let path = tools::round_rect_path(tray, self.macro_pitch, 1.5, size);
                self.start_macro(ToolRun::stylus(path, speed, self.stylus_radius));
            }
        });
        ui.add(egui::Slider::new(&mut self.pattern_size, 10.0..=100.0).text("size %")).on_hover_text(
            "How far out the spiral and the round rectangle go. At 100% they cover the tray: the spiral out to the \
             corners, the round rectangle out to the walls.",
        );
    }

    fn paints_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Paints");
        let base = self.planner.bath.colour;
        let vol = self.drop_ul;
        let mut pick = None;
        egui::ScrollArea::vertical().id_salt("palette").max_height(250.0).show(ui, |ui| {
            for (i, p) in self.palette.iter().enumerate() {
                let plan = self.planner.plan(p, vol);
                ui.horizontal(|ui| {
                    let (r, resp) = ui.allocate_exact_size(vec2(22.0, 16.0), egui::Sense::click());
                    let fill = if p.pigment.is_clear() { srgb(base) } else { swatch(p, &plan, base) };
                    ui.painter().rect_filled(r, 3.0, fill);
                    ui.painter().rect_stroke(r, 3.0, Stroke::new(1.0, Color32::from_gray(90)), egui::StrokeKind::Inside);
                    let mut text = egui::RichText::new(p.label());
                    if plan.sinks.is_some() {
                        text = text.color(Color32::from_rgb(220, 80, 70));
                    }
                    let l = ui.selectable_label(self.selected == i, text);
                    let l = match (plan.sinks, plan.sank_fraction) {
                        (Some(reason), _) => l.on_hover_text(reason.explain()),
                        (None, f) if f > 0.05 => l.on_hover_text(format!("{:.0}% would sink: too thick for this bath", f * 100.0)),
                        _ => l.on_hover_text(format!("Spreads to about {:.1} cm across here", 2.0 * plan.r_settle)),
                    };
                    if plan.sinks.is_some() {
                        ui.colored_label(Color32::from_rgb(220, 80, 70), "sinks");
                    } else if plan.sank_fraction > 0.05 {
                        ui.colored_label(Color32::from_rgb(220, 160, 60), "partly sinks");
                    }
                    if l.clicked() || resp.clicked() {
                        pick = Some(i);
                    }
                });
            }
        });
        if let Some(i) = pick {
            self.selected = i;
            self.next_clear = false;
        }
        ui.horizontal(|ui| {
            if ui.button("Duplicate").clicked() {
                let p = (*self.paint()).clone();
                self.palette.push(Arc::new(p));
                self.selected = self.palette.len() - 1;
            }
            if ui.add_enabled(self.palette.len() > 1, egui::Button::new("Remove")).clicked() {
                self.palette.remove(self.selected);
                self.selected = self.selected.min(self.palette.len() - 1);
            }
        });
        ui.separator();
        self.recipe_editor(ui);
    }

    fn recipe_editor(&mut self, ui: &mut egui::Ui) {
        let mut p = (*self.paint()).clone();
        let before = p.clone();
        ui.strong("Recipe");
        egui::ComboBox::new("pigment", "pigment").selected_text(p.pigment.name.clone()).show_ui(ui, |ui| {
            for pig in pigment_presets() {
                let name = pig.name.clone();
                if ui.selectable_label(p.pigment.name == name, name).clicked() {
                    p.pigment = pig;
                }
            }
        });
        self.colour_wheel(ui, &mut p);
        ui.add(egui::Slider::new(&mut p.body, 0.0..=1.0).text("body"))
            .on_hover_text("Watery (0) to thick (1). Thick paint makes bigger, slower, deeper-coloured drops that sink more easily.");
        egui::ComboBox::new("dispersant", "dispersant").selected_text(p.dispersant.props().name).show_ui(ui, |ui| {
            for d in Dispersant::ALL {
                ui.selectable_value(&mut p.dispersant, d, d.props().name).on_hover_text(d.props().blurb);
            }
        });
        ui.add_enabled(p.dispersant != Dispersant::None, egui::Slider::new(&mut p.dose, 0.0..=1.0).text("dose")).on_hover_text(
            "How much dispersant is mixed in. More pushes harder and spreads thinner; too much leaves the film pale and full of pinholes.",
        );
        let film = p.film();
        let plan = self.planner.plan(&p, self.drop_ul);
        ui.label(format!("Pushes up to {:.1} mN/m (bath now {:.2})", film.pi_max, self.planner.p_star + self.planner.tired));
        match plan.sinks {
            Some(reason) => {
                ui.colored_label(Color32::from_rgb(220, 80, 70), reason.explain());
            }
            None => {
                let area = PI * plan.r_settle * plan.r_settle;
                ui.label(format!(
                    "A {:.0} µL drop spreads to {:.1} cm, film {:.1} µm",
                    self.drop_ul,
                    2.0 * plan.r_settle,
                    plan.volume as f32 / area.max(1e-6) * 1e4
                ));
            }
        }
        if p != before {
            self.palette[self.selected] = Arc::new(p);
        }
    }

    /// Mixes the paint to any colour: a hue and saturation wheel, a brightness
    /// bar, a hex box and the paint's opacity, with what the film will look like.
    fn colour_wheel(&mut self, ui: &mut egui::Ui, p: &mut Paint) {
        let base = self.planner.bath.colour;
        if self.mix_for.as_ref() != Some(&p.pigment) {
            // Read the wheel from the paint as a film H_REF thick shows on this
            // bath; that is the colour a mixed paint is made to show.
            if !p.pigment.is_clear() {
                let shown = p.pigment.film_colour(H_REF, base).map(linear_to_srgb);
                self.mix = Hsv::from_srgb(shown, self.mix.h);
                self.mix_opacity = p.pigment.opacity().clamp(OPACITY_MIN, OPACITY_MAX);
            }
            self.mix_for = Some(p.pigment.clone());
        }
        egui::CollapsingHeader::new("Colour wheel").default_open(true).show(ui, |ui| {
            let size = (0.55 * ui.available_width()).clamp(110.0, 170.0);
            let mut changed = false;
            ui.horizontal(|ui| {
                changed |= wheel::disc(ui, &mut self.mix, size)
                    .on_hover_text("Hue around the wheel, stronger colour toward the rim. Mixes the selected paint.")
                    .changed();
                ui.vertical(|ui| {
                    changed |= wheel::value_bar(ui, &mut self.mix, ui.available_width().min(110.0)).on_hover_text("Brightness").changed();
                    ui.horizontal(|ui| {
                        let l = ui.label("hex");
                        let edit = ui
                            .add(egui::TextEdit::singleline(&mut self.mix_hex).desired_width(76.0).font(egui::TextStyle::Monospace))
                            .labelled_by(l.id);
                        if edit.changed()
                            && let Some(c) = wheel::parse_hex(&self.mix_hex)
                        {
                            self.mix = Hsv::from_srgb(c, self.mix.h);
                            changed = true;
                        }
                        if !edit.has_focus() {
                            self.mix_hex = wheel::to_hex(self.mix.to_srgb());
                        }
                    });
                    changed |= ui
                        .add(egui::Slider::new(&mut self.mix_opacity, OPACITY_MIN..=OPACITY_MAX).text("opacity").show_value(false))
                        .on_hover_text(
                            "Transparent paint (left) is a glaze: thin films are pale and thick veins go deep and dark. \
                             Opaque paint (right) hides the bath and keeps its colour however thick it lies.",
                        )
                        .changed();
                    if changed {
                        let colour = self.mix.to_srgb().map(srgb_to_linear);
                        p.pigment = p.pigment.recoloured(colour, self.mix_opacity, base);
                        self.mix_for = Some(p.pigment.clone());
                    }
                    if !p.pigment.is_clear() {
                        let plan = self.planner.plan(p, self.drop_ul);
                        let h = film_h(p, &plan);
                        let tip = |ui: &mut egui::Ui, fill: Color32, text: &str, hover: &str| {
                            ui.horizontal(|ui| {
                                let (r, _) = ui.allocate_exact_size(vec2(26.0, 14.0), egui::Sense::hover());
                                ui.painter().rect_filled(r, 2.0, fill);
                                ui.painter().rect_stroke(r, 2.0, Stroke::new(1.0, Color32::from_gray(90)), egui::StrokeKind::Inside);
                                ui.label(text);
                            })
                            .response
                            .on_hover_text(hover);
                        };
                        tip(ui, self.mix.colour32(), "chosen", "The colour on the wheel");
                        tip(ui, srgb(p.pigment.film_colour(h, base)), "floating", "A drop of this size, spread on the bath as it is now");
                        tip(ui, srgb(p.pigment.film_colour(4.0 * h, base)), "in a vein", "The same paint squeezed four times thicker");
                    }
                });
            });
            let reached = p.pigment.film_colour(H_REF, base).map(linear_to_srgb);
            let want = self.mix.to_srgb();
            if !p.pigment.is_clear() && (0..3).any(|c| want[c] - reached[c] > 0.03) {
                ui.colored_label(
                    Color32::from_rgb(220, 160, 60),
                    "Lighter than the bath: a glaze can only darken it. Raise the opacity to show this colour.",
                );
            }
        });
    }

    fn bath_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Bath");
        let mut kind = self.bath.kind;
        egui::ComboBox::new("bath", "size").selected_text(kind.name()).show_ui(ui, |ui| {
            for k in BathKind::ALL {
                ui.selectable_value(&mut kind, k, k.name());
            }
        });
        if kind != self.bath.kind {
            let b = if kind == BathKind::Custom { BathParams { kind, ..self.bath.clone() } } else { BathParams::preset(kind) };
            // Suminagashi is done with a brush tip's worth of ink; ebru drops are bigger.
            self.drop_ul = if kind == BathKind::Water { 3.0 } else { 12.0 };
            self.set_bath(b);
        }
        if self.bath.kind == BathKind::Custom {
            let mut b = self.bath.clone();
            ui.add(egui::Slider::new(&mut b.nu, 0.01..=3.0).logarithmic(true).text("viscosity cm²/s"));
            ui.add(egui::Slider::new(&mut b.beta, 0.05..=12.0).logarithmic(true).text("drag 1/s"));
            ui.add(egui::Slider::new(&mut b.tau, 0.1..=3.0).text("spread time s"));
            ui.add(egui::Slider::new(&mut b.drafts, 0.0..=1.0).text("air drafts"));
            ui.add(egui::Slider::new(&mut b.tool_speed, 3.0..=40.0).text("tool speed cm/s"));
            ui.checkbox(&mut b.inertial, "carries momentum");
            if b != self.bath {
                self.set_bath(b);
            }
        } else {
            ui.weak(match self.bath.kind {
                BathKind::Water => "Plain water for suminagashi: everything drifts and keeps swirling.",
                BathKind::Carrageenan => "Carrageenan size: holds the paint, slows down quickly.",
                BathKind::Kitre => "Kitre (gum tragacanth): thick and traditional, stops dead.",
                BathKind::Custom => "",
            });
        }
        if ui.checkbox(&mut self.forgiving, "Forgiving").on_hover_text("Drops never sink, however crowded or thick").changed() {
            self.engine.send(Cmd::Forgiving(self.forgiving));
        }
        if ui
            .add(egui::Slider::new(&mut self.tiring, 0.0..=4.0).text("bath tires"))
            .on_hover_text(
                "How fast the dispersant a drop brings beyond what its film holds dissolves into the bath (1 = real). A tired bath gives later drops less to push with; skim it to start fresh.",
            )
            .changed()
        {
            self.engine.send(Cmd::Tiring(self.tiring));
        }
        ui.separator();
        ui.heading("Paper");
        let tint = PAPERS.iter().find(|(_, hex)| hex_linear(*hex) == self.paper.colour).map_or("Custom", |(n, _)| n);
        egui::ComboBox::new("paper", "sheet").selected_text(tint).show_ui(ui, |ui| {
            for (name, hex) in PAPERS {
                ui.selectable_value(&mut self.paper.colour, hex_linear(hex), name);
            }
        });
        ui.checkbox(&mut self.paper.alum, "Alum-treated")
            .on_hover_text("Paper brushed with alum takes the paint evenly; untreated paper prints faint and patchy.");
        ui.checkbox(&mut self.paper.bubbles, "Air under the sheet")
            .on_hover_text("Lay the sheet carelessly: trapped air leaves small bare specks.");
    }

    fn gallery(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::horizontal().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Prints");
                for (i, s) in self.sheets.iter().enumerate() {
                    let name = format!("Print {}", i + 1);
                    let clicked = match &s.texture {
                        Some(t) => {
                            let img = egui::Image::new(t).fit_to_exact_size(vec2(96.0 * t.aspect_ratio(), 96.0)).alt_text(name.clone());
                            ui.add(egui::Button::image(img).selected(self.viewing == Some(i))).on_hover_text(&name).clicked()
                        }
                        None => ui.button(name).clicked(),
                    };
                    if clicked {
                        self.viewing = Some(i);
                    }
                }
            });
        });
    }

    fn viewer(&mut self, ctx: &egui::Context) {
        let Some(i) = self.viewing.filter(|&i| i < self.sheets.len()) else {
            self.viewing = None;
            return;
        };
        let mut open = true;
        let mut action = None;
        egui::Window::new(format!("Print {}", i + 1)).id(egui::Id::unique("print viewer")).open(&mut open).default_width(900.0).show(
            ctx,
            |ui| {
                if let Some(t) = &self.sheets[i].texture {
                    let w = ui.available_width().clamp(300.0, 1200.0);
                    ui.add(egui::Image::new(t).fit_to_exact_size(vec2(w, w / t.aspect_ratio())).alt_text("the print"));
                }
                ui.horizontal(|ui| {
                    if ui.button("Save PNG…").on_hover_text(format!("{} pixels wide, with the paper", print::EXPORT_W)).clicked() {
                        action = Some("png");
                    }
                    if ui.button("Save SVG…").on_hover_text("Vector outlines of every film, without the paper texture").clicked() {
                        action = Some("svg");
                    }
                    if ui.button("Discard").clicked() {
                        action = Some("discard");
                    }
                });
            },
        );
        match action {
            Some("png") => {
                let path =
                    rfd::FileDialog::new().add_filter("PNG image", &["png"]).set_file_name(format!("marbling-{}.png", i + 1)).save_file();
                if let Some(path) = path {
                    let done = self.export_png(i, &path);
                    self.report(done.map(|()| format!("Saved {}", path.display())).map_err(|e| format!("Could not save the print: {e}")));
                }
            }
            Some("svg") => {
                let path =
                    rfd::FileDialog::new().add_filter("SVG drawing", &["svg"]).set_file_name(format!("marbling-{}.svg", i + 1)).save_file();
                if let Some(path) = path {
                    let done = self.export_svg(i, &path);
                    self.report(done.map(|()| format!("Saved {}", path.display())).map_err(|e| format!("Could not save the print: {e}")));
                }
            }
            Some(_) => {
                self.sheets.remove(i);
                open = false;
            }
            None => {}
        }
        if !open {
            self.viewing = None;
        }
    }

    fn readouts_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Surface");
        let r = &self.readouts;
        let ceiling = self.paint().film().pi_max as f64;
        let tired = self.planner.tired;
        let text = if tired >= 0.005 {
            format!("P* {:.2} + tired {:.2} of {:.1} mN/m", r.p_star, tired, ceiling)
        } else {
            format!("P* {:.2} of {:.1} mN/m", r.p_star, ceiling)
        };
        ui.add(egui::ProgressBar::new(((r.p_star + tired) / ceiling.max(0.1)) as f32).text(text)).on_hover_text(
            "Surface pressure of the bath, and how much dispersant dissolved in the water has tired it, against the most the selected paint can push. When the bar fills, its drops sink.",
        );
        egui::Grid::new("readouts").num_columns(2).show(ui, |ui| {
            ui.label("covered");
            ui.label(format!("{:.0}%", r.coverage * 100.0));
            ui.end_row();
            ui.label("films");
            ui.label(format!("{} ({} moving)", r.films, r.stats.awake));
            ui.end_row();
            ui.label("vertices");
            ui.label(format!("{}", r.vertices));
            ui.end_row();
            ui.label("bath time");
            ui.label(format!("{:.1} s", r.time));
            ui.end_row();
            ui.label("sim step");
            ui.label(format!("{:.1} ms ({} sub, {} flow)", r.step_ms, r.stats.substeps, r.stats.flow_steps));
            ui.end_row();
            ui.label("pace");
            ui.label(if r.paused { "paused".to_string() } else { format!("{:.0}% of real time", (r.pace * 100.0).min(100.0)) });
            ui.end_row();
            ui.label("window");
            ui.label(format!("{:.0} fps", self.fps));
            ui.end_row();
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            match &self.message {
                Some((m, t)) if t.elapsed().as_secs_f32() < 8.0 => {
                    if self.message_warns {
                        ui.colored_label(Color32::from_rgb(230, 120, 90), m);
                    } else {
                        ui.strong(m);
                    }
                }
                _ => {
                    ui.weak(self.tool.hint());
                }
            };
        });
    }

    // ---------------------------------------------------------------- the tray

    fn canvas(&mut self, ui: &mut egui::Ui, rs: Option<&egui_wgpu::RenderState>) {
        let rect = ui.available_rect_before_wrap();
        self.canvas_rect = rect;
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let size = [(rect.width() * ppp).round().max(1.0) as u32, (rect.height() * ppp).round().max(1.0) as u32];
        let margin = 18.0 * ppp;

        // Camera.
        if !self.user_view {
            self.camera = Camera::fit(size, margin);
        } else {
            self.camera.size = size;
        }
        let px_of = |p: Pos2| V2::new((p.x - rect.min.x) * ppp, (p.y - rect.min.y) * ppp);
        let hover = ctx.input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p));
        if resp.hovered() {
            let (mut scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if self.wheel_turns() {
                self.turn_pipettes(&ctx);
                scroll = 0.0;
            }
            let f = (scroll * 0.002).exp() * zoom;
            if (f - 1.0).abs() > 1e-4
                && let Some(h) = hover
            {
                let fit = Camera::fit(size, margin).scale;
                let anchor = self.camera.to_tray(px_of(h));
                self.camera.scale = (self.camera.scale * f).clamp(0.5 * fit, 60.0 * fit);
                let half = V2::new(0.5 * size[0] as f32, 0.5 * size[1] as f32);
                self.camera.center = anchor - (px_of(h) - half) / self.camera.scale;
                self.user_view = true;
            }
        }
        let space = ctx.input(|i| i.key_down(egui::Key::Space)) && !ctx.egui_wants_keyboard_input();
        let panning = resp.dragged_by(egui::PointerButton::Middle) || (space && resp.dragged_by(egui::PointerButton::Primary));
        if panning {
            let d = resp.drag_delta() * ppp / self.camera.scale;
            self.camera.center -= V2::new(d.x, d.y);
            self.user_view = true;
            if matches!(self.gesture, Gesture::None) {
                self.gesture = Gesture::Pan;
            }
        }

        self.tool_input(&ctx, &resp, hover.map(|h| self.camera.to_tray(px_of(h))), space);

        // Picture.
        if let (Some(gpu), Some(rs)) = (&mut self.gpu, rs) {
            if gpu.target.size != size {
                gpu.target = Target::new(&rs.device, size, gpu.renderer.msaa);
                rs.renderer.write().update_egui_texture_from_wgpu_texture(
                    &rs.device,
                    &gpu.target.view,
                    wgpu::FilterMode::Linear,
                    gpu.texture,
                );
                gpu.drawn_camera = None;
            }
            if gpu.drawn_camera.as_ref() != Some(&self.camera) {
                if gpu.busy(rs) {
                    ctx.request_repaint();
                } else {
                    gpu.draw(rs, &self.camera);
                }
            }
            let uv = egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            ui.painter().image(gpu.texture, rect, uv, Color32::WHITE);
        } else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "No GPU renderer",
                egui::FontId::proportional(18.0),
                Color32::GRAY,
            );
        }
        self.overlay(ui, rect, ppp, hover);
    }

    fn tool_input(&mut self, ctx: &egui::Context, resp: &egui::Response, at: Option<V2>, space: bool) {
        let (pressed, down, released, shift) =
            ctx.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_down(), i.pointer.primary_released(), i.modifiers.shift));
        let tray = tray_size();
        let inside = |p: V2| V2::new(p.x.clamp(0.05, tray.x - 0.05), p.y.clamp(0.05, tray.y - 0.05));
        if pressed
            && resp.hovered()
            && !space
            && matches!(self.gesture, Gesture::None)
            && let Some(p) = at
        {
            let p = inside(p);
            match self.tool {
                Tool::Pipette => {
                    let pos = if shift { self.last_drop.unwrap_or(p) } else { p };
                    self.gesture = Gesture::Pipette { start: Instant::now(), pos };
                }
                Tool::Brush => {
                    self.engine.send(Cmd::Checkpoint);
                    self.flick(p);
                    self.gesture = Gesture::Brush { last_flick: Instant::now(), last_pos: p };
                }
                Tool::Stylus => {
                    self.checkpointed(Cmd::StrokeBegin { tool: StrokeTool::Stylus { radius: self.stylus_radius }, pos: p });
                    self.gesture = Gesture::Stroke { start: p, straight_dir: None };
                }
                Tool::Breath => {
                    let tool = StrokeTool::Breath { gain: self.breath_gain, radius: self.breath_radius };
                    self.checkpointed(Cmd::StrokeBegin { tool, pos: p });
                    self.gesture = Gesture::Stroke { start: p, straight_dir: None };
                }
                Tool::Comb => self.gesture = Gesture::CombPending { start: p },
            }
        }
        let at = at.map(inside);
        if down {
            match &mut self.gesture {
                Gesture::Pipette { pos, .. } => {
                    if !shift && let Some(p) = at {
                        *pos = p;
                    }
                    ctx.request_repaint();
                }
                Gesture::Brush { last_flick, last_pos } => {
                    if let Some(p) = at {
                        let moved = p.dist(*last_pos);
                        let since = last_flick.elapsed().as_secs_f32();
                        if (moved > 0.6 * self.brush_spread && since > 0.08) || since > 0.4 {
                            *last_flick = Instant::now();
                            *last_pos = p;
                            self.flick(p);
                        }
                    }
                    ctx.request_repaint();
                }
                Gesture::Stroke { start, straight_dir } => {
                    if let Some(p) = at {
                        let target = match (shift, *straight_dir) {
                            (true, Some(d)) => *start + d * (p - *start).dot(d),
                            (true, None) => {
                                let d = p - *start;
                                if d.len() > 0.3 {
                                    let dir = if d.x.abs() > d.y.abs() { V2::new(d.x.signum(), 0.0) } else { V2::new(0.0, d.y.signum()) };
                                    *straight_dir = Some(dir);
                                    *start + dir * d.dot(dir)
                                } else {
                                    *start
                                }
                            }
                            (false, _) => p,
                        };
                        self.engine.send(Cmd::StrokeMove(target));
                    }
                }
                Gesture::CombPending { start } => {
                    if let Some(p) = at {
                        let d = p - *start;
                        if d.len() > 0.4 {
                            let mut dir = d.norm();
                            if shift {
                                dir = if d.x.abs() > d.y.abs() { V2::new(d.x.signum(), 0.0) } else { V2::new(0.0, d.y.signum()) };
                            }
                            let start = *start;
                            let spec = self.comb;
                            self.checkpointed(Cmd::StrokeBegin { tool: StrokeTool::Comb { spec, axis: dir.perp() }, pos: start });
                            // The comb travels along `dir` only, like a comb held in a rail.
                            self.gesture = Gesture::Stroke { start, straight_dir: Some(dir) };
                            let target = start + dir * (p - start).dot(dir);
                            self.engine.send(Cmd::StrokeMove(target));
                        }
                    }
                }
                Gesture::Pan | Gesture::None => {}
            }
        }
        if released || (!down && !matches!(self.gesture, Gesture::None)) {
            match std::mem::replace(&mut self.gesture, Gesture::None) {
                Gesture::Pipette { start, pos } => {
                    let volume_ul = self.pipette_volume(start.elapsed().as_secs_f32());
                    let paint = self.pipette_paint();
                    let drops: Vec<DropRequest> = self
                        .tips(pos)
                        .into_iter()
                        .filter(|&p| drips(p))
                        .map(|pos| DropRequest { pos, volume_ul, paint: paint.clone() })
                        .collect();
                    if !drops.is_empty() {
                        self.checkpointed(Cmd::Drops(drops));
                        self.last_drop = Some(pos);
                        if self.alternate {
                            self.next_clear = !self.next_clear;
                        }
                    }
                }
                Gesture::Stroke { .. } => self.engine.send(Cmd::StrokeEnd),
                Gesture::Brush { .. } | Gesture::CombPending { .. } | Gesture::Pan | Gesture::None => {}
            }
        }
    }

    fn flick(&mut self, at: V2) {
        let tray = tray_size();
        let paint = self.paint();
        let drops: Vec<DropRequest> = tools::sprinkle(&mut self.rng, at, self.brush_spread, self.brush_count, self.brush_ul)
            .into_iter()
            .filter(|(p, _)| p.x > 0.3 && p.y > 0.3 && p.x < tray.x - 0.3 && p.y < tray.y - 0.3)
            .map(|(pos, volume_ul)| DropRequest { pos, volume_ul, paint: paint.clone() })
            .collect();
        if !drops.is_empty() {
            self.engine.send(Cmd::Drops(drops));
        }
    }

    fn overlay(&self, ui: &egui::Ui, rect: egui::Rect, ppp: f32, hover: Option<Pos2>) {
        let painter = ui.painter_at(rect);
        let cam = &self.camera;
        let screen = |p: V2| self.tray_to_screen(p);
        let len = |cm: f32| cm * cam.scale / ppp;
        let ink = Color32::from_rgba_unmultiplied(40, 40, 40, 200);
        let red = Color32::from_rgb(210, 50, 40);
        let hover_tray = hover.map(|h| cam.to_tray(V2::new((h.x - rect.min.x) * ppp, (h.y - rect.min.y) * ppp)));

        // Where drops just sank, fading out.
        for m in &self.marks {
            let fade = (1.0 - m.at.elapsed().as_secs_f32() / MARK_SECS).clamp(0.0, 1.0);
            let c = screen(m.pos);
            if m.whole {
                let (r, col) = (8.0, red.gamma_multiply(fade));
                painter.line_segment([c - vec2(r, r), c + vec2(r, r)], Stroke::new(2.5, col));
                painter.line_segment([c - vec2(r, -r), c + vec2(r, -r)], Stroke::new(2.5, col));
            } else {
                painter.circle_stroke(c, 10.0, Stroke::new(1.5, Color32::from_rgb(220, 150, 40).gamma_multiply(fade)));
            }
        }

        // The tool's tines in the bath.
        for &t in &self.tines {
            painter.circle_filled(screen(t), len(self.tine_radius).max(2.0), Color32::from_rgba_unmultiplied(30, 30, 30, 170));
        }

        match self.tool {
            Tool::Pipette => {
                let (pos, held) = match &self.gesture {
                    Gesture::Pipette { start, pos } => (Some(*pos), start.elapsed().as_secs_f32()),
                    _ => {
                        let shift = ui.ctx().input(|i| i.modifiers.shift);
                        (if shift { self.last_drop.or(hover_tray) } else { hover_tray }, 0.0)
                    }
                };
                if let Some(p) = pos {
                    let plan = self.planner.plan(&self.pipette_paint(), self.pipette_volume(held));
                    let tips = self.tips(p);
                    // The frame the pipettes hang from.
                    let frame = Stroke::new(1.0, ink.gamma_multiply(0.45));
                    match self.pipettes.layout {
                        _ if tips.len() < 2 => {}
                        Layout::Row => {
                            painter.line_segment([screen(tips[0]), screen(tips[tips.len() - 1])], frame);
                        }
                        Layout::Ring => {
                            painter.circle_stroke(screen(p), len(self.pipettes.radius), frame);
                        }
                    }
                    for t in tips {
                        let c = screen(t);
                        if !drips(t) {
                            painter.circle_stroke(c, 3.0, Stroke::new(1.0, ink.gamma_multiply(0.45)));
                        } else if plan.sinks.is_some() {
                            let r = 7.0;
                            painter.line_segment([c - vec2(r, r), c + vec2(r, r)], Stroke::new(2.5, red));
                            painter.line_segment([c - vec2(r, -r), c + vec2(r, -r)], Stroke::new(2.5, red));
                        } else {
                            let r = len(plan.r_settle).max(3.0);
                            let n = 64;
                            let pts: Vec<Pos2> =
                                (0..=n).map(|k| c + egui::Vec2::angled(k as f32 / n as f32 * std::f32::consts::TAU) * r).collect();
                            painter.extend(egui::Shape::dashed_line(&pts, Stroke::new(1.2, ink), 5.0, 4.0));
                            painter.circle_filled(c, len(plan.r_land).max(1.5), ink);
                            if plan.sank_fraction > 0.05 {
                                painter.circle_stroke(c, r + 3.0, Stroke::new(1.0, Color32::from_rgb(220, 150, 40)));
                            }
                        }
                    }
                }
            }
            Tool::Brush => {
                if let Some(p) = hover_tray {
                    painter.circle_stroke(screen(p), len(2.0 * self.brush_spread), Stroke::new(1.0, ink.gamma_multiply(0.6)));
                }
            }
            Tool::Stylus => {
                if let Some(p) = hover_tray {
                    painter.circle_stroke(screen(p), len(self.stylus_radius).max(3.0), Stroke::new(1.0, ink));
                }
            }
            Tool::Comb => {
                if let Some(p) = hover_tray {
                    painter.circle_stroke(screen(p), 4.0, Stroke::new(1.0, ink));
                }
            }
            Tool::Breath => {
                if let Some(p) = hover_tray {
                    painter.circle_stroke(
                        screen(p),
                        len(self.breath_radius),
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(60, 110, 180, 180)),
                    );
                }
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 {
            self.fps += 0.1 * (1.0 / dt - self.fps);
        }
        let rs = frame.wgpu_render_state().cloned();
        self.pull_view(&ctx, rs.as_ref());
        self.poll_saving(&ctx);
        self.shortcuts(&ctx);

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        if !self.sheets.is_empty() {
            egui::Panel::bottom("gallery").show(ui, |ui| self.gallery(ui));
        }
        egui::Panel::left("tools").resizable(true).default_size(240.0).min_size(200.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.tools_panel(ui));
        });
        egui::Panel::right("paints").resizable(true).default_size(300.0).min_size(240.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.paints_panel(ui);
                ui.separator();
                self.bath_panel(ui);
                ui.separator();
                self.readouts_panel(ui);
            });
        });
        egui::CentralPanel::no_frame().show(ui, |ui| self.canvas(ui, rs.as_ref()));
        self.viewer(&ctx);
        if !self.marks.is_empty() {
            ctx.request_repaint();
        } else if self.message.as_ref().is_some_and(|(_, t)| t.elapsed().as_secs_f32() < 8.5) {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
    }
}

/// A pattern's name and its four direction buttons; the heading clicked.
/// Whether a pipette tip at `p` is over the tray, so it drips.
fn drips(p: V2) -> bool {
    let t = tray_size();
    p.x > 0.05 && p.y > 0.05 && p.x < t.x - 0.05 && p.y < t.y - 0.05
}

fn pattern_row(ui: &mut egui::Ui, name: &str, enabled: bool, tip: impl Fn(Heading) -> String) -> Option<Heading> {
    let mut hit = None;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(vec2(56.0, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_width(56.0);
            ui.label(name);
        });
        for h in Heading::ALL {
            if arrow_button(ui, name, h, enabled).on_hover_text(tip(h)).clicked() {
                hit = Some(h);
            }
        }
    });
    hit
}

/// A button with an arrow drawn on it pointing `heading`; the default font
/// has no arrow glyphs.
fn arrow_button(ui: &mut egui::Ui, what: &str, heading: Heading, enabled: bool) -> egui::Response {
    let resp = ui.add_enabled(enabled, egui::Button::new("").min_size(vec2(28.0, 20.0)));
    let name = format!("{what} {}", heading.name());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, &name));
    let color = if enabled { ui.style().interact(&resp).fg_stroke.color } else { ui.visuals().weak_text_color() };
    let d = heading.dir();
    let (d, n) = (vec2(d.x, d.y), vec2(-d.y, d.x));
    let c = resp.rect.center();
    let painter = ui.painter();
    painter.line_segment([c - d * 6.0, c + d * 1.0], egui::Stroke::new(2.0, color));
    painter.add(egui::Shape::convex_polygon(vec![c + d * 6.0, c + n * 4.5, c - n * 4.5], color, egui::Stroke::NONE));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;
    use std::time::Duration;

    fn save(h: &mut Harness<App>, name: &str) {
        let t = Instant::now();
        let img = h.render().expect("render");
        println!("  [{name}] rendered in {:.2?}", t.elapsed());
        std::fs::create_dir_all("out/ui").ok();
        img.save(format!("out/ui/{name}.png")).expect("save");
    }

    /// Step the UI in real time so the bath worker can run.
    fn wait(h: &mut Harness<App>, secs: f32) {
        let end = Instant::now() + Duration::from_secs_f32(secs);
        while Instant::now() < end {
            h.step();
            std::thread::sleep(Duration::from_millis(16));
        }
        h.step();
    }

    fn press(h: &mut Harness<App>, at: Pos2, down: bool, shift: bool) {
        let modifiers = if shift { egui::Modifiers::SHIFT } else { egui::Modifiers::NONE };
        h.event(egui::Event::ModifiersChanged(modifiers));
        h.event(egui::Event::PointerMoved(at));
        h.event(egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: down, modifiers });
        h.step();
    }

    fn drag(h: &mut Harness<App>, from: V2, to: V2, secs: f32, shift: bool) {
        let t0 = Instant::now();
        let sim0 = h.state().readouts.time;
        let a = h.state().tray_to_screen(from);
        press(h, a, true, shift);
        let n = (secs * 60.0) as usize;
        for k in 1..=n {
            let p = h.state().tray_to_screen(from.lerp(to, k as f32 / n as f32));
            h.event(egui::Event::PointerMoved(p));
            h.step();
            std::thread::sleep(Duration::from_millis(16));
        }
        let r = &h.state().readouts;
        println!(
            "  drag took {:.2} s wall, {:.2} s bath; pace {:.2}, step {:.1} ms; tines {:?}",
            t0.elapsed().as_secs_f32(),
            r.time - sim0,
            r.pace,
            r.step_ms,
            h.state().tines.first()
        );
        let b = h.state().tray_to_screen(to);
        press(h, b, false, shift);
        h.step();
        println!("  after release: tool busy {}", h.state().readouts.macro_running);
        h.event(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
        h.step();
    }

    fn pipette(h: &mut Harness<App>, at: V2, hold: f32) {
        let p = h.state().tray_to_screen(at);
        h.event(egui::Event::PointerMoved(p));
        h.step();
        press(h, p, true, false);
        wait(h, hold);
        press(h, p, false, false);
    }

    /// Drives the real window offscreen: run with
    /// `cargo test --release ui_walkthrough -- --ignored --nocapture`, then look at out/ui/*.png.
    #[test]
    #[ignore = "needs a GPU and takes ~20 s; writes out/ui/*.png"]
    fn ui_walkthrough() {
        let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).wgpu().build_eframe(|cc| App::new(cc));
        assert!(h.state().gpu.is_some(), "no wgpu render state reached the app");
        wait(&mut h, 0.3);
        save(&mut h, "0_start");

        // Pipette: a few drops of different sizes, then one on top of another.
        let tray = tray_size();
        h.key_press(egui::Key::D);
        for (k, (x, y)) in [(0.3, 0.35), (0.6, 0.4), (0.45, 0.65), (0.7, 0.7)].into_iter().enumerate() {
            pipette(&mut h, V2::new(x * tray.x, y * tray.y), 0.05 + 0.15 * k as f32);
        }
        // Hover to show the spread preview.
        let hover = h.state().tray_to_screen(V2::new(0.2 * tray.x, 0.7 * tray.y));
        h.event(egui::Event::PointerMoved(hover));
        wait(&mut h, 1.5);
        let r = h.state().readouts.clone();
        println!("after drops: {} films, coverage {:.0}%, P* {:.2}", r.films, r.coverage * 100.0, r.p_star);
        assert!(r.films >= 4, "drops did not land: {r:?}");
        save(&mut h, "1_drops");

        // A row of three pipettes, turned upright with the wheel, drips three
        // drops at once; the wheel turns the row instead of zooming.
        {
            let st = h.state_mut();
            st.pipettes = Pipettes { count: 3, gap: 5.0, ..Default::default() };
        }
        let centre = V2::new(0.12 * tray.x, 0.5 * tray.y);
        let at = h.state().tray_to_screen(centre);
        h.event(egui::Event::PointerMoved(at));
        h.step();
        let scale = h.state().camera.scale;
        for _ in 0..6 {
            h.event(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Line,
                delta: vec2(0.0, -1.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Wheel,
                modifiers: egui::Modifiers::NONE,
            });
            h.step();
        }
        wait(&mut h, 0.3);
        assert_eq!(h.state().pipettes.angle, 90.0, "six notches should turn the row upright");
        assert_eq!(h.state().camera.scale, scale, "the wheel zoomed instead of turning the row");
        let films = h.state().readouts.films;
        pipette(&mut h, centre, 0.05);
        wait(&mut h, 1.0);
        assert_eq!(h.state().readouts.films, films + 3, "three pipettes, three drops");
        h.event(egui::Event::PointerMoved(at));
        wait(&mut h, 0.2);
        save(&mut h, "1b_pipette_row");

        // A ring of six with one in the middle drips seven.
        h.state_mut().pipettes = Pipettes { count: 6, layout: Layout::Ring, radius: 3.5, middle: true, ..Default::default() };
        let centre = V2::new(0.86 * tray.x, 0.3 * tray.y);
        let films = h.state().readouts.films;
        pipette(&mut h, centre, 0.05);
        wait(&mut h, 1.0);
        assert_eq!(h.state().readouts.films, films + 7, "a ring of six and one in the middle, seven drops");
        h.event(egui::Event::PointerMoved(h.state().tray_to_screen(centre)));
        wait(&mut h, 0.2);
        save(&mut h, "1c_pipette_ring");
        h.state_mut().pipettes = Pipettes::default();

        // Brush: two flicks of a second colour.
        h.state_mut().selected = 2;
        h.key_press(egui::Key::B);
        pipette(&mut h, V2::new(0.35 * tray.x, 0.5 * tray.y), 0.05);
        pipette(&mut h, V2::new(0.65 * tray.x, 0.3 * tray.y), 0.05);
        wait(&mut h, 1.5);
        let films_before_comb = h.state().readouts.films;
        println!("after brush: {} films", films_before_comb);
        save(&mut h, "2_brush");

        // Stylus: a stroke across the drops.
        h.key_press(egui::Key::S);
        drag(&mut h, V2::new(0.1 * tray.x, 0.5 * tray.y), V2::new(0.9 * tray.x, 0.5 * tray.y), 1.2, false);
        wait(&mut h, 1.0);
        save(&mut h, "3_stylus");

        // Comb: a vertical pull with Shift.
        h.key_press(egui::Key::C);
        drag(&mut h, V2::new(0.5 * tray.x, 0.1 * tray.y), V2::new(0.5 * tray.x, 0.9 * tray.y), 1.5, true);
        // The comb trails the cursor; after the mouse is up it must still pull
        // through to where the drag ended, then lift.
        let mut reach = 0.0f32;
        let t0 = Instant::now();
        loop {
            wait(&mut h, 0.05);
            let st = h.state();
            reach = st.tines.iter().map(|t| t.y).fold(reach, f32::max);
            if !st.readouts.macro_running && st.tines.is_empty() {
                break;
            }
            assert!(t0.elapsed().as_secs_f32() < 4.0, "comb never finished");
        }
        assert!(reach > 0.88 * tray.y, "comb lifted early at y = {reach:.2} of {:.2}", 0.9 * tray.y);
        let r = h.state().readouts.clone();
        println!("after comb: {} films, {} vertices, step {:.1} ms, pace {:.2}", r.films, r.vertices, r.step_ms, r.pace);
        save(&mut h, "4_comb");

        // Undo the comb.
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.5);
        save(&mut h, "5_undo");
        assert!(h.state().readouts.can_redo, "undo did nothing");

        // Gel-git to the left: a rake of pins, one on every other line,
        // moving left together.
        h.get_by_label("Gel-git left").click();
        wait(&mut h, 0.2);
        let x0: Vec<f32> = h.state().tines.iter().map(|t| t.x).collect();
        wait(&mut h, 0.4);
        let st = h.state();
        let pitch = st.macro_pitch;
        let pins = ((((tray.y - 2.0) / pitch + 1.0) / 2.0).floor() as usize).max(1);
        assert!(st.readouts.macro_running, "the gel-git did not start");
        assert_eq!((x0.len(), st.tines.len()), (pins, pins), "not a pin on every other line");
        assert!(st.tines.iter().zip(&x0).all(|(t, x)| t.x < x - 0.1), "the pins are not moving left");
        save(&mut h, "5b_gelgit");
        h.key_press(egui::Key::Escape);
        wait(&mut h, 0.2);
        assert!(!h.state().readouts.macro_running, "Esc did not stop the gel-git");
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.3);

        // A wide comb pulled down: its teeth follow the spacing.
        h.state_mut().comb.spacing = 10.0;
        h.get_by_label("Comb down").click();
        wait(&mut h, 0.3);
        let st = h.state();
        assert!(st.readouts.macro_running, "the comb pass did not start");
        assert_eq!(st.tines.len(), (tray.x / 10.0) as usize, "teeth {:?}", st.tines);
        save(&mut h, "5c_wide_comb");
        h.key_press(egui::Key::Escape);
        wait(&mut h, 0.2);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.3);

        // A small spiral stays in the middle, as far out as it was asked to go.
        h.state_mut().pattern_size = 20.0;
        h.get_by_label("Spiral").click();
        wait(&mut h, 0.1);
        assert!(h.state().readouts.macro_running, "the spiral did not start");
        let mut out = 0.0f32;
        for _ in 0..40 {
            for t in &h.state().tines {
                out = out.max(t.dist(tray * 0.5));
            }
            if !h.state().readouts.macro_running {
                break;
            }
            wait(&mut h, 0.25);
        }
        assert!(!h.state().readouts.macro_running, "the spiral did not finish");
        let r = 0.2 * (tray * 0.5 - V2::new(1.5, 1.5)).len();
        assert!(out > r - 0.5 && out < r + 0.2, "the spiral went {out} out, its radius is {r}");
        save(&mut h, "5d_small_spiral");
        h.key_press(egui::Key::Escape);
        wait(&mut h, 0.2);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.3);

        // Zoom in on the cursor.
        let c = h.state().tray_to_screen(tray * 0.5);
        h.event(egui::Event::PointerMoved(c));
        h.event(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, 400.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
            source: egui::MouseWheelSource::Wheel,
        });
        wait(&mut h, 0.5);
        save(&mut h, "6_zoom");
        assert!(h.state().user_view);
        h.key_press(egui::Key::Home);

        // Lift a print: the films go with the paper, and the print opens.
        h.state_mut().paper.bubbles = true;
        h.get_by_label("Lift print").click();
        wait(&mut h, 0.5);
        assert_eq!(h.state().sheets.len(), 1, "no print came back");
        assert!(h.state().sheets[0].texture.is_some(), "the print has no preview");
        assert_eq!(h.state().readouts.films, 0, "films stayed on the bath");
        assert_eq!(h.state().viewing, Some(0));
        save(&mut h, "7_print");
        let t = Instant::now();
        h.state_mut().export_png(0, std::path::Path::new("out/ui/print.png")).expect("export png");
        h.state_mut().export_svg(0, std::path::Path::new("out/ui/print.svg")).expect("export svg");
        println!("exported the print in {:.2} s", t.elapsed().as_secs_f32());
        let png = image::open("out/ui/print.png").expect("read the exported png");
        assert_eq!(png.width(), print::EXPORT_W);

        // Undo puts the films back on the bath.
        h.get_by_label("Close window").click();
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.5);
        assert!(h.state().readouts.films > 0, "undo did not bring the films back");
        assert_eq!(h.state().viewing, None);
        save(&mut h, "8_after_print");

        // Save the session, skim the bath, then open the session again.
        let films = h.state().readouts.films;
        let path = PathBuf::from("out/ui/session.sumi");
        h.state_mut().save_session(path.clone());
        let t = Instant::now();
        while h.state().saving.is_some() && t.elapsed() < Duration::from_secs(10) {
            wait(&mut h, 0.05);
        }
        let said = h.state().message.as_ref().map(|(m, _)| m.clone()).unwrap_or_default();
        assert!(said.starts_with("Saved"), "{said}");
        println!("{said}");
        h.get_by_label("Skim clean").click();
        wait(&mut h, 0.3);
        assert_eq!(h.state().readouts.films, 0, "skim left films behind");
        h.state_mut().palette.truncate(3);
        h.state_mut().selected = 0;
        h.state_mut().open_session(&path);
        wait(&mut h, 0.5);
        assert_eq!(h.state().readouts.films, films, "the session did not bring the films back");
        assert_eq!(h.state().palette.len(), Paint::presets().len(), "the palette was not restored");
        assert_eq!(h.state().selected, 2, "the selected paint was not restored");
        save(&mut h, "9_reopened");
        h.get_by_label("Undo").click();
        wait(&mut h, 0.3);
        assert_eq!(h.state().readouts.films, 0, "undo did not go back to the skimmed bath");
    }

    /// The colour wheel mixes the selected paint, the hex box sets it exactly,
    /// and Ctrl+N skims the bath for a new painting. Run with
    /// `cargo test --release colour_wheel -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a GPU; writes out/ui/wheel*.png"]
    fn colour_wheel_mixes_the_selected_paint() {
        let mut h = Harness::builder().with_size(vec2(1440.0, 900.0)).wgpu().build_eframe(|cc| App::new(cc));
        wait(&mut h, 0.3);
        let indigo = h.state().paint();

        // Press near the rim, to the right of the centre: red, nearly full strength.
        let r = h.get_by_role_and_label(egui::Role::ColorWell, "Colour wheel").rect();
        assert!(r.max.y < 900.0 && r.min.x < 1440.0, "the wheel is off screen at {r:?}");
        let at = r.center() + vec2(0.42 * r.width(), 0.0);
        press(&mut h, at, true, false);
        press(&mut h, at, false, false);
        let red = h.state().paint();
        println!("wheel gave {} (opacity {:.2})", red.pigment.name, red.pigment.opacity());
        assert!(red.pigment.name.starts_with("Custom #"), "{}", red.pigment.name);
        let m = red.pigment.masstone;
        assert!(m[0] > 2.0 * m[1] && m[0] > 2.0 * m[2], "not red: {m:?}");
        assert_eq!((red.body, red.dispersant, red.dose), (indigo.body, indigo.dispersant, indigo.dose), "the recipe changed");
        assert_eq!(h.state().palette.len(), Paint::presets().len());

        // Type exact colours. White over the bath needs an opaque paint, and
        // this one is as transparent as the indigo it was mixed from.
        let type_hex = |h: &mut Harness<App>, text: &str| {
            h.get_by_role_and_label(egui::Role::TextInput, "hex").focus();
            h.step();
            h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
            h.get_by_role_and_label(egui::Role::TextInput, "hex").type_text(text);
            h.step();
            h.step();
        };
        type_hex(&mut h, "#ffffff");
        assert_eq!(h.state().paint().pigment.name, "Custom #ffffff");
        assert!(h.query_by_label_contains("Lighter than the bath").is_some(), "no hint that a glaze cannot lighten");
        type_hex(&mut h, "#2050c0");
        assert_eq!(h.state().paint().pigment.name, "Custom #2050c0");
        assert!(h.query_by_label_contains("Lighter than the bath").is_none());
        h.key_press(egui::Key::Escape);
        h.step();

        // Drop it on the bath and look.
        let tray = tray_size();
        h.key_press(egui::Key::D);
        pipette(&mut h, tray * 0.5, 0.3);
        h.state_mut().selected = 1;
        wait(&mut h, 0.2);
        pipette(&mut h, V2::new(0.3 * tray.x, 0.5 * tray.y), 0.3);
        h.state_mut().selected = 0;
        wait(&mut h, 1.5);
        assert!(h.state().readouts.films >= 2, "the drops did not land");
        save(&mut h, "wheel");

        // Ctrl+N clears the bath for a new painting, and undo brings it back.
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::N);
        wait(&mut h, 0.3);
        assert_eq!(h.state().readouts.films, 0, "Ctrl+N left films on the bath");
        save(&mut h, "wheel_new");
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        wait(&mut h, 0.3);
        assert!(h.state().readouts.films >= 2, "undo did not bring the painting back");
    }
}
