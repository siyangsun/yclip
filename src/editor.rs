//! A live clip-curve screen beside six dials: jade on gray, cut corners, key-fret borders and
//! light embossing. Plain shapes and one system serif, no assets.

use crate::dsp::{self, Settings};
use crate::{Meter, YClipParams};
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use nice_plug::context::gui::GuiContext;
use nice_plug::editor::dpi::LogicalSize;
use nice_plug::prelude::*;
use nice_plug_egui::{EguiEditorState, Frame, NiceEguiApp, baseview};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const WIDTH: f32 = 640.0;
const HEIGHT: f32 = 300.0;
/// The layout is drawn in WIDTH x HEIGHT points and scaled by this, so the window is smaller.
/// A layer transform, not egui's zoom: the zoom makes nice-plug-egui report the wrong size.
const SCALE: f32 = 0.8;

const BACKGROUND: Color32 = Color32::from_rgb(78, 81, 82);
const SCREEN: Color32 = Color32::from_rgb(29, 32, 33);
const GRID: Color32 = Color32::from_rgb(50, 55, 56);
/// Raised panels behind the knobs.
const CARD: Color32 = Color32::from_rgb(90, 94, 95);
const DARK: Color32 = Color32::from_rgb(44, 47, 48);
const TRACK: Color32 = Color32::from_rgb(52, 55, 56);
const TEXT: Color32 = Color32::from_rgb(236, 240, 237);
const DIM: Color32 = Color32::from_rgb(178, 185, 182);
const GREEN: Color32 = Color32::from_rgb(122, 214, 158);
const GREEN_HI: Color32 = Color32::from_rgb(160, 236, 190);
const LIGHT: Color32 = Color32::from_rgba_premultiplied(70, 72, 72, 70);
const GREEN_DIM: Color32 = Color32::from_rgb(84, 128, 103);
const MUTED: Color32 = Color32::from_rgb(120, 126, 124);
/// Output passed 0 dBFS.
const CLIP: Color32 = Color32::from_rgb(232, 108, 92);
const SHADE: Color32 = Color32::from_rgba_premultiplied(0, 0, 0, 90);
const REMOVED: Color32 = Color32::from_rgba_premultiplied(25, 52, 36, 90);

/// How fast the gain-reduction reading falls.
const FALL_DB_PER_S: f32 = 30.0;
/// Seconds the clip light stays on after the output passes 0 dBFS.
const CLIP_HOLD: f32 = 3.0;
/// Frames of input-peak history: about four seconds at 30 Hz.
const HISTORY: usize = 120;

/// What the screen shows besides the knob positions.
struct View {
    reduction_db: f32,
    /// Input peak, linear.
    level: f32,
    /// Input peak per frame, linear, oldest first.
    history: [f32; HISTORY],
    /// Output peak, linear.
    out_level: f32,
    /// Output peak including between samples, linear.
    true_peak: f32,
    /// Seconds of clip light left.
    clip_left: f32,
}

impl Default for View {
    fn default() -> Self {
        Self {
            reduction_db: 0.0,
            level: 0.0,
            history: [0.0; HISTORY],
            out_level: 0.0,
            true_peak: 0.0,
            clip_left: 0.0,
        }
    }
}

pub(crate) fn default_state() -> Arc<EguiEditorState> {
    EguiEditorState::from_size(LogicalSize::new(WIDTH * SCALE, HEIGHT * SCALE), 1.0)
}

pub struct App {
    params: Arc<YClipParams>,
    meter: Meter,
    gui: Option<GuiContext>,
    view: View,
}

impl App {
    pub(crate) fn new(params: Arc<YClipParams>, meter: Meter) -> Self {
        Self {
            params,
            meter,
            gui: None,
            view: View::default(),
        }
    }
}

/// A serif from the system, so nothing is bundled. Keeps egui's font if none is found.
fn load_font(ctx: &egui::Context) {
    const FACES: [&str; 3] = [
        "/System/Library/Fonts/Supplemental/Baskerville.ttc",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    ];
    let Some(bytes) = FACES.iter().find_map(|path| std::fs::read(path).ok()) else {
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts
        .font_data
        .insert("serif".into(), Arc::new(egui::FontData::from_owned(bytes)));
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, "serif".into());
    ctx.set_fonts(fonts);
}

fn text(ui: &egui::Ui, pos: Pos2, align: Align2, size: f32, color: Color32, s: impl ToString) {
    ui.painter()
        .text(pos, align, s, FontId::proportional(size), color);
}

/// Rectangle with rounded corners, as a polygon so the bevel can follow it.
fn rounded(rect: Rect, radius: f32) -> Vec<Pos2> {
    use std::f32::consts::FRAC_PI_2;
    let (l, r, t, b) = (rect.left(), rect.right(), rect.top(), rect.bottom());
    let corners = [
        (pos2(r - radius, t + radius), -FRAC_PI_2),
        (pos2(r - radius, b - radius), 0.0),
        (pos2(l + radius, b - radius), FRAC_PI_2),
        (pos2(l + radius, t + radius), 2.0 * FRAC_PI_2),
    ];
    corners
        .into_iter()
        .flat_map(|(center, start)| {
            (0..=5).map(move |i| {
                let a = start + FRAC_PI_2 * i as f32 / 5.0;
                center + radius * vec2(a.cos(), a.sin())
            })
        })
        .collect()
}

/// A disc as a polygon.
fn disc(center: Pos2, radius: f32) -> Vec<Pos2> {
    (0..32)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / 32.0;
            center + radius * vec2(a.cos(), a.sin())
        })
        .collect()
}

/// Light along the edges that face the top left and shade along the others. `raised` false
/// flips them, so the shape reads as pressed in.
fn bevel(painter: &egui::Painter, points: &[Pos2], raised: bool) {
    let center = points.iter().fold(Pos2::ZERO, |a, p| a + p.to_vec2()) / points.len() as f32;
    let (light, shade) = if raised {
        (LIGHT, SHADE)
    } else {
        (SHADE, LIGHT)
    };
    for (i, &a) in points.iter().enumerate() {
        let b = points[(i + 1) % points.len()];
        let outward = ((a + b.to_vec2()) / 2.0 - center).normalized();
        let facing = outward.dot(vec2(-0.7, -0.7));
        if facing.abs() > 0.3 {
            let color = if facing > 0.0 { light } else { shade };
            painter.line_segment([a, b], Stroke::new(2.0, color));
        }
    }
}

/// Banded dial. Drag vertically (Shift for fine), double-click to type a value, right-click
/// to reset.
fn knob(
    ui: &mut egui::Ui,
    setter: Option<&ParamSetter>,
    param: &FloatParam,
    name: &str,
    center: Pos2,
    radius: f32,
    muted: bool,
) {
    let hit = Rect::from_center_size(center, egui::Vec2::splat(radius * 2.0 + 8.0));
    let response = ui.interact(hit, ui.scope_id().with(name), Sense::click_and_drag());
    let mut value = param.unmodulated_normalized_value();

    if let Some(setter) = setter {
        if response.drag_started() {
            setter.begin_set_parameter(param);
        }
        if response.dragged() {
            let fine = ui.input(|i| i.modifiers.shift);
            let speed = if fine { 0.001 } else { 0.006 };
            value = (value - response.drag_delta().y / SCALE * speed).clamp(0.0, 1.0);
            setter.set_parameter_normalized(param, value);
        }
        if response.drag_stopped() {
            setter.end_set_parameter(param);
        }
        if response.secondary_clicked() {
            value = param.default_normalized_value();
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, value);
            setter.end_set_parameter(param);
        }
    }

    // Double-click to type a value. The text lives in egui's memory between frames.
    let edit_id = ui.scope_id().with(name).with("edit");
    let mut editing: Option<String> = ui.data(|d| d.get_temp(edit_id));
    let just_opened = response.double_clicked();
    if just_opened {
        editing = Some(param.normalized_value_to_string(value, false));
    }

    // 270 degree sweep, starting bottom left.
    let angle = |t: f32| std::f32::consts::PI * (0.75 + 1.5 * t);
    let point = |t: f32, r: f32| center + r * vec2(angle(t).cos(), angle(t).sin());
    let arc = |from: f32, to: f32| {
        (0..=48)
            .map(|i| point(from + (to - from) * i as f32 / 48.0, radius))
            .collect::<Vec<_>>()
    };
    let active = response.hovered() || response.dragged();
    let band = radius * 0.4;
    let painter = ui.painter();
    painter.add(Shape::line(arc(0.0, 1.0), Stroke::new(band, TRACK)));
    if value > 0.001 {
        let color = match (muted, active) {
            (_, true) => GREEN_HI,
            (true, false) => GREEN_DIM,
            (false, false) => GREEN,
        };
        painter.add(Shape::line(arc(0.0, value), Stroke::new(band, color)));
    }
    let hub = disc(center, radius - band / 2.0 - 3.0);
    painter.add(Shape::convex_polygon(
        hub.clone(),
        if active { TRACK } else { DARK },
        Stroke::NONE,
    ));

    let top = center - vec2(0.0, radius * 1.2 + 9.0);
    text(
        ui,
        top,
        Align2::CENTER_CENTER,
        16.0,
        if muted { MUTED } else { DIM },
        name,
    );
    // Recessed value field. Double-click it to type.
    let bottom = center + vec2(0.0, radius + 17.0);
    let field_rect = Rect::from_center_size(bottom, vec2(70.0, 20.0));
    ui.painter().rect_filled(field_rect, 3.0, SCREEN);
    let mut typed: Option<Option<f32>> = None;
    if let Some(buffer) = editing.as_mut() {
        let field = egui::TextEdit::singleline(buffer)
            .font(FontId::proportional(14.0))
            .align(Align2::CENTER_CENTER);
        let edit = ui.put(field_rect, field);
        if just_opened {
            edit.request_focus();
        }
        if edit.lost_focus() {
            // Enter applies it. Escape or a click elsewhere cancels.
            let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
            typed = Some(
                enter
                    .then(|| param.string_to_normalized_value(buffer))
                    .flatten(),
            );
        }
    } else {
        let readout = param.normalized_value_to_string(value, true);
        text(
            ui,
            bottom + vec2(0.0, 1.0),
            Align2::CENTER_CENTER,
            14.0,
            TEXT,
            readout,
        );
    }
    if let Some(result) = typed {
        editing = None;
        if let Some(normalized) = result
            && let Some(setter) = setter
        {
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, normalized);
            setter.end_set_parameter(param);
        }
    }
    ui.data_mut(|d| {
        if let Some(text) = editing {
            d.insert_temp(edit_id, text);
        } else {
            d.remove_temp::<String>(edit_id);
        }
    });
}

/// Square-cornered button, filled green while `on`.
fn button(ui: &mut egui::Ui, rect: Rect, label: &str, on: bool) -> bool {
    let response = ui.interact(rect, ui.scope_id().with(label), Sense::click());
    let fill = match (on, response.hovered()) {
        (true, _) => GREEN,
        (false, true) => TRACK,
        (false, false) => DARK,
    };
    let shape = rounded(rect, 4.0);
    ui.painter()
        .add(Shape::convex_polygon(shape.clone(), fill, Stroke::NONE));
    bevel(ui.painter(), &shape, !on);
    let color = if on { SCREEN } else { TEXT };
    let center = rect.center() + vec2(0.0, 1.0);
    text(ui, center, Align2::CENTER_CENTER, 15.0, color, label);
    response.clicked()
}

/// Output against input, with what is being removed shaded, the live peak, and recent reduction.
fn screen(ui: &mut egui::Ui, rect: Rect, p: &YClipParams, view: &View) {
    let settings = Settings {
        // The curve is drawn between Input and Output.
        input_db: 0.0,
        output_db: 0.0,
        slam_db: p.slam.value(),
        bright: p.bright.value(),
        asym: p.asym.value(),
        ceiling_db: p.ceiling.value(),
        warmth: p.warmth.value(),
        mix: p.mix.value(),
        // The screen always shows the clipper itself.
        delta: false,
        oversample: true,
        low_cut_hz: 0.0,
    };
    let curve_at = dsp::Transfer::new(&settings);
    let painter = ui.painter().with_clip_rect(rect);
    painter.add(Shape::convex_polygon(
        rounded(rect, 9.0),
        SCREEN,
        Stroke::NONE,
    ));

    // Both axes run from -1 to 1 full scale.
    let half = rect.size() * 0.46;
    let to_screen = |x: f32, y: f32| rect.center() + vec2(x * half.x, -y * half.y);
    let line = Stroke::new(1.0, GRID);
    painter.line_segment([to_screen(-1.0, 0.0), to_screen(1.0, 0.0)], line);
    painter.line_segment([to_screen(0.0, -1.0), to_screen(0.0, 1.0)], line);
    painter.line_segment([to_screen(-1.0, -1.0), to_screen(1.0, 1.0)], line);

    let samples = rect.width() as usize;
    let mut curve = Vec::with_capacity(samples + 1);
    for i in 0..=samples {
        let x = i as f32 / samples as f32 * 2.0 - 1.0;
        let y = curve_at.at(x);
        if (y - x).abs() > 0.004 {
            let stroke = Stroke::new(1.5, REMOVED);
            painter.line_segment([to_screen(x, x), to_screen(x, y)], stroke);
        }
        curve.push(to_screen(x, y));
    }
    painter.add(Shape::line(curve, Stroke::new(2.5, GREEN)));

    if view.level > 0.001 {
        for x in [view.level.min(1.0), -view.level.min(1.0)] {
            let dot = to_screen(x, curve_at.at(x));
            painter.add(Shape::convex_polygon(
                vec![
                    dot - vec2(0.0, 6.0),
                    dot + vec2(6.0, 0.0),
                    dot + vec2(0.0, 6.0),
                    dot - vec2(6.0, 0.0),
                ],
                TEXT,
                Stroke::NONE,
            ));
        }
    }

    let corner = rect.right_bottom() - vec2(16.0, 10.0);
    let readout = format!("GR {:.1} dB", view.reduction_db);
    text(ui, corner, Align2::RIGHT_CENTER, 15.0, DIM, readout);
    // Pressed-in frame.
    bevel(ui.painter(), &rounded(rect, 9.0), false);
}

/// Recent input peaks against the level where clipping starts; the part above it is green.
fn waveform(ui: &mut egui::Ui, rect: Rect, p: &YClipParams, view: &View) {
    let painter = ui.painter().with_clip_rect(rect);
    let shape = rounded(rect, 6.0);
    painter.add(Shape::convex_polygon(shape.clone(), SCREEN, Stroke::NONE));

    // Full scale at the edges; the threshold is where the ceiling sits in input terms.
    let threshold = util::db_to_gain(p.ceiling.value() - p.slam.value()).min(1.0);
    let half = rect.height() * 0.5 - 4.0;
    let center = rect.center();
    let inner = rect.shrink2(vec2(12.0, 0.0));
    let step = inner.width() / HISTORY as f32;
    for (i, &peak) in view.history.iter().enumerate() {
        let x = inner.left() + step * (i as f32 + 0.5);
        let peak = peak.min(1.0);
        let kept = peak.min(threshold);
        let bar = |from: f32, to: f32, color: Color32| {
            let (lo, hi) = (from * half, to * half);
            let width = step * 0.7;
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(x - width / 2.0, center.y - hi),
                    pos2(x + width / 2.0, center.y - lo),
                ),
                0.0,
                color,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    pos2(x - width / 2.0, center.y + lo),
                    pos2(x + width / 2.0, center.y + hi),
                ),
                0.0,
                color,
            );
        };
        bar(0.0, kept, TRACK);
        if peak > threshold {
            bar(threshold, peak, GREEN);
        }
    }
    let line = Stroke::new(1.0, DIM);
    for sign in [-1.0, 1.0] {
        let y = center.y + sign * threshold * half;
        painter.line_segment([pos2(inner.left(), y), pos2(inner.right(), y)], line);
    }
    bevel(ui.painter(), &shape, false);
}

/// Small section title with a rule under it.
/// Output peak, with a light that stays on for a few seconds after anything passes 0 dBFS.
fn output_meter(ui: &mut egui::Ui, rect: Rect, p: &YClipParams, view: &View) {
    ui.painter().add(Shape::convex_polygon(
        rounded(rect, 3.0),
        SCREEN,
        Stroke::NONE,
    ));
    let mid = rect.center().y;
    text(
        ui,
        pos2(rect.left() + 10.0, mid),
        Align2::LEFT_CENTER,
        12.0,
        DIM,
        "Out",
    );
    let bar = Rect::from_min_max(
        pos2(rect.left() + 36.0, mid - 3.0),
        pos2(rect.right() - 86.0, mid + 3.0),
    );
    const FLOOR_DB: f32 = -36.0;
    const TOP_DB: f32 = 3.0;
    let at_db = |db: f32| {
        bar.left() + bar.width() * ((db - FLOOR_DB) / (TOP_DB - FLOOR_DB)).clamp(0.0, 1.0)
    };
    // The bar and the number include the peaks between samples; the light follows samples.
    let level_db = 20.0 * view.true_peak.max(1e-6).log10();
    let painter = ui.painter();
    painter.rect_filled(bar, 0.0, TRACK);
    painter.rect_filled(
        Rect::from_min_max(bar.min, pos2(at_db(level_db), bar.max.y)),
        0.0,
        GREEN,
    );
    // Where the ceiling lands at the output, and full scale.
    let ceiling_db = p.ceiling.value() - p.slam.value() + p.output.value();
    for (db, color) in [(ceiling_db, DIM), (0.0, TEXT)] {
        let x = at_db(db);
        painter.line_segment(
            [pos2(x, mid - 6.0), pos2(x, mid + 6.0)],
            Stroke::new(1.0, color),
        );
    }
    let readout = if level_db < -60.0 {
        "-inf".to_string()
    } else {
        format!("{level_db:.1} TP")
    };
    let color = if level_db > 0.0 { CLIP } else { TEXT };
    text(
        ui,
        pos2(rect.right() - 26.0, mid),
        Align2::RIGHT_CENTER,
        13.0,
        color,
        readout,
    );
    let light = if view.clip_left > 0.0 { CLIP } else { TRACK };
    ui.painter().add(Shape::convex_polygon(
        disc(pos2(rect.right() - 13.0, mid), 5.5),
        light,
        Stroke::NONE,
    ));
}

/// A raised panel. Its name sits in a gutter on the left, with an optional two-line note.
fn card(ui: &egui::Ui, rect: Rect, title: &str, note: Option<&str>) {
    let shape = rounded(rect, 10.0);
    ui.painter()
        .add(Shape::convex_polygon(shape.clone(), CARD, Stroke::NONE));
    bevel(ui.painter(), &shape, true);
    let x = rect.left() + 16.0;
    let y = rect.center().y;
    // A small diamond ahead of the name.
    let diamond: Vec<Pos2> = [
        vec2(0.0, -4.0),
        vec2(4.0, 0.0),
        vec2(0.0, 4.0),
        vec2(-4.0, 0.0),
    ]
    .iter()
    .map(|d| pos2(x + 4.0, y - 17.0) + *d)
    .collect();
    ui.painter()
        .add(Shape::convex_polygon(diamond, GREEN, Stroke::NONE));
    text(
        ui,
        pos2(x, y - 2.0),
        Align2::LEFT_CENTER,
        15.0,
        GREEN,
        title,
    );
    if let Some(note) = note {
        for (i, line) in note.lines().enumerate() {
            text(
                ui,
                pos2(x, y + 15.0 + 12.0 * i as f32),
                Align2::LEFT_CENTER,
                11.0,
                MUTED,
                line,
            );
        }
    }
    let rule = rect.left() + 82.0;
    ui.painter().line_segment(
        [
            pos2(rule, rect.top() + 14.0),
            pos2(rule, rect.bottom() - 14.0),
        ],
        Stroke::new(1.0, TRACK),
    );
}

/// One whole gesture: begin, set, end.
fn set<P: Param>(setter: &ParamSetter, param: &P, value: P::Plain) {
    setter.begin_set_parameter(param);
    setter.set_parameter(param, value);
    setter.end_set_parameter(param);
}

fn draw(ui: &mut egui::Ui, p: &YClipParams, setter: Option<&ParamSetter>, view: &View) {
    let origin = ui.max_rect().min;
    let at = |x: f32, y: f32| origin + vec2(x, y);
    let area = |x0: f32, y0: f32, x1: f32, y1: f32| Rect::from_min_max(at(x0, y0), at(x1, y1));

    ui.painter()
        .rect_filled(area(0.0, 0.0, WIDTH, HEIGHT), 0.0, BACKGROUND);

    // Header: name on the left, switches on the right, green rule underneath.
    ui.painter()
        .rect_filled(area(0.0, 0.0, WIDTH, 36.0), 0.0, DARK);
    ui.painter()
        .rect_filled(area(0.0, 36.0, WIDTH, 38.0), 0.0, GREEN);
    ui.painter().circle_filled(at(20.0, 18.0), 4.0, GREEN);
    text(ui, at(32.0, 18.0), Align2::LEFT_CENTER, 22.0, TEXT, "yclip");

    // Two times oversampling: less aliasing, with latency the host compensates.
    let os_on = p.oversample.value();
    if button(ui, area(394.0, 7.0, 442.0, 29.0), "2x", os_on)
        && let Some(setter) = setter
    {
        set(setter, &p.oversample, !os_on);
    }

    // The mastering/codec guard preset.
    if button(ui, area(450.0, 7.0, 550.0, 29.0), "-1 dB ceiling", false)
        && let Some(setter) = setter
    {
        set(setter, &p.ceiling, -1.0);
    }
    let delta_on = p.delta.value();
    if button(ui, area(558.0, 7.0, 626.0, 29.0), "Delta", delta_on)
        && let Some(setter) = setter
    {
        set(setter, &p.delta, !delta_on);
    }

    // Left: one recessed bay holding the curve, the input history and the output meter.
    let bay = rounded(area(14.0, 46.0, 254.0, 290.0), 12.0);
    ui.painter()
        .add(Shape::convex_polygon(bay.clone(), DARK, Stroke::NONE));
    bevel(ui.painter(), &bay, false);
    screen(ui, area(26.0, 58.0, 242.0, 212.0), p, view);
    waveform(ui, area(26.0, 220.0, 242.0, 254.0), p, view);
    output_meter(ui, area(26.0, 262.0, 242.0, 278.0), p, view);

    // Right: the Drive card, then a slot that shows Output or Tone, then the bar that swaps
    // them. The window has a fixed size, so Tone takes the Output card's place when open.
    // Bright, Warmth and Asym shape what the clipper removes, so with nothing being clipped they
    // have nothing to act on.
    let idle = p.slam.value() < 1.0 && view.reduction_db < 0.1;
    let tone_id = ui.scope_id().with("tone open");
    let mut tone_open = ui.data(|d| d.get_temp::<bool>(tone_id)).unwrap_or(false);
    let tone_in_use = p.asym.value() > 0.0 || p.bright.value() > 0.0 || p.warmth.value() > 0.0;

    type Knobs<'a> = [(&'a FloatParam, &'a str, bool); 3];
    let drive: Knobs = [
        (&p.input, "Input", false),
        (&p.slam, "Slam", false),
        (&p.ceiling, "Ceiling", false),
    ];
    let tone: Knobs = [
        (&p.asym, "Asym", idle),
        (&p.bright, "Bright", idle),
        (&p.warmth, "Warmth", idle),
    ];
    let output: Knobs = [
        (&p.low_cut, "Low cut", false),
        (&p.mix, "Mix", false),
        (&p.output, "Output", false),
    ];
    let (second, second_title, second_note) = if tone_open {
        (tone, "Tone", idle.then_some("needs\nclipping"))
    } else {
        (output, "Output", None)
    };
    for (top, title, note, knobs) in [
        (46.0, "Drive", None, drive),
        (152.0, second_title, second_note, second),
    ] {
        card(ui, area(268.0, top, 626.0, top + 100.0), title, note);
        for (column, (param, name, muted)) in knobs.into_iter().enumerate() {
            let x = 398.0 + 94.0 * column as f32;
            knob(ui, setter, param, name, at(x, top + 50.0), 22.0, muted);
        }
    }

    // The bar: click to swap Tone and Output. A dot shows Tone is doing something while hidden.
    let bar = area(268.0, 258.0, 626.0, 290.0);
    let label = if tone_open { "Back to output" } else { "Tone" };
    if button(ui, bar, label, tone_open) {
        tone_open = !tone_open;
        ui.data_mut(|d| d.insert_temp(tone_id, tone_open));
    }
    if tone_in_use && !tone_open {
        ui.painter()
            .circle_filled(bar.center() + vec2(-34.0, 1.0), 3.0, GREEN);
    }
}

impl NiceEguiApp for App {
    fn build(
        &mut self,
        ctx: egui::Context,
        gui: GuiContext,
        _: &mut Frame,
    ) -> Result<(), baseview::HandlerError> {
        load_font(&ctx);
        self.gui = Some(gui);
        // Drop readings left from before the editor was last closed.
        self.meter.reduction.store(0, Ordering::Relaxed);
        self.meter.input.store(0, Ordering::Relaxed);
        self.meter.output.store(0, Ordering::Relaxed);
        self.meter.true_peak.store(0, Ordering::Relaxed);
        self.view = View::default();
        Ok(())
    }

    fn editor_closed(&mut self) {
        self.gui = None;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut Frame) {
        let Some(gui) = &self.gui else { return };
        let setter = gui.param_setter();
        ui.ctx()
            .set_transform_layer(ui.layer_id(), egui::emath::TSTransform::from_scaling(SCALE));
        ui.set_clip_rect(Rect::from_min_size(Pos2::ZERO, vec2(WIDTH, HEIGHT)));

        let reduction = f32::from_bits(self.meter.reduction.swap(0, Ordering::Relaxed));
        let level = f32::from_bits(self.meter.input.swap(0, Ordering::Relaxed));
        let out = f32::from_bits(self.meter.output.swap(0, Ordering::Relaxed));
        let between = f32::from_bits(self.meter.true_peak.swap(0, Ordering::Relaxed));
        let reduction_db = 20.0 * reduction.max(1.0).log10();
        let dt = ui.input(|i| i.stable_dt);
        let view = &mut self.view;
        view.reduction_db = reduction_db.max(view.reduction_db - FALL_DB_PER_S * dt);
        view.level = level.max(view.level * (-8.0 * dt).exp());
        view.out_level = out.max(view.out_level * (-6.0 * dt).exp());
        view.true_peak = between.max(view.true_peak * (-6.0 * dt).exp());
        view.clip_left = if out > 1.0 {
            CLIP_HOLD
        } else {
            (view.clip_left - dt).max(0.0)
        };
        view.history.rotate_left(1);
        view.history[HISTORY - 1] = level;

        draw(ui, &self.params, Some(&setter), view);
    }
}
