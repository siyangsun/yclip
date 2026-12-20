mod dsp;
mod editor;

use nice_plug::prelude::*;
use nice_plug_egui::{EguiEditor, EguiEditorState, RepaintNotifier};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Params)]
struct YClipParams {
    #[id = "input"]
    input: FloatParam,
    #[id = "slam"]
    slam: FloatParam,
    #[id = "bright"]
    bright: FloatParam,
    #[id = "asym"]
    asym: FloatParam,
    #[id = "ceiling"]
    ceiling: FloatParam,
    #[id = "warmth"]
    warmth: FloatParam,
    #[id = "mix"]
    mix: FloatParam,
    #[id = "output"]
    output: FloatParam,
    #[id = "delta"]
    delta: BoolParam,
    #[id = "os"]
    oversample: BoolParam,
    #[id = "lowcut"]
    low_cut: FloatParam,
}

/// The Low cut knob's lowest value, which means off. The first active cutoff is just above it:
/// the cut's phase shift peaks at its corner, so it should never land on the bass.
const LOW_CUT_MIN: f32 = 100.0;
const LOW_CUT_OFF: f32 = 100.5;

/// No nice-plug smoothers: `dsp::Clipper` does the ramping.
fn knob(name: &str, default: f32, min: f32, max: f32, unit: &'static str) -> FloatParam {
    FloatParam::new(name, default, FloatRange::Linear { min, max })
        .with_unit(unit)
        .with_value_to_string(formatters::v2s_f32_rounded(2))
}

impl Default for YClipParams {
    fn default() -> Self {
        Self {
            input: knob("Input", 0.0, -12.0, 24.0, " dB"),
            slam: knob("Slam", 0.0, 0.0, 24.0, " dB"),
            bright: knob("Bright", 0.0, 0.0, 2.0, ""),
            asym: knob("Asym", 0.0, 0.0, 0.6, ""),
            ceiling: knob("Ceiling", 0.0, -12.0, 0.0, " dB"),
            warmth: knob("Warmth", 0.0, 0.0, 1.5, ""),
            mix: knob("Mix", 1.0, 0.0, 1.0, "%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            delta: BoolParam::new("Delta", false),
            oversample: BoolParam::new("2x", false),
            // Off at the bottom of the knob.
            low_cut: FloatParam::new(
                "Low cut",
                LOW_CUT_MIN,
                FloatRange::Skewed {
                    min: LOW_CUT_MIN,
                    max: 500.0,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_value_to_string(Arc::new(|hz| {
                if hz <= LOW_CUT_OFF {
                    "Off".to_string()
                } else {
                    format!("{hz:.0} Hz")
                }
            }))
            .with_string_to_value(Arc::new(|text| {
                let text = text.trim().trim_end_matches("Hz").trim();
                if text.eq_ignore_ascii_case("off") {
                    Some(LOW_CUT_MIN)
                } else {
                    text.parse().ok()
                }
            })),
            output: knob("Output", 0.0, -24.0, 12.0, " dB"),
        }
    }
}

/// Peaks since the editor last read them, as f32 bits.
/// Non-negative floats sort the same as their bits, so `fetch_max` works.
#[derive(Default)]
struct Meters {
    /// Gain reduction as a linear ratio.
    reduction: AtomicU32,
    input: AtomicU32,
    /// Peak leaving the plugin, Output knob included.
    output: AtomicU32,
    /// The same, with the peaks between samples.
    true_peak: AtomicU32,
}

type Meter = Arc<Meters>;

pub struct YClip {
    params: Arc<YClipParams>,
    clipper: dsp::Clipper,
    true_peak: [dsp::TruePeak; 2],
    editor_state: Arc<EguiEditorState>,
    meter: Meter,
    /// Wakes the editor so the meters move without mouse input.
    repaint: RepaintNotifier,
    repaint_every: u32,
    since_repaint: u32,
    /// What the host was last told.
    latency: u32,
}

impl Default for YClip {
    fn default() -> Self {
        Self {
            params: Arc::default(),
            clipper: dsp::Clipper::default(),
            true_peak: Default::default(),
            editor_state: editor::default_state(),
            meter: Meter::default(),
            repaint: RepaintNotifier::new(),
            repaint_every: 1600,
            since_repaint: 0,
            latency: 0,
        }
    }
}

fn peak(channels: &[&mut [f32]]) -> f32 {
    // `f32::max` ignores NaN.
    channels
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0, |m, x| m.max(x.abs()))
}

impl Plugin for YClip {
    const NAME: &'static str = "yclip";
    const VENDOR: &'static str = "siyang";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
    ];

    // The clipper ramps parameters over 64 samples itself, so splitting buffers at automation
    // events would only add calls.
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type Editor = EguiEditor<editor::App>;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _: AsyncExecutor<Self>) -> Option<Self::Editor> {
        nice_plug_egui::create_egui_editor(
            self.editor_state.clone(),
            self.repaint.clone(),
            Default::default(),
            editor::App::new(self.params.clone(), self.meter.clone()),
        )
    }

    fn activate(
        &mut self,
        _: &AudioIOLayout,
        config: &BufferConfig,
        context: &mut impl ActivateContext<Self>,
    ) -> bool {
        // The dry path is held back by the same amount, so a host that compensates lines it up.
        self.clipper.set_sample_rate(config.sample_rate);
        self.clipper
            .set_offline(config.process_mode == ProcessMode::Offline);
        self.latency = self.clipper.latency(self.params.oversample.value());
        context.set_latency_samples(self.latency);
        self.repaint_every = (config.sample_rate / 30.0) as u32;
        true
    }

    fn reset(&mut self) {
        self.clipper.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let settings = dsp::Settings {
            input_db: self.params.input.value(),
            slam_db: self.params.slam.value(),
            bright: self.params.bright.value(),
            asym: self.params.asym.value(),
            ceiling_db: self.params.ceiling.value(),
            warmth: self.params.warmth.value(),
            mix: self.params.mix.value(),
            delta: self.params.delta.value(),
            output_db: self.params.output.value(),
            oversample: self.params.oversample.value(),
            low_cut_hz: match self.params.low_cut.value() {
                hz if hz <= LOW_CUT_OFF => 0.0,
                hz => hz,
            },
        };
        if self.clipper.latency(settings.oversample) != self.latency {
            self.latency = self.clipper.latency(settings.oversample);
            context.set_latency_samples(self.latency);
        }
        let channels = buffer.as_slice();
        let metering = self.editor_state.is_open() && !settings.delta;
        // What reaches the clipper, after the Input knob.
        let input_peak = if metering {
            peak(channels) * util::db_to_gain(settings.input_db)
        } else {
            0.0
        };

        self.clipper.process(channels, settings);

        if metering {
            // The wet path is level-matched, so input against output is the reduction.
            // Judge the clipper alone, not the Output knob after it.
            let out = peak(channels);
            if out.is_finite() {
                self.meter
                    .output
                    .fetch_max(out.to_bits(), Ordering::Relaxed);
            }
            let between = channels
                .iter()
                .zip(&mut self.true_peak)
                .fold(0.0f32, |m, (c, meter)| m.max(meter.process(c)));
            if between.is_finite() {
                self.meter
                    .true_peak
                    .fetch_max(between.to_bits(), Ordering::Relaxed);
            }
            let output_peak = out / util::db_to_gain(settings.output_db);
            if output_peak > 0.0 && input_peak.is_finite() {
                let reduction = (input_peak / output_peak).max(1.0);
                let meters = &self.meter;
                meters
                    .reduction
                    .fetch_max(reduction.to_bits(), Ordering::Relaxed);
                meters
                    .input
                    .fetch_max(input_peak.to_bits(), Ordering::Relaxed);
            }
        }

        // About 30 times a second while the editor is open.
        if self.editor_state.is_open() {
            self.since_repaint += buffer.samples() as u32;
            if self.since_repaint >= self.repaint_every {
                self.since_repaint = 0;
                self.repaint.request_repaint();
            }
        }

        ProcessStatus::Normal
    }
}

impl ClapPlugin for YClip {
    const CLAP_ID: &'static str = "com.siyang.yclip";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Lightweight ADAA clipper");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Distortion,
        ClapFeature::Stereo,
        ClapFeature::Mono,
    ];
}

impl Vst3Plugin for YClip {
    const VST3_CLASS_ID: [u8; 16] = *b"yclipSiyangClip1";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Distortion];
}

nice_export_clap!(YClip);
nice_export_vst3!(YClip);
