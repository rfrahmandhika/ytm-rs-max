//! Live karaoke microphone capture, real-time vocal DSP effects (noise gate,
//! warmth/clarity tone, stereo echo, Schroeder hall reverb), low-latency live
//! monitoring to the output device, and optional stereo PCM capture for MP4 recording.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MicEffectPreset {
    Clean,
    #[default]
    KaraokeHall,
    Studio,
    Concert,
    Warm,
    Custom,
}

impl MicEffectPreset {
    #[cfg(test)]
    pub const SELECTABLE: [Self; 5] = [Self::Clean, Self::KaraokeHall, Self::Studio, Self::Concert, Self::Warm];

    pub fn key(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::KaraokeHall => "karaoke_hall",
            Self::Studio => "studio",
            Self::Concert => "concert",
            Self::Warm => "warm",
            Self::Custom => "custom",
        }
    }

    pub fn from_key(key: &str) -> Self {
        match key {
            "clean" => Self::Clean,
            "karaoke_hall" => Self::KaraokeHall,
            "studio" => Self::Studio,
            "concert" => Self::Concert,
            "warm" => Self::Warm,
            "custom" => Self::Custom,
            _ => Self::KaraokeHall,
        }
    }

    pub fn apply(self, cfg: &mut MicConfig) {
        cfg.preset = self;
        match self {
            Self::Clean => {
                cfg.echo_mix = 0.0;
                cfg.echo_delay_ms = 200.0;
                cfg.echo_feedback = 0.20;
                cfg.reverb_mix = 0.0;
                cfg.noise_gate = 0.012;
                cfg.warmth = 0.0;
            }
            Self::KaraokeHall => {
                cfg.echo_mix = 0.28;
                cfg.echo_delay_ms = 230.0;
                cfg.echo_feedback = 0.34;
                cfg.reverb_mix = 0.32;
                cfg.noise_gate = 0.015;
                cfg.warmth = 0.18;
            }
            Self::Studio => {
                cfg.echo_mix = 0.10;
                cfg.echo_delay_ms = 140.0;
                cfg.echo_feedback = 0.20;
                cfg.reverb_mix = 0.18;
                cfg.noise_gate = 0.018;
                cfg.warmth = -0.15;
            }
            Self::Concert => {
                cfg.echo_mix = 0.40;
                cfg.echo_delay_ms = 310.0;
                cfg.echo_feedback = 0.44;
                cfg.reverb_mix = 0.52;
                cfg.noise_gate = 0.015;
                cfg.warmth = 0.25;
            }
            Self::Warm => {
                cfg.echo_mix = 0.20;
                cfg.echo_delay_ms = 190.0;
                cfg.echo_feedback = 0.28;
                cfg.reverb_mix = 0.24;
                cfg.noise_gate = 0.014;
                cfg.warmth = 0.55;
            }
            Self::Custom => {}
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MicConfig {
    pub device_name: String,
    pub preset: MicEffectPreset,
    /// Output gain for mic voice (0.0..=2.5, 1.0 = 100%).
    pub gain: f32,
    /// Wet echo blend (0.0..=0.8).
    pub echo_mix: f32,
    /// Echo delay time in ms (80.0..=450.0).
    pub echo_delay_ms: f32,
    /// Echo feedback amount (0.0..=0.65).
    pub echo_feedback: f32,
    /// Wet hall reverb blend (0.0..=0.8).
    pub reverb_mix: f32,
    /// Noise gate threshold (0.0..=0.1).
    pub noise_gate: f32,
    /// Tone tilt: positive = warm low-mid body, negative = crisp presence (-0.5..=1.0).
    pub warmth: f32,
    /// Audio timing sync offset in ms (-500..=500).
    /// Negative delays the song (helps when mic lags behind song);
    /// positive delays live mic monitoring (helps when Bluetooth/speaker lags).
    pub sync_ms: i32,
    /// Lyrics timing sync offset in ms (-500..=500).
    /// Negative delays lyrics (matches Bluetooth audio lag); positive advances lyrics.
    pub lyrics_sync_ms: i32,
}

impl Default for MicConfig {
    fn default() -> Self {
        let mut cfg = Self {
            device_name: String::new(),
            preset: MicEffectPreset::KaraokeHall,
            gain: 1.0,
            echo_mix: 0.28,
            echo_delay_ms: 230.0,
            echo_feedback: 0.34,
            reverb_mix: 0.32,
            noise_gate: 0.015,
            warmth: 0.18,
            sync_ms: 0,
            lyrics_sync_ms: 0,
        };
        MicEffectPreset::KaraokeHall.apply(&mut cfg);
        cfg
    }
}

impl MicConfig {
    pub fn clamped(mut self) -> Self {
        self.gain = self.gain.clamp(0.0, 2.5);
        self.echo_mix = self.echo_mix.clamp(0.0, 0.8);
        self.echo_delay_ms = self.echo_delay_ms.clamp(80.0, 450.0);
        self.echo_feedback = self.echo_feedback.clamp(0.0, 0.65);
        self.reverb_mix = self.reverb_mix.clamp(0.0, 0.8);
        self.noise_gate = self.noise_gate.clamp(0.0, 0.1);
        self.warmth = self.warmth.clamp(-0.5, 1.0);
        self.sync_ms = self.sync_ms.clamp(-500, 500);
        self.lyrics_sync_ms = self.lyrics_sync_ms.clamp(-500, 500);
        self
    }
}

/// Captured processed stereo mic voice from a live recording session.
#[derive(Clone, Debug)]
pub struct MicRecording {
    pub sample_rate: u32,
    /// Interleaved stereo `f32` samples (`L, R, L, R, ...`).
    pub stereo_pcm: Vec<f32>,
}

/// Simple feedback comb filter for Schroeder stereo reverb.
struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    damp_state: f32,
    feedback: f32,
    damp: f32,
}

impl CombFilter {
    fn new(delay_samples: usize, feedback: f32, damp: f32) -> Self {
        Self { buf: vec![0.0; delay_samples.max(1)], idx: 0, damp_state: 0.0, feedback, damp }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let out = self.buf[self.idx];
        self.damp_state = out * (1.0 - self.damp) + self.damp_state * self.damp;
        self.buf[self.idx] = input + self.damp_state * self.feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Simple Schroeder all-pass diffuser.
struct AllPassFilter {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl AllPassFilter {
    fn new(delay_samples: usize, gain: f32) -> Self {
        Self { buf: vec![0.0; delay_samples.max(1)], idx: 0, gain }
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        self.buf[self.idx] = input + buf_out * self.gain;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Real-time mono-in -> stereo-out vocal DSP chain.
pub struct VocalProcessor {
    rate: f32,
    // 80 Hz DC/rumble high-pass filter
    hp_alpha: f32,
    hp_prev_in: f32,
    hp_prev_out: f32,
    // Noise gate envelope & smooth gain
    gate_env: f32,
    gate_gain: f32,
    gate_attack: f32,
    gate_release: f32,
    // Warmth / clarity 1-pole tilt filter
    tone_lp: f32,
    tone_alpha: f32,
    // Stereo echo delay lines (up to 600ms)
    echo_l: Vec<f32>,
    echo_r: Vec<f32>,
    echo_idx: usize,
    echo_damp_l: f32,
    echo_damp_r: f32,
    // Schroeder stereo reverb
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    ap_l: [AllPassFilter; 2],
    ap_r: [AllPassFilter; 2],
    // Live meter envelope
    meter: f32,
}

impl VocalProcessor {
    pub fn new(sample_rate: u32) -> Self {
        let rate = (sample_rate.max(8_000)) as f32;
        let rc_hp = 1.0 / (std::f32::consts::TAU * 80.0);
        let dt = 1.0 / rate;
        let hp_alpha = rc_hp / (rc_hp + dt);

        let rc_tone = 1.0 / (std::f32::consts::TAU * 2_600.0);
        let tone_alpha = dt / (rc_tone + dt);

        let max_echo = ((rate * 0.65) as usize).max(64);
        let scale = rate / 44_100.0;
        let comb_lens_l = [1116, 1188, 1277, 1356];
        let comb_lens_r = [1139, 1211, 1300, 1379];
        let ap_lens_l = [556, 441];
        let ap_lens_r = [579, 464];

        let combs_l = comb_lens_l.map(|n| CombFilter::new((n as f32 * scale) as usize, 0.78, 0.25));
        let combs_r = comb_lens_r.map(|n| CombFilter::new((n as f32 * scale) as usize, 0.78, 0.25));
        let ap_l = ap_lens_l.map(|n| AllPassFilter::new((n as f32 * scale) as usize, 0.5));
        let ap_r = ap_lens_r.map(|n| AllPassFilter::new((n as f32 * scale) as usize, 0.5));

        Self {
            rate,
            hp_alpha,
            hp_prev_in: 0.0,
            hp_prev_out: 0.0,
            gate_env: 0.0,
            gate_gain: 0.0,
            gate_attack: (-1.0 / (0.004 * rate)).exp(),
            gate_release: (-1.0 / (0.100 * rate)).exp(),
            tone_lp: 0.0,
            tone_alpha,
            echo_l: vec![0.0; max_echo],
            echo_r: vec![0.0; max_echo],
            echo_idx: 0,
            echo_damp_l: 0.0,
            echo_damp_r: 0.0,
            combs_l,
            combs_r,
            ap_l,
            ap_r,
            meter: 0.0,
        }
    }

    #[inline]
    pub fn process_sample(&mut self, input: f32, cfg: &MicConfig) -> [f32; 2] {
        // 1) High-pass rumble filter (~80 Hz)
        let hp = self.hp_alpha * (self.hp_prev_out + input - self.hp_prev_in);
        self.hp_prev_in = input;
        self.hp_prev_out = hp;

        // 2) Smooth noise gate
        let abs_in = hp.abs();
        let coeff = if abs_in > self.gate_env { self.gate_attack } else { self.gate_release };
        self.gate_env = coeff * self.gate_env + (1.0 - coeff) * abs_in;

        let target_gate = if cfg.noise_gate <= 0.0005 || self.gate_env >= cfg.noise_gate {
            1.0
        } else {
            let ratio = (self.gate_env / cfg.noise_gate).clamp(0.0, 1.0);
            ratio * ratio * ratio
        };
        let g_coeff = if target_gate > self.gate_gain { self.gate_attack } else { self.gate_release };
        self.gate_gain = g_coeff * self.gate_gain + (1.0 - g_coeff) * target_gate;
        let gated = hp * self.gate_gain;

        // Track live voice level for UI meter (pre-effects, post-gate)
        let m_coeff = if abs_in > self.meter { 0.85 } else { 0.9992 };
        self.meter = m_coeff * self.meter + (1.0 - m_coeff) * (gated.abs() * cfg.gain.max(0.5));

        // 3) Warmth / Presence tone tilt
        self.tone_lp += self.tone_alpha * (gated - self.tone_lp);
        let dry = if cfg.warmth >= 0.0 {
            gated + self.tone_lp * (cfg.warmth * 0.65)
        } else {
            let high = gated - self.tone_lp;
            gated + high * (-cfg.warmth * 0.85)
        };

        // 4) Stereo karaoke echo (slight L/R offset for wide stereo feel)
        let echo_len = self.echo_l.len();
        let delay_l = ((cfg.echo_delay_ms * 0.001 * self.rate) as usize).clamp(1, echo_len - 1);
        let delay_r = ((cfg.echo_delay_ms * 0.00108 * self.rate) as usize).clamp(1, echo_len - 1);
        let read_l = (self.echo_idx + echo_len - delay_l) % echo_len;
        let read_r = (self.echo_idx + echo_len - delay_r) % echo_len;
        let tap_l = self.echo_l[read_l];
        let tap_r = self.echo_r[read_r];
        // Damped low-pass feedback so repeats sound warm
        self.echo_damp_l = tap_l * 0.72 + self.echo_damp_l * 0.28;
        self.echo_damp_r = tap_r * 0.72 + self.echo_damp_r * 0.28;
        let fb = cfg.echo_feedback.clamp(0.0, 0.65);
        self.echo_l[self.echo_idx] = dry + self.echo_damp_r * fb;
        self.echo_r[self.echo_idx] = dry + self.echo_damp_l * fb;
        self.echo_idx += 1;
        if self.echo_idx >= echo_len {
            self.echo_idx = 0;
        }

        // 5) Schroeder stereo hall reverb
        let rev_in = (dry + (tap_l + tap_r) * 0.15 * cfg.echo_mix) * 0.25;
        let mut rev_l = 0.0;
        let mut rev_r = 0.0;
        for c in &mut self.combs_l {
            rev_l += c.process(rev_in);
        }
        for c in &mut self.combs_r {
            rev_r += c.process(rev_in);
        }
        for ap in &mut self.ap_l {
            rev_l = ap.process(rev_l);
        }
        for ap in &mut self.ap_r {
            rev_r = ap.process(rev_r);
        }

        // 6) Mix & soft limiter
        let l = (dry + tap_l * cfg.echo_mix + rev_l * cfg.reverb_mix) * cfg.gain;
        let r = (dry + tap_r * cfg.echo_mix + rev_r * cfg.reverb_mix) * cfg.gain;
        [soft_limit(l), soft_limit(r)]
    }

    pub fn meter_level(&self) -> f32 {
        (self.meter * 2.4).clamp(0.0, 1.0)
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if x.abs() <= 0.85 {
        x
    } else {
        let sign = x.signum();
        let over = x.abs() - 0.85;
        sign * (0.85 + 0.15 * (over / 0.15).tanh())
    }
}

/// Linear resampler for bridging different input/output hardware sample rates.
struct LinearResampler {
    ratio: f64,
    phase: f64,
    prev: f32,
}

impl LinearResampler {
    fn new(in_rate: u32, out_rate: u32) -> Self {
        Self { ratio: f64::from(in_rate.max(1)) / f64::from(out_rate.max(1)), phase: 0.0, prev: 0.0 }
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        if (self.ratio - 1.0).abs() < 1e-6 {
            out.extend_from_slice(input);
            if let Some(&last) = input.last() {
                self.prev = last;
            }
            return;
        }
        for &sample in input {
            while self.phase < 1.0 {
                let t = self.phase as f32;
                out.push(self.prev + (sample - self.prev) * t);
                self.phase += self.ratio;
            }
            self.phase -= 1.0;
            self.prev = sample;
        }
    }
}

struct CaptureBuffer {
    active: bool,
    sample_rate: u32,
    stereo_pcm: Vec<f32>,
}

struct EngineState {
    config: Arc<RwLock<MicConfig>>,
    output_device_id: RwLock<Option<String>>,
    enabled: AtomicBool,
    level_bits: Arc<AtomicU32>,
    last_error: Arc<Mutex<Option<String>>>,
    capture: Arc<Mutex<CaptureBuffer>>,
    worker: Mutex<Option<WorkerHandle>>,
}

struct WorkerHandle {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

static ENGINE: LazyLock<EngineState> = LazyLock::new(|| EngineState {
    config: Arc::new(RwLock::new(MicConfig::default())),
    output_device_id: RwLock::new(None),
    enabled: AtomicBool::new(false),
    level_bits: Arc::new(AtomicU32::new(0)),
    last_error: Arc::new(Mutex::new(None)),
    capture: Arc::new(Mutex::new(CaptureBuffer { active: false, sample_rate: 48_000, stereo_pcm: Vec::new() })),
    worker: Mutex::new(None),
});

pub fn init(cfg: MicConfig) {
    *ENGINE.config.write().unwrap() = cfg.clamped();
}

pub fn set_output_device(id: Option<String>) {
    let changed = {
        let mut cur = ENGINE.output_device_id.write().unwrap();
        let changed = *cur != id;
        *cur = id;
        changed
    };
    if changed && is_enabled() {
        stop_worker();
        start_worker();
    }
}

pub fn config() -> MicConfig {
    ENGINE.config.read().unwrap().clone()
}

pub fn set_config(cfg: MicConfig) {
    let clamped = cfg.clamped();
    let device_changed = {
        let mut cur = ENGINE.config.write().unwrap();
        let changed = cur.device_name != clamped.device_name;
        *cur = clamped;
        changed
    };
    if device_changed && is_enabled() {
        stop_worker();
        start_worker();
    }
}

pub fn is_enabled() -> bool {
    ENGINE.enabled.load(Ordering::Acquire)
}

pub fn set_enabled(on: bool) {
    let prev = ENGINE.enabled.swap(on, Ordering::AcqRel);
    if on && !prev {
        start_worker();
    } else if !on && prev {
        stop_worker();
    }
}

pub fn level() -> f32 {
    if !is_enabled() {
        return 0.0;
    }
    f32::from_bits(ENGINE.level_bits.load(Ordering::Relaxed))
}

pub fn last_error() -> Option<String> {
    ENGINE.last_error.lock().unwrap().clone()
}

/// Begin capturing processed stereo mic audio for a live MP4 recording.
pub fn start_recording() {
    let mut cap = ENGINE.capture.lock().unwrap();
    cap.stereo_pcm.clear();
    cap.active = is_enabled();
}

/// Finish capturing mic audio and return the recorded stereo PCM if any was captured.
pub fn stop_recording() -> Option<MicRecording> {
    let mut cap = ENGINE.capture.lock().unwrap();
    cap.active = false;
    if cap.stereo_pcm.is_empty() {
        return None;
    }
    let pcm = std::mem::take(&mut cap.stereo_pcm);
    Some(MicRecording { sample_rate: cap.sample_rate, stereo_pcm: pcm })
}

/// Enumerate all available microphone input devices on this system.
pub fn list_input_devices() -> Vec<String> {
    use rodio::cpal::traits::{DeviceTrait, HostTrait};
    let Ok(devices) = rodio::cpal::default_host().input_devices() else {
        return Vec::new();
    };
    let mut names: Vec<String> = devices
        .filter_map(|d| {
            let desc = d.description().ok()?;
            let name = desc.extended().first().cloned().unwrap_or_else(|| desc.name().to_owned());
            (!name.is_empty()).then_some(name)
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

fn stop_worker() {
    if let Some(mut w) = ENGINE.worker.lock().unwrap().take() {
        w.stop.store(true, Ordering::Release);
        if let Some(j) = w.join.take() {
            let _ = j.join();
        }
    }
    ENGINE.level_bits.store(0, Ordering::Relaxed);
}

fn start_worker() {
    stop_worker();
    *ENGINE.last_error.lock().unwrap() = None;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();
    let cfg = ENGINE.config.clone();
    let level_bits = ENGINE.level_bits.clone();
    let last_error = ENGINE.last_error.clone();
    let capture = ENGINE.capture.clone();

    let join = std::thread::Builder::new()
        .name("ytm-karaoke-mic".into())
        .spawn(move || {
            if let Err(err) = run_mic_loop(&stop_bg, cfg, level_bits.clone(), capture) {
                log::warn!("karaoke_mic: {err}");
                *last_error.lock().unwrap() = Some(err);
                ENGINE.enabled.store(false, Ordering::Release);
            }
            level_bits.store(0, Ordering::Relaxed);
        })
        .ok();

    *ENGINE.worker.lock().unwrap() = Some(WorkerHandle { stop, join });
}

fn device_display_name(d: &rodio::cpal::Device) -> Option<String> {
    use rodio::cpal::traits::DeviceTrait;
    let desc = d.description().ok()?;
    Some(desc.extended().first().cloned().unwrap_or_else(|| desc.name().to_owned()))
}

fn run_mic_loop(
    stop: &AtomicBool,
    cfg_lock: Arc<RwLock<MicConfig>>,
    level_bits: Arc<AtomicU32>,
    capture: Arc<Mutex<CaptureBuffer>>,
) -> Result<(), String> {
    use rodio::cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use rodio::cpal::{FromSample, SampleFormat, SizedSample};

    let host = rodio::cpal::default_host();
    let wanted = cfg_lock.read().unwrap().device_name.clone();
    let in_dev = if !wanted.is_empty() {
        host.input_devices()
            .ok()
            .and_then(|mut all| all.find(|d| device_display_name(d).as_deref() == Some(wanted.as_str())))
            .or_else(|| host.default_input_device())
    } else {
        host.default_input_device()
    }
    .ok_or_else(|| "No microphone input device found".to_owned())?;

    let wanted_out = ENGINE.output_device_id.read().unwrap().clone();
    let out_dev = crate::audio::target_output_device(wanted_out.as_deref())
        .ok_or_else(|| "No audio output device found".to_owned())?;

    let in_cfg = in_dev.default_input_config().map_err(|e| format!("Mic config error: {e}"))?;
    let out_cfg = out_dev.default_output_config().map_err(|e| format!("Output config error: {e}"))?;

    let in_rate = in_cfg.sample_rate();
    let out_rate = out_cfg.sample_rate();
    let in_ch = (in_cfg.channels() as usize).max(1);
    let out_ch = (out_cfg.channels() as usize).max(1);

    {
        let mut cap = capture.lock().unwrap();
        cap.sample_rate = out_rate;
    }

    // Ring buffer holding interleaved stereo f32 samples ready for the output callback.
    // Capped to ~45ms to guarantee low latency and avoid buffer drift.
    let max_ring_samples = ((out_rate as usize * 45) / 1000).max(256) * 2;
    let ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::with_capacity(max_ring_samples)));

    struct ProcState {
        proc: VocalProcessor,
        resampler: LinearResampler,
        mono_buf: Vec<f32>,
        resampled_buf: Vec<f32>,
        /// Stereo delay line for live monitoring when `sync_ms > 0` (up to 550 ms).
        out_rate: u32,
        sync_delay_buf: Vec<[f32; 2]>,
        sync_delay_write: usize,
    }

    struct InputCtx {
        in_ch: usize,
        cfg_lock: Arc<RwLock<MicConfig>>,
        proc_state: Arc<Mutex<ProcState>>,
        ring: Arc<Mutex<VecDeque<f32>>>,
        max_ring: usize,
        level_bits: Arc<AtomicU32>,
        capture: Arc<Mutex<CaptureBuffer>>,
    }

    let delay_cap = ((out_rate as usize * 550) / 1000).max(2);
    let in_ctx = InputCtx {
        in_ch,
        cfg_lock,
        proc_state: Arc::new(Mutex::new(ProcState {
            proc: VocalProcessor::new(out_rate),
            resampler: LinearResampler::new(in_rate, out_rate),
            mono_buf: Vec::new(),
            resampled_buf: Vec::new(),
            out_rate,
            sync_delay_buf: vec![[0.0; 2]; delay_cap],
            sync_delay_write: 0,
        })),
        ring: ring.clone(),
        max_ring: max_ring_samples,
        level_bits,
        capture,
    };

    fn build_in<T: SizedSample>(
        dev: &rodio::cpal::Device,
        cfg: &rodio::cpal::StreamConfig,
        ctx: InputCtx,
    ) -> Result<rodio::cpal::Stream, String>
    where
        f32: FromSample<T>,
    {
        dev.build_input_stream(
            cfg,
            move |data: &[T], _| {
                let mic_cfg = ctx.cfg_lock.read().unwrap().clone();
                let mut state = ctx.proc_state.lock().unwrap();
                let ProcState {
                    proc,
                    resampler,
                    mono_buf,
                    resampled_buf,
                    out_rate,
                    sync_delay_buf,
                    sync_delay_write,
                } = &mut *state;
                mono_buf.clear();
                for frame in data.chunks_exact(ctx.in_ch) {
                    let mut sum = 0.0f32;
                    for &s in frame {
                        sum += f32::from_sample_(s);
                    }
                    mono_buf.push(sum / ctx.in_ch as f32);
                }
                resampler.process(mono_buf, resampled_buf);

                let mut raw_stereo = Vec::with_capacity(resampled_buf.len() * 2);
                let mut monitor_stereo = Vec::with_capacity(resampled_buf.len() * 2);
                let buf_len = sync_delay_buf.len();
                let delay_frames = if mic_cfg.sync_ms > 0 {
                    ((*out_rate as usize * mic_cfg.sync_ms as usize) / 1000).clamp(1, buf_len.saturating_sub(1))
                } else {
                    0
                };

                for &s in resampled_buf.iter() {
                    let [l, r] = proc.process_sample(s, &mic_cfg);
                    raw_stereo.push(l);
                    raw_stereo.push(r);

                    sync_delay_buf[*sync_delay_write] = [l, r];
                    let [ml, mr] = if delay_frames > 0 {
                        let read_idx = (*sync_delay_write + buf_len - delay_frames) % buf_len;
                        sync_delay_buf[read_idx]
                    } else {
                        [l, r]
                    };
                    *sync_delay_write = (*sync_delay_write + 1) % buf_len;
                    monitor_stereo.push(ml);
                    monitor_stereo.push(mr);
                }
                ctx.level_bits.store(proc.meter_level().to_bits(), Ordering::Relaxed);

                if let Ok(mut q) = ctx.ring.try_lock() {
                    for &s in &monitor_stereo {
                        if q.len() >= ctx.max_ring {
                            q.pop_front();
                        }
                        q.push_back(s);
                    }
                }
                if let Ok(mut cap) = ctx.capture.try_lock()
                    && cap.active
                {
                    cap.stereo_pcm.extend_from_slice(&raw_stereo);
                }
            },
            |e| log::warn!("karaoke_mic input stream error: {e}"),
            None,
        )
        .map_err(|e| format!("Failed to open microphone: {e}"))
    }

    fn build_out<T: SizedSample + rodio::cpal::FromSample<f32>>(
        dev: &rodio::cpal::Device,
        cfg: &rodio::cpal::StreamConfig,
        out_ch: usize,
        ring: Arc<Mutex<VecDeque<f32>>>,
    ) -> Result<rodio::cpal::Stream, String> {
        dev.build_output_stream(
            cfg,
            move |data: &mut [T], _| {
                let mut q = match ring.try_lock() {
                    Ok(g) => g,
                    Err(_) => {
                        for s in data.iter_mut() {
                            *s = T::from_sample_(0.0f32);
                        }
                        return;
                    }
                };
                for frame in data.chunks_exact_mut(out_ch) {
                    let l = q.pop_front().unwrap_or(0.0);
                    let r = q.pop_front().unwrap_or(l);
                    if out_ch == 1 {
                        frame[0] = T::from_sample_((l + r) * 0.5);
                    } else {
                        frame[0] = T::from_sample_(l);
                        frame[1] = T::from_sample_(r);
                        for extra in &mut frame[2..] {
                            *extra = T::from_sample_(0.0f32);
                        }
                    }
                }
            },
            |e| log::warn!("karaoke_mic output stream error: {e}"),
            None,
        )
        .map_err(|e| format!("Failed to open output stream: {e}"))
    }

    let in_stream_cfg = in_cfg.config();
    let in_stream = match in_cfg.sample_format() {
        SampleFormat::F32 => build_in::<f32>(&in_dev, &in_stream_cfg, in_ctx),
        SampleFormat::I16 => build_in::<i16>(&in_dev, &in_stream_cfg, in_ctx),
        SampleFormat::I32 => build_in::<i32>(&in_dev, &in_stream_cfg, in_ctx),
        fmt => Err(format!("Unsupported mic sample format: {fmt:?}")),
    }?;

    let out_stream_cfg = out_cfg.config();
    let out_stream = match out_cfg.sample_format() {
        SampleFormat::F32 => build_out::<f32>(&out_dev, &out_stream_cfg, out_ch, ring),
        SampleFormat::I16 => build_out::<i16>(&out_dev, &out_stream_cfg, out_ch, ring),
        SampleFormat::I32 => build_out::<i32>(&out_dev, &out_stream_cfg, out_ch, ring),
        fmt => Err(format!("Unsupported output sample format: {fmt:?}")),
    }?;

    out_stream.play().map_err(|e| format!("Couldn't start mic output: {e}"))?;
    in_stream.play().map_err(|e| format!("Couldn't start mic input: {e}"))?;

    while !stop.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(30));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_roundtrip_and_apply() {
        for p in MicEffectPreset::SELECTABLE {
            assert_eq!(MicEffectPreset::from_key(p.key()), p);
            let mut cfg = MicConfig::default();
            p.apply(&mut cfg);
            assert_eq!(cfg.preset, p);
        }
        assert_eq!(MicEffectPreset::from_key("custom"), MicEffectPreset::Custom);
        assert_eq!(MicEffectPreset::from_key("unknown"), MicEffectPreset::KaraokeHall);
    }

    #[test]
    fn vocal_processor_echo_reverb_and_limiter() {
        let mut proc = VocalProcessor::new(44_100);
        let mut cfg = MicConfig::default();
        MicEffectPreset::KaraokeHall.apply(&mut cfg);
        cfg.noise_gate = 0.0;
        cfg.gain = 2.0;

        // Feed a loud short burst then silence; expect bounded output and non-zero echo/reverb tail.
        let mut max_peak = 0.0f32;
        for i in 0..400 {
            let s = (i as f32 * 0.15).sin() * 0.9;
            let [l, r] = proc.process_sample(s, &cfg);
            max_peak = max_peak.max(l.abs()).max(r.abs());
        }
        assert!(max_peak <= 1.01, "limiter failed: peak={max_peak}");

        let mut tail_energy = 0.0f32;
        for _ in 0..15_000 {
            let [l, r] = proc.process_sample(0.0, &cfg);
            tail_energy += l.abs() + r.abs();
        }
        assert!(tail_energy > 1.0, "expected audible echo/reverb tail, got {tail_energy}");
    }

    #[test]
    fn noise_gate_attenuates_quiet_floor() {
        let mut proc = VocalProcessor::new(44_100);
        let mut cfg = MicConfig::default();
        MicEffectPreset::Clean.apply(&mut cfg);
        cfg.noise_gate = 0.05;
        let mut out_peak = 0.0f32;
        for i in 0..2000 {
            let tiny = (i as f32 * 0.2).sin() * 0.004;
            let [l, r] = proc.process_sample(tiny, &cfg);
            out_peak = out_peak.max(l.abs()).max(r.abs());
        }
        assert!(out_peak < 0.001, "noise gate should silence quiet hum: {out_peak}");
    }
}
