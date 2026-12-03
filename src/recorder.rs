//! Lyrics video recorder: captures clean 16:9 frames of the Now playing lyrics view
//! and encodes them to 1920x1080 60 fps MP4 with the song's audio via `ffmpeg`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, bounded};

use crate::stream::Shared;

pub const OUT_W: u32 = 1920;
pub const OUT_H: u32 = 1080;
pub const OUT_FPS: u32 = 60;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mode {
    #[default]
    Realtime,
    Fast,
}

impl Mode {
    pub const ALL: [Self; 2] = [Self::Realtime, Self::Fast];

    pub fn key(self) -> &'static str {
        match self {
            Self::Realtime => "realtime",
            Self::Fast => "fast",
        }
    }

    pub fn from_key(key: &str) -> Self {
        Self::ALL.into_iter().find(|m| m.key() == key).unwrap_or(Self::Realtime)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Watermark {
    pub text: String,
    pub size: f32,
    pub opacity: f32,
    pub speed: f32,
}

impl Default for Watermark {
    fn default() -> Self {
        Self { text: String::new(), size: 18.0, opacity: 0.45, speed: 45.0 }
    }
}

/// Random-direction bouncing motion for the watermark inside the cover art box.
pub struct WatermarkMotion {
    pos: Option<egui::Vec2>,
    dir: egui::Vec2,
    last_t: Option<f64>,
    rng: u64,
}

impl Default for WatermarkMotion {
    fn default() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64)
            | 1;
        let mut m = Self { pos: None, dir: egui::vec2(0.8, 0.6), last_t: None, rng: seed };
        let angle = m.next_f32() * std::f32::consts::TAU;
        m.dir = egui::vec2(angle.cos(), angle.sin()).normalized();
        m
    }
}

impl WatermarkMotion {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x.max(1);
        x
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }

    fn jitter_dir(&mut self) {
        let angle = self.dir.y.atan2(self.dir.x);
        let delta = (self.next_f32() - 0.5) * 0.6; // +/- ~17 deg
        let a = angle + delta;
        let mut d = egui::vec2(a.cos(), a.sin());
        // Avoid near-horizontal/vertical grazing loops.
        if d.x.abs() < 0.25 {
            d.x = 0.25_f32.copysign(d.x);
        }
        if d.y.abs() < 0.25 {
            d.y = 0.25_f32.copysign(d.y);
        }
        self.dir = d.normalized();
    }

    /// Advance the watermark position inside `bounds` (top-left offset of the text box).
    pub fn step(&mut self, now: f64, bounds: egui::Vec2, text_size: egui::Vec2, speed: f32) -> egui::Vec2 {
        let max_x = (bounds.x - text_size.x).max(0.0);
        let max_y = (bounds.y - text_size.y).max(0.0);
        let mut p = match self.pos {
            Some(p) => p,
            None => egui::vec2(self.next_f32() * max_x, self.next_f32() * max_y),
        };
        let dt = match self.last_t {
            Some(prev) => (now - prev).clamp(0.0, 0.1) as f32,
            None => 0.0,
        };
        self.last_t = Some(now);

        if speed > 0.0 && dt > 0.0 {
            p += self.dir * speed * dt;
            let mut bounced = false;
            if p.x <= 0.0 {
                p.x = 0.0;
                self.dir.x = self.dir.x.abs();
                bounced = true;
            } else if p.x >= max_x {
                p.x = max_x;
                self.dir.x = -self.dir.x.abs();
                bounced = true;
            }
            if p.y <= 0.0 {
                p.y = 0.0;
                self.dir.y = self.dir.y.abs();
                bounced = true;
            } else if p.y >= max_y {
                p.y = max_y;
                self.dir.y = -self.dir.y.abs();
                bounced = true;
            }
            if bounced {
                self.jitter_dir();
            }
        } else {
            p.x = p.x.clamp(0.0, max_x);
            p.y = p.y.clamp(0.0, max_y);
        }
        self.pos = Some(p);
        p
    }
}

struct Config {
    folder: PathBuf,
    mode: Mode,
    watermark: Watermark,
}

static CONFIG: LazyLock<RwLock<Config>> = LazyLock::new(|| {
    RwLock::new(Config { folder: default_folder(), mode: Mode::Realtime, watermark: Watermark::default() })
});

/// Videos/ytm-rs.
pub fn default_folder() -> PathBuf {
    let base = directories::UserDirs::new()
        .and_then(|u| u.video_dir().map(Path::to_path_buf).or_else(|| Some(u.home_dir().join("Videos"))))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("ytm-rs")
}

pub fn init(folder: &str, mode: Mode, watermark: Watermark) {
    let mut cfg = CONFIG.write().unwrap();
    cfg.folder = if folder.is_empty() { default_folder() } else { PathBuf::from(folder) };
    cfg.mode = mode;
    cfg.watermark = Watermark {
        text: watermark.text,
        size: watermark.size.clamp(10.0, 48.0),
        opacity: watermark.opacity.clamp(0.05, 1.0),
        speed: watermark.speed.clamp(0.0, 240.0),
    };
}

pub fn folder() -> PathBuf {
    CONFIG.read().unwrap().folder.clone()
}

pub fn set_folder(dir: PathBuf) {
    CONFIG.write().unwrap().folder = dir;
}

pub fn mode() -> Mode {
    CONFIG.read().unwrap().mode
}

pub fn set_mode(mode: Mode) {
    CONFIG.write().unwrap().mode = mode;
}

pub fn watermark() -> Watermark {
    CONFIG.read().unwrap().watermark.clone()
}

pub fn set_watermark(watermark: Watermark) {
    CONFIG.write().unwrap().watermark = Watermark {
        text: watermark.text,
        size: watermark.size.clamp(10.0, 48.0),
        opacity: watermark.opacity.clamp(0.05, 1.0),
        speed: watermark.speed.clamp(0.0, 240.0),
    };
}

/// Ask for a new output folder on a background thread.
pub fn pick_folder(ctx: &egui::Context) {
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title(crate::tr!("settings-record-folder"))
            .set_directory(folder())
            .pick_folder()
        {
            set_folder(dir);
            ctx.request_repaint();
        }
    });
}

pub fn open_folder() {
    let dir = folder();
    let _ = std::fs::create_dir_all(&dir);
    crate::downloads::open_dir(&dir);
}

/// Largest centered 16:9 rect inside `screen`.
pub fn fit_16_9(screen: egui::Rect) -> egui::Rect {
    let w = screen.width().max(1.0);
    let h = screen.height().max(1.0);
    let target = 16.0 / 9.0;
    let size = if w / h > target {
        egui::vec2(h * target, h)
    } else {
        egui::vec2(w, w / target)
    };
    egui::Rect::from_center_size(screen.center(), size)
}

/// Crop the 16:9 `canvas` region out of a full-window screenshot `img` as tightly packed RGBA.
/// If `target_size` is provided and the cropped size differs (e.g., after a window resize),
/// the frame is resized to match `target_size` so `ffmpeg`'s rawvideo stream stays valid.
pub fn crop_16_9_rgba(
    img: &egui::ColorImage,
    screen: egui::Rect,
    canvas: egui::Rect,
    target_size: Option<(u32, u32)>,
) -> (Vec<u8>, u32, u32) {
    let [iw, ih] = img.size;
    if iw < 2 || ih < 2 || screen.width() <= 0.0 || screen.height() <= 0.0 {
        let (tw, th) = target_size.unwrap_or((2, 2));
        return (vec![0u8; (tw * th * 4) as usize], tw, th);
    }
    let sx = iw as f32 / screen.width();
    let sy = ih as f32 / screen.height();

    let x0 = (((canvas.left() - screen.left()) * sx).round() as i32).clamp(0, iw as i32 - 2) as usize;
    let y0 = (((canvas.top() - screen.top()) * sy).round() as i32).clamp(0, ih as i32 - 2) as usize;
    let mut cw = ((canvas.width() * sx).round() as usize).clamp(2, iw - x0);
    let mut ch = ((canvas.height() * sy).round() as usize).clamp(2, ih - y0);
    // Keep even dimensions for clean scaling and YUV420p encoding.
    cw &= !1;
    ch &= !1;
    cw = cw.max(2);
    ch = ch.max(2);

    let mut rgba = Vec::with_capacity(cw * ch * 4);
    for row in y0..(y0 + ch) {
        let start = row * iw + x0;
        for c in &img.pixels[start..start + cw] {
            rgba.extend_from_slice(&c.to_array());
        }
    }
    let (w, h) = (cw as u32, ch as u32);
    if let Some((tw, th)) = target_size
        && (w != tw || h != th)
        && let Some(buf) = image::RgbaImage::from_raw(w, h, rgba.clone())
    {
        let resized = image::imageops::resize(&buf, tw, th, image::imageops::FilterType::Triangle);
        return (resized.into_raw(), tw, th);
    }
    (rgba, w, h)
}

/// Clean a string for use in a cross-platform filename.
pub fn sanitize_filename(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = false;
    for ch in input.chars() {
        let bad = ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*');
        if bad || ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim_matches(|c: char| c == ' ' || c == '.').to_owned()
}

/// Output path `<dir>/<Artist - Title>.mp4`, adding ` (2)` etc. if the file already exists.
pub fn output_path(dir: &Path, artist: &str, title: &str) -> PathBuf {
    let artist = sanitize_filename(artist);
    let title = sanitize_filename(title);
    let base = match (artist.is_empty(), title.is_empty()) {
        (false, false) => format!("{artist} - {title}"),
        (true, false) => title,
        (false, true) => artist,
        (true, true) => "recording".to_owned(),
    };
    let first = dir.join(format!("{base}.mp4"));
    if !first.exists() {
        return first;
    }
    for n in 2..10_000u32 {
        let candidate = dir.join(format!("{base} ({n}).mp4"));
        if !candidate.exists() {
            return candidate;
        }
    }
    first
}

fn ffmpeg_cmd() -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Whether `ffmpeg` can be executed from PATH.
pub fn ffmpeg_available() -> bool {
    ffmpeg_cmd()
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub enum FrameMsg {
    Frame { rgba: Vec<u8>, w: u32, h: u32, song_secs: f64 },
    Finish { shared: Option<Arc<Shared>>, cancel: bool },
}

pub enum Outcome {
    Saved(PathBuf),
    Canceled,
    Failed(String),
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Spawn the background `ffmpeg` encoder thread.
pub fn spawn(output: PathBuf, mode: Mode) -> (Sender<FrameMsg>, Receiver<Outcome>) {
    // Bounded so screenshot readback can't balloon RAM if encoding momentarily lags.
    let (tx, rx) = bounded::<FrameMsg>(16);
    let (done_tx, done_rx) = bounded::<Outcome>(1);
    std::thread::Builder::new()
        .name("lyrics-recorder".into())
        .spawn(move || {
            let outcome = run_encoder(output, mode, rx);
            let _ = done_tx.send(outcome);
        })
        .expect("spawn lyrics-recorder thread");
    (tx, done_rx)
}

fn run_encoder(output: PathBuf, mode: Mode, rx: Receiver<FrameMsg>) -> Outcome {
    if let Some(parent) = output.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return Outcome::Failed(format!("Couldn't create output folder: {e}"));
    }

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = output.parent().unwrap_or_else(|| Path::new("."));
    let temp_video = TempFile(dir.join(format!(".ytm-rec-{pid}-{seq}-video.mp4")));
    let temp_audio = TempFile(dir.join(format!(".ytm-rec-{pid}-{seq}-audio.bin")));

    let mut child: Option<Child> = None;
    let mut stdin: Option<ChildStdin> = None;
    let mut frames_written: u64 = 0;
    let mut next_frame_idx: u64 = 0;
    let mut last_rgba: Option<Vec<u8>> = None;
    let mut locked_size: Option<(u32, u32)> = None;
    let mut finish_req: Option<(Option<Arc<Shared>>, bool)> = None;
    let mut write_err: Option<String> = None;

    while let Ok(msg) = rx.recv() {
        match msg {
            FrameMsg::Finish { shared, cancel } => {
                finish_req = Some((shared, cancel));
                break;
            }
            FrameMsg::Frame { rgba, w, h, song_secs } => {
                if write_err.is_some() {
                    continue;
                }
                if child.is_none() {
                    match spawn_video_ffmpeg(&temp_video.0, w, h) {
                        Ok((c, s)) => {
                            locked_size = Some((w, h));
                            stdin = Some(s);
                            child = Some(c);
                        }
                        Err(e) => {
                            write_err = Some(e);
                            continue;
                        }
                    }
                }
                // Guard against mismatched frame sizes if the window resized before the UI locked it.
                let expected = locked_size.map_or(rgba.len(), |(lw, lh)| (lw * lh * 4) as usize);
                if rgba.len() != expected {
                    continue;
                }
                let Some(pipe) = stdin.as_mut() else { continue };
                match mode {
                    Mode::Fast => {
                        if let Err(e) = pipe.write_all(&rgba) {
                            write_err = Some(format!("ffmpeg write failed: {e}"));
                            continue;
                        }
                        frames_written += 1;
                    }
                    Mode::Realtime => {
                        // Pace rawvideo frames to the song's exact playback clock so the
                        // 60 fps output stays in sync with the audio regardless of screen Hz.
                        let target_idx = (song_secs.max(0.0) * f64::from(OUT_FPS)).floor() as u64;
                        if frames_written == 0 {
                            if let Err(e) = pipe.write_all(&rgba) {
                                write_err = Some(format!("ffmpeg write failed: {e}"));
                                continue;
                            }
                            frames_written = 1;
                            next_frame_idx = target_idx.saturating_add(1);
                            last_rgba = Some(rgba);
                        } else if target_idx >= next_frame_idx {
                            // Cap gap fill to 2 seconds so a seek jump can't stall the encoder.
                            let gap = (target_idx - next_frame_idx).min(u64::from(OUT_FPS) * 2);
                            if let Some(prev) = &last_rgba {
                                for _ in 0..gap {
                                    if let Err(e) = pipe.write_all(prev) {
                                        write_err = Some(format!("ffmpeg write failed: {e}"));
                                        break;
                                    }
                                    frames_written += 1;
                                }
                            }
                            if write_err.is_none() {
                                if let Err(e) = pipe.write_all(&rgba) {
                                    write_err = Some(format!("ffmpeg write failed: {e}"));
                                    continue;
                                }
                                frames_written += 1;
                                next_frame_idx = target_idx.saturating_add(1);
                                last_rgba = Some(rgba);
                            }
                        } else {
                            // Monitor is running faster than 60 fps: keep latest frame for next tick.
                            last_rgba = Some(rgba);
                        }
                    }
                }
            }
        }
    }

    // Close stdin so ffmpeg flushes and finalizes the MP4 moov atom.
    drop(stdin);
    let mut video_ok = true;
    if let Some(c) = child {
        match c.wait_with_output() {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                video_ok = false;
                if write_err.is_none() {
                    let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                    write_err = Some(if msg.is_empty() { format!("ffmpeg exited with {}", out.status) } else { msg });
                }
            }
            Err(e) => {
                video_ok = false;
                if write_err.is_none() {
                    write_err = Some(format!("ffmpeg wait failed: {e}"));
                }
            }
        }
    }

    let (shared, cancel) = finish_req.unwrap_or((None, true));
    if cancel || frames_written == 0 {
        return Outcome::Canceled;
    }
    if let Some(err) = write_err {
        return Outcome::Failed(err);
    }
    if !video_ok {
        return Outcome::Failed("ffmpeg failed to encode video".to_owned());
    }

    // Wait briefly if the last blocks of the song's audio buffer are still arriving.
    let audio_bytes = shared.and_then(|s| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !s.is_complete() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
        s.bytes()
    });

    if let Some(bytes) = audio_bytes
        && !bytes.is_empty()
    {
        if let Err(e) = std::fs::write(&temp_audio.0, &bytes) {
            return Outcome::Failed(format!("Couldn't write temporary audio: {e}"));
        }
        match mux_audio(&temp_video.0, &temp_audio.0, &output) {
            Ok(()) => return Outcome::Saved(output),
            Err(e) => return Outcome::Failed(e),
        }
    }

    // Fallback when no audio buffer was available: keep the encoded video.
    if let Err(e) = std::fs::rename(&temp_video.0, &output)
        && let Err(e2) = std::fs::copy(&temp_video.0, &output)
    {
        return Outcome::Failed(format!("Couldn't save recording: {e} / {e2}"));
    }
    Outcome::Saved(output)
}

fn spawn_video_ffmpeg(out: &Path, w: u32, h: u32) -> Result<(Child, ChildStdin), String> {
    let mut child = ffmpeg_cmd()
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            &OUT_FPS.to_string(),
            "-i",
            "pipe:0",
            "-vf",
            &format!("scale={OUT_W}:{OUT_H}:flags=lanczos,format=yuv420p"),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Couldn't start ffmpeg: {e}"))?;
    let stdin = child.stdin.take().ok_or_else(|| "ffmpeg stdin unavailable".to_owned())?;
    Ok((child, stdin))
}

fn mux_audio(video: &Path, audio: &Path, output: &Path) -> Result<(), String> {
    let out = ffmpeg_cmd()
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(video)
        .arg("-i")
        .arg(audio)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
        ])
        .arg(output)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("Couldn't start ffmpeg for audio mux: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        Err(if msg.is_empty() { format!("ffmpeg mux exited with {}", out.status) } else { msg })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_16_9_preserves_ratio_and_center() {
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(2560.0, 1080.0));
        let c = fit_16_9(wide);
        assert!((c.width() - 1920.0).abs() < 0.5);
        assert!((c.height() - 1080.0).abs() < 0.5);
        assert!((c.center().x - wide.center().x).abs() < 0.5);

        let tall = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1200.0, 780.0));
        let c2 = fit_16_9(tall);
        assert!((c2.width() - 1200.0).abs() < 0.5);
        assert!((c2.height() - 675.0).abs() < 0.5);
        assert!((c2.center().y - tall.center().y).abs() < 0.5);
    }

    #[test]
    fn sanitize_and_output_path_clean_illegal_chars() {
        assert_eq!(sanitize_filename("Rex: Orange / County?"), "Rex Orange County");
        assert_eq!(sanitize_filename("  ...Hannah Montana...  "), "Hannah Montana");
        let dir = Path::new("/tmp/nonexistent-ytm-rs-test-dir");
        assert_eq!(
            output_path(dir, "Rex Orange County", "Hannah: Montana?"),
            dir.join("Rex Orange County - Hannah Montana.mp4")
        );
    }

    #[test]
    fn crop_16_9_rgba_extracts_exact_region() {
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 100.0));
        let canvas = fit_16_9(screen);
        let mut pixels = vec![egui::Color32::BLACK; 100 * 100];
        // Mark the center pixel white.
        pixels[50 * 100 + 50] = egui::Color32::WHITE;
        let img = egui::ColorImage { size: [100, 100], source_size: egui::vec2(100.0, 100.0), pixels };
        let (rgba, w, h) = crop_16_9_rgba(&img, screen, canvas, None);
        assert_eq!(w, 100);
        assert_eq!(h, 56);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        // White pixel should be present inside the cropped region.
        assert!(rgba.as_chunks::<4>().0.contains(&[255, 255, 255, 255]));
    }

    #[test]
    fn mode_key_roundtrip() {
        for m in Mode::ALL {
            assert_eq!(Mode::from_key(m.key()), m);
        }
        assert_eq!(Mode::from_key("unknown"), Mode::Realtime);
    }

    #[test]
    fn watermark_motion_stays_within_bounds() {
        let mut m = WatermarkMotion::default();
        let bounds = egui::vec2(300.0, 300.0);
        let text = egui::vec2(80.0, 24.0);
        let p0 = m.step(0.0, bounds, text, 90.0);
        let mut moved = false;
        for step in 1..=200 {
            let p = m.step(f64::from(step) * 0.05, bounds, text, 90.0);
            assert!(p.x >= 0.0 && p.x <= bounds.x - text.x + 1e-3, "x out of bounds: {}", p.x);
            assert!(p.y >= 0.0 && p.y <= bounds.y - text.y + 1e-3, "y out of bounds: {}", p.y);
            if (p - p0).length() > 1.0 {
                moved = true;
            }
        }
        assert!(moved, "watermark should move over time");
    }

    #[test]
    fn encode_and_mux_mp4_with_audio() {
        if !ffmpeg_available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("ytm-rs-rec-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("Test Artist - Test Song.mp4");
        let _ = std::fs::remove_file(&out);

        let opus = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/testdata/opus.webm")).expect("read opus fixture");
        let shared = Shared::from_bytes(opus, 1000, None);

        let (tx, done_rx) = spawn(out.clone(), Mode::Fast);
        let (w, h) = (320u32, 180u32);
        for i in 0..12u32 {
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            for px in rgba.as_chunks_mut::<4>().0 {
                px[0] = (i * 20) as u8;
                px[1] = 40;
                px[2] = 80;
                px[3] = 255;
            }
            tx.send(FrameMsg::Frame { rgba, w, h, song_secs: f64::from(i) / f64::from(OUT_FPS) }).unwrap();
        }
        tx.send(FrameMsg::Finish { shared: Some(shared), cancel: false }).unwrap();
        drop(tx);

        let outcome = done_rx.recv().expect("encoder outcome");
        match outcome {
            Outcome::Saved(p) => {
                assert_eq!(p, out);
                let meta = std::fs::metadata(&p).expect("mp4 exists");
                assert!(meta.len() > 1024, "mp4 too small: {}", meta.len());
                // Verify 1920x1080 60fps video + audio stream with ffprobe when available.
                if let Ok(probe) = Command::new("ffprobe")
                    .args(["-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate", "-of", "csv=p=0"])
                    .arg(&p)
                    .output()
                    && probe.status.success()
                {
                    let text = String::from_utf8_lossy(&probe.stdout);
                    assert!(text.contains("video,1920,1080,60/1"), "unexpected video stream: {text}");
                    assert!(text.contains("audio"), "missing audio stream: {text}");
                }
            }
            Outcome::Canceled => panic!("unexpected cancel"),
            Outcome::Failed(e) => panic!("encode failed: {e}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
