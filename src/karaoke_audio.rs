//! Local AI vocal removal (Karaoke mode) using ONNX Runtime (`ort`) and UVR MDX-Net.
//!
//! Downloads `UVR-MDX-NET-Inst_HQ_3.onnx` (~64 MB) on first use into `<data_dir>/models/`,
//! decodes the active track to 44.1 kHz stereo PCM, runs chunked STFT -> ONNX -> iSTFT,
//! and returns the instrumental track for seamless playback swapping.

use std::f32::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use realfft::RealFftPlanner;
use rodio::Source;

use crate::stream::{self, Shared};

pub const MODEL_FILE: &str = "UVR-MDX-NET-Inst_HQ_3.onnx";
const MODEL_URL: &str = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx";
pub const TARGET_RATE: u32 = 44_100;
const HOP_LENGTH: usize = 1024;
const CACHE_DIR: &str = "karaoke_cache";
const CACHE_MAGIC: &[u8; 4] = b"KPC1";
const MAX_CACHE_BYTES: u64 = 500 * 1024 * 1024;
const MAX_CACHE_FILES: usize = 15;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum KaraokeModel {
    #[default]
    Off,
    Dsp,
    MdxNet,
}

impl KaraokeModel {
    pub const ALL: [Self; 3] = [Self::Off, Self::Dsp, Self::MdxNet];
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Stage {
    Idle = 0,
    Downloading = 1,
    Loading = 2,
    Separating = 3,
}

impl Stage {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Downloading,
            2 => Self::Loading,
            3 => Self::Separating,
            _ => Self::Idle,
        }
    }
}

/// Lock-free progress reported from the AI separation worker to the UI toast.
#[derive(Default)]
pub struct Progress {
    stage: AtomicU8,
    percent: AtomicU8,
}

impl Progress {
    pub fn set(&self, stage: Stage, percent: u8) {
        self.percent.store(percent.min(100), Ordering::Relaxed);
        self.stage.store(stage as u8, Ordering::Release);
    }

    pub fn get(&self) -> (Stage, u8) {
        let stage = Stage::from_u8(self.stage.load(Ordering::Acquire));
        let percent = self.percent.load(Ordering::Relaxed);
        (stage, percent)
    }
}

/// Thread-safe progressive stereo 44.1 kHz PCM buffer for streaming MDX-Net playback.
#[derive(Default)]
pub struct StreamingPcm {
    inner: Mutex<StreamingState>,
    ready_cv: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadStatus {
    /// Filled `dst` with MDX-Net vocal-removed samples.
    Processed,
    /// `idx` has not been processed by MDX-Net yet (e.g., user seeked ahead or before `start_frame`).
    Pending,
    /// End of stream.
    Eof,
}

#[derive(Default)]
struct StreamingState {
    start_frame: usize,
    samples: Vec<f32>,
    total_interleaved_len: usize,
    finished: bool,
    fallback: Option<Arc<Shared>>,
}

impl StreamingPcm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_fallback(&self, shared: Arc<Shared>) {
        self.inner.lock().unwrap().fallback = Some(shared);
    }

    pub fn fallback(&self) -> Option<Arc<Shared>> {
        self.inner.lock().unwrap().fallback.clone()
    }

    pub fn start_frame(&self) -> usize {
        self.inner.lock().unwrap().start_frame
    }

    pub fn set_start_frame(&self, frame: usize) {
        let mut guard = self.inner.lock().unwrap();
        guard.start_frame = frame;
    }

    pub fn set_total_frames(&self, frames: usize) {
        let mut guard = self.inner.lock().unwrap();
        guard.total_interleaved_len = frames.saturating_mul(2);
    }

    pub fn push_interleaved(&self, chunk: &[f32]) {
        if chunk.is_empty() {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        guard.samples.extend_from_slice(chunk);
        self.ready_cv.notify_all();
    }

    /// Prepend samples covering `[0 .. start_frame]` and reset `start_frame` to `0`
    /// atomically so active readers keep their exact timeline positions.
    pub fn take_samples(&self) -> Vec<f32> {
        std::mem::take(&mut self.inner.lock().unwrap().samples)
    }

    pub fn clone_samples(&self) -> Vec<f32> {
        self.inner.lock().unwrap().samples.clone()
    }

    pub fn prepend_interleaved(&self, prefix: &[f32]) {
        if prefix.is_empty() {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        let mut merged = Vec::with_capacity(prefix.len() + guard.samples.len());
        merged.extend_from_slice(prefix);
        merged.extend_from_slice(&guard.samples);
        guard.samples = merged;
        guard.start_frame = 0;
        self.ready_cv.notify_all();
    }

    pub fn finish(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.finished = true;
        guard.total_interleaved_len = guard.start_frame.saturating_mul(2).saturating_add(guard.samples.len());
        self.ready_cv.notify_all();
    }

    pub fn fail(&self) {
        let mut guard = self.inner.lock().unwrap();
        guard.finished = true;
        self.ready_cv.notify_all();
    }

    pub fn ready_end_frames(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        guard.start_frame.saturating_add(guard.samples.len() / 2)
    }

    pub fn total_frames(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        let end_len = guard.start_frame.saturating_mul(2).saturating_add(guard.samples.len());
        guard.total_interleaved_len.max(end_len) / 2
    }

    pub fn is_finished(&self) -> bool {
        self.inner.lock().unwrap().finished
    }

    pub fn max_len(&self) -> usize {
        let guard = self.inner.lock().unwrap();
        let end_len = guard.start_frame.saturating_mul(2).saturating_add(guard.samples.len());
        guard.total_interleaved_len.max(end_len)
    }

    pub fn remaining_from(&self, idx: usize) -> usize {
        self.max_len().saturating_sub(idx)
    }

    /// Fill `dst` with up to `max_samples` contiguous interleaved samples starting at `idx`.
    /// Returns `false` at end-of-stream with no more samples available.
    pub fn read_block(&self, idx: usize, dst: &mut Vec<f32>, max_samples: usize) -> bool {
        dst.clear();
        let max_samples = max_samples.max(2);
        let mut guard = self.inner.lock().unwrap();
        let start_idx = guard.start_frame.saturating_mul(2);
        if idx < start_idx {
            let gap = (start_idx - idx).min(max_samples);
            dst.resize(gap, 0.0);
            return true;
        }
        let mut rel = idx - start_idx;
        if rel >= guard.samples.len() && !guard.finished {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
            while rel >= guard.samples.len() && !guard.finished {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (g, res) = self.ready_cv.wait_timeout(guard, deadline - now).unwrap();
                guard = g;
                let new_start = guard.start_frame.saturating_mul(2);
                rel = idx.saturating_sub(new_start);
                if res.timed_out() {
                    break;
                }
            }
        }
        let new_start = guard.start_frame.saturating_mul(2);
        let rel = idx.saturating_sub(new_start);
        if rel < guard.samples.len() {
            let avail = (guard.samples.len() - rel).min(max_samples);
            dst.extend_from_slice(&guard.samples[rel..rel + avail]);
            true
        } else if guard.finished {
            false
        } else if idx < guard.total_interleaved_len || guard.total_interleaved_len == 0 {
            dst.resize(256.min(max_samples), 0.0);
            true
        } else {
            false
        }
    }

    /// Non-blocking live playback read: returns `Processed` if MDX-Net has already separated
    /// audio at `idx`, `Pending` if `idx` is ahead of (or before) what MDX-Net has processed
    /// so playback can seamlessly fall back to the original track, or `Eof` at end of song.
    pub fn read_block_live(&self, idx: usize, dst: &mut Vec<f32>, max_samples: usize) -> ReadStatus {
        dst.clear();
        let max_samples = max_samples.max(2);
        let guard = self.inner.lock().unwrap();
        let start_idx = guard.start_frame.saturating_mul(2);
        if idx < start_idx {
            return if guard.finished && guard.fallback.is_none() {
                ReadStatus::Eof
            } else {
                ReadStatus::Pending
            };
        }
        let rel = idx - start_idx;
        if rel < guard.samples.len() {
            let avail = (guard.samples.len() - rel).min(max_samples);
            dst.extend_from_slice(&guard.samples[rel..rel + avail]);
            ReadStatus::Processed
        } else if guard.finished {
            ReadStatus::Eof
        } else if idx < guard.total_interleaved_len || guard.total_interleaved_len == 0 {
            ReadStatus::Pending
        } else {
            ReadStatus::Eof
        }
    }
}

pub fn session_cached() -> bool {
    SESSION_CACHE
        .get()
        .is_some_and(|m| m.lock().unwrap().is_some())
}

type CachedSession = (PathBuf, Arc<Mutex<Session>>, ModelParams);

static SESSION_CACHE: OnceLock<Mutex<Option<CachedSession>>> = OnceLock::new();
static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

fn ort_env() -> Result<ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("ytm-rs")
        .build()
        .map_err(|e| anyhow::anyhow!("ort init: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(ORT_ENV.get().cloned().unwrap_or(env))
}

#[derive(Clone, Copy, Debug)]
struct ModelParams {
    dim_f: usize,
    dim_t: usize,
    n_fft: usize,
}

impl ModelParams {
    fn from_dims(dim_f: usize, dim_t: usize) -> Self {
        let n_fft = match dim_f {
            2048 => 4096,
            3072 => 6144,
            4096 => 8192,
            _ => dim_f * 2,
        };
        Self { dim_f, dim_t, n_fft }
    }
}

pub fn model_path(data_dir: &Path) -> PathBuf {
    data_dir.join("models").join(MODEL_FILE)
}

/// Download the MDX-Net ONNX model if it isn't already present on disk.
pub fn ensure_model(http: &reqwest::Client, data_dir: &Path, cancel: &AtomicBool, progress: &Progress) -> Result<PathBuf> {
    let path = model_path(data_dir);
    if path.is_file() && std::fs::metadata(&path).is_ok_and(|m| m.len() > 10_000_000) {
        return Ok(path);
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("canceled");
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).context("create models directory")?;
    }
    let tmp = path.with_extension("onnx.part");
    let _ = std::fs::remove_file(&tmp);

    log::info!("karaoke: downloading {MODEL_FILE}");
    progress.set(Stage::Downloading, 0);
    let url = MODEL_URL.to_owned();
    let http = http.clone();
    let res = if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| handle.block_on(download_to_file(&http, &url, &tmp, cancel, progress)))
    } else {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        rt.block_on(download_to_file(&http, &url, &tmp, cancel, progress))
    };
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, &path).context("finalize downloaded model")?;
    progress.set(Stage::Downloading, 100);
    log::info!("karaoke: model ready at {}", path.display());
    Ok(path)
}

async fn download_to_file(http: &reqwest::Client, url: &str, tmp: &Path, cancel: &AtomicBool, progress: &Progress) -> Result<()> {
    let mut resp = http.get(url).send().await.context("request model")?;
    if !resp.status().is_success() {
        bail!("model download HTTP {}", resp.status());
    }
    let total = resp.content_length().unwrap_or(67_000_000).max(1);
    let mut got: u64 = 0;
    let mut file = std::fs::File::create(tmp).context("create temp model file")?;
    while let Some(chunk) = resp.chunk().await.context("read model chunk")? {
        if cancel.load(Ordering::Relaxed) {
            bail!("canceled");
        }
        file.write_all(&chunk).context("write model chunk")?;
        got = got.saturating_add(chunk.len() as u64);
        let pct = ((got * 100) / total).min(100) as u8;
        progress.set(Stage::Downloading, pct);
    }
    file.flush()?;
    Ok(())
}

fn load_session(path: &Path) -> Result<(Arc<Mutex<Session>>, ModelParams)> {
    let cache = SESSION_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().unwrap();
    if let Some((cached_path, sess, params)) = guard.as_ref()
        && cached_path == path
    {
        return Ok((sess.clone(), *params));
    }

    let env = ort_env()?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
    let mut builder = Session::builder(&env)
        .map_err(|e| anyhow::anyhow!("ort session builder: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow::anyhow!("ort threads: {e}"))?;
    #[cfg(windows)]
    {
        builder = builder
            .with_execution_providers([
                ort::ep::DirectML::default().build(),
                ort::ep::CPU::default().build(),
            ])
            .map_err(|e| anyhow::anyhow!("ort execution providers: {e}"))?;
    }
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("load onnx model: {e}"))?;

    let (dim_f, dim_t) = session
        .inputs()
        .first()
        .and_then(|inlet| inlet.dtype().tensor_shape())
        .and_then(|shape| {
            if shape.len() == 4 {
                let f = usize::try_from(shape[2]).ok().filter(|&v| v > 0)?;
                let t = usize::try_from(shape[3]).ok().filter(|&v| v > 0)?;
                Some((f, t))
            } else {
                None
            }
        })
        .unwrap_or((3072, 256));

    let params = ModelParams::from_dims(dim_f, dim_t);
    log::info!("karaoke: loaded {MODEL_FILE} (dim_f={}, dim_t={}, n_fft={})", params.dim_f, params.dim_t, params.n_fft);
    let sess = Arc::new(Mutex::new(session));
    *guard = Some((path.to_path_buf(), sess.clone(), params));
    Ok((sess, params))
}

/// Separate vocals from `shared` starting at `start_pos` using the local MDX-Net ONNX model,
/// streaming finalized 44.1 kHz stereo `f32` instrumental samples into `pcm` chunk by chunk.
#[allow(clippy::too_many_arguments)]
pub fn separate_vocals(
    http: &reqwest::Client,
    data_dir: &Path,
    track_id: &str,
    shared: &Arc<Shared>,
    start_pos: std::time::Duration,
    cancel: &AtomicBool,
    progress: &Progress,
    pcm: &StreamingPcm,
) -> Result<()> {
    let res = separate_vocals_inner(http, data_dir, track_id, shared, start_pos, cancel, progress, pcm);
    if res.is_err() {
        pcm.fail();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn separate_vocals_inner(
    http: &reqwest::Client,
    data_dir: &Path,
    track_id: &str,
    shared: &Arc<Shared>,
    start_pos: std::time::Duration,
    cancel: &AtomicBool,
    progress: &Progress,
    pcm: &StreamingPcm,
) -> Result<()> {
    pcm.set_fallback(shared.clone());
    if load_cached_pcm(data_dir, track_id, pcm) {
        log::info!("karaoke: loaded cached instrumental for {track_id}");
        progress.set(Stage::Separating, 100);
        return Ok(());
    }

    let model = ensure_model(http, data_dir, cancel, progress)?;
    if cancel.load(Ordering::Relaxed) {
        bail!("canceled");
    }

    progress.set(Stage::Loading, 0);
    let (session, params) = load_session(&model)?;
    if cancel.load(Ordering::Relaxed) {
        bail!("canceled");
    }

    progress.set(Stage::Separating, 0);
    let (decoder, start_frame) = StreamingDecoder::open(shared, start_pos, None)?;
    pcm.set_start_frame(start_frame);
    if decoder.est_total_frames > 0 {
        pcm.set_total_frames(decoder.est_total_frames);
    }
    let est_total = decoder.est_total_frames;

    run_mdx_net(&session, params, decoder, start_frame, est_total, cancel, Some(progress), pcm)?;

    // If playback started mid-track, backfill [0 .. start_frame] in the background so seeking
    // backwards and the cached track cover the full song seamlessly.
    if start_frame > 0
        && !cancel.load(Ordering::Relaxed)
        && let Ok((prefix_dec, _)) = StreamingDecoder::open(shared, std::time::Duration::ZERO, Some(start_frame))
    {
        let prefix_pcm = StreamingPcm::new();
        if run_mdx_net(&session, params, prefix_dec, 0, est_total, cancel, None, &prefix_pcm).is_ok() {
            let prefix = prefix_pcm.take_samples();
            pcm.prepend_interleaved(&prefix);
        }
    }
    pcm.finish();
    if !cancel.load(Ordering::Relaxed) && pcm.start_frame() == 0 {
        save_cached_pcm(data_dir, track_id, pcm);
    }
    progress.set(Stage::Separating, 100);
    Ok(())
}

fn cache_path(data_dir: &Path, track_id: &str) -> PathBuf {
    let safe: String = track_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    data_dir.join(CACHE_DIR).join(format!("{safe}.kpc"))
}

fn load_cached_pcm(data_dir: &Path, track_id: &str, pcm: &StreamingPcm) -> bool {
    use std::io::Read;
    if track_id.is_empty() {
        return false;
    }
    let path = cache_path(data_dir, track_id);
    let Ok(mut file) = std::fs::File::open(&path) else { return false };
    let mut header = [0u8; 16];
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    if &header[0..4] != CACHE_MAGIC {
        return false;
    }
    let rate = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let channels = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let sample_count = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    if rate != TARGET_RATE || channels != 2 || sample_count == 0 || !sample_count.is_multiple_of(2) {
        return false;
    }
    let mut raw = vec![0u8; sample_count * 2];
    if file.read_exact(&mut raw).is_err() {
        return false;
    }
    let samples: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f32::from(i16::from_le_bytes(c)) / 32767.0)
        .collect();
    pcm.set_start_frame(0);
    pcm.set_total_frames(samples.len() / 2);
    pcm.push_interleaved(&samples);
    pcm.finish();
    true
}

fn save_cached_pcm(data_dir: &Path, track_id: &str, pcm: &StreamingPcm) {
    if track_id.is_empty() {
        return;
    }
    let samples = pcm.clone_samples();
    if samples.is_empty() || !samples.len().is_multiple_of(2) {
        return;
    }
    let path = cache_path(data_dir, track_id);
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let tmp = path.with_extension("kpc.part");
    let res = (|| -> std::io::Result<()> {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        writer.write_all(CACHE_MAGIC)?;
        writer.write_all(&TARGET_RATE.to_le_bytes())?;
        writer.write_all(&2u32.to_le_bytes())?;
        writer.write_all(&(samples.len() as u32).to_le_bytes())?;
        for &s in &samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer.write_all(&q.to_le_bytes())?;
        }
        writer.flush()?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    if std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    if let Some(dir) = path.parent() {
        prune_cache(dir, &path);
    }
}

fn prune_cache(dir: &Path, keep: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().is_none_or(|ext| ext != "kpc") {
                return None;
            }
            let meta = e.metadata().ok()?;
            let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((p, meta.len(), mtime))
        })
        .collect();
    entries.sort_by_key(|(_, _, t)| *t);
    let mut total_bytes: u64 = entries.iter().map(|(_, sz, _)| *sz).sum();
    let mut count = entries.len();
    for (p, sz, _) in entries {
        if total_bytes <= MAX_CACHE_BYTES && count <= MAX_CACHE_FILES {
            break;
        }
        if p == keep {
            continue;
        }
        if std::fs::remove_file(&p).is_ok() {
            total_bytes = total_bytes.saturating_sub(sz);
            count = count.saturating_sub(1);
        }
    }
}

/// Incremental planar 44.1 kHz stereo decoder that pulls and resamples continuously per chunk.
struct StreamingDecoder {
    dec: Option<stream::TrackDecoder>,
    channels: usize,
    src_rate: u32,
    est_total_frames: usize,
    max_frames: Option<usize>,
    raw_l: Vec<f32>,
    raw_r: Vec<f32>,
    raw_pos: f64,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    eof: bool,
}

impl StreamingDecoder {
    fn open(shared: &Arc<Shared>, start_pos: std::time::Duration, max_frames: Option<usize>) -> Result<(Self, usize)> {
        let mut dec = stream::decoder(shared.clone(), !start_pos.is_zero())?;
        let channels = dec.channels().get() as usize;
        let src_rate = dec.sample_rate().get();
        let est_total_frames = dec
            .total_duration()
            .map(|d| (d.as_secs_f64() * f64::from(TARGET_RATE)).round() as usize)
            .unwrap_or(0);
        let mut actual_start_frame = 0usize;
        if !start_pos.is_zero() && rodio::Source::try_seek(&mut dec, start_pos).is_ok() {
            actual_start_frame = (start_pos.as_secs_f64() * f64::from(TARGET_RATE)).round() as usize;
        }
        Ok((
            Self {
                dec: Some(dec),
                channels: channels.max(1),
                src_rate: src_rate.max(1),
                est_total_frames,
                max_frames,
                raw_l: Vec::new(),
                raw_r: Vec::new(),
                raw_pos: 0.0,
                buf_l: Vec::new(),
                buf_r: Vec::new(),
                eof: false,
            },
            actual_start_frame,
        ))
    }

    #[cfg(test)]
    fn from_vecs(left: Vec<f32>, right: Vec<f32>) -> Self {
        let len = left.len().min(right.len());
        Self {
            dec: None,
            channels: 2,
            src_rate: TARGET_RATE,
            est_total_frames: len,
            max_frames: None,
            raw_l: Vec::new(),
            raw_r: Vec::new(),
            raw_pos: 0.0,
            buf_l: left,
            buf_r: right,
            eof: true,
        }
    }

    fn len(&self) -> usize {
        self.buf_l.len().min(self.buf_r.len())
    }

    fn push_resampled(&mut self, batch_l: &[f32], batch_r: &[f32]) {
        if self.src_rate == TARGET_RATE {
            self.buf_l.extend_from_slice(batch_l);
            self.buf_r.extend_from_slice(batch_r);
            return;
        }
        self.raw_l.extend_from_slice(batch_l);
        self.raw_r.extend_from_slice(batch_r);
        let step = f64::from(self.src_rate) / f64::from(TARGET_RATE);
        while self.raw_pos + 1.0 < self.raw_l.len() as f64 {
            let idx = self.raw_pos.floor() as usize;
            let frac = (self.raw_pos - idx as f64) as f32;
            let al = self.raw_l[idx];
            let bl = self.raw_l[idx + 1];
            let ar = self.raw_r[idx];
            let br = self.raw_r[idx + 1];
            self.buf_l.push(al + (bl - al) * frac);
            self.buf_r.push(ar + (br - ar) * frac);
            self.raw_pos += step;
        }
        let drop = (self.raw_pos.floor() as usize).min(self.raw_l.len());
        if drop > 0 {
            self.raw_l.drain(..drop);
            self.raw_r.drain(..drop);
            self.raw_pos -= drop as f64;
        }
        if self.eof && !self.raw_l.is_empty() && self.raw_pos < self.raw_l.len() as f64 {
            self.buf_l.push(*self.raw_l.last().unwrap());
            self.buf_r.push(*self.raw_r.last().unwrap());
            self.raw_l.clear();
            self.raw_r.clear();
        }
    }

    fn fill_to(&mut self, needed_len: usize, cancel: &AtomicBool) -> Result<()> {
        const BATCH_FRAMES: usize = 4096;
        let needed_len = self.max_frames.map_or(needed_len, |m| needed_len.min(m));
        if self.dec.is_none() {
            self.eof = true;
            return Ok(());
        }
        let mut batch_l = Vec::with_capacity(BATCH_FRAMES);
        let mut batch_r = Vec::with_capacity(BATCH_FRAMES);
        let mut frame = Vec::with_capacity(self.channels);

        while !self.eof && self.buf_l.len().min(self.buf_r.len()) < needed_len {
            if cancel.load(Ordering::Relaxed) {
                bail!("canceled");
            }
            batch_l.clear();
            batch_r.clear();
            frame.clear();
            {
                let dec = self.dec.as_mut().unwrap();
                for _ in 0..(BATCH_FRAMES * self.channels) {
                    match dec.next() {
                        Some(sample) => {
                            frame.push(sample);
                            if frame.len() == self.channels {
                                let l = frame[0];
                                let r = if self.channels >= 2 { frame[1] } else { frame[0] };
                                batch_l.push(l);
                                batch_r.push(r);
                                frame.clear();
                            }
                        }
                        None => {
                            self.eof = true;
                            break;
                        }
                    }
                }
            }
            if batch_l.is_empty() && !self.eof {
                break;
            }
            self.push_resampled(&batch_l, &batch_r);
            if let Some(cap) = self.max_frames
                && self.len() >= cap
            {
                self.buf_l.truncate(cap);
                self.buf_r.truncate(cap);
                self.eof = true;
                break;
            }
        }
        Ok(())
    }
}

fn hann_window(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .map(|i| 0.5 * (1.0 - (TAU * i as f32 / n_fft as f32).cos()))
        .collect()
}

/// Run chunked STFT -> MDX-Net ONNX -> overlap-add iSTFT on an incremental stereo decoder,
/// committing finalized samples to `pcm` after each chunk.
#[allow(clippy::too_many_arguments)]
fn run_mdx_net(
    session: &Arc<Mutex<Session>>,
    params: ModelParams,
    mut decoder: StreamingDecoder,
    start_frame: usize,
    est_total_frames: usize,
    cancel: &AtomicBool,
    progress: Option<&Progress>,
    pcm: &StreamingPcm,
) -> Result<()> {
    let n_fft = params.n_fft;
    let dim_f = params.dim_f;
    let dim_t = params.dim_t;
    let hop = HOP_LENGTH;
    let chunk_size = hop * (dim_t - 1);

    let window = hann_window(n_fft);
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let c2r = planner.plan_fft_inverse(n_fft);

    let mut scratch_fwd = r2c.make_scratch_vec();
    let mut scratch_inv = c2r.make_scratch_vec();
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut ifft_in = c2r.make_input_vec();
    let mut ifft_out = c2r.make_output_vec();

    // Trim/pad to chunks of `chunk_size` with half-chunk overlap? Standard UVR uses
    // `chunk_size` steps with `trim = n_fft / 2` padding on each chunk.
    let pad = n_fft / 2;
    let mut out_l = Vec::new();
    let mut out_r = Vec::new();
    let mut norm = Vec::new();
    let mut chunk_l = vec![0.0f32; chunk_size];
    let mut chunk_r = vec![0.0f32; chunk_size];
    let mut chunk_w = vec![0.0f32; chunk_size];

    // Overlap-add step: advance by chunk_size / 2 (50% overlap) for artifact-free seams.
    let step = (chunk_size / 2).max(hop);
    let mut pos = 0usize;
    let mut committed = 0usize;
    let plane_stride = dim_f * dim_t;
    let mut tensor_buf = vec![0.0f32; 4 * plane_stride];

    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("canceled");
        }
        decoder.fill_to(pos + chunk_size + pad, cancel)?;
        let avail = decoder.len();
        if pos == 0 && avail == 0 {
            bail!("empty audio");
        }
        if pos >= avail {
            break;
        }
        let end = (pos + chunk_size).min(avail);
        let seg_len = end - pos;
        if out_l.len() < end {
            out_l.resize(end, 0.0);
            out_r.resize(end, 0.0);
            norm.resize(end, 0.0);
        }

        tensor_buf.fill(0.0);

        // Compute STFT for Left (channels 0, 1) and Right (channels 2, 3).
        for (ch, src) in [(0usize, decoder.buf_l.as_slice()), (1usize, decoder.buf_r.as_slice())] {
            for t in 0..dim_t {
                let center = pos as isize + (t * hop) as isize;
                let frame_start = center - pad as isize;
                for (i, dst) in fft_in.iter_mut().enumerate() {
                    let s_idx = frame_start + i as isize;
                    let sample = if s_idx >= 0 && (s_idx as usize) < avail {
                        src[s_idx as usize]
                    } else {
                        0.0
                    };
                    *dst = sample * window[i];
                }
                r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch_fwd)
                    .map_err(|e| anyhow::anyhow!("r2c fft: {e}"))?;

                let re_base = (ch * 2) * plane_stride;
                let im_base = (ch * 2 + 1) * plane_stride;
                for (f, &c) in fft_out.iter().enumerate().take(dim_f) {
                    let idx = f * dim_t + t;
                    tensor_buf[re_base + idx] = c.re;
                    tensor_buf[im_base + idx] = c.im;
                }
            }
        }

        // Run ONNX inference on `[1, 4, dim_f, dim_t]`.
        let input_tensor = Tensor::from_array(([1usize, 4, dim_f, dim_t], std::mem::take(&mut tensor_buf)))
            .map_err(|e| anyhow::anyhow!("ort tensor: {e}"))?;
        let out_data: Vec<f32> = {
            let mut sess = session.lock().unwrap();
            let outputs = sess
                .run(ort::inputs![input_tensor])
                .map_err(|e| anyhow::anyhow!("ort run: {e}"))?;
            let (_, slice) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("ort extract: {e}"))?;
            slice.to_vec()
        };
        tensor_buf = vec![0.0f32; 4 * plane_stride];

        // Inverse STFT + overlap-add for Left and Right instrumental stems.
        chunk_l.fill(0.0);
        chunk_r.fill(0.0);
        chunk_w.fill(0.0);
        let inv_scale = 1.0 / n_fft as f32;

        for (ch, dst_chunk) in [(0usize, &mut chunk_l), (1usize, &mut chunk_r)] {
            let re_base = (ch * 2) * plane_stride;
            let im_base = (ch * 2 + 1) * plane_stride;
            for t in 0..dim_t {
                ifft_in.fill(Default::default());
                for (f, dst) in ifft_in.iter_mut().enumerate().take(dim_f) {
                    let idx = f * dim_t + t;
                    let re = out_data[re_base + idx];
                    let im = if f == 0 { 0.0 } else { out_data[im_base + idx] };
                    *dst = realfft::num_complex::Complex32::new(re, im);
                }
                c2r.process_with_scratch(&mut ifft_in, &mut ifft_out, &mut scratch_inv)
                    .map_err(|e| anyhow::anyhow!("c2r fft: {e}"))?;

                let center = (t * hop) as isize;
                let frame_start = center - pad as isize;
                for (i, &val) in ifft_out.iter().enumerate() {
                    let c_idx = frame_start + i as isize;
                    if c_idx >= 0 && (c_idx as usize) < chunk_size {
                        let u = c_idx as usize;
                        let w = window[i];
                        dst_chunk[u] += val * inv_scale * w;
                        if ch == 0 {
                            chunk_w[u] += w * w;
                        }
                    }
                }
            }
        }

        let is_last = decoder.eof && end == avail;
        for i in 0..seg_len {
            let w_cola = chunk_w[i].max(1e-8);
            // Triangular fade at chunk edges when overlapping.
            let blend = if !(decoder.eof && pos + step >= avail) && pos > 0 {
                let half = (chunk_size / 2).max(1) as f32;
                if i < chunk_size / 2 {
                    i as f32 / half
                } else {
                    1.0 - (i - chunk_size / 2) as f32 / half
                }
            } else {
                1.0
            }
            .clamp(0.05, 1.0);
            out_l[pos + i] += (chunk_l[i] / w_cola) * blend;
            out_r[pos + i] += (chunk_r[i] / w_cola) * blend;
            norm[pos + i] += blend;
        }

        // Commit finalized samples up to `safe_end` (unaffected by future overlapping chunks).
        let safe_end = if is_last {
            end
        } else {
            (pos + step).min(end)
        };
        if safe_end > committed {
            let mut chunk_interleaved = Vec::with_capacity((safe_end - committed) * 2);
            for i in committed..safe_end {
                let d = norm[i].max(1e-8);
                chunk_interleaved.push((out_l[i] / d).clamp(-1.0, 1.0));
                chunk_interleaved.push((out_r[i] / d).clamp(-1.0, 1.0));
            }
            pcm.push_interleaved(&chunk_interleaved);
            committed = safe_end;
        }

        if let Some(progress) = progress {
            let remaining = est_total_frames.saturating_sub(start_frame);
            let pct = if remaining > 0 {
                ((safe_end as u64 * 100) / remaining as u64).min(99) as u8
            } else {
                50
            };
            progress.set(Stage::Separating, pct);
        }

        if is_last {
            break;
        }
        pos += step;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_resampler_is_continuous_across_batches() {
        let src: Vec<f32> = (0..48_000).map(|i| (TAU * 440.0 * i as f32 / 48_000.0).sin() * 0.5).collect();
        let mut dec = StreamingDecoder {
            dec: None,
            channels: 2,
            src_rate: 48_000,
            est_total_frames: 44_100,
            max_frames: None,
            raw_l: Vec::new(),
            raw_r: Vec::new(),
            raw_pos: 0.0,
            buf_l: Vec::new(),
            buf_r: Vec::new(),
            eof: false,
        };
        let chunks: Vec<&[f32]> = src.chunks(4096).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx + 1 == chunks.len() {
                dec.eof = true;
            }
            dec.push_resampled(chunk, chunk);
        }
        assert!((dec.len() as isize - 44_100).abs() <= 2);
        let max_delta = dec.buf_l.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        let ideal_delta = 0.5 * (TAU * 440.0 / 44_100.0);
        assert!(max_delta <= ideal_delta * 1.02, "max_delta={max_delta} exceeded ideal={ideal_delta}");
    }

    #[test]
    fn streaming_pcm_prepend_preserves_timeline() {
        let pcm = StreamingPcm::new();
        pcm.set_start_frame(2);
        pcm.push_interleaved(&[10.0, 11.0, 20.0, 21.0]);
        let mut block = Vec::new();
        assert!(pcm.read_block(4, &mut block, 4));
        assert_eq!(block, [10.0, 11.0, 20.0, 21.0]);

        pcm.prepend_interleaved(&[1.0, 2.0, 3.0, 4.0]);
        pcm.finish();
        assert_eq!(pcm.start_frame(), 0);
        assert!(pcm.read_block(4, &mut block, 4));
        assert_eq!(block, [10.0, 11.0, 20.0, 21.0]);
        assert!(pcm.read_block(0, &mut block, 8));
        assert_eq!(block, [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 20.0, 21.0]);
    }

    #[test]
    fn disk_cache_round_trip() {
        let dir = std::env::temp_dir().join(format!("ytm-rs-kcache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let pcm_out = StreamingPcm::new();
        pcm_out.set_start_frame(0);
        pcm_out.set_total_frames(4);
        pcm_out.push_interleaved(&[0.5, -0.5, 0.25, -0.25, 0.0, 0.75, -0.75, 0.1]);
        pcm_out.finish();
        save_cached_pcm(&dir, "test_track_1", &pcm_out);

        let pcm_in = StreamingPcm::new();
        assert!(load_cached_pcm(&dir, "test_track_1", &pcm_in));
        assert!(pcm_in.is_finished());
        let mut got = Vec::new();
        assert!(pcm_in.read_block(0, &mut got, 16));
        assert_eq!(got.len(), 8);
        assert!((got[0] - 0.5).abs() < 1e-3);
        assert!((got[1] + 0.5).abs() < 1e-3);
        assert!((got[7] - 0.1).abs() < 1e-3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_download_and_inference_smoke_when_cached() {
        let path = Path::new("/tmp/UVR-MDX-NET-Inst_HQ_3.onnx");
        if !path.is_file() {
            return;
        }
        let (sess, params) = load_session(path).expect("load cached HQ3 onnx model");
        assert!(params.dim_f > 0 && params.dim_t > 0);
        let left: Vec<f32> = (0..44_100).map(|i| (TAU * 440.0 * i as f32 / 44_100.0).sin() * 0.2).collect();
        let right = left.clone();
        let cancel = AtomicBool::new(false);
        let progress = Progress::default();
        let pcm = StreamingPcm::new();
        let expected_len = left.len();
        let decoder = StreamingDecoder::from_vecs(left, right);
        run_mdx_net(&sess, params, decoder, 0, expected_len, &cancel, Some(&progress), &pcm).expect("run mdx-net");
        pcm.finish();
        assert_eq!(pcm.ready_end_frames(), expected_len);
    }
}
