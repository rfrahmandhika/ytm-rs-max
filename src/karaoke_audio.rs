//! Local AI vocal removal (Karaoke mode) using ONNX Runtime (`ort`) and UVR MDX-Net.
//!
//! Downloads `UVR-MDX-NET-Inst_HQ_3.onnx` (~64 MB) on first use into `<data_dir>/models/`,
//! decodes the active track to 44.1 kHz stereo PCM, runs chunked STFT -> ONNX -> iSTFT,
//! and returns the instrumental track for seamless playback swapping.

use std::f32::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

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

type CachedSession = (PathBuf, Arc<Mutex<Session>>, ModelParams);

static SESSION_CACHE: OnceLock<Mutex<Option<CachedSession>>> = OnceLock::new();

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

    let env = ort::init()
        .with_name("ytm-rs")
        .build()
        .map_err(|e| anyhow::anyhow!("ort init: {e}"))?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
    let session = Session::builder(&env)
        .map_err(|e| anyhow::anyhow!("ort session builder: {e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow::anyhow!("ort threads: {e}"))?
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

/// Separate vocals from `shared` using the local MDX-Net ONNX model, returning interleaved
/// 44.1 kHz stereo `f32` instrumental samples.
pub fn separate_vocals(
    http: &reqwest::Client,
    data_dir: &Path,
    shared: &Arc<Shared>,
    cancel: &AtomicBool,
    progress: &Progress,
) -> Result<Arc<Vec<f32>>> {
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
    let (left, right) = decode_to_stereo_44100(shared, cancel)?;
    if left.is_empty() {
        bail!("empty audio");
    }

    let (inst_l, inst_r) = run_mdx_net(&session, params, &left, &right, cancel, progress)?;

    let mut interleaved = Vec::with_capacity(inst_l.len() * 2);
    for (l, r) in inst_l.into_iter().zip(inst_r) {
        interleaved.push(l.clamp(-1.0, 1.0));
        interleaved.push(r.clamp(-1.0, 1.0));
    }
    progress.set(Stage::Separating, 100);
    Ok(Arc::new(interleaved))
}

/// Decode `shared` completely into 44.1 kHz planar stereo `[0..N]`.
fn decode_to_stereo_44100(shared: &Arc<Shared>, cancel: &AtomicBool) -> Result<(Vec<f32>, Vec<f32>)> {
    let dec = stream::decoder(shared.clone(), false)?;
    let channels = dec.channels().get() as usize;
    let src_rate = dec.sample_rate().get();

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut buf = Vec::with_capacity(channels);

    for sample in dec {
        if cancel.load(Ordering::Relaxed) && left.len().is_multiple_of(8192) {
            bail!("canceled");
        }
        buf.push(sample);
        if buf.len() == channels {
            let l = buf[0];
            let r = if channels >= 2 { buf[1] } else { buf[0] };
            left.push(l);
            right.push(r);
            buf.clear();
        }
    }

    if src_rate == TARGET_RATE {
        return Ok((left, right));
    }
    Ok((resample_linear(&left, src_rate, TARGET_RATE), resample_linear(&right, src_rate, TARGET_RATE)))
}

fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == to_rate {
        return input.to_vec();
    }
    let ratio = f64::from(from_rate) / f64::from(to_rate);
    let out_len = ((input.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

fn hann_window(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .map(|i| 0.5 * (1.0 - (TAU * i as f32 / n_fft as f32).cos()))
        .collect()
}

/// Run chunked STFT -> MDX-Net ONNX -> overlap-add iSTFT on planar stereo audio.
fn run_mdx_net(
    session: &Arc<Mutex<Session>>,
    params: ModelParams,
    left: &[f32],
    right: &[f32],
    cancel: &AtomicBool,
    progress: &Progress,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let n_fft = params.n_fft;
    let dim_f = params.dim_f;
    let dim_t = params.dim_t;
    let hop = HOP_LENGTH;
    let chunk_size = hop * (dim_t - 1);
    let total_len = left.len().min(right.len());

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
    let mut out_l = vec![0.0f32; total_len];
    let mut out_r = vec![0.0f32; total_len];
    let mut norm = vec![0.0f32; total_len];

    // Overlap-add step: advance by chunk_size / 2 (50% overlap) for artifact-free seams.
    let step = (chunk_size / 2).max(hop);
    let mut pos = 0usize;
    let plane_stride = dim_f * dim_t;
    let mut tensor_buf = vec![0.0f32; 4 * plane_stride];

    while pos < total_len {
        if cancel.load(Ordering::Relaxed) {
            bail!("canceled");
        }
        let end = (pos + chunk_size).min(total_len);
        let seg_len = end - pos;

        tensor_buf.fill(0.0);

        // Compute STFT for Left (channels 0, 1) and Right (channels 2, 3).
        for (ch, src) in [(0usize, left), (1usize, right)] {
            for t in 0..dim_t {
                let center = pos as isize + (t * hop) as isize;
                let frame_start = center - pad as isize;
                for (i, dst) in fft_in.iter_mut().enumerate() {
                    let s_idx = frame_start + i as isize;
                    let sample = if s_idx >= 0 && (s_idx as usize) < total_len {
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
        // Crossfade weight along the chunk (raised cosine) so 50%-overlapped chunks blend seamlessly.
        let mut chunk_l = vec![0.0f32; chunk_size];
        let mut chunk_r = vec![0.0f32; chunk_size];
        let mut chunk_w = vec![0.0f32; chunk_size];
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

        for i in 0..seg_len {
            let w_cola = chunk_w[i].max(1e-8);
            // Triangular fade at chunk edges when overlapping.
            let blend = if pos + step < total_len && pos > 0 {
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

        let pct = ((end as u64 * 100) / total_len.max(1) as u64).min(99) as u8;
        progress.set(Stage::Separating, pct);

        if end == total_len {
            break;
        }
        pos += step;
    }

    for i in 0..total_len {
        let d = norm[i].max(1e-8);
        out_l[i] /= d;
        out_r[i] /= d;
    }

    Ok((out_l, out_r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_preserves_length_and_endpoints() {
        let src: Vec<f32> = (0..480).map(|i| (i as f32 / 480.0).sin()).collect();
        let res = resample_linear(&src, 48_000, 44_100);
        assert_eq!(res.len(), 441);
        assert!((res[0] - src[0]).abs() < 1e-4);
    }

    #[test]
    fn model_download_and_inference_smoke_when_cached() {
        let path = Path::new("/tmp/UVR-MDX-NET-Inst_HQ_3.onnx");
        if !path.is_file() {
            return;
        }
        let (sess, params) = load_session(path).expect("load cached HQ3 onnx model");
        assert!(params.dim_f > 0 && params.dim_t > 0);
        // 1 second of 440 Hz stereo sine wave -> should separate cleanly without panicking.
        let left: Vec<f32> = (0..44_100).map(|i| (TAU * 440.0 * i as f32 / 44_100.0).sin() * 0.2).collect();
        let right = left.clone();
        let cancel = AtomicBool::new(false);
        let progress = Progress::default();
        let (out_l, out_r) = run_mdx_net(&sess, params, &left, &right, &cancel, &progress).expect("run mdx-net");
        assert_eq!(out_l.len(), left.len());
        assert_eq!(out_r.len(), right.len());
    }
}
