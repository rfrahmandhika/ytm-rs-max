//! UI state machine for the 16:9 lyrics video recorder.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};

use super::{App, NpTab};
use crate::audio::AudioCmd;
use crate::recorder::{self, FrameMsg, Mode, OUT_FPS, Outcome};
use crate::stream::Shared;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Idle,
    Preparing,
    Recording,
    CapturingThumbnail,
    ThumbnailOnly,
    Finalizing,
}

struct SavedState {
    np_open: bool,
    np_tab: NpTab,
    was_playing: bool,
    stop_at_end: bool,
}

pub(super) struct Session {
    phase: Phase,
    mode: Mode,
    track_id: String,
    duration_secs: f64,
    started_prep_at: f64,
    resumed_from_prep: bool,
    shared: Option<Arc<Shared>>,
    saved: Option<SavedState>,
    output_path: Option<std::path::PathBuf>,
    /// Virtual clock for `Mode::Fast`.
    frame_idx: u64,
    virtual_pos: f64,
    virtual_now: f64,
    /// Updated from the screenshot callback once a frame is cropped and queued.
    completed_frames: Arc<AtomicU64>,
    awaiting_shot: Arc<AtomicBool>,
    locked_size: Arc<Mutex<Option<(u32, u32)>>>,
    last_shot_at: f64,
    thumb_warmup: u8,
    thumb_shot_requested: bool,
    thumb_captured: Arc<AtomicBool>,
    thumb_started_at: f64,
    thumb_result: Option<Result<std::path::PathBuf, String>>,
    thumb_done_rx: Option<Receiver<Result<std::path::PathBuf, String>>>,
    video_outcome: Option<Outcome>,
    pub(super) watermark_motion: recorder::WatermarkMotion,
    tx: Option<Sender<FrameMsg>>,
    done_rx: Option<Receiver<Outcome>>,
}

impl Default for Session {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            mode: Mode::Realtime,
            track_id: String::new(),
            duration_secs: 0.0,
            started_prep_at: 0.0,
            resumed_from_prep: false,
            shared: None,
            saved: None,
            output_path: None,
            frame_idx: 0,
            virtual_pos: 0.0,
            virtual_now: 0.0,
            completed_frames: Arc::new(AtomicU64::new(0)),
            awaiting_shot: Arc::new(AtomicBool::new(false)),
            locked_size: Arc::new(Mutex::new(None)),
            last_shot_at: -1.0,
            thumb_warmup: 0,
            thumb_shot_requested: false,
            thumb_captured: Arc::new(AtomicBool::new(false)),
            thumb_started_at: 0.0,
            thumb_result: None,
            thumb_done_rx: None,
            video_outcome: None,
            watermark_motion: recorder::WatermarkMotion::default(),
            tx: None,
            done_rx: None,
        }
    }
}

impl Session {
    /// Whether the clean 16:9 recording or thumbnail view should take over the window.
    pub(super) fn active(&self) -> bool {
        matches!(self.phase, Phase::Preparing | Phase::Recording | Phase::CapturingThumbnail | Phase::ThumbnailOnly)
    }

    pub(super) fn is_recording(&self) -> bool {
        self.phase == Phase::Recording
    }

    pub(super) fn is_thumbnail(&self) -> bool {
        matches!(self.phase, Phase::CapturingThumbnail | Phase::ThumbnailOnly)
    }

    pub(super) fn is_fast(&self) -> bool {
        self.active() && self.mode == Mode::Fast && !matches!(self.phase, Phase::ThumbnailOnly)
    }

    /// Virtual playback position (seconds) in Fast mode; `None` in Real-time mode.
    pub(super) fn virtual_pos(&self) -> Option<f64> {
        self.is_fast().then_some(self.virtual_pos)
    }

    /// Clock (`now`) used by lyrics and backdrop animations during recording.
    pub(super) fn anim_now(&self, real_now: f64) -> f64 {
        if self.is_fast() { self.virtual_now } else { real_now }
    }

    /// Window title override while recording or finalizing.
    pub(super) fn title_hint(&self, real_pos: f64, total: f64) -> Option<String> {
        match self.phase {
            Phase::Idle | Phase::ThumbnailOnly => None,
            Phase::Preparing => Some(crate::tr!("record-title-preparing").to_owned()),
            Phase::Recording => {
                let pos = if self.mode == Mode::Fast { self.virtual_pos } else { real_pos };
                let dur = if self.duration_secs > 0.0 { self.duration_secs } else { total };
                let pct = if dur > 0.0 { ((pos / dur).clamp(0.0, 1.0) * 100.0).round() as u32 } else { 0 };
                Some(crate::tr!("record-title-progress", percent = pct))
            }
            Phase::CapturingThumbnail | Phase::Finalizing => Some(crate::tr!("record-title-finalizing").to_owned()),
        }
    }
}

/// Start recording the currently playing song from the beginning.
pub(super) fn start(app: &mut App, ctx: &egui::Context, mode_override: Option<Mode>) {
    if app.recorder.phase != Phase::Idle {
        return;
    }
    if !recorder::ffmpeg_available() {
        app.toast(crate::tr!("record-ffmpeg-missing"));
        return;
    }
    let Some(track) = app.current().cloned() else {
        app.toast(crate::tr!("record-nothing-playing"));
        return;
    };
    let mode = mode_override.unwrap_or_else(recorder::mode);
    let now = ctx.input(|i| i.time);
    let duration_secs = app
        .audio
        .status
        .duration()
        .map_or(f64::from(track.duration.unwrap_or(0)), |d| d.as_secs_f64());
    if mode == Mode::Fast && duration_secs <= 0.0 {
        app.toast(crate::tr!("record-unknown-duration"));
        return;
    }

    let artist = track.artist_line();
    let out = recorder::output_path(&recorder::folder(), &artist, &track.title);
    let (tx, done_rx) = recorder::spawn(out.clone(), mode);

    let saved = SavedState {
        np_open: app.np_open,
        np_tab: app.np_tab,
        was_playing: app.playing(),
        stop_at_end: app.audio.status.stop_at_end.load(Ordering::Relaxed),
    };

    app.np_open = true;
    app.np_tab = NpTab::Lyrics;
    app.ab_loop = None;
    app.seek_drag = None;
    app.toast = None;
    app.lyric_clock = Default::default();
    app.audio.status.stop_at_end.store(true, Ordering::Relaxed);

    let shared = app.audio.status.current_shared();
    let mut pre_resumed = false;
    match mode {
        Mode::Realtime => {
            // If MDX-Net is running from a mid-song offset, restart it from 0:00 to match the recording.
            let mdx_needs_prep = app.karaoke_model == crate::karaoke_audio::KaraokeModel::MdxNet
                && !app.karaoke_active.as_ref().is_some_and(|(id, g)| *id == track.id && *g == app.generation);
            if app.karaoke_model == crate::karaoke_audio::KaraokeModel::MdxNet
                && !app.karaoke_cache.as_ref().is_some_and(|(id, _)| *id == track.id)
                && app.karaoke_busy.as_ref().is_some_and(|j| j.pcm.start_frame() > 0)
                && let Some(job) = app.karaoke_busy.take()
            {
                job.cancel.store(true, Ordering::Relaxed);
            }
            if app.resume_at.is_some() {
                app.resume_at = None;
                app.play_current();
            } else {
                app.audio.send(AudioCmd::Seek(Duration::ZERO));
                if mdx_needs_prep {
                    if app.playing() {
                        app.audio.send(AudioCmd::Pause);
                    }
                } else {
                    if !app.playing() {
                        app.audio.send(AudioCmd::Resume);
                    }
                    pre_resumed = true;
                }
            }
        }
        Mode::Fast => {
            if app.karaoke_model == crate::karaoke_audio::KaraokeModel::MdxNet
                && !app.karaoke_cache.as_ref().is_some_and(|(id, _)| *id == track.id)
                && app.karaoke_busy.as_ref().is_some_and(|j| j.pcm.start_frame() > 0)
                && let Some(job) = app.karaoke_busy.take()
            {
                job.cancel.store(true, Ordering::Relaxed);
            }
            if app.playing() {
                app.audio.send(AudioCmd::Pause);
            }
        }
    }

    app.recorder = Session {
        phase: Phase::Preparing,
        mode,
        track_id: track.id,
        duration_secs,
        started_prep_at: now,
        resumed_from_prep: pre_resumed,
        shared,
        saved: Some(saved),
        output_path: Some(out),
        frame_idx: 0,
        virtual_pos: 0.0,
        virtual_now: now,
        completed_frames: Arc::new(AtomicU64::new(0)),
        awaiting_shot: Arc::new(AtomicBool::new(false)),
        locked_size: Arc::new(Mutex::new(None)),
        last_shot_at: -1.0,
        thumb_warmup: 0,
        thumb_shot_requested: false,
        thumb_captured: Arc::new(AtomicBool::new(false)),
        thumb_started_at: 0.0,
        thumb_result: None,
        thumb_done_rx: None,
        video_outcome: None,
        watermark_motion: recorder::WatermarkMotion::default(),
        tx: Some(tx),
        done_rx: Some(done_rx),
    };
    ctx.request_repaint();
}

/// Export a standalone 1920x1080 Apple-style thumbnail for the current track without needing ffmpeg or Python.
pub(super) fn export_thumbnail_now(app: &mut App, ctx: &egui::Context) {
    if app.recorder.phase != Phase::Idle {
        return;
    }
    let Some(track) = app.current().cloned() else {
        app.toast(crate::tr!("record-nothing-playing"));
        return;
    };
    let artist = track.artist_line();
    let out = recorder::thumbnail_output_path(&recorder::folder(), &artist, &track.title);
    let saved = SavedState {
        np_open: app.np_open,
        np_tab: app.np_tab,
        was_playing: app.playing(),
        stop_at_end: app.audio.status.stop_at_end.load(Ordering::Relaxed),
    };
    app.np_open = true;
    app.np_tab = NpTab::Lyrics;
    app.toast = None;

    app.recorder = Session {
        phase: Phase::ThumbnailOnly,
        mode: Mode::Realtime,
        track_id: track.id,
        saved: Some(saved),
        output_path: Some(out),
        thumb_warmup: 3,
        thumb_started_at: ctx.input(|i| i.time),
        ..Session::default()
    };
    ctx.request_repaint();
}

fn restore_saved(app: &mut App) {
    if let Some(saved) = app.recorder.saved.take() {
        app.np_open = saved.np_open;
        app.np_tab = saved.np_tab;
        if app.recorder.phase != Phase::ThumbnailOnly {
            app.audio.status.stop_at_end.store(saved.stop_at_end, Ordering::Relaxed);
            if app.recorder.mode == Mode::Fast && saved.was_playing {
                app.audio.send(AudioCmd::Resume);
            }
        }
    }
}

/// Stop the active recording (`cancel = true` discards the file; `false` finalizes & muxes audio).
pub(super) fn finish(app: &mut App, ctx: &egui::Context, cancel: bool) {
    if !app.recorder.active() {
        return;
    }
    if app.recorder.phase == Phase::ThumbnailOnly {
        restore_saved(app);
        app.recorder = Session::default();
        ctx.request_repaint();
        return;
    }
    if app.recorder.phase == Phase::CapturingThumbnail {
        if cancel {
            restore_saved(app);
            app.recorder.phase = Phase::Finalizing;
        }
        ctx.request_repaint();
        return;
    }
    let shared = app.recorder.shared.take().or_else(|| app.audio.status.current_shared());
    let karaoke = if cancel {
        recorder::KaraokeAudio::Off
    } else {
        match app.karaoke_model {
            crate::karaoke_audio::KaraokeModel::Off => recorder::KaraokeAudio::Off,
            crate::karaoke_audio::KaraokeModel::Dsp => recorder::KaraokeAudio::Dsp,
            crate::karaoke_audio::KaraokeModel::MdxNet => {
                let track_id = &app.recorder.track_id;
                if let Some((cached_id, pcm)) = &app.karaoke_cache
                    && cached_id == track_id
                {
                    recorder::KaraokeAudio::MdxNet(pcm.clone())
                } else if let Some(job) = &app.karaoke_busy
                    && &job.track_id == track_id
                {
                    recorder::KaraokeAudio::MdxNet(job.pcm.clone())
                } else {
                    recorder::KaraokeAudio::Off
                }
            }
        }
    };
    let mic_audio = if cancel {
        let _ = crate::karaoke_mic::stop_recording();
        None
    } else {
        crate::karaoke_mic::stop_recording()
    };
    if let Some(tx) = app.recorder.tx.take() {
        let _ = tx.send(FrameMsg::Finish { shared, karaoke, mic_audio, cancel });
    }
    if !cancel && app.recorder.output_path.is_some() && recorder::thumbnail_config().auto_export {
        app.recorder.phase = Phase::CapturingThumbnail;
        app.recorder.thumb_warmup = 3;
        app.recorder.thumb_shot_requested = false;
        app.recorder.thumb_captured.store(false, Ordering::Release);
        app.recorder.thumb_started_at = ctx.input(|i| i.time);
    } else {
        restore_saved(app);
        app.recorder.phase = Phase::Finalizing;
    }
    ctx.request_repaint();
}

/// Per-frame state update, called from `App::logic`.
pub(super) fn tick(app: &mut App, ctx: &egui::Context, now: f64) {
    match app.recorder.phase {
        Phase::Idle => {}
        Phase::CapturingThumbnail | Phase::ThumbnailOnly => {
            let captured = app.recorder.thumb_captured.load(Ordering::Acquire);
            let timed_out = (now - app.recorder.thumb_started_at) > 4.0;
            if captured || timed_out {
                restore_saved(app);
                app.recorder.phase = Phase::Finalizing;
                ctx.request_repaint();
            } else {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }
        Phase::Finalizing => {
            if app.recorder.thumb_result.is_none()
                && let Some(trx) = &app.recorder.thumb_done_rx
                && let Ok(res) = trx.try_recv()
            {
                app.recorder.thumb_result = Some(res);
                app.recorder.thumb_done_rx = None;
            }
            if app.recorder.video_outcome.is_none()
                && let Some(rx) = &app.recorder.done_rx
            {
                match rx.try_recv() {
                    Ok(outcome) => {
                        app.recorder.video_outcome = Some(outcome);
                        app.recorder.done_rx = None;
                    }
                    Err(crossbeam_channel::TryRecvError::Empty) => {}
                    Err(crossbeam_channel::TryRecvError::Disconnected) => {
                        app.recorder.done_rx = None;
                    }
                }
            }

            if app.recorder.video_outcome.is_some() {
                // Wait briefly if the background PNG thread is still finishing encoding.
                if app.recorder.thumb_done_rx.is_some() {
                    ctx.request_repaint_after(Duration::from_millis(30));
                    return;
                }
                let outcome = app.recorder.video_outcome.take().unwrap();
                let has_thumb = app.recorder.thumb_result.as_ref().is_some_and(Result::is_ok);
                app.recorder = Session::default();
                match outcome {
                    Outcome::Saved(path) => {
                        let name = path.file_name().map_or_else(|| path.display().to_string(), |s| s.to_string_lossy().into_owned());
                        if has_thumb {
                            app.toast(crate::tr!("record-saved-with-thumb", file = name));
                        } else {
                            app.toast(crate::tr!("record-saved", file = name));
                        }
                    }
                    Outcome::Canceled => app.toast(crate::tr!("record-canceled")),
                    Outcome::Failed(err) => app.toast(crate::tr!("record-failed", error = err)),
                }
            } else if app.recorder.done_rx.is_some() || app.recorder.thumb_done_rx.is_some() {
                ctx.request_repaint_after(Duration::from_millis(80));
            } else if let Some(res) = app.recorder.thumb_result.take() {
                app.recorder = Session::default();
                match res {
                    Ok(path) => {
                        let name = path.file_name().map_or_else(|| path.display().to_string(), |s| s.to_string_lossy().into_owned());
                        app.toast(crate::tr!("record-thumbnail-saved", file = name));
                    }
                    Err(err) => {
                        app.toast(crate::tr!("record-thumbnail-failed", error = err));
                    }
                }
            } else {
                app.recorder = Session::default();
            }
        }
        Phase::Preparing => {
            // Abort if the track disappeared or changed unexpectedly.
            if app.current().is_none_or(|t| t.id != app.recorder.track_id) {
                finish(app, ctx, true);
                return;
            }
            // Refresh shared audio handle if it just became available.
            if app.recorder.shared.is_none() {
                app.recorder.shared = app.audio.status.current_shared();
            }
            if let Some(d) = app.audio.status.duration()
                && d.as_secs_f64() > 0.0
            {
                app.recorder.duration_secs = d.as_secs_f64();
            }
            let waited = now - app.recorder.started_prep_at;
            let ready = match app.recorder.mode {
                Mode::Realtime => {
                    let mdx_ready = app.karaoke_model != crate::karaoke_audio::KaraokeModel::MdxNet
                        || app.karaoke_active.as_ref().is_some_and(|(id, g)| *id == app.recorder.track_id && *g == app.generation)
                        || (app.karaoke_busy.is_none() && app.recorder.shared.is_none() && waited > 3.0)
                        || (app.karaoke_busy.is_none() && waited > 45.0)
                        || waited > 60.0;
                    if mdx_ready && !app.recorder.resumed_from_prep && !app.buffering {
                        app.recorder.resumed_from_prep = true;
                        app.audio.send(AudioCmd::Seek(Duration::ZERO));
                        if !app.playing() {
                            app.audio.send(AudioCmd::Resume);
                        }
                    }
                    let pos = app.audio.status.position_smooth().as_secs_f64();
                    (mdx_ready && app.recorder.resumed_from_prep && app.playing() && !app.buffering && pos < 1.0)
                        || waited > 62.0
                }
                Mode::Fast => {
                    app.recorder.shared.as_ref().is_none_or(|s| s.is_complete()) || waited > 15.0
                }
            };
            if ready {
                app.recorder.phase = Phase::Recording;
                app.recorder.last_shot_at = -1.0;
                app.recorder.virtual_now = now;
                app.recorder.virtual_pos = 0.0;
                app.recorder.frame_idx = 0;
                app.recorder.completed_frames.store(0, Ordering::Relaxed);
                app.lyric_clock = Default::default();
                if app.recorder.mode == Mode::Realtime {
                    crate::karaoke_mic::start_recording();
                }
            }
            ctx.request_repaint();
        }
        Phase::Recording => {
            if app.current().is_none_or(|t| t.id != app.recorder.track_id) {
                finish(app, ctx, false);
                return;
            }
            if app.recorder.shared.is_none() {
                app.recorder.shared = app.audio.status.current_shared();
            }
            if app.recorder.mode == Mode::Fast {
                let done = app.recorder.completed_frames.load(Ordering::Acquire);
                if done > app.recorder.frame_idx {
                    let step = done - app.recorder.frame_idx;
                    let dt = step as f64 / f64::from(OUT_FPS);
                    app.recorder.frame_idx = done;
                    app.recorder.virtual_pos = done as f64 / f64::from(OUT_FPS);
                    app.recorder.virtual_now += dt;
                    // Keep the animated backdrop moving at natural 60 fps speed.
                    app.bg_time += dt * f64::from(app.look().background.speed * app.bg_speed);
                    app.layer_time += dt * f64::from(app.bg_speed);
                }
                if app.recorder.duration_secs > 0.0 && app.recorder.virtual_pos >= app.recorder.duration_secs {
                    finish(app, ctx, false);
                    return;
                }
                ctx.request_repaint();
            } else {
                // Keep 60 fps repaint pace while recording in real time.
                super::pace::repaint_after(ctx, Duration::from_millis(16));
            }
        }
    }
}

/// Request a framebuffer screenshot after drawing the clean 16:9 canvas.
pub(super) fn after_draw(app: &mut App, ctx: &egui::Context, screen: egui::Rect, canvas: egui::Rect, now: f64) {
    if app.recorder.is_thumbnail() {
        if app.recorder.thumb_shot_requested {
            return;
        }
        // Wait for any in-flight video frame screenshot to finish first so screenshots never collide.
        if app.recorder.awaiting_shot.load(Ordering::Acquire) {
            ctx.request_repaint();
            return;
        }
        if app.recorder.thumb_warmup > 0 {
            app.recorder.thumb_warmup -= 1;
            ctx.request_repaint();
            return;
        }
        let Some(base_out) = app.recorder.output_path.clone() else { return };
        let thumb_path = if app.recorder.phase == Phase::ThumbnailOnly {
            base_out
        } else {
            recorder::thumbnail_path_for(&base_out)
        };
        app.recorder.thumb_shot_requested = true;
        let (tx, rx) = crossbeam_channel::bounded(1);
        app.recorder.thumb_done_rx = Some(rx);
        let captured = app.recorder.thumb_captured.clone();
        let repaint_ctx = ctx.clone();
        ctx.request_screenshot(move |img| {
            captured.store(true, Ordering::Release);
            repaint_ctx.request_repaint();
            let (rgba, w, h) = recorder::crop_16_9_rgba(&img, screen, canvas, None);
            std::thread::Builder::new()
                .name("ytm-thumb-save".into())
                .spawn(move || {
                    let res = recorder::save_thumbnail_png(rgba, w, h, &thumb_path);
                    let _ = tx.send(res);
                    repaint_ctx.request_repaint();
                })
                .ok();
        });
        ctx.request_repaint();
        return;
    }
    if !app.recorder.is_recording() {
        return;
    }
    if app.recorder.awaiting_shot.load(Ordering::Acquire) {
        return;
    }
    if app.recorder.mode == Mode::Realtime && app.recorder.last_shot_at >= 0.0 && (now - app.recorder.last_shot_at) < (1.0 / 62.0) {
        return;
    }
    let Some(tx) = app.recorder.tx.clone() else { return };
    app.recorder.last_shot_at = now;
    app.recorder.awaiting_shot.store(true, Ordering::Release);

    let song_secs = match app.recorder.mode {
        Mode::Fast => app.recorder.virtual_pos,
        Mode::Realtime => app.audio.status.position_smooth().as_secs_f64(),
    };
    let awaiting = app.recorder.awaiting_shot.clone();
    let completed = app.recorder.completed_frames.clone();
    let locked = app.recorder.locked_size.clone();
    let repaint_ctx = ctx.clone();

    ctx.request_screenshot(move |img| {
        let target = *locked.lock().unwrap();
        let (rgba, w, h) = recorder::crop_16_9_rgba(&img, screen, canvas, target);
        if target.is_none() {
            *locked.lock().unwrap() = Some((w, h));
        }
        let _ = tx.send(FrameMsg::Frame { rgba, w, h, song_secs });
        completed.fetch_add(1, Ordering::Release);
        awaiting.store(false, Ordering::Release);
        repaint_ctx.request_repaint();
    });
}
