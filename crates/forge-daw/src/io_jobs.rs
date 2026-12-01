//! Non-blocking background I/O workers for ForgeStudio DAW (`bounce`, `export_stems`,
//! audio `import`, `.forgeproj` `save`/`load`, and recording save).

use std::path::{Path, PathBuf};

use forge_core::{AudioBuffer, AuditReport};
use forge_engine::{AudioObject, ClipCache, DawProject, LiveRecorder, ObjectOrientedEngine, Track};

use crate::ForgeDawApp;

pub(crate) enum IoJobOutcome {
    ImportedAudio {
        path: PathBuf,
        name: String,
        buf: AudioBuffer,
        target_track: usize,
        start_samples: u64,
    },
    LoadedProject {
        path: PathBuf,
        project: DawProject,
        clips: Vec<(PathBuf, AudioBuffer)>,
        missing_clips: Vec<PathBuf>,
    },
    SavedProject {
        path: PathBuf,
    },
    BouncedMaster {
        path: PathBuf,
        report: AuditReport,
    },
    ExportedStems {
        out_dir: PathBuf,
        count: usize,
    },
    SavedRecording {
        path: PathBuf,
        buf: AudioBuffer,
        track_idx: usize,
        start_samples: u64,
        obj_id: u64,
        dropped_frames: u64,
    },
}

pub(crate) fn unique_job_media_dir(
    media_dir: &Path,
    prefix: &str,
    obj_id: u64,
    job_id: u64,
) -> PathBuf {
    media_dir.join(format!("{prefix}_{obj_id}_{job_id}"))
}

pub(crate) fn load_project_and_clips(path: &Path) -> Result<IoJobOutcome, String> {
    let loaded = DawProject::load_from_file(path).map_err(|e| format!("Load failed: {e}"))?;
    let proj_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let mut cache = ClipCache::default();
    let mut clips = Vec::new();
    let mut missing_clips = Vec::new();
    for tr in &loaded.tracks {
        for obj in &tr.objects {
            if cache.get_clip(&obj.source_path).is_some() {
                continue;
            }
            let disk_path = forge_engine::resolve_project_media_path(&obj.source_path, proj_dir);
            match cache.load_clip_from_path_for_rate(
                obj.source_path.clone(),
                &disk_path,
                loaded.sample_rate,
            ) {
                Ok(buf) => clips.push((obj.source_path.clone(), (*buf).clone())),
                Err(_) => missing_clips.push(obj.source_path.clone()),
            }
        }
    }
    Ok(IoJobOutcome::LoadedProject {
        path: path.to_path_buf(),
        project: loaded,
        clips,
        missing_clips,
    })
}

fn format_missing_clip_warning(missing: &[PathBuf]) -> String {
    let preview: Vec<String> = missing
        .iter()
        .take(3)
        .map(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("clip")
                .to_string()
        })
        .collect();
    if missing.len() > 3 {
        format!(
            "WARNING: {} missing clips ({}, ...)",
            missing.len(),
            preview.join(", ")
        )
    } else {
        format!(
            "WARNING: {} missing clip(s): {}",
            missing.len(),
            preview.join(", ")
        )
    }
}

impl ForgeDawApp {
    pub(crate) fn is_io_busy(&self) -> bool {
        self.io_job_rx.is_some()
    }

    pub(crate) fn start_io_job<F>(&mut self, label: &str, work: F)
    where
        F: FnOnce() -> Result<IoJobOutcome, String> + Send + 'static,
    {
        if self.io_job_rx.is_some() {
            self.status_line = format!("Background I/O '{}' already running...", self.io_job_label);
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.io_job_rx = Some(rx);
        self.io_job_label = label.to_string();
        self.status_line = format!("{label}...");
        std::thread::spawn(move || {
            let _ = tx.send(work());
        });
    }

    pub(crate) fn start_import_audio_job(&mut self) {
        let raw = self.import_path_buf.trim().to_string();
        if raw.is_empty() {
            self.status_line = "Enter a WAV/audio file path to import".to_string();
            return;
        }
        let disk_path = PathBuf::from(&raw);
        let proj_dir = self.project_dir();
        let target_sr = self.project.sample_rate;
        let target_track = self
            .selected_track_idx
            .min(self.project.tracks.len().saturating_sub(1));
        let start_samples = self.playhead_samples();
        self.start_io_job("Importing audio clip", move || {
            let stored_path =
                forge_engine::normalize_project_media_path(&disk_path, proj_dir.as_deref());
            let mut cache = ClipCache::default();
            let buf = cache
                .load_clip_from_path_for_rate(stored_path.clone(), &disk_path, target_sr)
                .map_err(|e| format!("Import failed: {e}"))?;
            let name = disk_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Clip")
                .to_string();
            Ok(IoJobOutcome::ImportedAudio {
                path: stored_path,
                name,
                buf: (*buf).clone(),
                target_track,
                start_samples,
            })
        });
    }

    pub(crate) fn start_save_project_job(&mut self) {
        let p = PathBuf::from(self.project_path_buf.trim());
        let snapshot = self.project.clone();
        self.start_io_job("Saving project", move || {
            snapshot
                .save_to_file(&p)
                .map_err(|e| format!("Save failed: {e}"))?;
            Ok(IoJobOutcome::SavedProject { path: p })
        });
    }

    pub(crate) fn start_load_project_job(&mut self) {
        let p = PathBuf::from(self.project_path_buf.trim());
        self.start_io_job("Loading project", move || load_project_and_clips(&p));
    }

    pub(crate) fn start_bounce_master_job(&mut self) {
        let out_path = PathBuf::from(self.bounce_path_buf.trim());
        let proj = self.project.clone();
        let cache = self.cache.clone();
        self.start_io_job("Bouncing master WAV", move || {
            let report = ObjectOrientedEngine::bounce_to_wav(&proj, &cache, &out_path)
                .map_err(|e| format!("Bounce failed: {e}"))?;
            Ok(IoJobOutcome::BouncedMaster {
                path: out_path,
                report,
            })
        });
    }

    pub(crate) fn start_export_stems_job(&mut self) {
        let out_dir = PathBuf::from("stems_export");
        let proj = self.project.clone();
        let cache = self.cache.clone();
        self.start_io_job("Exporting track stems", move || {
            let paths = ObjectOrientedEngine::bounce_stems(&proj, &cache, &out_dir)
                .map_err(|e| format!("Stem export failed: {e}"))?;
            Ok(IoJobOutcome::ExportedStems {
                out_dir,
                count: paths.len(),
            })
        });
    }

    pub(crate) fn start_save_recording_job(
        &mut self,
        rec: LiveRecorder,
    ) -> Result<(), Box<LiveRecorder>> {
        if self.is_io_busy() {
            self.status_line = format!(
                "Wait for '{}' to finish before saving recording (take preserved)",
                self.io_job_label
            );
            return Err(Box::new(rec));
        }
        let track_idx = rec.track_idx();
        let start_samples = rec.start_timeline_samples();
        let obj_id = self.project.alloc_id();
        let disk_wav = self
            .project_media_dir()
            .join(format!("recording_{obj_id}.wav"));
        let stored_path = self.normalize_media_path(&disk_wav);
        let target_sr = self.project.sample_rate;
        if let Some(ref eng) = self.audio {
            eng.set_playing(false);
        }
        self.start_io_job("Saving live recording", move || {
            let take = rec
                .stop_and_save_with_status(&disk_wav, target_sr)
                .map_err(|e| format!("Recording failed: {e}"))?;
            Ok(IoJobOutcome::SavedRecording {
                path: stored_path,
                buf: take.buffer,
                track_idx,
                start_samples,
                obj_id,
                dropped_frames: take.dropped_frames,
            })
        });
        Ok(())
    }

    fn apply_imported_audio(
        &mut self,
        path: PathBuf,
        name: String,
        buf: AudioBuffer,
        target_track: usize,
        start_samples: u64,
    ) {
        let prev = self.project.clone();
        if self.project.tracks.is_empty() {
            self.project.add_track("01 Audio Track");
        }
        let tr_idx = target_track.min(self.project.tracks.len().saturating_sub(1));
        let len = buf.num_frames() as u64;
        self.cache.insert_memory_clip(path.clone(), buf);
        let id = self.project.alloc_id();
        let mut obj = AudioObject::new(id, name, path.clone(), len);
        obj.timeline_start_samples = start_samples;
        self.project.tracks[tr_idx].objects.push(obj);
        self.selected_object_id = Some(id);
        self.commit_project_change(prev);
        self.status_line = format!(
            "Imported '{}' ({} Hz) onto track {}",
            path.display(),
            self.project.sample_rate,
            tr_idx + 1
        );
    }

    fn apply_loaded_project(
        &mut self,
        path: PathBuf,
        project: DawProject,
        clips: Vec<(PathBuf, AudioBuffer)>,
        missing_clips: Vec<PathBuf>,
    ) {
        let prev = self.project.clone();
        self.project = project;
        self.project_path_buf = path.display().to_string();
        for (clip_path, buf) in clips {
            self.cache.insert_memory_clip(clip_path, buf);
        }
        self.commit_project_change(prev);
        self.status_line = if missing_clips.is_empty() {
            format!("Loaded '{}'", path.display())
        } else {
            format!(
                "Loaded '{}' — {}",
                path.display(),
                format_missing_clip_warning(&missing_clips)
            )
        };
    }

    fn apply_saved_recording(
        &mut self,
        path: PathBuf,
        buf: AudioBuffer,
        track_idx: usize,
        start_samples: u64,
        obj_id: u64,
        dropped_frames: u64,
    ) {
        let prev = self.project.clone();
        if self.project.tracks.is_empty() {
            self.project.tracks.push(Track::new(
                obj_id.saturating_add(1),
                "Recorded Track",
                [56, 189, 248],
            ));
        }
        let tr_idx = track_idx.min(self.project.tracks.len().saturating_sub(1));
        let len = buf.num_frames() as u64;
        self.cache.insert_memory_clip(path.clone(), buf);
        let mut obj = AudioObject::new(obj_id, format!("Take {obj_id}"), path, len);
        obj.timeline_start_samples = start_samples;
        self.project.tracks[tr_idx].objects.push(obj);
        self.selected_object_id = Some(obj_id);
        self.commit_project_change(prev);
        let secs = (len as f64) / f64::from(self.project.sample_rate.max(1));
        self.status_line = if dropped_frames > 0 {
            format!(
                "WARNING: Recorded {secs:.2}s onto track {} ({dropped_frames} dropped frame(s) filled with silence)",
                tr_idx + 1
            )
        } else {
            format!("Recorded {secs:.2}s onto track {}", tr_idx + 1)
        };
    }

    fn apply_io_outcome(&mut self, outcome: IoJobOutcome) {
        match outcome {
            IoJobOutcome::ImportedAudio {
                path,
                name,
                buf,
                target_track,
                start_samples,
            } => {
                self.apply_imported_audio(path, name, buf, target_track, start_samples);
            }
            IoJobOutcome::LoadedProject {
                path,
                project,
                clips,
                missing_clips,
            } => {
                self.apply_loaded_project(path, project, clips, missing_clips);
            }
            IoJobOutcome::SavedProject { path } => {
                self.status_line = format!("Saved '{}'", path.display());
            }
            IoJobOutcome::BouncedMaster { path, report } => {
                self.status_line = format!(
                    "Bounced '{}' | {:.2} LUFS | {:.2} dBTP | DistroKid Ready: {}",
                    path.display(),
                    report.integrated_lufs,
                    report.true_peak_dbtp,
                    if report.distrokid_ready { "YES" } else { "NO" }
                );
            }
            IoJobOutcome::ExportedStems { out_dir, count } => {
                self.status_line = format!(
                    "Exported {count} PDC-aligned 24-bit WAV stems into '{}'",
                    out_dir.display()
                );
            }
            IoJobOutcome::SavedRecording {
                path,
                buf,
                track_idx,
                start_samples,
                obj_id,
                dropped_frames,
            } => {
                self.apply_saved_recording(
                    path,
                    buf,
                    track_idx,
                    start_samples,
                    obj_id,
                    dropped_frames,
                );
            }
        }
    }

    pub(crate) fn poll_io_job_result(&mut self) {
        let Some(ref rx) = self.io_job_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(outcome)) => {
                self.io_job_rx = None;
                self.io_job_label.clear();
                self.apply_io_outcome(outcome);
            }
            Ok(Err(err)) => {
                self.io_job_rx = None;
                self.io_job_label.clear();
                self.status_line = err;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.io_job_rx = None;
                self.io_job_label.clear();
                self.status_line = "Background I/O worker terminated unexpectedly".to_string();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_project_resolves_relative_media_against_project_dir() {
        let dir = tempfile::tempdir().expect("proj dir");
        let media = dir.path().join("media");
        std::fs::create_dir_all(&media).expect("media dir");
        let wav_path = media.join("clip.wav");
        AudioBuffer::from_channels(vec![vec![0.75; 4_800]; 2], 48_000)
            .expect("buf")
            .save_wav(&wav_path, 24)
            .expect("save");
        let mut proj = DawProject::new("PortableProj", 48_000, 120.0);
        let rel_path = PathBuf::from("media").join("clip.wav");
        let obj_id = proj.alloc_id();
        proj.tracks[0]
            .objects
            .push(AudioObject::new(obj_id, "Clip", rel_path.clone(), 4_800));
        let proj_path = dir.path().join("session.forgeproj");
        proj.save_to_file(&proj_path).expect("save proj");

        let IoJobOutcome::LoadedProject {
            clips,
            missing_clips,
            project,
            ..
        } = load_project_and_clips(&proj_path).expect("load project")
        else {
            panic!("expected LoadedProject");
        };
        assert!(missing_clips.is_empty(), "{missing_clips:?}");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].0, rel_path);
        assert!((clips[0].1.channels[0][100] - 0.75).abs() < 1e-4);
        assert_eq!(project.tracks[0].objects[0].source_path, rel_path);
    }

    #[test]
    fn nested_relative_project_normalizes_media_dir_and_reloads_cleanly() {
        let dir = tempfile::tempdir().expect("temp root");
        let sessions = dir.path().join("sessions");
        let media = sessions.join("session_media");
        std::fs::create_dir_all(&media).expect("media dir");
        let wav_abs = media.join("recording_1.wav");
        AudioBuffer::from_channels(vec![vec![0.5; 4_800]; 2], 48_000)
            .expect("buf")
            .save_wav(&wav_abs, 24)
            .expect("save");

        let proj_path = PathBuf::from("sessions").join("session.forgeproj");
        let proj_dir = proj_path.parent();
        let disk_wav = PathBuf::from("sessions")
            .join("session_media")
            .join("recording_1.wav");
        let stored_path = forge_engine::normalize_project_media_path(&disk_wav, proj_dir);
        assert_eq!(
            stored_path,
            PathBuf::from("session_media").join("recording_1.wav")
        );

        let mut proj = DawProject::new("NestedProj", 48_000, 120.0);
        let obj_id = proj.alloc_id();
        proj.tracks[0].objects.push(AudioObject::new(
            obj_id,
            "Take 1",
            stored_path.clone(),
            4_800,
        ));
        let proj_abs = dir.path().join(&proj_path);
        proj.save_to_file(&proj_abs).expect("save proj");

        let IoJobOutcome::LoadedProject {
            clips,
            missing_clips,
            ..
        } = load_project_and_clips(&proj_abs).expect("reload nested proj")
        else {
            panic!("expected LoadedProject");
        };
        assert!(missing_clips.is_empty(), "{missing_clips:?}");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].0, stored_path);
        assert!((clips[0].1.channels[0][100] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn legacy_cwd_relative_project_path_still_resolves() {
        let dir = tempfile::tempdir().expect("temp root");
        let legacy_rel = Path::new("Cargo.toml");
        assert!(legacy_rel.exists(), "Cargo.toml should exist in crate CWD");

        // When project-relative does not exist, a relative CWD-existing file falls back cleanly.
        let resolved_cwd = forge_engine::resolve_project_media_path(legacy_rel, Some(dir.path()));
        assert_eq!(resolved_cwd, legacy_rel);

        // When project-relative DOES exist under `proj_dir`, it takes precedence over CWD.
        let proj_copy = dir.path().join(legacy_rel);
        std::fs::write(&proj_copy, b"# shadow").expect("write proj-relative copy");
        let resolved_proj = forge_engine::resolve_project_media_path(legacy_rel, Some(dir.path()));
        assert_eq!(resolved_proj, proj_copy);
    }

    #[test]
    fn external_relative_import_normalizes_to_absolute_for_nested_project() {
        let ext_rel = Path::new("external_audio").join("loop.wav");
        let normalized =
            forge_engine::normalize_project_media_path(&ext_rel, Some(Path::new("sessions")));
        assert!(normalized.is_absolute(), "{normalized:?}");
        assert!(normalized.ends_with(&ext_rel), "{normalized:?}");
    }
}
