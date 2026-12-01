//! Audio object waveform/drag, MIDI clips, and automation lane rendering.

use eframe::egui;
use forge_engine::{AudioObject, AutomationLane, ClipCache, MidiClip};

use crate::timeline::{DragTarget, trim_object_left};
use crate::{AutoLaneMode, DragMode, ForgeDawApp, InspectorTab};

fn draw_object_waveform_columns(
    p: &egui::Painter,
    cache: &ClipCache,
    lane_rect: egui::Rect,
    obj_rect: egui::Rect,
    obj: &AudioObject,
    tr_color: egui::Color32,
) {
    let Some(peaks) = cache.get_peaks(&obj.source_path) else {
        return;
    };
    let (mid_y, half_h, step_px) = (
        obj_rect.center().y,
        (obj_rect.height() * 0.42).max(4.0),
        2.0_f32,
    );
    let n_cols = ((obj_rect.width() / step_px) as usize).max(1);
    let c_start = (((lane_rect.left() - obj_rect.left()) / step_px)
        .floor()
        .max(0.0) as usize)
        .min(n_cols);
    let c_end = (((lane_rect.right() - obj_rect.left()) / step_px)
        .ceil()
        .max(0.0) as usize)
        .min(n_cols);
    let stretch = f64::from(obj.time_stretch.clamp(0.5, 2.0));
    let obj_len = obj.length_samples.max(1) as f64;
    for c in c_start..c_end {
        let smp = obj
            .source_offset_samples
            .saturating_add(((c as f64 / n_cols as f64) * obj_len * stretch) as u64);
        if let Some(&(mn, mx)) = peaks.min_max.get((smp as usize) / peaks.samples_per_bucket) {
            let cx = obj_rect.left() + (c as f32) * step_px;
            p.line_segment(
                [
                    egui::pos2(cx, mid_y - mx * half_h),
                    egui::pos2(cx, mid_y - mn * half_h),
                ],
                egui::Stroke::new(1.0_f32, tr_color),
            );
        }
    }
}

fn draw_midi_clip_visuals(
    p: &egui::Painter,
    lane_rect: egui::Rect,
    mrect: egui::Rect,
    mc: &MidiClip,
    is_sel: bool,
    pps: f32,
    sr: f64,
) {
    p.rect_filled(
        mrect,
        4.0,
        egui::Color32::from_rgba_unmultiplied(168, 85, 247, if is_sel { 90 } else { 55 }),
    );
    let stroke_col = if is_sel {
        egui::Color32::from_rgb(250, 204, 21)
    } else {
        egui::Color32::from_rgb(192, 132, 252)
    };
    p.rect_stroke(
        mrect,
        4.0,
        egui::Stroke::new(if is_sel { 2.0 } else { 1.25 }, stroke_col),
        egui::StrokeKind::Inside,
    );
    p.text(
        egui::pos2(mrect.left() + 6.0, mrect.top() + 10.0),
        egui::Align2::LEFT_CENTER,
        format!("MIDI: {}", mc.name),
        egui::FontId::proportional(10.5),
        egui::Color32::from_rgb(233, 213, 255),
    );
    for note in &mc.notes {
        let nx0 = mrect.left() + ((note.start_samples as f64 / sr) as f32) * pps;
        let nw = (((note.length_samples as f64 / sr) as f32) * pps).max(3.0);
        let pitch_norm = ((f32::from(note.pitch) - 44.0) / 32.0).clamp(0.0, 1.0);
        let ny = mrect.bottom() - 6.0 - pitch_norm * (mrect.height() - 22.0);
        if nx0 + nw >= lane_rect.left() && nx0 <= lane_rect.right() {
            p.rect_filled(
                egui::Rect::from_min_size(egui::pos2(nx0, ny), egui::vec2(nw, 3.5)),
                1.0,
                egui::Color32::from_rgb(216, 180, 254),
            );
        }
    }
}

fn paint_automation_curve(
    p: &egui::Painter,
    lane_rect: egui::Rect,
    lane: &AutomationLane,
    val_range: [f32; 2],
    stroke_col: egui::Color32,
    scroll_secs: f32,
    pps: f32,
    sr: f64,
) {
    let [min_v, max_v] = val_range;
    let span = max_v - min_v;
    let pts: Vec<egui::Pos2> = lane
        .points
        .iter()
        .map(|ap| {
            let x = lane_rect.left() + (((ap.sample_pos as f64 / sr) as f32) - scroll_secs) * pps;
            let norm = ((ap.value.clamp(min_v, max_v) - min_v) / span).clamp(0.0, 1.0);
            egui::pos2(
                x,
                lane_rect.bottom() - 6.0 - norm * (lane_rect.height() - 12.0),
            )
        })
        .collect();
    if pts.len() >= 2 {
        p.add(egui::Shape::line(
            pts.clone(),
            egui::Stroke::new(2.0_f32, stroke_col),
        ));
    }
    for sp in pts {
        if sp.x >= lane_rect.left() && sp.x <= lane_rect.right() {
            p.circle_filled(sp, 4.0, stroke_col);
        }
    }
}

impl ForgeDawApp {
    pub(crate) fn draw_object_waveform_and_fades(
        &self,
        p: &egui::Painter,
        lane_rect: egui::Rect,
        obj_rect: egui::Rect,
        obj: &AudioObject,
        tr_color: egui::Color32,
        sr: f64,
    ) {
        draw_object_waveform_columns(p, &self.cache, lane_rect, obj_rect, obj, tr_color);
        let fade_stroke = egui::Stroke::new(
            1.5_f32,
            egui::Color32::from_rgba_unmultiplied(250, 204, 21, 200),
        );
        let rem_fi = obj
            .fade_in_samples
            .saturating_sub(obj.fade_in_offset_samples);
        if rem_fi > 0 {
            let fi_w = (((rem_fi as f64 / sr) as f32) * self.pixels_per_sec).min(obj_rect.width());
            let y0 = obj_rect.bottom() - (obj.fade_gain_at(0) as f32) * obj_rect.height();
            p.line_segment(
                [
                    egui::pos2(obj_rect.left(), y0),
                    egui::pos2(obj_rect.left() + fi_w, obj_rect.top()),
                ],
                fade_stroke,
            );
        }
        let rem_fo = obj
            .fade_out_samples
            .saturating_sub(obj.fade_out_offset_samples);
        if rem_fo > 0 {
            let fo_w = (((rem_fo as f64 / sr) as f32) * self.pixels_per_sec).min(obj_rect.width());
            let y1 = obj_rect.bottom()
                - (obj.fade_gain_at(obj.length_samples) as f32) * obj_rect.height();
            p.line_segment(
                [
                    egui::pos2(obj_rect.right() - fo_w, obj_rect.top()),
                    egui::pos2(obj_rect.right(), y1),
                ],
                fade_stroke,
            );
        }
    }

    fn start_or_click_object(
        &mut self,
        lane_resp: &egui::Response,
        ti: usize,
        oi: usize,
        obj_id: u64,
        obj_rect: egui::Rect,
    ) {
        if self.project.tracks[ti].show_automation {
            return;
        }
        let Some(pt) = lane_resp
            .interact_pointer_pos()
            .filter(|p| obj_rect.contains(*p))
        else {
            return;
        };
        if lane_resp.drag_started() || lane_resp.clicked() {
            self.selected_track_idx = ti;
            self.selected_object_id = Some(obj_id);
            self.selected_midi_clip_id = None;
        }
        if lane_resp.drag_started() {
            let mode = if (pt.x - obj_rect.left()).abs() <= 8.0 {
                DragMode::TrimLeft
            } else if (obj_rect.right() - pt.x).abs() <= 8.0 {
                DragMode::TrimRight
            } else {
                DragMode::Move
            };
            self.active_drag = Some((ti, DragTarget::AudioObject(obj_id), mode));
            self.drag_anchor_samples = self.project.tracks[ti].objects[oi].timeline_start_samples;
            self.drag_anchor_x = pt.x;
        }
    }

    pub(crate) fn handle_object_drag(
        &mut self,
        lane_resp: &egui::Response,
        ti: usize,
        oi: usize,
        obj_rect: egui::Rect,
        sr: f64,
    ) -> bool {
        let obj_id = self.project.tracks[ti].objects[oi].id;
        self.start_or_click_object(lane_resp, ti, oi, obj_id, obj_rect);
        let Some((drag_ti, DragTarget::AudioObject(drag_id), drag_mode)) = self.active_drag else {
            return false;
        };
        if drag_ti != ti || drag_id != obj_id || !lane_resp.dragged() {
            return false;
        }
        let dx = lane_resp.drag_delta().x;
        let cum_dx = lane_resp
            .interact_pointer_pos()
            .map_or(dx, |pt| pt.x - self.drag_anchor_x);
        if dx.abs() <= 0.1 && !matches!(drag_mode, DragMode::Move) {
            return false;
        }
        let delta_smp = (f64::from(dx / self.pixels_per_sec) * sr).round() as i64;
        let snapped_move = matches!(drag_mode, DragMode::Move).then(|| {
            let cum_smp = (f64::from(cum_dx / self.pixels_per_sec) * sr).round() as i64;
            let raw = (self.drag_anchor_samples as i64 + cum_smp).max(0) as u64;
            self.snap_grid.snap_samples_for_project(raw, &self.project)
        });
        let obj = &mut self.project.tracks[ti].objects[oi];
        match drag_mode {
            DragMode::Move if snapped_move.is_some_and(|s| s != obj.timeline_start_samples) => {
                obj.timeline_start_samples = snapped_move.unwrap();
                true
            }
            DragMode::Move => false,
            DragMode::TrimLeft => {
                trim_object_left(obj, delta_smp);
                true
            }
            DragMode::TrimRight => {
                obj.length_samples = (obj.length_samples as i64 + delta_smp).max(256) as u64;
                true
            }
        }
    }

    pub(crate) fn draw_track_midi_clips(
        &mut self,
        p: &egui::Painter,
        lane_rect: egui::Rect,
        lane_resp: &egui::Response,
        ti: usize,
        sr: f64,
    ) -> bool {
        let mut changed = false;
        for mi in 0..self.project.tracks[ti].midi_clips.len() {
            let (mc_id, mrect) = {
                let mc = &self.project.tracks[ti].midi_clips[mi];
                let ms = (mc.timeline_start_samples as f64 / sr) as f32;
                let ml = (mc.length_samples as f64 / sr) as f32;
                let mx0 = lane_rect.left() + (ms - self.scroll_secs) * self.pixels_per_sec;
                let rect = egui::Rect::from_min_size(
                    egui::pos2(mx0, lane_rect.top() + 4.0),
                    egui::vec2(
                        (ml * self.pixels_per_sec).max(20.0),
                        lane_rect.height() - 8.0,
                    ),
                );
                let is_sel = self.selected_midi_clip_id == Some(mc.id);
                draw_midi_clip_visuals(p, lane_rect, rect, mc, is_sel, self.pixels_per_sec, sr);
                (mc.id, rect)
            };
            self.interact_midi_clip(lane_resp, ti, mi, mc_id, mrect);
            if let Some((drag_ti, DragTarget::MidiClip(drag_id), drag_mode)) = self.active_drag
                && drag_ti == ti
                && drag_id == mc_id
                && lane_resp.dragged()
            {
                changed |= self.apply_midi_drag_step(ti, mi, lane_resp, drag_mode, sr);
            }
        }
        changed
    }

    fn interact_midi_clip(
        &mut self,
        lane_resp: &egui::Response,
        ti: usize,
        mi: usize,
        mc_id: u64,
        mrect: egui::Rect,
    ) {
        let Some(pt) = lane_resp
            .interact_pointer_pos()
            .filter(|p| mrect.contains(*p))
        else {
            return;
        };
        if lane_resp.clicked()
            || (lane_resp.drag_started() && !self.project.tracks[ti].show_automation)
        {
            self.selected_track_idx = ti;
            self.selected_object_id = None;
            self.selected_midi_clip_id = Some(mc_id);
            self.inspector_tab = InspectorTab::PianoRoll;
        }
        if lane_resp.drag_started() && !self.project.tracks[ti].show_automation {
            let mode = if (mrect.right() - pt.x).abs() <= 8.0 {
                DragMode::TrimRight
            } else {
                DragMode::Move
            };
            self.active_drag = Some((ti, DragTarget::MidiClip(mc_id), mode));
            self.drag_anchor_samples =
                self.project.tracks[ti].midi_clips[mi].timeline_start_samples;
            self.drag_anchor_x = pt.x;
        }
    }

    fn apply_midi_drag_step(
        &mut self,
        ti: usize,
        mi: usize,
        lane_resp: &egui::Response,
        drag_mode: DragMode,
        sr: f64,
    ) -> bool {
        let dx = lane_resp.drag_delta().x;
        let cum_dx = lane_resp
            .interact_pointer_pos()
            .map_or(dx, |pt| pt.x - self.drag_anchor_x);
        if matches!(drag_mode, DragMode::Move) {
            let cum_smp = (f64::from(cum_dx / self.pixels_per_sec) * sr).round() as i64;
            let raw = (self.drag_anchor_samples as i64 + cum_smp).max(0) as u64;
            let snapped = self.snap_grid.snap_samples_for_project(raw, &self.project);
            let snapped_beat = self.project.secs_to_beat((snapped as f64) / sr);
            let clip = &mut self.project.tracks[ti].midi_clips[mi];
            if snapped != clip.timeline_start_samples {
                clip.timeline_start_samples = snapped;
                if clip.timeline_start_beats.is_some() {
                    clip.timeline_start_beats = Some(snapped_beat);
                }
                return true;
            }
            return false;
        }
        if matches!(drag_mode, DragMode::TrimRight) && dx.abs() > 0.1 {
            let delta_smp = (f64::from(dx / self.pixels_per_sec) * sr).round() as i64;
            let bpm = self.project.bpm.max(20.0);
            let clip = &mut self.project.tracks[ti].midi_clips[mi];
            clip.length_samples = (clip.length_samples as i64 + delta_smp).max(1024) as u64;
            if clip.length_beats.is_some() {
                clip.length_beats =
                    Some((clip.length_samples as f64) / ((60.0 / bpm) * sr).max(1.0));
            }
            return true;
        }
        false
    }

    pub(crate) fn draw_track_automation_lane(
        &mut self,
        p: &egui::Painter,
        lane_rect: egui::Rect,
        lane_resp: &egui::Response,
        ti: usize,
        sr: f64,
    ) -> bool {
        if !self.project.tracks[ti].show_automation {
            return false;
        }
        let is_pan = matches!(self.auto_lane_mode, AutoLaneMode::Pan);
        let (min_v, max_v, stroke_col) = if is_pan {
            (-1.0_f32, 1.0_f32, egui::Color32::from_rgb(56, 189, 248))
        } else {
            (-48.0_f32, 12.0_f32, egui::Color32::from_rgb(250, 204, 21))
        };
        let changed = self.upsert_automation_point(
            lane_rect,
            lane_resp,
            ti,
            sr,
            is_pan,
            min_v,
            max_v - min_v,
        );
        let lane = if is_pan {
            &self.project.tracks[ti].pan_auto
        } else {
            &self.project.tracks[ti].volume_auto
        };
        paint_automation_curve(
            p,
            lane_rect,
            lane,
            [min_v, max_v],
            stroke_col,
            self.scroll_secs,
            self.pixels_per_sec,
            sr,
        );
        changed
    }

    fn upsert_automation_point(
        &mut self,
        lane_rect: egui::Rect,
        lane_resp: &egui::Response,
        ti: usize,
        sr: f64,
        is_pan: bool,
        min_v: f32,
        span: f32,
    ) -> bool {
        if !(lane_resp.clicked() || lane_resp.dragged()) {
            return false;
        }
        let Some(pt) = lane_resp
            .interact_pointer_pos()
            .filter(|p| lane_rect.contains(*p))
        else {
            return false;
        };
        let secs = ((pt.x - lane_rect.left()) / self.pixels_per_sec) + self.scroll_secs;
        let raw_smp = (f64::from(secs.max(0.0)) * sr).round() as u64;
        let smp = self
            .snap_grid
            .snap_samples_for_project(raw_smp, &self.project);
        let norm = ((lane_rect.bottom() - 6.0 - pt.y) / (lane_rect.height() - 12.0).max(1.0))
            .clamp(0.0, 1.0);
        let val = norm * span + min_v;
        let lane = if is_pan {
            &mut self.project.tracks[ti].pan_auto
        } else {
            &mut self.project.tracks[ti].volume_auto
        };
        lane.enabled = true;
        lane.upsert_point(smp, val);
        true
    }
}
