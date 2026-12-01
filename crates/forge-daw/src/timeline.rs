//! Arrange Timeline canvas: arrange tracks, audio objects, overlaps, and playhead cursor.

use eframe::egui;
use forge_engine::AudioObject;

use crate::ForgeDawApp;
use crate::timeline_ruler::draw_loop_brace_band;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DragTarget {
    AudioObject(u64),
    MidiClip(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum AutoLaneMode {
    #[default]
    Volume,
    Pan,
}

pub(crate) fn trim_object_left(obj: &mut AudioObject, delta_smp: i64) {
    let max_shift = obj.length_samples.saturating_sub(256).min(i64::MAX as u64) as i64;
    let min_lim = obj
        .source_offset_samples
        .min(obj.timeline_start_samples)
        .min(i64::MAX as u64) as i64;
    let shift = delta_smp.clamp((-min_lim).min(max_shift), max_shift);
    if shift >= 0 {
        let s = shift as u64;
        obj.timeline_start_samples = obj.timeline_start_samples.saturating_add(s);
        obj.source_offset_samples = obj.source_offset_samples.saturating_add(s);
        obj.length_samples = obj.length_samples.saturating_sub(s);
    } else {
        let s = (-shift) as u64;
        obj.timeline_start_samples = obj.timeline_start_samples.saturating_sub(s);
        obj.source_offset_samples = obj.source_offset_samples.saturating_sub(s);
        obj.length_samples = obj.length_samples.saturating_add(s);
    }
}

fn draw_crossfade_overlaps(
    p: &egui::Painter,
    lane_rect: egui::Rect,
    overlaps: &[(u64, u64)],
    scroll_secs: f32,
    pps: f32,
    sr: f64,
) {
    for &(ov_start, ov_end) in overlaps {
        let ox0 = lane_rect.left() + (((ov_start as f64 / sr) as f32) - scroll_secs) * pps;
        let ox1 = lane_rect.left() + (((ov_end as f64 / sr) as f32) - scroll_secs) * pps;
        if ox1 > lane_rect.left() && ox0 < lane_rect.right() {
            let xrect = egui::Rect::from_min_max(
                egui::pos2(ox0.max(lane_rect.left()), lane_rect.top() + 4.0),
                egui::pos2(ox1.min(lane_rect.right()), lane_rect.bottom() - 4.0),
            );
            p.rect_filled(
                xrect,
                2.0,
                egui::Color32::from_rgba_unmultiplied(250, 204, 21, 45),
            );
            let stroke = egui::Stroke::new(1.25_f32, egui::Color32::from_rgb(250, 204, 21));
            p.line_segment([xrect.left_top(), xrect.right_bottom()], stroke);
            p.line_segment([xrect.left_bottom(), xrect.right_top()], stroke);
        }
    }
}

fn draw_playhead_cursor(
    p: &egui::Painter,
    lane_rect: egui::Rect,
    playhead_secs: f32,
    scroll_secs: f32,
    pps: f32,
) {
    let ph_x = lane_rect.left() + (playhead_secs - scroll_secs) * pps;
    if ph_x >= lane_rect.left() && ph_x <= lane_rect.right() {
        p.line_segment(
            [
                egui::pos2(ph_x, lane_rect.top()),
                egui::pos2(ph_x, lane_rect.bottom()),
            ],
            egui::Stroke::new(1.75_f32, egui::Color32::from_rgb(248, 113, 113)),
        );
    }
}

fn paint_audio_object_frame(
    p: &egui::Painter,
    obj_rect: egui::Rect,
    tr_color: egui::Color32,
    is_sel: bool,
) {
    let fill = egui::Color32::from_rgba_unmultiplied(
        tr_color.r(),
        tr_color.g(),
        tr_color.b(),
        if is_sel { 80 } else { 42 },
    );
    let border = if is_sel {
        egui::Color32::from_rgb(250, 204, 21)
    } else {
        tr_color
    };
    p.rect_filled(obj_rect, 4.0, fill);
    p.rect_stroke(
        obj_rect,
        4.0,
        egui::Stroke::new(if is_sel { 2.0 } else { 1.0 }, border),
        egui::StrokeKind::Inside,
    );
}

impl ForgeDawApp {
    fn draw_single_audio_object(
        &mut self,
        p: &egui::Painter,
        lane_rect: egui::Rect,
        lane_resp: &egui::Response,
        ti: usize,
        oi: usize,
        tr_color: egui::Color32,
        sr: f64,
    ) -> bool {
        let obj = &self.project.tracks[ti].objects[oi];
        let label = if obj.fx_chain.is_empty() {
            obj.name.clone()
        } else {
            format!("{}  [FX:{}]", obj.name, obj.fx_chain.len())
        };
        let start_s = (obj.timeline_start_samples as f64 / sr) as f32;
        let len_s = (obj.length_samples as f64 / sr) as f32;
        let obj_rect = egui::Rect::from_min_size(
            egui::pos2(
                lane_rect.left() + (start_s - self.scroll_secs) * self.pixels_per_sec,
                lane_rect.top() + 4.0,
            ),
            egui::vec2(
                (len_s * self.pixels_per_sec).max(16.0),
                lane_rect.height() - 8.0,
            ),
        );
        paint_audio_object_frame(
            p,
            obj_rect,
            tr_color,
            self.selected_object_id == Some(obj.id),
        );
        self.draw_object_waveform_and_fades(p, lane_rect, obj_rect, obj, tr_color, sr);
        p.text(
            egui::pos2(obj_rect.left() + 6.0, obj_rect.top() + 10.0),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(11.0),
            egui::Color32::WHITE,
        );
        self.handle_object_drag(lane_resp, ti, oi, obj_rect, sr)
    }

    fn draw_track_lane_contents(
        &mut self,
        p: &egui::Painter,
        lane_rect: egui::Rect,
        lane_resp: &egui::Response,
        ti: usize,
        playhead_secs: f32,
        sr: f64,
    ) -> bool {
        let rgb = self.project.tracks[ti].color_rgb;
        let tr_color = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
        let mut changed = false;
        draw_loop_brace_band(
            p,
            lane_rect,
            &self.project,
            self.scroll_secs,
            self.pixels_per_sec,
            sr,
            false,
        );
        for oi in 0..self.project.tracks[ti].objects.len() {
            changed |= self.draw_single_audio_object(p, lane_rect, lane_resp, ti, oi, tr_color, sr);
        }
        if lane_resp.drag_stopped() {
            self.active_drag = None;
        }
        changed |= self.draw_track_midi_clips(p, lane_rect, lane_resp, ti, sr);
        let overlaps = self.project.tracks[ti].overlap_regions();
        draw_crossfade_overlaps(
            p,
            lane_rect,
            &overlaps,
            self.scroll_secs,
            self.pixels_per_sec,
            sr,
        );
        changed |= self.draw_track_automation_lane(p, lane_rect, lane_resp, ti, sr);
        draw_playhead_cursor(
            p,
            lane_rect,
            playhead_secs,
            self.scroll_secs,
            self.pixels_per_sec,
        );
        changed
    }

    fn draw_single_track_row(
        &mut self,
        ui: &mut egui::Ui,
        ti: usize,
        header_w: f32,
        lane_h: f32,
        playhead_secs: f32,
        sr: f64,
    ) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= self.draw_track_header(ui, ti, header_w, lane_h);
            let (lane_rect, lane_resp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width().max(200.0), lane_h),
                egui::Sense::click_and_drag(),
            );
            let p = ui.painter_at(lane_rect);
            p.rect_filled(lane_rect, 4.0, egui::Color32::from_rgb(14, 18, 26));
            p.rect_stroke(
                lane_rect,
                4.0,
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(35, 45, 62)),
                egui::StrokeKind::Inside,
            );
            changed |=
                self.draw_track_lane_contents(&p, lane_rect, &lane_resp, ti, playhead_secs, sr);
        });
        ui.add_space(4.0);
        changed
    }

    pub(crate) fn draw_arrange_timeline(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("ARRANGE TIMELINE").strong());
                ui.separator();
                ui.add(
                    egui::Slider::new(&mut self.pixels_per_sec, 30.0..=400.0).text("Zoom (px/s)"),
                );
                let sr = f64::from(self.project.sample_rate.max(1));
                let max_scroll_secs =
                    ((self.project.total_length_samples() as f64 / sr) as f32 + 30.0).max(120.0);
                ui.add(
                    egui::Slider::new(&mut self.scroll_secs, 0.0..=max_scroll_secs)
                        .text("Scroll (s)"),
                );
            });
            ui.separator();
            let sr = f64::from(self.project.sample_rate.max(1));
            let playhead_secs = (self.playhead_samples() as f64 / sr) as f32;
            self.draw_time_ruler(ui, 175.0_f32, sr);
            let prev_snapshot = self.project.clone();
            let mut changed = false;
            egui::ScrollArea::vertical().show(ui, |ui| {
                for ti in 0..self.project.tracks.len() {
                    changed |=
                        self.draw_single_track_row(ui, ti, 175.0_f32, 84.0_f32, playhead_secs, sr);
                }
            });
            if changed {
                if self.auto_crossfade {
                    for tr in &mut self.project.tracks {
                        tr.auto_crossfade_overlaps();
                    }
                }
                self.commit_project_change(prev_snapshot);
            }
        });
    }
}
