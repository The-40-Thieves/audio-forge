//! Arrange Timeline time ruler, track header, loop brace overlay, and tempo markers.

use eframe::egui;
use forge_engine::{DawProject, Track};

use crate::{AutoLaneMode, ForgeDawApp};

pub(crate) fn draw_loop_brace_band(
    p: &egui::Painter,
    rect: egui::Rect,
    proj: &DawProject,
    scroll_secs: f32,
    pps: f32,
    sr: f64,
    is_ruler: bool,
) {
    if !proj.loop_enabled || proj.loop_end_samples <= proj.loop_start_samples {
        return;
    }
    let lx0 = rect.left() + (((proj.loop_start_samples as f64 / sr) as f32) - scroll_secs) * pps;
    let lx1 = rect.left() + (((proj.loop_end_samples as f64 / sr) as f32) - scroll_secs) * pps;
    if lx1 <= rect.left() || lx0 >= rect.right() {
        return;
    }
    let bottom = if is_ruler {
        rect.top() + 5.0
    } else {
        rect.bottom()
    };
    let clamped = egui::Rect::from_min_max(
        egui::pos2(lx0.max(rect.left()), rect.top()),
        egui::pos2(lx1.min(rect.right()), bottom),
    );
    let fill = if is_ruler {
        egui::Color32::from_rgba_unmultiplied(56, 189, 248, 180)
    } else {
        egui::Color32::from_rgba_unmultiplied(56, 189, 248, 16)
    };
    p.rect_filled(clamped, 1.0, fill);
}

fn draw_ruler_second_ticks(rp: &egui::Painter, ruler_rect: egui::Rect, scroll_secs: f32, pps: f32) {
    let start_sec = scroll_secs.floor() as i32;
    let vis_secs = (ruler_rect.width() / pps).ceil() as i32 + 2;
    for s in start_sec..(start_sec + vis_secs) {
        if s < 0 {
            continue;
        }
        let x = ruler_rect.left() + ((s as f32) - scroll_secs) * pps;
        if x >= ruler_rect.left() && x <= ruler_rect.right() {
            rp.line_segment(
                [
                    egui::pos2(x, ruler_rect.top()),
                    egui::pos2(x, ruler_rect.bottom()),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(60, 74, 96)),
            );
            rp.text(
                egui::pos2(x + 3.0, ruler_rect.center().y),
                egui::Align2::LEFT_CENTER,
                format!("{s}s"),
                egui::FontId::monospace(10.0),
                egui::Color32::from_rgb(165, 175, 195),
            );
        }
    }
}

fn draw_ruler_tempo_grid(
    rp: &egui::Painter,
    ruler_rect: egui::Rect,
    proj: &DawProject,
    scroll_secs: f32,
    pps: f32,
) {
    if proj.tempo_map.is_empty() {
        return;
    }
    let vis_end_s = f64::from(scroll_secs) + f64::from(ruler_rect.width() / pps) + 2.0;
    let b_start = proj.secs_to_beat(f64::from(scroll_secs.max(0.0))).floor() as u64;
    let b_end = (proj.secs_to_beat(vis_end_s).ceil() as u64).min(b_start.saturating_add(512));
    let bar_len = u64::from(proj.time_sig_num.max(1));
    for b in b_start..=b_end {
        if !b.is_multiple_of(bar_len) {
            continue;
        }
        let bx = ruler_rect.left() + (proj.beat_to_secs(b as f64) as f32 - scroll_secs) * pps;
        if bx >= ruler_rect.left() && bx <= ruler_rect.right() {
            rp.line_segment(
                [
                    egui::pos2(bx, ruler_rect.center().y),
                    egui::pos2(bx, ruler_rect.bottom()),
                ],
                egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(250, 204, 21)),
            );
        }
    }
    for tp in proj.tempo_map.iter().take(64) {
        let tx = ruler_rect.left() + (tp.time_secs as f32 - scroll_secs) * pps;
        if tx >= ruler_rect.left() && tx <= ruler_rect.right() {
            rp.text(
                egui::pos2(tx + 2.0, ruler_rect.top() + 2.0),
                egui::Align2::LEFT_TOP,
                format!("{:.0}", tp.bpm),
                egui::FontId::monospace(8.5),
                egui::Color32::from_rgb(250, 204, 21),
            );
        }
    }
}

fn draw_track_arm_and_auto(
    ui: &mut egui::Ui,
    tr: &mut Track,
    auto_mode: &mut AutoLaneMode,
) -> bool {
    let mut changed = false;
    let rec_col = if tr.record_armed {
        egui::Color32::from_rgb(248, 113, 113)
    } else {
        egui::Color32::from_rgb(160, 170, 188)
    };
    if ui
        .selectable_label(tr.record_armed, egui::RichText::new("R").color(rec_col))
        .clicked()
    {
        tr.record_armed = !tr.record_armed;
    }
    let auto_col = if tr.show_automation {
        egui::Color32::from_rgb(250, 204, 21)
    } else {
        egui::Color32::from_rgb(160, 170, 188)
    };
    if ui
        .selectable_label(tr.show_automation, egui::RichText::new("A").color(auto_col))
        .clicked()
    {
        tr.show_automation = !tr.show_automation;
        if tr.show_automation {
            tr.volume_auto.enabled = true;
            changed = true;
        }
    }
    if tr.show_automation {
        let lbl = match *auto_mode {
            AutoLaneMode::Volume => "Vol",
            AutoLaneMode::Pan => "Pan",
        };
        if ui.small_button(lbl).clicked() {
            *auto_mode = match *auto_mode {
                AutoLaneMode::Volume => AutoLaneMode::Pan,
                AutoLaneMode::Pan => AutoLaneMode::Volume,
            };
        }
    }
    changed
}

fn draw_track_controls_row(
    ui: &mut egui::Ui,
    tr: &mut Track,
    auto_mode: &mut AutoLaneMode,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if ui.selectable_label(tr.mute, "M").clicked() {
            tr.mute = !tr.mute;
            changed = true;
        }
        if ui.selectable_label(tr.solo, "S").clicked() {
            tr.solo = !tr.solo;
            changed = true;
        }
        changed |= draw_track_arm_and_auto(ui, tr, auto_mode);
    });
    changed
}

impl ForgeDawApp {
    fn draw_ruler_markers(
        &mut self,
        rp: &egui::Painter,
        ruler_rect: egui::Rect,
        ruler_resp: &egui::Response,
        sr: f64,
    ) {
        let mut clicked_sample = None;
        for mk in &self.project.markers {
            let mk_secs = (mk.sample_pos as f64 / sr) as f32;
            let mx = ruler_rect.left() + (mk_secs - self.scroll_secs) * self.pixels_per_sec;
            if mx >= ruler_rect.left() && mx <= ruler_rect.right() {
                let flag = egui::Rect::from_min_size(
                    egui::pos2(mx, ruler_rect.top() + 1.0),
                    egui::vec2(38.0, 14.0),
                );
                rp.rect_filled(flag, 2.0, egui::Color32::from_rgb(14, 116, 144));
                rp.text(
                    egui::pos2(mx + 3.0, ruler_rect.top() + 8.0),
                    egui::Align2::LEFT_CENTER,
                    &mk.name,
                    egui::FontId::monospace(9.5),
                    egui::Color32::WHITE,
                );
                if ruler_resp.clicked()
                    && let Some(pt) = ruler_resp.interact_pointer_pos()
                    && flag.contains(pt)
                {
                    clicked_sample = Some(mk.sample_pos);
                }
            }
        }
        if let Some(sample_pos) = clicked_sample {
            self.set_playhead_samples(sample_pos);
        }
    }

    pub(crate) fn draw_time_ruler(&mut self, ui: &mut egui::Ui, header_w: f32, sr: f64) {
        ui.horizontal(|ui| {
            ui.allocate_exact_size(egui::vec2(header_w, 22.0), egui::Sense::hover());
            let (ruler_rect, ruler_resp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width().max(200.0), 22.0),
                egui::Sense::click_and_drag(),
            );
            let rp = ui.painter_at(ruler_rect);
            rp.rect_filled(ruler_rect, 3.0, egui::Color32::from_rgb(22, 28, 40));
            draw_loop_brace_band(
                &rp,
                ruler_rect,
                &self.project,
                self.scroll_secs,
                self.pixels_per_sec,
                sr,
                true,
            );
            if (ruler_resp.clicked() || ruler_resp.dragged())
                && let Some(pos) = ruler_resp.interact_pointer_pos()
            {
                let rel_x = (pos.x - ruler_rect.left()).max(0.0);
                let target_secs = f64::from(self.scroll_secs + rel_x / self.pixels_per_sec);
                self.set_playhead_samples((target_secs * sr).round() as u64);
            }
            draw_ruler_second_ticks(&rp, ruler_rect, self.scroll_secs, self.pixels_per_sec);
            draw_ruler_tempo_grid(
                &rp,
                ruler_rect,
                &self.project,
                self.scroll_secs,
                self.pixels_per_sec,
            );
            self.draw_ruler_markers(&rp, ruler_rect, &ruler_resp, sr);
        });
    }

    pub(crate) fn draw_track_header(
        &mut self,
        ui: &mut egui::Ui,
        ti: usize,
        header_w: f32,
        lane_h: f32,
    ) -> bool {
        let mut changed = false;
        let selected_tr = self.selected_track_idx == ti;
        let rgb = self.project.tracks[ti].color_rgb;
        let tr_color = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
        let fill = if selected_tr {
            egui::Color32::from_rgb(30, 41, 59)
        } else {
            egui::Color32::from_rgb(20, 26, 37)
        };
        egui::Frame::group(ui.style()).fill(fill).show(ui, |ui| {
            ui.set_min_size(egui::vec2(header_w - 14.0, lane_h - 10.0));
            ui.set_max_size(egui::vec2(header_w - 14.0, lane_h - 10.0));
            ui.vertical(|ui| {
                let lbl = egui::RichText::new(&self.project.tracks[ti].name)
                    .strong()
                    .color(tr_color);
                if ui.selectable_label(selected_tr, lbl).clicked() {
                    self.selected_track_idx = ti;
                }
                changed |= draw_track_controls_row(
                    ui,
                    &mut self.project.tracks[ti],
                    &mut self.auto_lane_mode,
                );
                ui.label(
                    egui::RichText::new(format!("{:+.1} dB", self.project.tracks[ti].gain_db))
                        .monospace()
                        .small(),
                );
            });
        });
        changed
    }
}
