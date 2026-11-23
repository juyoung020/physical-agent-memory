//! 결과 그림(PNG): 과제군 × 조건 묶음 막대. 글꼴은 DejaVu Sans 를 ab_glyph 로 직접 읽음.

use plotters::prelude::*;
use std::path::Path;

pub fn init_font() {
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"] {
        if let Ok(b) = std::fs::read(p) {
            let b: &'static [u8] = Box::leak(b.into_boxed_slice());
            let _ = plotters::style::register_font("sans-serif", FontStyle::Normal, b);
            return;
        }
    }
}

pub const COLORS: [RGBColor; 4] = [RGBColor(0x9a, 0x9a, 0x9a), RGBColor(0x1f, 0x6f, 0xd1), RGBColor(0x7a, 0xb6, 0xf0), RGBColor(0xe0, 0x8a, 0x1e)];

/// groups: x 축 이름들, series: (조건 이름, 값들 — NaN 은 빈 칸), log: y 로그 축
pub fn grouped_bars(path: &Path, title: &str, ylabel: &str, groups: &[String], series: &[(String, Vec<f64>)], log: bool, ymax_hint: Option<f64>) {
    let root = BitMapBackend::new(path, (1400, 640)).into_drawing_area();
    root.fill(&WHITE).unwrap();
    let ns = series.len().max(1);
    let vmax = series.iter().flat_map(|s| s.1.iter()).copied().filter(|v| v.is_finite()).fold(0.0f64, f64::max);
    let vmin = series.iter().flat_map(|s| s.1.iter()).copied().filter(|v| v.is_finite() && *v > 0.0).fold(f64::INFINITY, f64::min);
    let top = ymax_hint.unwrap_or(vmax * 1.18).max(1e-6);
    let ng = groups.len();
    let mut ch = ChartBuilder::on(&root);
    ch.caption(title, ("sans-serif", 26)).margin(14).x_label_area_size(90).y_label_area_size(80);
    if log {
        let lo = (vmin / 2.0).max(1e-3);
        let mut c = ch.build_cartesian_2d(0.0f64..ng as f64, (lo..top * 2.0).log_scale()).unwrap();
        c.configure_mesh()
            .disable_x_mesh()
            .light_line_style(WHITE)
            .x_labels(0)
            .y_desc(ylabel)
            .label_style(("sans-serif", 17))
            .axis_desc_style(("sans-serif", 19))
            .draw()
            .unwrap();
        for (si, (name, vals)) in series.iter().enumerate() {
            let col = COLORS[si % COLORS.len()];
            c.draw_series(vals.iter().enumerate().filter(|(_, v)| v.is_finite() && **v > 0.0).map(|(g, v)| {
                let x0 = g as f64 + 0.1 + 0.8 * si as f64 / ns as f64;
                Rectangle::new([(x0, lo), (x0 + 0.8 / ns as f64 * 0.92, *v)], col.filled())
            }))
            .unwrap()
            .label(name.clone())
            .legend(move |(x, y)| Rectangle::new([(x, y - 7), (x + 16, y + 7)], col.filled()));
            c.draw_series(vals.iter().enumerate().filter(|(_, v)| v.is_finite() && **v > 0.0).map(|(g, v)| {
                let x0 = g as f64 + 0.1 + 0.8 * (si as f64 + 0.5) / ns as f64;
                Text::new(fmt(*v), (x0 - 0.035, *v * 1.12), ("sans-serif", 14))
            }))
            .unwrap();
        }
        c.configure_series_labels().position(SeriesLabelPosition::UpperLeft).background_style(WHITE.mix(0.9)).border_style(BLACK).label_font(("sans-serif", 17)).draw().unwrap();
        labels(&root, groups, ng);
    } else {
        let mut c = ch.build_cartesian_2d(0.0f64..ng as f64, 0.0f64..top).unwrap();
        c.configure_mesh()
            .disable_x_mesh()
            .light_line_style(WHITE)
            .x_labels(0)
            .y_desc(ylabel)
            .label_style(("sans-serif", 17))
            .axis_desc_style(("sans-serif", 19))
            .draw()
            .unwrap();
        for (si, (name, vals)) in series.iter().enumerate() {
            let col = COLORS[si % COLORS.len()];
            c.draw_series(vals.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(g, v)| {
                let x0 = g as f64 + 0.1 + 0.8 * si as f64 / ns as f64;
                Rectangle::new([(x0, 0.0), (x0 + 0.8 / ns as f64 * 0.92, v.max(top * 0.004))], col.filled())
            }))
            .unwrap()
            .label(name.clone())
            .legend(move |(x, y)| Rectangle::new([(x, y - 7), (x + 16, y + 7)], col.filled()));
            c.draw_series(vals.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(g, v)| {
                let x0 = g as f64 + 0.1 + 0.8 * (si as f64 + 0.5) / ns as f64;
                Text::new(fmt(*v), (x0 - 0.035, *v + top * 0.015), ("sans-serif", 14))
            }))
            .unwrap();
        }
        c.configure_series_labels().position(SeriesLabelPosition::UpperLeft).background_style(WHITE.mix(0.9)).border_style(BLACK).label_font(("sans-serif", 17)).draw().unwrap();
        labels(&root, groups, ng);
    }
    root.present().unwrap();
}

fn fmt(v: f64) -> String {
    if v >= 100.0 {
        format!("{v:.0}")
    } else if v >= 10.0 {
        format!("{v:.0}")
    } else if v >= 1.0 {
        format!("{v:.1}")
    } else if v >= 0.01 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

/// x 축 묶음 이름(두 줄까지)
fn labels(root: &DrawingArea<BitMapBackend, plotters::coord::Shift>, groups: &[String], ng: usize) {
    let (w, h) = root.dim_in_pixel();
    let (x0, x1) = (14.0 + 80.0, w as f64 - 14.0);
    for (g, name) in groups.iter().enumerate() {
        let cx = x0 + (x1 - x0) * (g as f64 + 0.5) / ng as f64;
        let mut lines: Vec<String> = vec![];
        let mut cur = String::new();
        for word in name.split(' ') {
            if cur.len() + word.len() > 16 && !cur.is_empty() {
                lines.push(cur.clone());
                cur.clear();
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(word);
        }
        lines.push(cur);
        for (li, l) in lines.iter().take(3).enumerate() {
            let tw = l.len() as f64 * 8.0;
            root.draw(&Text::new(l.clone(), ((cx - tw / 2.0) as i32, h as i32 - 84 + li as i32 * 22), ("sans-serif", 17))).unwrap();
        }
    }
}
