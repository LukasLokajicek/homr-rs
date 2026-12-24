//! fillPoly for polygons of whole pixels, without antialiasing (modules/imgproc/src/drawing.cpp): the outline is
//! drawn with 8-connected lines, then the inside is filled with the even-odd rule.
use crate::{Image, Point};

const XY_SHIFT: u32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

struct Edge {
    y0: i64,
    y1: i64,
    x: i64,
    dx: i64,
}

/// Cuts the line to the image; false when it lies outside.
fn clip_line(width: i64, height: i64, a: &mut (i64, i64), b: &mut (i64, i64)) -> bool {
    let (right, bottom) = (width - 1, height - 1);
    if width <= 0 || height <= 0 {
        return false;
    }
    let sides = |x: i64| (x < 0) as i32 + (x > right) as i32 * 2;
    let code = |p: &(i64, i64)| sides(p.0) + (p.1 < 0) as i32 * 4 + (p.1 > bottom) as i32 * 8;
    let (mut c1, mut c2) = (code(a), code(b));
    if c1 & c2 == 0 && c1 | c2 != 0 {
        if c1 & 12 != 0 {
            let y = if c1 < 8 { 0 } else { bottom };
            a.0 += ((y - a.1) as f64 * (b.0 - a.0) as f64 / (b.1 - a.1) as f64) as i64;
            a.1 = y;
            c1 = sides(a.0);
        }
        if c2 & 12 != 0 {
            let y = if c2 < 8 { 0 } else { bottom };
            b.0 += ((y - b.1) as f64 * (b.0 - a.0) as f64 / (b.1 - a.1) as f64) as i64;
            b.1 = y;
            c2 = sides(b.0);
        }
        if c1 & c2 == 0 && c1 | c2 != 0 {
            if c1 != 0 {
                let x = if c1 == 1 { 0 } else { right };
                a.1 += ((x - a.0) as f64 * (b.1 - a.1) as f64 / (b.0 - a.0) as f64) as i64;
                a.0 = x;
                c1 = 0;
            }
            if c2 != 0 {
                let x = if c2 == 1 { 0 } else { right };
                b.1 += ((x - b.0) as f64 * (b.1 - a.1) as f64 / (b.0 - a.0) as f64) as i64;
                b.0 = x;
                c2 = 0;
            }
        }
    }
    c1 | c2 == 0
}

/// An 8-connected line, drawn from left to right.
pub(crate) fn line(image: &mut Image, mut a: (i64, i64), mut b: (i64, i64), value: u8) {
    if !clip_line(image.width as i64, image.height as i64, &mut a, &mut b) {
        return;
    }
    if b.0 < a.0 {
        std::mem::swap(&mut a, &mut b);
    }
    let (mut dx, mut dy) = (b.0 - a.0, (b.1 - a.1).abs());
    let down = if b.1 < a.1 { -1 } else { 1 };
    // Each step moves along the longer axis, and along the shorter one when the error asks for it.
    let (mut along, mut across) = ((1, 0), (0, down));
    if dy > dx {
        std::mem::swap(&mut dx, &mut dy);
        std::mem::swap(&mut along, &mut across);
    }
    let mut error = dx - 2 * dy;
    let (mut x, mut y) = a;
    for _ in 0..=dx {
        image.data[y as usize * image.width + x as usize] = value;
        let turn = error < 0;
        error += -2 * dy + if turn { 2 * dx } else { 0 };
        x += along.0 + if turn { across.0 } else { 0 };
        y += along.1 + if turn { across.1 } else { 0 };
    }
}

fn collect_edges(image: &mut Image, polygon: &[Point], edges: &mut Vec<Edge>, value: u8) {
    let (w, h) = (image.width as i64, image.height as i64);
    let inside = |p: (i64, i64)| p.0 >= 0 && p.0 < w && p.1 >= 0 && p.1 < h;
    let Some(last) = polygon.last() else { return };
    let mut p0 = (last.x as i64, last.y as i64);
    for p in polygon {
        let p1 = (p.x as i64, p.y as i64);
        let (a, b) = (p0, p1);
        p0 = p1;
        line(image, a, b, value);
        // The clipped ends give a more exact slope.
        let (mut t0, mut t1) = (a, b);
        let (mut y0, mut y1) = (a.1, b.1);
        if !inside(a) || !inside(b) {
            clip_line(w, h, &mut t0, &mut t1);
            if t0.1 != t1.1 {
                (y0, y1) = (t0.1, t1.1);
            }
        }
        if a.1 == b.1 {
            continue;
        }
        let (x0, x1) = (t0.0 << XY_SHIFT, t1.0 << XY_SHIFT);
        let dx = (x1 - x0) / (y1 - y0);
        edges.push(if a.1 < b.1 {
            Edge { y0: a.1, y1: b.1, x: x0 + (a.1 - y0) * dx, dx }
        } else {
            Edge { y0: b.1, y1: a.1, x: x1 + (b.1 - y1) * dx, dx }
        });
    }
}

fn fill_edges(image: &mut Image, mut edges: Vec<Edge>, value: u8) {
    let (w, h) = (image.width as i64, image.height as i64);
    if edges.len() < 2 {
        return;
    }
    edges.sort_by_key(|e| (e.y0, e.x, e.dx));
    let y_end = edges.iter().map(|e| e.y1).max().unwrap().min(h);
    let mut waiting = 0;
    let mut active: Vec<usize> = Vec::new();
    for y in edges[0].y0..y_end {
        active.retain(|&i| edges[i].y1 != y);
        // New edges go before the first active one that is not to their left.
        let mut at = 0;
        while waiting < edges.len() && edges[waiting].y0 == y {
            while at < active.len() && edges[active[at]].x < edges[waiting].x {
                at += 1;
            }
            active.insert(at, waiting);
            at += 1;
            waiting += 1;
        }
        for pair in active.chunks_exact(2) {
            let (a, b) = (edges[pair[0]].x, edges[pair[1]].x);
            if y >= 0 {
                let x1 = ((a.min(b) + XY_ONE - 1) >> XY_SHIFT).max(0);
                let x2 = (a.max(b) >> XY_SHIFT).min(w - 1);
                if x1 <= x2 {
                    image.row_mut(y as usize)[x1 as usize..=x2 as usize].fill(value);
                }
            }
            for &i in pair {
                edges[i].x += edges[i].dx;
            }
        }
        active.sort_by_key(|&i| edges[i].x);
    }
}

pub fn fill_poly(image: &mut Image, polygons: &[&[Point]], value: u8) {
    assert_eq!(image.channels, 1);
    let mut edges = Vec::new();
    for polygon in polygons {
        collect_edges(image, polygon, &mut edges, value);
    }
    fill_edges(image, edges, value);
}
