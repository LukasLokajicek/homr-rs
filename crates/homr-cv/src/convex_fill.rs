//! fillConvexPoly for whole-pixel corners, without antialiasing (modules/imgproc/src/drawing.cpp).
use crate::fill::line;
use crate::{Image, Point};

const XY_SHIFT: u32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// One side of the polygon on its way down from the top corner.
#[derive(Clone, Copy)]
struct Side {
    corner: usize,
    /// To the next corner, around the polygon.
    step: usize,
    x: i64,
    dx: i64,
    bottom: i64,
}

/// Fills a convex polygon with its outline. For one that is not convex, the result is OpenCV's too.
pub fn fill_convex_poly(image: &mut Image, polygon: &[Point], value: u8) {
    assert_eq!(image.channels, 1);
    let n = polygon.len();
    let (w, h) = (image.width as i64, image.height as i64);
    let corner = |i: usize| (polygon[i].x as i64, polygon[i].y as i64);
    for i in 0..n {
        line(image, corner((i + n - 1) % n), corner(i), value);
    }
    if n < 3 {
        return;
    }
    let (mut top, mut top_index) = (corner(0).1, 0);
    let (mut bottom, mut left, mut right) = (corner(0).1, corner(0).0, corner(0).0);
    for i in 0..n {
        let (x, y) = corner(i);
        if y < top {
            (top, top_index) = (y, i);
        }
        bottom = bottom.max(y);
        left = left.min(x);
        right = right.max(x);
    }
    if right < 0 || bottom < 0 || left >= w || top >= h {
        return;
    }
    let side = |step| Side { corner: top_index, step, x: -XY_ONE, dx: 0, bottom: top };
    let mut sides = [side(1), side(n - 1)];
    let mut corners_left = n;
    for y in top..=bottom.min(h - 1) {
        for side in &mut sides {
            if y < side.bottom {
                continue;
            }
            let mut from = side.corner;
            let mut to = (from + side.step) % n;
            loop {
                if corners_left == 0 {
                    return;
                }
                corners_left -= 1;
                let end = corner(to).1;
                if end > y {
                    let (x0, x1) = (corner(from).0 << XY_SHIFT, corner(to).0 << XY_SHIFT);
                    // Rounded, as the slope of fillPoly is not.
                    let dx = ((x1 - x0) * 2 + (end - y)) / (2 * (end - y));
                    *side = Side { corner: to, step: side.step, x: x0, dx, bottom: end };
                    break;
                }
                from = to;
                to = (to + side.step) % n;
            }
        }
        if y >= 0 {
            let (a, b) = (sides[0].x, sides[1].x);
            let x1 = ((a.min(b) + XY_ONE / 2) >> XY_SHIFT).max(0);
            let x2 = ((a.max(b) + XY_ONE / 2) >> XY_SHIFT).min(w - 1);
            if x1 <= x2 {
                image.row_mut(y as usize)[x1 as usize..=x2 as usize].fill(value);
            }
        }
        for side in &mut sides {
            side.x += side.dx;
        }
    }
}
