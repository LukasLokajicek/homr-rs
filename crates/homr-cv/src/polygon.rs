//! Rotated rectangles and convex polygons: minAreaRect, boxPoints, intersectConvexConvex, pointPolygonTest,
//! rotatedRectangleIntersection (modules/geometry/src) and ellipse2Poly (modules/imgproc/src/drawing.cpp).
//!
//! OpenCV works in single precision here, and so does every step below: homr cuts the results to whole pixels, where
//! the last bit decides.
use crate::{convex_hull, Point};
use std::f64::consts::PI;

/// OpenCV's RotatedRect as Python sees it: the numbers are doubles, the functions here round them to single precision
/// as the way into OpenCV does.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct RotatedRect {
    pub center: (f64, f64),
    /// Width and height.
    pub size: (f64, f64),
    /// In degrees.
    pub angle: f64,
}

type Point2f = (f32, f32);

fn to_f32(p: (f64, f64)) -> Point2f {
    (p.0 as f32, p.1 as f32)
}

pub(crate) fn to_f64(p: Point2f) -> (f64, f64) {
    (p.0 as f64, p.1 as f64)
}

fn sub(a: Point2f, b: Point2f) -> Point2f {
    (a.0 - b.0, a.1 - b.1)
}

fn cross(a: Point2f, b: Point2f) -> f64 {
    a.0 as f64 * b.1 as f64 - a.1 as f64 * b.0 as f64
}

fn dot(a: Point2f, b: Point2f) -> f64 {
    a.0 as f64 * b.0 as f64 + a.1 as f64 * b.1 as f64
}

fn length(v: Point2f) -> f32 {
    dot(v, v).sqrt() as f32
}

/// The corners of a rotated rectangle, in OpenCV's order.
pub fn box_points(rect: &RotatedRect) -> [(f32, f32); 4] {
    corners(to_f32(rect.center), to_f32(rect.size), rect.angle as f32)
}

fn corners((x, y): Point2f, (width, height): Point2f, angle: f32) -> [Point2f; 4] {
    let angle = angle as f64 * PI / 180.0;
    let b = angle.cos() as f32 * 0.5;
    let a = angle.sin() as f32 * 0.5;
    let (ah, aw, bh, bw) = (a * height, a * width, b * height, b * width);
    [(x - ah - bw, y + bh - aw), (x + ah - bw, y - bh - aw), (x + ah + bw, y - bh + aw), (x - ah + bw, y + bh + aw)]
}

/// The smallest rectangle around the points. The angle is in -90..0.
pub fn min_area_rect(points: &[Point]) -> RotatedRect {
    let hull: Vec<Point2f> = convex_hull(points).iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let mut angle = -PI / 2.0;
    let (center, mut size): (Point2f, Point2f);
    match hull[..] {
        [] => (center, size) = Default::default(),
        [p] => (center, size) = (p, (0.0, 0.0)),
        [p, q] => {
            center = ((p.0 + q.0) * 0.5, (p.1 + q.1) * 0.5);
            let (dx, dy) = to_f64(sub(p, q));
            let long = (dx * dx + dy * dy).sqrt() as f32;
            size = (0.0, long);
            if dx == 0.0 {
                size = (long, 0.0);
            } else if dy < 0.0 {
                angle = dy.atan2(dx);
                size = (long, 0.0);
            } else if dy > 0.0 {
                angle = -dx.atan2(dy);
            }
        }
        _ => {
            let (corner, v1, v2) = rotating_calipers(&hull);
            center = (corner.0 + (v1.0 + v2.0) * 0.5, corner.1 + (v1.1 + v2.1) * 0.5);
            size = (length(v2), length(v1));
            if v1.0 == 0.0 && v1.1 > 0.0 {
                size = (size.1, size.0);
            } else {
                angle = -(v1.0 as f64).atan2(v1.1 as f64);
            }
        }
    }
    RotatedRect { center: to_f64(center), size: to_f64(size), angle: (angle * 180.0 / PI) as f32 as f64 }
}

/// Turns a rectangle around the hull, side by side, and returns the smallest: a corner and its two sides.
fn rotating_calipers(points: &[Point2f]) -> (Point2f, Point2f, Point2f) {
    let n = points.len();
    let after = |i: usize| if i + 1 == n { 0 } else { i + 1 };
    let sides: Vec<Point2f> = (0..n).map(|i| sub(points[after(i)], points[i])).collect();
    let inverse_lengths: Vec<f32> = sides.iter().map(|&s| (1.0 / dot(s, s).sqrt()) as f32).collect();
    let (mut left, mut bottom, mut right, mut top) = (0, 0, 0, 0);
    for (i, p) in points.iter().enumerate() {
        if p.0 < points[left].0 {
            left = i;
        }
        if p.0 > points[right].0 {
            right = i;
        }
        if p.1 > points[top].1 {
            top = i;
        }
        if p.1 < points[bottom].1 {
            bottom = i;
        }
    }
    // The points where the four sides of the rectangle touch the hull.
    let mut touching = [bottom, right, top, left];
    let mut smallest = f32::MAX;
    let mut best = Default::default();
    for _ in 0..n {
        // The hull's next side with the least turn, each seen from its side of the rectangle.
        let side = |k: usize| sides[touching[k]];
        let turned = [side(0), (side(1).1, -side(1).0), (-side(2).0, -side(2).1), (-side(3).1, side(3).0)];
        let mut main = 0;
        for i in 1..4 {
            let (a, b) = (turned[i], turned[main]);
            if a.1 * b.0 + -a.0 * b.1 < 0.0 {
                main = i;
            }
        }
        let at = touching[main];
        let (x, y) = (sides[at].0 * inverse_lengths[at], sides[at].1 * inverse_lengths[at]);
        let (a, b) = [(x, y), (y, -x), (-x, -y), (-y, x)][main];
        touching[main] = after(at);

        let across = sub(points[touching[1]], points[touching[3]]);
        let width = across.0 * a + across.1 * b;
        let up = sub(points[touching[2]], points[touching[0]]);
        let height = -up.0 * b + up.1 * a;
        let area = width * height;
        if area <= smallest {
            smallest = area;
            best = (points[touching[3]], points[touching[0]], a, b, width, height);
        }
    }
    let (left, bottom, a1, b1, width, height) = best;
    let (a2, b2) = (-b1, a1);
    let c1 = a1 * left.0 + left.1 * b1;
    let c2 = a2 * bottom.0 + bottom.1 * b2;
    let inverse = 1.0 / (a1 * b2 - a2 * b1);
    let corner = ((c1 * b2 - c2 * b1) * inverse, (a1 * c2 - a2 * c1) * inverse);
    (corner, (a1 * width, b1 * width), (a2 * height, b2 * height))
}

/// Sines of 0..=450 degrees as OpenCV's table has them: rounded to seven decimals.
fn sine(degrees: i32) -> f64 {
    // The table's text has seven decimals, and the compiler made single precision of it.
    let rounded = ((degrees as f64).to_radians().sin() * 1e7).round() / 1e7;
    rounded as f32 as f64
}

/// The outline of an ellipse with half the axes `axes`, turned by `angle` degrees: a point for every `delta` degrees
/// of the arc, without repeated points.
pub fn ellipse_2_poly(
    center: Point,
    axes: (i32, i32),
    angle: i32,
    arc_start: i32,
    arc_end: i32,
    delta: i32,
) -> Vec<Point> {
    assert!(0 < delta && delta <= 180);
    // OpenCV takes off full turns one by one, and leaves 360 as it is.
    let within_a_turn = |a: i32| if (0..=360).contains(&a) { a } else { a.rem_euclid(360) };
    let angle = within_a_turn(angle);
    let (mut start, mut end) = (arc_start.min(arc_end), arc_start.max(arc_end));
    while start < 0 {
        (start, end) = (start + 360, end + 360);
    }
    while end > 360 {
        (start, end) = (start - 360, end - 360);
    }
    if end - start > 360 {
        (start, end) = (0, 360);
    }
    let (sin, cos) = (sine(angle), sine(450 - angle));
    let mut points: Vec<Point> = Vec::new();
    for i in (start..end + delta).step_by(delta as usize) {
        let at = i.min(end);
        let at = if at < 0 { at + 360 } else { at };
        let (x, y) = (axes.0 as f64 * sine(450 - at), axes.1 as f64 * sine(at));
        let p = Point {
            x: (center.x as f64 + x * cos - y * sin).round_ties_even() as i32,
            y: (center.y as f64 + x * sin + y * cos).round_ties_even() as i32,
        };
        if points.last() != Some(&p) {
            points.push(p);
        }
    }
    if points.len() == 1 {
        points = vec![center; 2];
    }
    points
}

/// pointPolygonTest without the distance: 1 inside, 0 on the outline, -1 outside.
pub fn point_polygon_test(polygon: &[Point], point: Point) -> i32 {
    let as_wide = |p: &Point| (p.x as i64, p.y as i64);
    let Some(last) = polygon.last() else { return -1 };
    let (x, y) = as_wide(&point);
    let mut v = as_wide(last);
    let mut inside = false;
    for p in polygon {
        let v0 = v;
        v = as_wide(p);
        if (v0.1 <= y && v.1 <= y) || (v0.1 > y && v.1 > y) || (v0.0 < x && v.0 < x) {
            let between = v0.0.min(v.0) <= x && x <= v0.0.max(v.0);
            if y == v.1 && (x == v.0 || (y == v0.1 && between)) {
                return 0;
            }
            continue;
        }
        let distance = (y - v0.1) * (v.0 - v0.0) - (x - v0.0) * (v.1 - v0.1);
        if distance == 0 {
            return 0;
        }
        inside ^= (if v.1 < v0.1 { -distance } else { distance }) > 0;
    }
    if inside {
        1
    } else {
        -1
    }
}

/// The same for corners in single precision, which intersectConvexConvex may ask about.
fn is_inside_or_on(polygon: &[Point2f], (x, y): Point2f) -> bool {
    let mut v = polygon[polygon.len() - 1];
    let mut inside = false;
    for &p in polygon {
        let v0 = v;
        v = p;
        if (v0.1 <= y && v.1 <= y) || (v0.1 > y && v.1 > y) || (v0.0 < x && v.0 < x) {
            let between = (v0.0 <= x && x <= v.0) || (v.0 <= x && x <= v0.0);
            if y == v.1 && (x == v.0 || (y == v0.1 && between)) {
                return true;
            }
            continue;
        }
        let distance = (y - v0.1) as f64 * (v.0 - v0.0) as f64 - (x - v0.0) as f64 * (v.1 - v0.1) as f64;
        if distance == 0.0 {
            return true;
        }
        inside ^= (if v.1 < v0.1 { -distance } else { distance }) > 0.0;
    }
    inside
}

/// The sign of the area of a triangle, which tells on which side of ab the point c lies.
fn area_sign(a: Point2f, b: Point2f, c: Point2f) -> i32 {
    let area = (b.0 - a.0) as f64 * (c.1 - a.1) as f64 - (c.0 - a.0) as f64 * (b.1 - a.1) as f64;
    (area > 1e-5) as i32 - (area < -1e-5) as i32
}

enum Crossing {
    None,
    Overlap,
    At(Point2f),
}

fn cross_parallel(a: Point2f, b: Point2f, c: Point2f, d: Point2f) -> Crossing {
    // Whether r lies on pq, when the three are known to be on one line.
    let between = |p: Point2f, q: Point2f, r: Point2f| {
        let (p, q, r) = if p.0 != q.0 { (p.0, q.0, r.0) } else { (p.1, q.1, r.1) };
        (p <= r && r <= q) || (p >= r && r >= q)
    };
    // Segments on one line overlap when at least two of their ends lie on the other one.
    let ends = [between(a, b, c), between(a, b, d), between(c, d, a), between(c, d, b)];
    if area_sign(a, b, c) == 0 && ends.iter().filter(|&&on| on).count() >= 2 {
        Crossing::Overlap
    } else {
        Crossing::None
    }
}

fn cross_segments(a: Point2f, b: Point2f, c: Point2f, d: Point2f) -> Crossing {
    let [(ax, ay), (bx, by), (cx, cy), (dx, dy)] = [a, b, c, d].map(to_f64);
    let denominator = (ax - bx) * (dy - cy) - (ay - by) * (dx - cx);
    if denominator == 0.0 {
        return cross_parallel(a, b, c, d);
    }
    let s = ((dy - ay) * (ax - cx) + (ax - dx) * (ay - cy)) / denominator;
    let t = ((by - ay) * (ax - cx) + (cy - ay) * (bx - ax)) / denominator;
    if s < 0.0 || s > 1.0 || t < 0.0 || t > 1.0 {
        return Crossing::None;
    }
    Crossing::At(((ax + s * (bx - ax)) as f32, (ay + s * (by - ay)) as f32))
}

/// The points as single precision, turning the way intersectConvexConvex needs.
fn turned(points: &[Point]) -> Vec<Point2f> {
    let mut p: Vec<Point2f> = points.iter().map(|p| (p.x as f32, p.y as f32)).collect();
    let first = sub(p[0], p[p.len() - 1]);
    let turn = p.windows(2).map(|w| cross(first, sub(w[1], w[0]))).find(|&s| s != 0.0);
    if turn.is_some_and(|s| s < 0.0) {
        p.reverse();
    }
    p
}

/// The area two convex polygons have in common, or -1 where OpenCV gives up, as it can for polygons that are not
/// convex. Polygons that only touch have none.
pub fn intersect_convex_convex(p1: &[Point], p2: &[Point]) -> f32 {
    if p1.len() < 2 || p2.len() < 2 {
        return 0.0;
    }
    let (p, q) = (turned(p1), turned(p2));
    let common = match common_outline(&p, &q) {
        Ok(common) => common,
        Err(area) => return area,
    };
    // OpenCV drops the last point when it is the first one again: a single point always is, and does not count.
    let outline = if common.len() > 1 {
        &common[..]
    } else if q.iter().all(|&v| is_inside_or_on(&p, v)) {
        &q[..]
    } else if p.iter().all(|&v| is_inside_or_on(&q, v)) {
        &p[..]
    } else {
        return 0.0;
    };
    let mut area = 0.0;
    let mut previous = outline[outline.len() - 1];
    for &v in outline {
        area += cross(previous, v);
        previous = v;
    }
    (area * 0.5).abs() as f32
}

/// O'Rourke's walk along both outlines ("Computational Geometry in C", chapter 7): the points around the common area.
/// An error is the answer where the walk ends early: 0 when the polygons lie side by side, -1 for too many points.
fn common_outline(p: &[Point2f], q: &[Point2f]) -> Result<Vec<Point2f>, f32> {
    #[derive(PartialEq, Clone, Copy)]
    enum Inside {
        P,
        Q,
        Unknown,
    }
    fn add(out: &mut Vec<Point2f>, v: Point2f) {
        if out.last() != Some(&v) {
            out.push(v);
        }
    }
    let (n, m) = (p.len(), q.len());
    let (mut a, mut b) = (0, 0);
    // Steps on each outline since they first crossed.
    let (mut a_steps, mut b_steps) = (0, 0);
    let mut inside = Inside::Unknown;
    let mut first = true;
    let mut out: Vec<Point2f> = Vec::new();
    loop {
        let (a1, b1) = ((a + n - 1) % n, (b + m - 1) % m);
        let (side_p, side_q) = (sub(p[a], p[a1]), sub(q[b], q[b1]));
        let turn = area_sign((0.0, 0.0), side_p, side_q);
        let a_in_q = area_sign(q[b1], q[b], p[a]);
        let b_in_p = area_sign(p[a1], p[a], q[b]);
        match cross_segments(p[a1], p[a], q[b1], q[b]) {
            Crossing::At(v) => {
                if inside == Inside::Unknown && first {
                    (a_steps, b_steps) = (0, 0);
                    first = false;
                    out.push(v);
                }
                add(&mut out, v);
                if a_in_q > 0 {
                    inside = Inside::P;
                } else if b_in_p > 0 {
                    inside = Inside::Q;
                }
            }
            Crossing::Overlap if dot(side_p, side_q) < 0.0 => return Err(0.0),
            _ => {}
        }
        if turn == 0 && a_in_q < 0 && b_in_p < 0 {
            return Err(0.0);
        }
        let step_on_p = if turn == 0 && a_in_q == 0 && b_in_p == 0 {
            inside != Inside::P
        } else if turn >= 0 {
            b_in_p > 0
        } else {
            a_in_q <= 0
        };
        if step_on_p {
            if inside == Inside::P {
                add(&mut out, p[a]);
            }
            a_steps += 1;
            a = (a + 1) % n;
        } else {
            if inside == Inside::Q {
                add(&mut out, q[b]);
            }
            b_steps += 1;
            b = (b + 1) % m;
        }
        // OpenCV counts one more: its list starts with a mark.
        let too_many = out.len() + 1 > n + m + 1;
        if !((a_steps < n || b_steps < m) && a_steps < 2 * n && b_steps < 2 * m && !too_many) {
            return if too_many { Err(-1.0) } else { Ok(out) };
        }
    }
}

/// Whether rotatedRectangleIntersection finds anything in common, touching included.
pub fn rotated_rectangles_intersect(rect1: &RotatedRect, rect2: &RotatedRect) -> bool {
    let [(c1, s1), (c2, s2)] = [rect1, rect2].map(|r| (to_f32(r.center), to_f32(r.size)));
    if s1.0 <= 0.0 || s1.1 <= 0.0 || s2.0 <= 0.0 || s2.1 <= 0.0 {
        return false;
    }
    // Moved near the origin, where single precision is finest.
    let middle = ((c1.0 + c2.0) * 0.5, (c1.1 + c2.1) * 0.5);
    let p1 = corners(sub(c1, middle), s1, rect1.angle as f32);
    let p2 = corners(sub(c2, middle), s2, rect2.angle as f32);
    let same = 1e-6 * (s1.0 * s1.1).max(s2.0 * s2.1);
    if p1.iter().zip(&p2).all(|(a, b)| (a.0 - b.0).abs() <= same && (a.1 - b.1).abs() <= same) {
        return true;
    }
    let sides = |p: &[Point2f; 4]| [0, 1, 2, 3].map(|i| sub(p[(i + 1) % 4], p[i]));
    let (v1, v2) = (sides(&p1), sides(&p2));
    for i in 0..4 {
        for j in 0..4 {
            let (x21, y21) = sub(p2[j], p1[i]);
            let ((vx1, vy1), (vx2, vy2)) = (v1[i], v2[j]);
            let det = vx2 * vy1 - vx1 * vy2;
            if (det.abs() as f64) < 1e-12 {
                continue;
            }
            let inverse = 1.0 / det;
            let t1 = (vx2 * y21 - vy2 * x21) * inverse;
            let t2 = (vx1 * y21 - vy1 * x21) * inverse;
            if (0.0..=1.0).contains(&t1) && (0.0..=1.0).contains(&t2) {
                return true;
            }
        }
    }
    // A corner is inside when it is on the same side of all four lines.
    let any_inside = |points: &[Point2f; 4], corners: &[Point2f; 4], sides: &[Point2f; 4]| {
        points.iter().any(|pt| {
            let positive =
                (0..4).filter(|&j| sides[j].1 * (corners[j].0 - pt.0) >= sides[j].0 * (corners[j].1 - pt.1)).count();
            positive == 4 || positive == 0
        })
    };
    any_inside(&p1, &p2, &v2) || any_inside(&p2, &p1, &v1)
}
