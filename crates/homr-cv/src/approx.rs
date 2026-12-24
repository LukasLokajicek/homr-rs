//! arcLength and approxPolyDP for closed outlines of whole-pixel points (modules/geometry/src).
use crate::Point;

/// The length of a closed outline.
pub fn arc_length(points: &[Point]) -> f64 {
    let Some(mut prev) = points.last() else { return 0.0 };
    let mut length = 0.0;
    for p in points {
        let (dx, dy) = (p.x as f32 - prev.x as f32, p.y as f32 - prev.y as f32);
        length += (dx * dx + dy * dy).sqrt() as f64;
        prev = p;
    }
    length
}

/// The offset from a to b.
fn offset(a: Point, b: Point) -> (f64, f64) {
    ((b.x - a.x) as f64, (b.y - a.y) as f64)
}

fn square((x, y): (f64, f64)) -> f64 {
    x * x + y * y
}

/// Leaves out points of a closed outline that lie within `epsilon` of the line without them (Douglas and Peucker).
pub fn approx_poly_dp(points: &[Point], epsilon: f64) -> Vec<Point> {
    let count = points.len();
    if count == 0 {
        return Vec::new();
    }
    let eps = epsilon * epsilon;
    // Two points far from each other: three times the farthest one from the last.
    let mut start = 0;
    let mut farthest = 0;
    let mut distance = 0.0;
    for _ in 0..3 {
        start = (start + farthest) % count;
        distance = 0.0;
        // As in OpenCV, the step stays as it was when all points are equal.
        for j in 1..count {
            let d = square(offset(points[start], points[(start + j) % count]));
            if d > distance {
                distance = d;
                farthest = j;
            }
        }
    }
    let mut kept = Vec::new();
    if distance <= eps {
        kept.push(points[start]);
    } else {
        let other = (start + farthest) % count;
        let mut open = vec![(other, start), (start, other)];
        while let Some((from, to)) = open.pop() {
            let line = offset(points[from], points[to]);
            let length = square(line);
            let mut largest = 0.0;
            let mut at = from;
            let mut i = (from + 1) % count;
            while i != to {
                let p = offset(points[from], points[i]);
                let along = p.0 * line.0 + p.1 * line.1;
                let d = if along < 0.0 {
                    square(p) * length
                } else if along > length {
                    square(offset(points[to], points[i])) * length
                } else {
                    let across = p.1 * line.0 - p.0 * line.1;
                    across * across
                };
                if d > largest {
                    largest = d;
                    at = i;
                }
                i = (i + 1) % count;
            }
            if largest <= eps * length {
                kept.push(points[from]);
            } else {
                open.push((at, to));
                open.push((from, at));
            }
        }
    }
    drop_points_on_lines(kept, eps)
}

/// The last step of approxPolyDP: points almost on the line between their neighbours go too. It reads and writes the
/// same list, which wraps around.
fn drop_points_on_lines(mut p: Vec<Point>, eps: f64) -> Vec<Point> {
    let count = p.len();
    let mut left = count;
    let next = |i: usize| if i + 1 >= count { 0 } else { i + 1 };
    let mut read = count - 1;
    let mut start = p[read];
    read = next(read);
    let mut write = read;
    let mut point = p[read];
    read = next(read);
    let mut i = 0;
    while i < count && left > 2 {
        let end = p[read];
        read = next(read);
        let line = offset(start, end);
        let a = offset(start, point);
        let b = offset(point, end);
        let across = a.0 * line.1 - a.1 * line.0;
        let forward = a.0 * b.0 + a.1 * b.1;
        if across * across <= 0.5 * eps * square(line) && line.0 != 0.0 && line.1 != 0.0 && forward >= 0.0 {
            left -= 1;
            p[write] = end;
            start = end;
            write = next(write);
            point = p[read];
            read = next(read);
            i += 2;
            continue;
        }
        p[write] = point;
        start = point;
        write = next(write);
        point = end;
        i += 1;
    }
    p.truncate(left);
    p
}
