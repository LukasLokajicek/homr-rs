//! boundingRect, contourArea and convexHull for whole-pixel points (modules/geometry/src).
use crate::{Point, Rect};

pub fn bounding_rect(points: &[Point]) -> Rect {
    let Some(&first) = points.first() else { return Rect::default() };
    let (mut lo, mut hi) = (first, first);
    for p in points {
        lo = Point { x: lo.x.min(p.x), y: lo.y.min(p.y) };
        hi = Point { x: hi.x.max(p.x), y: hi.y.max(p.y) };
    }
    Rect { x: lo.x, y: lo.y, width: hi.x - lo.x + 1, height: hi.y - lo.y + 1 }
}

/// The area inside the outline, whichever way it turns.
pub fn contour_area(points: &[Point]) -> f64 {
    let Some(&last) = points.last() else { return 0.0 };
    let mut sum = 0i64;
    let mut prev = last;
    for &p in points {
        sum += prev.x as i64 * p.y as i64 - prev.y as i64 * p.x as i64;
        prev = p;
    }
    (sum as f64 * 0.5).abs()
}

fn sklansky(p: &[Point], start: usize, end: usize, nsign: i64, sign2: i64) -> Vec<usize> {
    if start == end || p[start] == p[end] {
        return vec![start];
    }
    let step = |i: usize| if end > start { i + 1 } else { i.wrapping_sub(1) };
    let after = step(end);
    let mut prev = start;
    let mut cur = step(prev);
    let mut next = step(cur);
    let mut stack = vec![prev, cur, next];
    while next != after {
        let by = (p[next].y - p[cur].y) as i64;
        if by.signum() == nsign {
            next = step(next);
            *stack.last_mut().unwrap() = next;
            continue;
        }
        let (ax, ay) = ((p[cur].x - p[prev].x) as i64, (p[cur].y - p[prev].y) as i64);
        let bx = (p[next].x - p[cur].x) as i64;
        if (ay * bx - ax * by).signum() == sign2 && (ax != 0 || ay != 0) {
            prev = cur;
            cur = next;
            next = step(next);
            stack.push(next);
        } else if prev == start {
            cur = next;
            stack[1] = cur;
            next = step(next);
            stack[2] = next;
        } else {
            let n = stack.len();
            stack[n - 2] = next;
            cur = prev;
            prev = stack[n - 4];
            stack.pop();
        }
    }
    stack.pop();
    stack
}

/// The corners of the convex hull, in the order convexHull gives with its default arguments.
pub fn convex_hull(points: &[Point]) -> Vec<Point> {
    let total = points.len();
    if total == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by_key(|&i| (points[i].x, points[i].y, i));
    let p: Vec<Point> = order.iter().map(|&i| points[i]).collect();
    if p[0] == p[total - 1] {
        return vec![points[0]];
    }
    let (mut lowest, mut highest) = (0, 0);
    for i in 1..total {
        if p[lowest].y > p[i].y {
            lowest = i;
        }
        if p[highest].y < p[i].y {
            highest = i;
        }
    }
    let mut hull = Vec::new();
    // Upper half, right part first, as the hull is not clockwise.
    let tl = sklansky(&p, total - 1, highest, -1, -1);
    let tr = sklansky(&p, 0, highest, -1, 1);
    hull.extend_from_slice(&tl[..tl.len() - 1]);
    hull.extend(tr[1..].iter().rev());
    let stop = if tr.len() > 2 {
        Some(tr[1])
    } else if tl.len() > 2 {
        Some(tl[tl.len() - 2])
    } else {
        None
    };
    // Lower half.
    let mut bl = sklansky(&p, 0, lowest, 1, -1);
    let mut br = sklansky(&p, total - 1, lowest, 1, 1);
    if let Some(stop) = stop {
        let check = if bl.len() > 2 {
            Some(bl[1])
        } else if bl.len() + br.len() > 2 {
            Some(br[2 - bl.len()])
        } else {
            None
        };
        // All points on one line: the lower half is the upper one mirrored, except its ends.
        if check.is_some_and(|c| c == stop || p[c] == p[stop]) {
            bl.truncate(2);
            br.truncate(2);
        }
    }
    hull.extend_from_slice(&bl[..bl.len() - 1]);
    hull.extend(br[1..].iter().rev());

    let mut hull: Vec<usize> = hull.into_iter().map(|i| order[i]).collect();
    start_in_order(&mut hull);
    hull.into_iter().map(|i| points[i]).collect()
}

/// Turns the hull so that its indices rise or fall throughout, where that is possible.
fn start_in_order(hull: &mut [usize]) {
    let n = hull.len();
    if n < 3 {
        return;
    }
    let (mut min, mut max, mut rises) = (0, 0, 0usize);
    for i in 1..n {
        rises += (hull[i - 1] < hull[i]) as usize;
        if rises > 1 && rises + 2 <= i {
            break;
        }
        if hull[i] < hull[min] {
            min = i;
        }
        if hull[i] > hull[max] {
            max = i;
        }
    }
    let distance = max.abs_diff(min);
    if (distance == 1 || distance == n - 1) && (rises <= 1 || rises >= n - 2) {
        let ascending = (max + 1) % n == min;
        let first = if ascending { min } else { max };
        let turned: Vec<usize> = (0..n).map(|i| hull[(first + i) % n]).collect();
        if turned.windows(2).all(|w| ascending == (w[0] < w[1])) {
            hull.copy_from_slice(&turned);
        }
    }
}
