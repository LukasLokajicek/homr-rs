//! findContours with RETR_LIST or RETR_TREE and CHAIN_APPROX_SIMPLE (modules/imgproc/src/contours_new.cpp). homr does
//! not use the hierarchy, but it decides the order of the contours.
use crate::contours::{follow, next_change, padded_marks, DELTAS, NEW, RIGHT};
use crate::{bounding_rect, Image, Point, Rect};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retrieval {
    /// RETR_LIST, as Python calls it, that is with a hierarchy.
    List,
    /// RETR_TREE.
    Tree,
}

/// An outline and its place among the others. The first node is the frame of the image.
struct Node {
    points: Vec<Point>,
    is_hole: bool,
    parent: usize,
    /// The child found last, and the sibling found before this one.
    first_child: Option<usize>,
    next: Option<usize>,
    /// In the padded image: where the outline starts, and what it spans.
    start: (usize, usize),
    bounds: Rect,
    /// The contour found before with the same mark.
    same_mark: Option<usize>,
}

struct Scanner {
    marks: Vec<i8>,
    step: usize,
    nodes: Vec<Node>,
    by_mark: [Option<usize>; 128],
    next_mark: i8,
}

/// The outlines of all areas that are not zero and of their holes, in OpenCV's order: each contour is followed by those
/// inside it (Tree), and of those beside each other the last one met by a scan from the top comes first.
pub fn find_contours(image: &Image, retrieval: Retrieval) -> Vec<Vec<Point>> {
    let (marks, step) = padded_marks(image);
    let frame = Node {
        points: Vec::new(),
        is_hole: true,
        parent: 0,
        first_child: None,
        next: None,
        start: (0, 0),
        bounds: Rect::default(),
        same_mark: None,
    };
    let mut scanner = Scanner { marks, step, nodes: vec![frame], by_mark: [None; 128], next_mark: NEW };
    scanner.scan(image.height, retrieval);

    let mut order = Vec::new();
    let mut waiting: Vec<usize> = scanner.nodes[0].first_child.into_iter().collect();
    while let Some(i) = waiting.pop() {
        order.push(i);
        // The first child comes next, then the other contours beside this one.
        waiting.extend(scanner.nodes[i].next);
        waiting.extend(scanner.nodes[i].first_child);
    }
    order.into_iter().map(|i| std::mem::take(&mut scanner.nodes[i].points)).collect()
}

impl Scanner {
    fn scan(&mut self, height: usize, retrieval: Retrieval) {
        for y in 1..=height {
            let row = y * self.step;
            // The column of the outline met last in this row, 0 for the frame.
            let mut last = 0;
            let mut prev = 0i8;
            let mut x = 1;
            while x < self.step - 1 {
                match next_change(&self.marks[row + x..row + self.step - 1], prev) {
                    Some(n) => x += n,
                    None => break,
                }
                let p = self.marks[row + x];
                let outer = prev == 0 && p == 1;
                if outer || p == 0 && prev >= 1 {
                    if !outer && prev & !1 != 0 {
                        last = x - 1;
                    }
                    let parent = match retrieval {
                        Retrieval::Tree if last > 0 => self.parent(last, y, !outer),
                        _ => 0,
                    };
                    last = if outer { x } else { x - 1 };
                    self.add(last, y, !outer, parent, retrieval);
                    prev = self.marks[row + x];
                } else {
                    prev = p;
                    if prev & !1 != 0 {
                        last = x;
                    }
                }
                x += 1;
            }
        }
    }

    /// Follows the outline that starts at (x, y) and puts it before the other children of its parent.
    fn add(&mut self, x: usize, y: usize, is_hole: bool, parent: usize, retrieval: Retrieval) {
        let mut mark = NEW;
        let index = self.nodes.len();
        let mut same_mark = None;
        if retrieval == Retrieval::Tree {
            mark = self.next_mark;
            self.next_mark = if mark == 127 { NEW | 1 } else { mark + 1 };
            same_mark = self.by_mark[mark as usize].replace(index);
        }
        let points = follow(&mut self.marks, self.step, x, y, is_hole, mark);
        let mut bounds = bounding_rect(&points);
        bounds.x += 1;
        bounds.y += 1;
        let next = self.nodes[parent].first_child.replace(index);
        self.nodes.push(Node { points, is_hole, parent, first_child: None, next, start: (x, y), bounds, same_mark });
    }

    /// The contour around a new one, judged by the outline met before it in the row.
    fn parent(&self, last: usize, y: usize, is_hole: bool) -> usize {
        let mark = (self.marks[y * self.step + last] & 127) as usize;
        let mut found: Option<usize> = None;
        let mut candidate = self.by_mark[mark];
        // Marks repeat after 126 contours, so several contours may have this one.
        while let Some(i) = candidate {
            let Node { bounds, same_mark, .. } = &self.nodes[i];
            if (last as i32 - bounds.x) < bounds.width && (y as i32 - bounds.y) < bounds.height {
                if found.is_some_and(|f| self.passes(f, last, y)) {
                    break;
                }
                found = Some(i);
            }
            candidate = *same_mark;
        }
        let Some(found) = found else { return 0 };
        // A hole beside a hole, or an area beside an area, has the same parent.
        if self.nodes[found].is_hole == is_hole {
            self.nodes[found].parent
        } else {
            found
        }
    }

    /// Whether the outline of a contour goes through a pixel, and is the last one there in the row.
    fn passes(&self, contour: usize, x: usize, y: usize) -> bool {
        let Node { start, is_hole, .. } = self.nodes[contour];
        let marks = &self.marks;
        let next = |i: usize, s: usize| {
            let (dx, dy) = DELTAS[s & 7];
            (i as isize + dx as isize + dy as isize * self.step as isize) as usize
        };
        let stop = y * self.step + x;
        let i0 = start.1 * self.step + start.0;
        let end = if is_hole { 0 } else { 4 };
        let mut s = end;
        let mut i1;
        loop {
            s = (s + 7) & 7;
            i1 = next(i0, s);
            if marks[i1] != 0 || s == end {
                break;
            }
        }
        if s == end {
            return i0 == stop;
        }
        let mut i3 = i0;
        loop {
            let mut i4;
            loop {
                s += 1;
                i4 = next(i3, s);
                if marks[i4] != 0 {
                    break;
                }
            }
            if i3 == stop {
                if marks[i3] & RIGHT == 0 {
                    return true;
                }
                let mut t = s;
                loop {
                    t = (t + 7) & 7;
                    if marks[next(i3, t)] != 0 {
                        break;
                    }
                    if t == 0 {
                        return true;
                    }
                }
            }
            if i4 == i0 && i3 == i1 {
                return false;
            }
            i3 = i4;
            s = (s + 4) & 7;
        }
    }
}
