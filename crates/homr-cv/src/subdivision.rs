//! Subdiv2D (modules/geometry/src/subdivision2d.cpp): Delaunay triangulation by inserting points one by one. Points on
//! a common circle make several triangulations valid, and this gives OpenCV's.
use crate::Rect;

type Point2f = (f32, f32);

// Edges are numbered by four: an edge, the one across it, and the same two the other way round.
const NEXT_AROUND_LEFT: usize = 0x13;
const PREV_AROUND_ORG: usize = 0x11;
const PREV_AROUND_DST: usize = 0x33;
const PREV_AROUND_LEFT: usize = 0x20;

const EPSILON: f64 = f32::EPSILON as f64;

#[derive(Clone, Copy, Default)]
struct QuadEdge {
    next: [usize; 4],
    ends: [usize; 4],
}

/// Why a point could not be inserted; cv2 raises an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutsideSubdivision;

impl std::fmt::Display for OutsideSubdivision {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "the point is outside the subdivision")
    }
}

impl std::error::Error for OutsideSubdivision {}

enum Location {
    /// In the triangle to the right of the edge.
    Inside(usize),
    OnEdge(usize),
    Vertex,
}

pub struct Subdivision {
    points: Vec<Point2f>,
    edges: Vec<QuadEdge>,
    /// Edges deleted, the last one first.
    free: Vec<usize>,
    recent: usize,
    top_left: Point2f,
    bottom_right: Point2f,
}

fn triangle_area(a: Point2f, b: Point2f, c: Point2f) -> f64 {
    let [(ax, ay), (bx, by), (cx, cy)] = [a, b, c].map(|p| (p.0 as f64, p.1 as f64));
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

/// Above zero when the point is inside the circle through three others.
fn in_circle(point: Point2f, a: Point2f, b: Point2f, c: Point2f) -> i32 {
    let square = |p: Point2f| p.0 as f64 * p.0 as f64 + p.1 as f64 * p.1 as f64;
    let mut value = square(a) * triangle_area(b, c, point);
    value -= square(b) * triangle_area(a, c, point);
    value += square(c) * triangle_area(a, b, point);
    value -= square(point) * triangle_area(a, b, c);
    let epsilon = EPSILON * 0.125;
    (value > epsilon) as i32 - (value < -epsilon) as i32
}

fn rotate(edge: usize, by: usize) -> usize {
    (edge & !3) + ((edge + by) & 3)
}

impl Subdivision {
    /// For points inside the rectangle.
    pub fn new(rect: Rect) -> Self {
        let big = 6.0 * rect.width.max(rect.height) as f32;
        let (x, y) = (rect.x as f32, rect.y as f32);
        let mut s = Subdivision {
            // The first point and the first edge are never used. The next three points make a triangle around all.
            points: vec![(0.0, 0.0), (x + big, y), (x, y + big), (x - big, y - big)],
            edges: vec![QuadEdge::default()],
            free: Vec::new(),
            recent: 0,
            top_left: (x, y),
            bottom_right: (x + rect.width as f32, y + rect.height as f32),
        };
        let [ab, bc, ca] = [(1, 2), (2, 3), (3, 1)].map(|(from, to)| {
            let edge = s.new_edge();
            s.set_ends(edge, from, to);
            edge
        });
        s.splice(ab, ca ^ 2);
        s.splice(bc, ab ^ 2);
        s.splice(ca, bc ^ 2);
        s.recent = ab;
        s
    }

    fn next(&self, edge: usize) -> usize {
        self.edges[edge >> 2].next[edge & 3]
    }

    fn edge(&self, edge: usize, which: usize) -> usize {
        rotate(self.edges[edge >> 2].next[(edge + which) & 3], which >> 4)
    }

    fn origin(&self, edge: usize) -> usize {
        self.edges[edge >> 2].ends[edge & 3]
    }

    fn destination(&self, edge: usize) -> usize {
        self.edges[edge >> 2].ends[(edge + 2) & 3]
    }

    fn set_ends(&mut self, edge: usize, from: usize, to: usize) {
        self.edges[edge >> 2].ends[edge & 3] = from;
        self.edges[edge >> 2].ends[(edge + 2) & 3] = to;
    }

    fn swap_next(&mut self, a: usize, b: usize) {
        let (next_a, next_b) = (self.next(a), self.next(b));
        self.edges[a >> 2].next[a & 3] = next_b;
        self.edges[b >> 2].next[b & 3] = next_a;
    }

    fn splice(&mut self, a: usize, b: usize) {
        let (a_turned, b_turned) = (rotate(self.next(a), 1), rotate(self.next(b), 1));
        self.swap_next(a, b);
        self.swap_next(a_turned, b_turned);
    }

    fn new_edge(&mut self) -> usize {
        let index = self.free.pop().unwrap_or_else(|| {
            self.edges.push(QuadEdge::default());
            self.edges.len() - 1
        });
        let edge = index * 4;
        self.edges[index] = QuadEdge { next: [edge, edge + 3, edge + 2, edge + 1], ends: [0; 4] };
        edge
    }

    fn delete_edge(&mut self, edge: usize) {
        self.splice(edge, self.edge(edge, PREV_AROUND_ORG));
        self.splice(edge ^ 2, self.edge(edge ^ 2, PREV_AROUND_ORG));
        self.edges[edge >> 2].next[0] = 0;
        self.free.push(edge >> 2);
    }

    fn connect(&mut self, a: usize, b: usize) -> usize {
        let edge = self.new_edge();
        self.splice(edge, self.edge(a, NEXT_AROUND_LEFT));
        self.splice(edge ^ 2, b);
        self.set_ends(edge, self.destination(a), self.origin(b));
        edge
    }

    /// Turns the diagonal of the two triangles beside the edge.
    fn swap_edge(&mut self, edge: usize) {
        let a = self.edge(edge, PREV_AROUND_ORG);
        let b = self.edge(edge ^ 2, PREV_AROUND_ORG);
        self.splice(edge, a);
        self.splice(edge ^ 2, b);
        self.set_ends(edge, self.destination(a), self.destination(b));
        self.splice(edge, self.edge(a, NEXT_AROUND_LEFT));
        self.splice(edge ^ 2, self.edge(b, NEXT_AROUND_LEFT));
    }

    fn right_of(&self, point: Point2f, edge: usize) -> i32 {
        let area = triangle_area(point, self.points[self.destination(edge)], self.points[self.origin(edge)]);
        (area > 0.0) as i32 - (area < 0.0) as i32
    }

    fn locate(&mut self, p: Point2f) -> Result<Location, OutsideSubdivision> {
        let inside =
            p.0 >= self.top_left.0 && p.1 >= self.top_left.1 && p.0 < self.bottom_right.0 && p.1 < self.bottom_right.1;
        if !inside {
            return Err(OutsideSubdivision);
        }
        let mut edge = self.recent;
        let mut right_of_current = self.right_of(p, edge);
        if right_of_current > 0 {
            edge ^= 2;
            right_of_current = -right_of_current;
        }
        let mut found = false;
        for _ in 0..self.edges.len() * 4 {
            let next = self.next(edge);
            let previous = self.edge(edge, PREV_AROUND_DST);
            let right_of_next = self.right_of(p, next);
            let right_of_previous = self.right_of(p, previous);
            if right_of_previous > 0 {
                if right_of_next > 0 || (right_of_next == 0 && right_of_current == 0) {
                    found = true;
                    break;
                }
                right_of_current = right_of_next;
                edge = next;
            } else if right_of_next > 0 {
                if right_of_previous == 0 && right_of_current == 0 {
                    found = true;
                    break;
                }
                right_of_current = right_of_previous;
                edge = previous;
            } else if right_of_current == 0 && self.right_of(self.points[self.destination(next)], edge) >= 0 {
                edge ^= 2;
            } else {
                right_of_current = right_of_next;
                edge = next;
            }
        }
        self.recent = edge;
        if !found {
            return Err(OutsideSubdivision);
        }
        let (from, to) = (self.points[self.origin(edge)], self.points[self.destination(edge)]);
        let distance = |a: Point2f, b: Point2f| (a.0 - b.0).abs() as f64 + (a.1 - b.1).abs() as f64;
        let (t1, t2, t3) = (distance(p, from), distance(p, to), distance(from, to));
        Ok(if t1 < EPSILON || t2 < EPSILON {
            Location::Vertex
        } else if (t1 < t3 || t2 < t3) && triangle_area(p, from, to).abs() < EPSILON {
            Location::OnEdge(edge)
        } else {
            Location::Inside(edge)
        })
    }

    /// Adds a point; one that is there already changes nothing.
    pub fn insert(&mut self, point: (f32, f32)) -> Result<(), OutsideSubdivision> {
        let mut current = match self.locate(point)? {
            Location::Vertex => return Ok(()),
            Location::Inside(edge) => edge,
            Location::OnEdge(edge) => {
                self.recent = self.edge(edge, PREV_AROUND_ORG);
                self.delete_edge(edge);
                self.recent
            }
        };
        self.points.push(point);
        let added = self.points.len() - 1;
        let mut base = self.new_edge();
        let first = self.origin(current);
        self.set_ends(base, first, added);
        self.splice(base, current);
        loop {
            base = self.connect(current, base ^ 2);
            current = self.edge(base, PREV_AROUND_ORG);
            if self.destination(current) == first {
                break;
            }
        }
        for _ in 0..self.edges.len() * 4 {
            let beyond = self.points[self.destination(self.edge(current, PREV_AROUND_ORG))];
            let (from, to) = (self.origin(current), self.destination(current));
            if self.right_of(beyond, current) > 0
                && in_circle(self.points[from], beyond, self.points[to], self.points[added]) < 0
            {
                self.swap_edge(current);
                current = self.edge(current, PREV_AROUND_ORG);
            } else if from == first {
                break;
            } else {
                current = self.edge(self.next(current), PREV_AROUND_LEFT);
            }
        }
        Ok(())
    }

    /// getTriangleList: the corners of each triangle inside the rectangle.
    pub fn triangles(&self) -> Vec<[(f32, f32); 3]> {
        let (left, top) = self.top_left;
        let (width, height) = (self.bottom_right.0 - left, self.bottom_right.1 - top);
        let inside = |p: Point2f| left <= p.0 && p.0 < left + width && top <= p.1 && p.1 < top + height;
        let mut seen = vec![false; self.edges.len() * 4];
        let mut triangles = Vec::new();
        for a in (4..seen.len()).step_by(2) {
            if seen[a] {
                continue;
            }
            let b = self.edge(a, NEXT_AROUND_LEFT);
            let c = self.edge(b, NEXT_AROUND_LEFT);
            let corners = [a, b, c].map(|e| self.points[self.origin(e)]);
            if corners.iter().all(|&p| inside(p)) {
                for e in [a, b, c] {
                    seen[e] = true;
                }
                triangles.push(corners);
            }
        }
        triangles
    }
}
