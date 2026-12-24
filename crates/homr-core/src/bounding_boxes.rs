//! homr/bounding_boxes.py. Left out: drawing for debugging, and what only homr's file of staff positions uses
//! (BoundingBox, create_lines, ensure_min_dimension and make_box_taller_keep_center).
use crate::constants;
use crate::numpy::floor_div;
use crate::point_mapping::PointF;
use homr_cv::{
    box_points, ellipse_2_poly, find_contours, fit_ellipse, intersect_convex_convex, min_area_rect, point_polygon_test,
    rotated_rectangles_intersect, Image, Point, Retrieval, Rng, RotatedRect,
};
use std::f64::consts::PI;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::Arc;

/// Whether two convex polygons share an area or touch.
fn do_polygons_overlap(poly1: &[Point], poly2: &[Point]) -> bool {
    // Long, thin rectangles can cross with every corner outside the other one, so the common area comes first.
    // Polygons that only touch have none, but count as overlapping.
    intersect_convex_convex(poly1, poly2) > 0.0
        || poly1.iter().any(|&p| point_polygon_test(poly2, p) >= 0)
        || poly2.iter().any(|&p| point_polygon_test(poly1, p) >= 0)
}

/// A rectangle turned by at most 45 degrees, with the outline and the contour it comes from. What
/// `RotatedBoundingBox` and `BoundingEllipse` have in common; both can be used in its place.
///
/// Copies share the points, so they are cheap. As in homr, boxes are equal when their rectangles are.
#[derive(Clone, Debug)]
pub struct AngledBoundingBox {
    /// The rectangle, with the angle brought into -45..=45.
    pub rect: RotatedRect,
    /// The outline in whole pixels. It comes from the rectangle as first given: its corners start elsewhere and can be
    /// a pixel off those of `rect`.
    pub polygon: Arc<[Point]>,
    pub contours: Arc<[Point]>,
    /// The number of the contour, in the order OpenCV finds them.
    pub debug_id: usize,
}

impl PartialEq for AngledBoundingBox {
    fn eq(&self, other: &Self) -> bool {
        self.rect == other.rect
    }
}

impl Eq for AngledBoundingBox {}

impl Hash for AngledBoundingBox {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let RotatedRect { center, size, angle } = self.rect;
        // Adding zero makes one value of the two zeros, which are equal.
        [center.0, center.1, size.0, size.1, angle].map(|v| (v + 0.0).to_bits()).hash(state)
    }
}

impl AngledBoundingBox {
    fn new(rect: RotatedRect, contours: Arc<[Point]>, polygon: Vec<Point>, debug_id: usize) -> Self {
        let RotatedRect { size, angle, .. } = rect;
        let (size, angle) = if angle > 135.0 {
            (size, angle - 180.0)
        } else if angle < -135.0 {
            (size, angle + 180.0)
        } else if angle > 45.0 {
            ((size.1, size.0), angle - 90.0)
        } else if angle < -45.0 {
            ((size.1, size.0), angle + 90.0)
        } else {
            (size, angle)
        };
        AngledBoundingBox { rect: RotatedRect { size, angle, ..rect }, polygon: polygon.into(), contours, debug_id }
    }

    pub fn center(&self) -> PointF {
        self.rect.center
    }

    /// Width and height.
    pub fn size(&self) -> (f64, f64) {
        self.rect.size
    }

    /// In degrees.
    pub fn angle(&self) -> f64 {
        self.rect.angle
    }

    /// The corner as if the box were not turned, like the three below.
    pub fn top_left(&self) -> PointF {
        self.corner(-1.0, -1.0)
    }

    pub fn bottom_left(&self) -> PointF {
        self.corner(-1.0, 1.0)
    }

    pub fn top_right(&self) -> PointF {
        self.corner(1.0, -1.0)
    }

    pub fn bottom_right(&self) -> PointF {
        self.corner(1.0, 1.0)
    }

    fn corner(&self, x: f64, y: f64) -> PointF {
        let RotatedRect { center, size, .. } = self.rect;
        (center.0 + x * (size.0 / 2.0), center.1 + y * (size.1 / 2.0))
    }

    fn major_axis(&self) -> f64 {
        self.rect.size.0.max(self.rect.size.1)
    }

    pub fn is_overlapping(&self, other: &AngledBoundingBox) -> bool {
        self.can_shapes_possibly_touch(other) && do_polygons_overlap(&self.polygon, &other.polygon)
    }

    /// `others` are references to boxes of either kind, such as `boxes.iter().map(|b| &**b)`.
    pub fn is_overlapping_with_any<'a>(&self, others: impl IntoIterator<Item = &'a AngledBoundingBox>) -> bool {
        others.into_iter().any(|other| self.is_overlapping(other))
    }

    /// A fast check. False means the boxes don't touch, true that they might.
    fn can_shapes_possibly_touch(&self, other: &AngledBoundingBox) -> bool {
        let ((x1, y1), (x2, y2)) = (self.rect.center, other.rect.center);
        let distance = ((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2)).sqrt();
        distance <= self.major_axis() + other.major_axis()
    }

    /// The same rectangle with another size, and the contour and number of this one.
    fn resized(&self, width: f64, height: f64) -> RotatedBoundingBox {
        self.moved(RotatedRect { size: (width, height), ..self.rect })
    }

    fn moved(&self, rect: RotatedRect) -> RotatedBoundingBox {
        RotatedBoundingBox::new(rect, self.contours.clone(), self.debug_id)
    }

    pub fn make_box_taller(&self, thickness: i32) -> RotatedBoundingBox {
        self.resized(self.rect.size.0, self.rect.size.1 + thickness as f64)
    }
}

/// A turned rectangle around a contour.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RotatedBoundingBox(AngledBoundingBox);

impl Deref for RotatedBoundingBox {
    type Target = AngledBoundingBox;
    fn deref(&self) -> &AngledBoundingBox {
        &self.0
    }
}

impl RotatedBoundingBox {
    pub fn new(rect: RotatedRect, contours: Arc<[Point]>, debug_id: usize) -> Self {
        let corners = box_points(&rect).map(|(x, y)| Point { x: x as i32, y: y as i32 });
        RotatedBoundingBox(AngledBoundingBox::new(rect, contours, corners.to_vec(), debug_id))
    }

    /// A box whose fields are known, such as a recorded one.
    pub fn from_parts(parts: AngledBoundingBox) -> Self {
        RotatedBoundingBox(parts)
    }

    pub fn is_intersecting(&self, other: &RotatedBoundingBox) -> bool {
        self.can_shapes_possibly_touch(other) && rotated_rectangles_intersect(&self.rect, &other.rect)
    }

    pub fn make_box_thicker(&self, thickness: i32) -> RotatedBoundingBox {
        if thickness <= 0 {
            return self.clone();
        }
        self.resized(self.rect.size.0 + thickness as f64, self.rect.size.1 + thickness as f64)
    }

    pub fn move_to_x_horizontal_by(&self, x_delta: i32) -> RotatedBoundingBox {
        let (x, y) = self.rect.center;
        self.moved(RotatedRect { center: (x + x_delta as f64, y), ..self.rect })
    }

    /// The y of the line through the center, along the box, at `x`.
    pub fn get_center_extrapolated(&self, x: f64) -> f64 {
        let RotatedRect { center, angle, .. } = self.rect;
        (x - center.0) * (angle / 180.0 * PI).tan() + center.1
    }

    /// Whether two pieces of staff lines continue each other.
    pub fn is_overlapping_extrapolated(&self, other: &RotatedBoundingBox, unit_size: f64) -> bool {
        let (left, right) = if self.rect.center.0 > other.rect.center.0 {
            (&other.rect, &self.rect)
        } else {
            (&self.rect, &other.rect)
        };
        let center_x = (left.center.0 + right.center.0) * 0.5;
        let tolerance = constants::tolerance_for_staff_line_detection(unit_size);
        let max_gap = constants::max_line_gap_size(unit_size);
        if center_x - left.center.0 - floor_div(left.size.0, 2.0) > max_gap
            || right.center.0 - center_x - floor_div(right.size.0, 2.0) > max_gap
        {
            return false;
        }
        // Not quite get_center_extrapolated: homr multiplies in another order here.
        let y = |rect: &RotatedRect| (center_x - rect.center.0) * (rect.angle * PI / 180.0).tan() + rect.center.1;
        (y(left) - y(right)).abs() <= tolerance
    }
}

/// An ellipse, whose outline has a point for each degree.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BoundingEllipse(AngledBoundingBox);

impl Deref for BoundingEllipse {
    type Target = AngledBoundingBox;
    fn deref(&self) -> &AngledBoundingBox {
        &self.0
    }
}

impl BoundingEllipse {
    pub fn new(rect: RotatedRect, contours: Arc<[Point]>, debug_id: usize) -> Self {
        let RotatedRect { center, size, angle } = rect;
        let center = Point { x: center.0 as i32, y: center.1 as i32 };
        let axes = ((size.0 / 2.0) as i32, (size.1 / 2.0) as i32);
        let polygon = ellipse_2_poly(center, axes, angle as i32, 0, 360, 1);
        BoundingEllipse(AngledBoundingBox::new(rect, contours, polygon, debug_id))
    }

    /// An ellipse whose fields are known, such as a recorded one.
    pub fn from_parts(parts: AngledBoundingBox) -> Self {
        BoundingEllipse(parts)
    }

    pub fn make_box_thicker(&self, thickness: i32) -> BoundingEllipse {
        let RotatedRect { size: (width, height), .. } = self.rect;
        let size = (width + thickness as f64, height + thickness as f64);
        BoundingEllipse::new(RotatedRect { size, ..self.rect }, self.contours.clone(), self.debug_id)
    }
}

/// Which boxes the `create` functions keep, and whether they join those that overlap.
#[derive(Clone, Copy, Debug)]
pub struct BoxOptions {
    pub merge: bool,
    /// Width and height, for boxes before they are joined.
    pub min_size: (f64, f64),
    pub max_size: (f64, f64),
}

impl Default for BoxOptions {
    fn default() -> Self {
        BoxOptions { merge: true, min_size: (0.0, 0.0), max_size: (f64::INFINITY, f64::INFINITY) }
    }
}

impl BoxOptions {
    fn keeps(&self, (width, height): (f64, f64)) -> bool {
        width >= self.min_size.0 && height >= self.min_size.1 && width <= self.max_size.0 && height <= self.max_size.1
    }
}

fn has_box_valid_size(rect: &RotatedRect) -> bool {
    rect.size.0 > 0.0 && rect.size.1 > 0.0
}

/// The boxes around the areas of a mask that are not zero, and around the holes in them.
pub fn create_rotated_bounding_boxes(image: &Image, options: BoxOptions) -> Vec<RotatedBoundingBox> {
    let mut boxes = Vec::new();
    for (i, contour) in find_contours(image, Retrieval::Tree).into_iter().enumerate() {
        let rect = min_area_rect(&contour);
        if has_box_valid_size(&rect) {
            let new = RotatedBoundingBox::new(rect, contour.into(), i);
            if options.keeps(new.size()) {
                boxes.push(new);
            }
        }
    }
    if options.merge {
        around_groups(merge_overlaying_bounding_boxes(&boxes), RotatedBoundingBox::new)
    } else {
        boxes
    }
}

pub fn create_rotated_bounding_box(contour: Vec<Point>, debug_id: usize) -> RotatedBoundingBox {
    RotatedBoundingBox::new(min_area_rect(&contour), contour.into(), debug_id)
}

/// The same with ellipses that fit the areas.
pub fn create_bounding_ellipses(image: &Image, options: BoxOptions) -> Vec<BoundingEllipse> {
    let mut boxes = Vec::new();
    // homr calls this once for a page, and nothing else on the way draws random numbers.
    let mut rng = Rng::default();
    for (i, contour) in find_contours(image, Retrieval::Tree).into_iter().enumerate() {
        if contour.len() < 5 {
            continue;
        }
        let rect = fit_ellipse(&contour, &mut rng);
        if has_box_valid_size(&rect) {
            let new = BoundingEllipse::new(rect, contour.into(), i);
            if options.keeps(new.size()) {
                boxes.push(new);
            }
        }
    }
    if options.merge {
        around_groups(merge_overlaying_bounding_boxes(&boxes), BoundingEllipse::new)
    } else {
        boxes
    }
}

/// A new box around all contours of each group.
fn around_groups<T>(groups: Vec<Vec<T>>, new: impl Fn(RotatedRect, Arc<[Point]>, usize) -> T) -> Vec<T>
where
    T: Deref<Target = AngledBoundingBox>,
{
    let around = |group: Vec<T>| {
        let contour: Vec<Point> = group.iter().flat_map(|b| b.contours.iter().copied()).collect();
        new(min_area_rect(&contour), contour.into(), 0)
    };
    groups.into_iter().map(around).collect()
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<usize>,
}

impl UnionFind {
    fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut next = x;
        while next != root {
            next = std::mem::replace(&mut self.parent[next], root);
        }
        root
    }

    fn union(&mut self, x: usize, y: usize) {
        let (x, y) = (self.find(x), self.find(y));
        if x == y {
            return;
        }
        let (above, below) = if self.rank[x] >= self.rank[y] { (x, y) } else { (y, x) };
        self.rank[above] += (self.rank[x] == self.rank[y]) as usize;
        self.parent[below] = above;
    }
}

/// homr's TouchFilter: the indices, from `start` on, of the boxes that might touch `other`, in their order. The exact
/// check must follow.
pub fn touch_candidates<'a, T>(
    boxes: &'a [T],
    other: &AngledBoundingBox,
    start: usize,
) -> impl Iterator<Item = usize> + 'a
where
    T: Deref<Target = AngledBoundingBox>,
{
    let (x, y) = other.center();
    let major_axis = other.major_axis();
    let might_touch = move |b: &AngledBoundingBox| {
        // One more for rounding.
        let reach = b.major_axis() + major_axis + 1.0;
        let (dx, dy) = (b.center().0 - x, b.center().1 - y);
        // Most boxes are far away, and `hypot` is slow in WASM.
        dx.abs() <= reach && dy.abs() <= reach && dx.hypot(dy) <= reach
    };
    boxes.iter().enumerate().skip(start).filter(move |(_, b)| might_touch(b)).map(|(i, _)| i)
}

/// Groups of boxes that overlap, directly or through others. Groups are in the order of their first box.
pub fn merge_overlaying_bounding_boxes<T>(boxes: &[T]) -> Vec<Vec<T>>
where
    T: Deref<Target = AngledBoundingBox> + Clone,
{
    let n = boxes.len();
    let mut sets = UnionFind { parent: (0..n).collect(), rank: vec![0; n] };
    for i in 0..n {
        for j in touch_candidates(boxes, &boxes[i], i + 1) {
            if sets.find(i) != sets.find(j) && boxes[i].is_overlapping(&boxes[j]) {
                sets.union(i, j);
            }
        }
    }
    let mut groups: Vec<Vec<T>> = Vec::new();
    let mut group_of = vec![None; n];
    for (i, b) in boxes.iter().enumerate() {
        let group = *group_of[sets.find(i)].get_or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[group].push(b.clone());
    }
    groups
}
