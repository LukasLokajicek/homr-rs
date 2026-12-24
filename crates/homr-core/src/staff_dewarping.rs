//! homr/staff_dewarping.py: straightens a bent staff, triangle by triangle. Left out: the random bends homr makes its
//! training images with.
//!
//! NumPy computes with the corners in single precision, and so does this.
use crate::model::Staff;
use crate::point_mapping::PointF;
use homr_cv::{
    bounding_rect_float, fill_convex_poly, get_affine_transform, invert_affine_transform, warp_affine, Affine, Image,
    OutsideSubdivision, Point, Rect, Subdivision,
};

type Corner = (f32, f32);

struct Triangle {
    /// Its corners in the bent image, and in the straight one.
    source: [Corner; 3],
    destination: [Corner; 3],
    /// From the bent image to the straight one; None if one of the two has no area.
    transform: Option<Affine>,
}

/// Straightens images and the points on them. Without triangles it changes nothing but paints the image.
struct PiecewiseAffineTransform {
    triangles: Vec<Triangle>,
}

/// The first of the points closest to this one, if they are practically the same.
fn find_point_index(point: Corner, points: &[Corner]) -> Option<usize> {
    let distance = |p: &Corner| {
        let (dx, dy) = (p.0 - point.0, p.1 - point.1);
        (dx * dx + dy * dy).sqrt()
    };
    let closest = points.iter().map(distance).enumerate().reduce(|a, b| if b.1 < a.1 { b } else { a })?;
    (closest.1 < 1e-3).then_some(closest.0)
}

/// By barycentric coordinates.
fn is_in_source_triangle((x, y): Corner, [(x0, y0), (x1, y1), (x2, y2)]: [Corner; 3]) -> bool {
    let denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if denominator.abs() < 1e-10 {
        return false;
    }
    let a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denominator;
    let b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denominator;
    let c = 1.0 - a - b;
    [a, b, c].iter().all(|&v| v >= -1e-10)
}

/// By the side of each edge the point is on. The point is in double precision here, unlike above.
fn is_in_destination_triangle(point: PointF, [a, b, c]: [Corner; 3]) -> bool {
    let cross = |a: Corner, b: Corner| {
        (b.0 - a.0) as f64 * (point.1 - a.1 as f64) - (b.1 - a.1) as f64 * (point.0 - a.0 as f64)
    };
    let sides = [cross(a, b), cross(b, c), cross(c, a)];
    !(sides.iter().any(|&d| d < 0.0) && sides.iter().any(|&d| d > 0.0))
}

fn is_degenerate([a, b, c]: [Corner; 3]) -> bool {
    let (v1, v2) = ((b.0 - a.0, b.1 - a.1), (c.0 - a.0, c.1 - a.1));
    (v1.0 * v2.1 - v1.1 * v2.0).abs() / 2.0 < 1e-6
}

fn apply(m: &Affine, (x, y): PointF) -> PointF {
    let (x, y) = (x as f32 as f64, y as f32 as f64);
    (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])
}

/// `image[y : y + height, x : x + width]` for a rectangle that starts inside the image or right after its end.
fn crop_to_image(image: &Image, r: Rect) -> Image {
    let clip = |from: i32, size: i32, limit: usize| {
        let (from, to) = (from.clamp(0, limit as i32), (from + size).clamp(0, limit as i32));
        (from, (to - from).max(0))
    };
    let ((x, width), (y, height)) = (clip(r.x, r.width, image.width), clip(r.y, r.height, image.height));
    image.crop(Rect { x, y, width, height })
}

impl PiecewiseAffineTransform {
    fn estimate(source: &[Corner], destination: &[Corner]) -> Result<Self, OutsideSubdivision> {
        let rect = bounding_rect_float(source);
        let mut subdivision =
            Subdivision::new(Rect { x: rect.x - 10, y: rect.y - 10, width: rect.width + 20, height: rect.height + 20 });
        for &point in source {
            subdivision.insert(point)?;
        }
        let triangle = |corners: [Corner; 3]| {
            let mut indices = [0; 3];
            for (index, corner) in indices.iter_mut().zip(corners) {
                *index = find_point_index(corner, source)?;
            }
            let (source, destination) = (indices.map(|i| source[i]), indices.map(|i| destination[i]));
            let flat = is_degenerate(source) || is_degenerate(destination);
            let transform = (!flat).then(|| get_affine_transform(&source, &destination));
            Some(Triangle { source, destination, transform })
        };
        Ok(PiecewiseAffineTransform { triangles: subdivision.triangles().into_iter().filter_map(triangle).collect() })
    }

    fn transform_point(&self, point: PointF) -> PointF {
        let corner = (point.0 as f32, point.1 as f32);
        let found = self.triangles.iter().find(|t| is_in_source_triangle(corner, t.source));
        found.and_then(|t| t.transform).map_or(point, |m| apply(&m, point))
    }

    fn inverse_transform_point(&self, point: PointF) -> PointF {
        let mut usable = self.triangles.iter().filter_map(|t| Some((t.destination, t.transform?)));
        match usable.find(|(destination, _)| is_in_destination_triangle(point, *destination)) {
            Some((_, m)) => apply(&invert_affine_transform(&m), point),
            None => point,
        }
    }

    fn warp_image(&self, image: &Image, fill_color: u8) -> Image {
        let mut output = Image::filled(image.width, image.height, 1, fill_color);
        for triangle in self.triangles.iter().filter(|t| t.transform.is_some()) {
            let source_rect = bounding_rect_float(&triangle.source);
            let rect = bounding_rect_float(&triangle.destination);
            let from_corner = |p: Corner, r: Rect| (p.0 - r.x as f32, p.1 - r.y as f32);
            let source = triangle.source.map(|p| from_corner(p, source_rect));
            let destination = triangle.destination.map(|p| from_corner(p, rect));
            if is_degenerate(source) || is_degenerate(destination) {
                continue;
            }
            let cropped = crop_to_image(image, source_rect);
            if cropped.data.is_empty() {
                continue;
            }
            let (width, height) = (rect.width as usize, rect.height as usize);
            let warp = get_affine_transform(&source, &destination);
            let warped = warp_affine(&cropped, &warp, width, height, fill_color);
            let mut mask = Image::filled(width, height, 1, 0);
            fill_convex_poly(&mut mask, &destination.map(|p| Point { x: p.0 as i32, y: p.1 as i32 }), 255);
            // The rectangle can end a pixel after the image.
            for y in rect.y.max(0)..(rect.y + rect.height).min(image.height as i32) {
                let line = (y - rect.y) as usize;
                let pixels = mask.row(line).iter().zip(warped.row(line));
                for (x, (_, &value)) in (rect.x..).zip(pixels).filter(|(_, (&inside, _))| inside > 0) {
                    if (0..image.width as i32).contains(&x) {
                        output.row_mut(y as usize)[x as usize] = value;
                    }
                }
            }
        }
        output
    }
}

/// Straightens the image of a staff, or leaves it as it is when that failed.
pub struct StaffDewarping {
    transform: Option<PiecewiseAffineTransform>,
}

impl StaffDewarping {
    /// Pixels no triangle covers get the value 1, as in homr.
    pub fn dewarp(&self, image: Image) -> Image {
        match &self.transform {
            Some(transform) => transform.warp_image(&image, 1),
            None => image,
        }
    }

    pub fn dewarp_point(&self, point: PointF) -> PointF {
        self.transform.as_ref().map_or(point, |t| t.transform_point(point))
    }

    /// From the straightened image back to the image as it was.
    pub fn undewarp_point(&self, point: PointF) -> PointF {
        self.transform.as_ref().map_or(point, |t| t.inverse_transform_point(point))
    }
}

fn is_point_on_image(p: Point, image: &Image) -> bool {
    const MARGIN: i32 = 10;
    let on = |v: i32, size: usize| (MARGIN..=size as i32 - MARGIN).contains(&v);
    on(p.x, image.width) && on(p.y, image.height)
}

/// Lines of points that follow the staff over the height of the image, and where they are on a straight staff.
fn calculate_span_and_optimal_points(staff: &Staff, image: &Image) -> (Vec<Vec<Point>>, Vec<Vec<Point>>) {
    const NUMBER_OF_Y_INTERVALS: usize = 6;
    let (mut span, mut optimal) = (Vec::new(), Vec::new());
    let step = image.height / NUMBER_OF_Y_INTERVALS;
    if step == 0 {
        return (span, optimal);
    }
    let mut first_y_offset = 0.0;
    for y in (2..image.height as i32 - 2).step_by(step) {
        let mut line = Vec::new();
        for x in (2..image.width as i32).step_by(80) {
            let Some(at) = staff.get_at(x as f64) else { continue };
            // An offset of 0 counts as none.
            if first_y_offset == 0.0 {
                first_y_offset = at.y[2];
            }
            let point = Point { x, y: y + (at.y[2] - first_y_offset) as i32 };
            if is_point_on_image(point, image) {
                line.push(point);
            }
        }
        if line.len() > 2 {
            let average = line.iter().map(|p| p.y as f64).sum::<f64>() / line.len() as f64;
            optimal.push(line.iter().map(|p| Point { x: p.x, y: average as i32 }).collect());
            span.push(line);
        }
    }
    (span, optimal)
}

/// The points of all lines, continued to both sides of the image, with the corners of the image before and after them.
fn with_edges(lines: &[Vec<Point>], image: &Image) -> Vec<Corner> {
    let (width, height) = (image.width as f32, image.height as f32);
    let mut points = vec![(0.0, 0.0), (width, 0.0)];
    for line in lines {
        points.push((0.0, line[0].y as f32));
        points.extend(line.iter().map(|p| (p.x as f32, p.y as f32)));
        points.push((width, line[line.len() - 1].y as f32));
    }
    points.extend([(0.0, height), (width, height)]);
    points
}

/// Finds out how to straighten the image of a staff. The staff is in the coordinates of the image.
pub fn dewarp_staff_image(image: &Image, staff: &Staff) -> StaffDewarping {
    let (span, optimal) = calculate_span_and_optimal_points(staff, image);
    let transform = PiecewiseAffineTransform::estimate(&with_edges(&span, image), &with_edges(&optimal, image));
    StaffDewarping { transform: transform.ok() }
}

/// homr's tests/test_point_mapping.py.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_go_there_and_back() {
        let source = [(0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100), (0, 200), (200, 200)]
            .map(|(x, y)| (x as f32, y as f32));
        let mut bent = source;
        bent[4] = (110.0, 120.0);
        let transform = PiecewiseAffineTransform::estimate(&source, &bent).ok().unwrap();
        let mut moved = 0;
        for point in [(50.0, 50.0), (130.0, 90.0), (20.0, 170.0), (150.0, 150.0)] {
            let there = transform.transform_point(point);
            let back = transform.inverse_transform_point(there);
            assert!((back.0 - point.0).abs() < 5e-4 && (back.1 - point.1).abs() < 5e-4, "{point:?}: {back:?}");
            moved += (there != point) as usize;
        }
        assert!(moved > 2);
    }

    #[test]
    fn points_outside_stay() {
        let source = [(0.0, 0.0), (100.0, 0.0), (0.0, 100.0), (100.0, 100.0)];
        let transform =
            PiecewiseAffineTransform::estimate(&source, &source.map(|(x, y)| (x + 5.0, y + 5.0))).ok().unwrap();
        assert_eq!(transform.inverse_transform_point((50.0, 50.0)), (45.0, 45.0));
        assert_eq!(transform.inverse_transform_point((500.0, 500.0)), (500.0, 500.0));
    }
}
