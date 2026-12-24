//! homr/point_mapping.py: every step that moves pixels (autocrop, resizing, staff extraction, dewarping, placing the
//! staff on the transformer's canvas) has an inverse here. One after the other they take a point from the
//! transformer's input back to the page as given.

/// A point between pixels.
pub type PointF = (f64, f64);

pub type PointMapping<'a> = Box<dyn Fn(PointF) -> PointF + 'a>;

pub fn identity(point: PointF) -> PointF {
    point
}

/// The inverse of cropping an image at the top left corner (x, y). Pasting an image at (x, y) is a crop at (-x, -y).
pub fn undo_crop(x: f64, y: f64) -> impl Fn(PointF) -> PointF + Copy {
    move |point| (point.0 + x, point.1 + y)
}

/// The inverse of resizing an image, each size as (width, height).
pub fn undo_resize(before: (usize, usize), after: (usize, usize)) -> impl Fn(PointF) -> PointF + Copy {
    let scale_x = after.0 as f64 / before.0 as f64;
    let scale_y = after.1 as f64 / before.1 as f64;
    move |point| (point.0 / scale_x, point.1 / scale_y)
}

/// Applies the mappings in order: list the inverse of the last step first.
pub fn chain<'a>(mappings: Vec<PointMapping<'a>>) -> PointMapping<'a> {
    Box::new(move |point| mappings.iter().fold(point, |p, mapping| mapping(p)))
}
