//! The functions of OpenCV and Pillow that homr calls, ported so that they give the same pixels and the same
//! geometry. Ported from OpenCV 5.1.0 (Apache-2.0, see NOTICE) unless a module says otherwise.
//!
//! Loops over the rows of large images hand each row to `on_its_own`.
mod approx;
mod blur;
mod canny;
mod clahe;
mod contour_tree;
mod contours;
mod convex_fill;
mod divide;
mod ellipse;
mod fill;
mod filter;
mod fit_ellipse;
mod float_image;
mod gaussian;
mod geometry;
mod image;
mod median;
mod morphology;
mod perspective;
mod pixels;
mod polygon;
mod regions;
mod resample;
mod resize;
mod simd;
mod structuring;
mod subdivision;
mod thresholds;
mod warp;

pub use approx::{approx_poly_dp, arc_length};
pub use blur::blur;
pub use canny::canny;
pub use clahe::clahe;
pub use contour_tree::{find_contours, Retrieval};
pub use contours::find_external_contours;
pub use convex_fill::fill_convex_poly;
pub use divide::divide;
pub use ellipse::close_ellipse;
pub use fill::fill_poly;
pub use filter::filter_2d;
pub use fit_ellipse::{fit_ellipse, Rng};
pub use float_image::FloatImage;
pub use gaussian::gaussian_blur;
pub use geometry::{bounding_rect, contour_area, convex_hull};
pub use image::{Image, Point, Rect};
pub use median::median_blur;
pub use morphology::{close, dilate, erode};
pub use perspective::{
    get_perspective_transform, invert_matrix, multiply_matrices, transform_point, warp_cubic, warp_perspective_cubic,
    Matrix,
};
pub use pixels::{bgr_to_gray, threshold_binary};
pub use polygon::{
    box_points, ellipse_2_poly, intersect_convex_convex, min_area_rect, point_polygon_test,
    rotated_rectangles_intersect, RotatedRect,
};
pub use regions::connected_components;
pub use resample::resample_bicubic;
pub use resize::{resize_area, resize_area_float, resize_linear, resize_linear_float, resize_linear_part};
pub use structuring::{close_float, close_with, dilate_float, dilate_with, erode_float, erode_with, Kernel};
pub use subdivision::{OutsideSubdivision, Subdivision};
pub use thresholds::{gray_to_bgr, masked, otsu_threshold, threshold_binary_float, threshold_binary_inv};
pub use warp::{bounding_rect_float, get_affine_transform, invert_affine_transform, remap, warp_affine, Affine};

/// Calls a function, and is never merged into its caller. Browsers and Node first compile WASM quickly, then a second
/// time for speed, and only calls that start after that are fast: a loop over a whole image in a single call would
/// run in slow code to its end.
#[inline(never)]
pub fn on_its_own<T>(work: impl FnOnce() -> T) -> T {
    work()
}
