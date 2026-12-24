//! Brings a photo of a page nearer to a scan: the four edges of the paper take the perspective away, and then the
//! shadows go. Not in homr. tools/straighten.py is the same in Python with OpenCV.
use crate::prepare::{target_size, PAGE_WIDTH};
use homr_cv::*;

/// The paper is looked for in a picture of this width.
const SMALL: usize = 800;

/// How much larger than the straightened page the sheet is when it is warped, if the photo has the pixels. The warp
/// blurs a little, and this makes up for it.
const SPARE: f64 = 1.25;

/// Top left, top right, bottom right, bottom left.
pub type Corners = [[f64; 2]; 4];

pub struct Straightened {
    /// The sheet seen from straight above, in gray, without shadows, and not wider than pages are read.
    pub image: Image,
    /// The corners of the sheet in the photo.
    pub corners: Corners,
    /// Takes points of `image` to the photo: a 3x3 matrix, row by row.
    pub to_photo: Matrix,
}

impl Straightened {
    /// Where a point of the straightened image lies in the photo.
    pub fn point_in_photo(&self, x: f64, y: f64) -> (f64, f64) {
        transform_point(&self.to_photo, x, y)
    }
}

/// Why a photo is left as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotStraightened {
    /// The picture is smaller than the one the paper would be looked for in.
    TooSmall,
    /// No sheet with four edges stands out from what is around it.
    NoPaperEdges,
    /// Staffs cross the edges found or lie beyond them, so these are not the edges of the sheet.
    StaffsBeyondEdges,
}

fn shrink(photo: &Image) -> Image {
    let height = (photo.height as f64 * SMALL as f64 / photo.width as f64).round_ties_even() as usize;
    resize_area(photo, SMALL, height.max(1))
}

/// Top, right, bottom and left.
fn side_lengths(q: &Corners) -> [f64; 4] {
    [0, 1, 2, 3].map(|i| {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    })
}

/// The corners of the sheet in the small picture. The paper is whatever can be reached from the middle of the picture
/// without crossing a sharp edge, once the printed music has been closed over.
fn paper_corners(small: &Image) -> Option<Corners> {
    let (w, h) = (small.width, small.height);
    let blank = median_blur(&close_ellipse(small, 17), 7);
    let mut edges = Image::filled(w, h, 1, 0);
    for channel in 0..3 {
        let one = blank.data.chunks_exact(3).map(|p| p[channel]).collect();
        for (e, &c) in edges.data.iter_mut().zip(&canny(&Image::new(w, h, 1, one), 15, 45).data) {
            *e |= c;
        }
    }
    let mut free = dilate(&edges, 3, 3);
    free.data.iter_mut().for_each(|v| *v = if *v > 0 { 0 } else { 255 });

    let (labels, count) = connected_components(&free, false);
    let mut counts = vec![0usize; count];
    for y in h / 4..3 * h / 4 {
        for &label in &labels[y * w + w / 4..y * w + 3 * w / 4] {
            counts[label as usize] += 1;
        }
    }
    // The first one of equals.
    let biggest = (1..count).rev().max_by_key(|&i| counts[i]).filter(|&i| counts[i] > 0)?;
    let paper = labels.iter().map(|&l| if l as usize == biggest { 255 } else { 0 }).collect();
    let paper = close(&Image::new(w, h, 1, paper), 15, 15);
    let contours = find_external_contours(&paper);
    let outline = contours.iter().rev().max_by(|a, b| contour_area(a).total_cmp(&contour_area(b)))?;
    let hull = convex_hull(outline);
    let share = contour_area(&hull) / (w * h) as f64;
    if !(share > 0.3 && share < 0.97) {
        return None;
    }

    let length = arc_length(&hull);
    let quad = (0..18).map(|i| approx_poly_dp(&hull, (0.01 + 0.005 * i as f64) * length)).find(|q| q.len() == 4)?;
    // The first one of equals, as NumPy's argmin.
    let lowest = |key: &dyn Fn(&Point) -> i32| {
        let p = quad.iter().min_by_key(|p| key(p)).unwrap();
        [p.x as f64, p.y as f64]
    };
    let corners = [lowest(&|p| p.x + p.y), lowest(&|p| p.y - p.x), lowest(&|p| -p.x - p.y), lowest(&|p| p.x - p.y)];
    // Opposite sides of a photographed sheet are of similar length.
    let [top, right, bottom, left] = side_lengths(&corners);
    let similar = |a: f64, b: f64| a.min(b) >= 0.8 * a.max(b);
    (similar(top, bottom) && similar(left, right)).then_some(corners)
}

/// Whether a staff crosses the edges found or lies beyond them. The edge of a sheet runs through its blank margin, so
/// such an edge is something else, mostly that of a shadow.
///
/// A staff is a long and thick piece of connected ink. What is found on a dark ground is not ink on this paper.
fn loses_staffs(small: &Image, q: &Corners) -> bool {
    let (w, h) = (small.width, small.height);
    let gray = bgr_to_gray(small);
    let ground = close_ellipse(&gray, 17);
    // How far each pixel is inside the nearest edge; negative beyond it.
    let sides = side_lengths(q);
    let mut depth = vec![f64::INFINITY; w * h];
    for i in 0..4 {
        let ([ax, ay], [bx, by]) = (q[i], q[(i + 1) % 4]);
        for (y, row) in depth.chunks_exact_mut(w).enumerate() {
            for (x, d) in row.iter_mut().enumerate() {
                let inside = ((y as f64 - ay) * (bx - ax) - (x as f64 - ax) * (by - ay)) / sides[i];
                // Not `min`, which is a slow call in WASM.
                if inside < *d {
                    *d = inside;
                }
            }
        }
    }
    let mut histogram = [0usize; 256];
    for (&g, _) in ground.data.iter().zip(&depth).filter(|(_, &d)| d >= 0.0) {
        histogram[g as usize] += 1;
    }
    let middle = histogram.iter().sum::<usize>() / 2;
    let mut seen = 0;
    let Some(paper) = histogram.iter().position(|&n| {
        seen += n;
        seen > middle
    }) else {
        return true;
    };
    let is_ink = |(&v, &g): (&u8, &u8)| (v as usize * 10 < g as usize * 9 && g as usize * 2 > paper) as u8;
    let ink = Image::new(w, h, 1, gray.data.iter().zip(&ground.data).map(is_ink).collect());

    /// The box around a piece of ink, and how deep it reaches.
    #[derive(Clone, Copy)]
    struct Piece {
        x: (usize, usize),
        y: (usize, usize),
        depth: (f64, f64),
    }
    let (labels, count) = connected_components(&ink, true);
    let nothing = Piece { x: (w, 0), y: (h, 0), depth: (f64::INFINITY, f64::NEG_INFINITY) };
    let mut pieces = vec![nothing; count];
    for (i, (&label, &d)) in labels.iter().zip(&depth).enumerate().filter(|(_, (&label, _))| label > 0) {
        let (x, y) = (i % w, i / w);
        let p = &mut pieces[label as usize];
        p.x = (p.x.0.min(x), p.x.1.max(x));
        p.y = (p.y.0.min(y), p.y.1.max(y));
        p.depth = (p.depth.0.min(d), p.depth.1.max(d));
    }
    let page = sides[0].max(sides[2]);
    pieces[1..].iter().any(|p| {
        let long = (p.x.1 - p.x.0).max(p.y.1 - p.y.0) + 1;
        long as f64 * 3.0 >= page && p.depth.0 < -page / 200.0 && p.depth.1 - p.depth.0 > page / 20.0
    })
}

/// The corners of the sheet in a photo given in BGR, or why it is better left as it is.
pub fn find_paper(photo: &Image) -> Result<Corners, NotStraightened> {
    if photo.width < SMALL || photo.height == 0 {
        return Err(NotStraightened::TooSmall);
    }
    let small = shrink(photo);
    let corners = paper_corners(&small).ok_or(NotStraightened::NoPaperEdges)?;
    if loses_staffs(&small, &corners) {
        return Err(NotStraightened::StaffsBeyondEdges);
    }
    let scale = photo.width as f64 / SMALL as f64;
    Ok(corners.map(|p| p.map(|v| v * scale)))
}

/// Removes shadows: divides by the brightness of the paper, then stretches the contrast.
fn clean(gray: &Image) -> Image {
    // The brightness changes slowly: half the size shows it as well, for a fraction of the time.
    let small = resize_area(gray, gray.width.div_ceil(2), gray.height.div_ceil(2));
    let paper = gaussian_blur(&median_blur(&close_ellipse(&small, 13), 7), 2.5);
    let mut flat = divide(gray, &resize_linear(&paper, gray.width, gray.height), 255.0);
    let stretched: Vec<u8> = (0..256).map(|v| ((v as f32 - 30.0) * 255.0 / 215.0).clamp(0.0, 255.0) as u8).collect();
    flat.data.iter_mut().for_each(|v| *v = stretched[*v as usize]);
    flat
}

/// A photo made smaller if `scale` is below 1. A warp reads single pixels, so it must not shrink an image much itself:
/// thin lines would get lost between them.
fn shrink_for_warp(gray: Image, scale: f64) -> Image {
    if scale >= 1.0 {
        return gray;
    }
    let size = |v: usize| ((v as f64 * scale).round_ties_even() as usize).max(1);
    resample_bicubic(&gray, size(gray.width), size(gray.height))
}

/// Takes the middle of a pixel to where it is in an image `sx` and `sy` times as large.
fn between_centers(sx: f64, sy: f64) -> Matrix {
    [sx, 0.0, 0.5 * sx - 0.5, 0.0, sy, 0.5 * sy - 0.5, 0.0, 0.0, 1.0]
}

/// Straightens a photo given in BGR. None when no sheet is found with confidence: the photo is then best left as it
/// is, and `find_paper` tells why.
pub fn straighten(page: &Image) -> Option<Straightened> {
    let corners = find_paper(page).ok()?;
    let [top, right, bottom, left] = side_lengths(&corners);
    let width = top.max(bottom) as usize;
    // The side lengths in the photo are foreshortened by the tilt, so take the proportions of an A4 sheet. To compute
    // them from the perspective does not work: the sheet is bent, and seen almost from above.
    let a4 = 2f64.sqrt();
    let height = if left + right > top + bottom { width as f64 * a4 } else { width as f64 / a4 } as usize;
    let (x, y) = (width as f32, height as f32);
    let target = [[0.0, 0.0], [x, 0.0], [x, y], [0.0, y]];
    let matrix = get_perspective_transform(&corners.map(|p| p.map(|v| v as f32)), &target)?;
    let to_photo = invert_matrix(&matrix)?;
    // The page is read at this size anyway, so more pixels would only cost time.
    let (new_width, new_height) = if width > PAGE_WIDTH { target_size(width, height) } else { (width, height) };
    // From pixels of the straightened page to those it would have at the size it has in the photo.
    let (sx, sy) = (width as f64 / new_width as f64, height as f64 / new_height as f64);
    let gray = shrink_for_warp(bgr_to_gray(page), SPARE / sx);
    let (rx, ry) = (gray.width as f64 / page.width as f64, gray.height as f64 / page.height as f64);
    let back = multiply_matrices(&multiply_matrices(&between_centers(rx, ry), &to_photo), &between_centers(sx, sy));
    let flat = warp_perspective_cubic(&gray, &back, new_width, new_height);
    drop(gray);
    let to_photo = multiply_matrices(&to_photo, &[sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0]);
    Some(Straightened { image: clean(&flat), corners, to_photo })
}
