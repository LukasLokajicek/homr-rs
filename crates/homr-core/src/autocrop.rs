//! homr/autocrop.py: finds the paper of a photo and crops to it. NumPy computes the colour checks in single
//! precision, and so does this.
use homr_cv::*;

/// Light and shadows change the brightness of paper but hardly its colour.
const MAX_CHROMATICITY_DIFFERENCE: f32 = 0.07;

/// Colour without brightness: each channel divided by the sum of the channels.
fn chromaticity(p: &[u8]) -> [f32; 3] {
    let [b, g, r] = [p[0] as f32 + 1.0, p[1] as f32 + 1.0, p[2] as f32 + 1.0];
    let sum = b + g + r;
    [b / sum, g / sum, r / sum]
}

fn difference(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
}

/// NumPy's median: the mean of the two values in the middle when their number is even.
fn median(values: &mut [f32]) -> f32 {
    let middle = values.len() / 2;
    let odd = values.len() % 2 == 1;
    let (below, &mut upper, _) = values.select_nth_unstable_by(middle, f32::total_cmp);
    if odd {
        upper
    } else {
        // Not `f32::max`, which is a slow call in WASM.
        (below.iter().copied().fold(f32::MIN, |a, b| if b > a { b } else { a }) + upper) / 2.0
    }
}

fn median_chromaticity<'a>(pixels: impl Iterator<Item = &'a [u8]>) -> Option<[f32; 3]> {
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for p in pixels {
        let c = chromaticity(p);
        for i in 0..3 {
            channels[i].push(c[i]);
        }
    }
    (!channels[0].is_empty()).then(|| channels.map(|mut c| median(&mut c)))
}

/// NumPy's median of 8-bit values, for each channel.
fn median_color(pixels: &[u8]) -> [f64; 3] {
    let n = pixels.len() / 3;
    [0, 1, 2].map(|c| {
        let mut counts = [0usize; 256];
        for p in pixels.chunks_exact(3) {
            counts[p[c] as usize] += 1;
        }
        let nth = |k: usize| {
            let mut seen = 0;
            counts
                .iter()
                .position(|&m| {
                    seen += m;
                    seen > k
                })
                .unwrap() as f64
        };
        if n % 2 == 1 {
            nth(n / 2)
        } else {
            (nth(n / 2 - 1) + nth(n / 2)) / 2.0
        }
    })
}

/// Whether a part of the image has the colour of the paper; an empty part has.
fn is_paper(image: &Image, x: i32, y: i32, width: i32, height: i32, paper: [f32; 3]) -> bool {
    if width <= 0 || height <= 0 {
        return true;
    }
    let (x0, x1) = (x as usize * 3, (x + width) as usize * 3);
    let pixels = (y as usize..(y + height) as usize).flat_map(|row| image.row(row)[x0..x1].chunks_exact(3));
    median_chromaticity(pixels).is_none_or(|c| difference(c, paper) <= MAX_CHROMATICITY_DIFFERENCE)
}

/// Extends the box to the image border on each side where the strip beside it is paper, e.g. in a shadow.
fn keep_sides_with_paper(image: &Image, r: Rect, paper: [f32; 3]) -> Rect {
    let (width, height) = (image.width as i32, image.height as i32);
    let (x1, y1) = (r.x + r.width, r.y + r.height);
    let left = if is_paper(image, 0, r.y, r.x, r.height, paper) { 0 } else { r.x };
    let right = if is_paper(image, x1, r.y, width - x1, r.height, paper) { width } else { x1 };
    let top = if is_paper(image, r.x, 0, r.width, r.y, paper) { 0 } else { r.y };
    let bottom = if is_paper(image, r.x, y1, r.width, height - y1, paper) { height } else { y1 };
    Rect { x: left, y: top, width: right - left, height: bottom - top }
}

/// Fills what is beside the sheet, such as the corners of a desk, with the colour of the paper.
fn remove_surroundings(crop: &mut Image, sheet: &[Point], paper: &[u8], paper_chromaticity: [f32; 3]) {
    let mut beside = Image::filled(crop.width, crop.height, 1, 1);
    fill_poly(&mut beside, &[&convex_hull(sheet)], 0);
    let color = median_color(paper);
    // Single pixels are too noisy to compare their colour. The colour of dark pixels is noise: ink in a shadow stays.
    let smooth = blur(crop, 7, 7);
    let dark = 0.25 * ((color[0] + color[1] + color[2]) / 3.0);
    let mut background = Image::filled(crop.width, crop.height, 1, 0);
    for ((o, &beside), p) in background.data.iter_mut().zip(&beside.data).zip(smooth.data.chunks_exact(3)) {
        if beside != 0 {
            let mean = (p[0] as u32 + p[1] as u32 + p[2] as u32) as f64 / 3.0;
            let other = difference(chromaticity(p), paper_chromaticity) > MAX_CHROMATICITY_DIFFERENCE;
            *o = (mean > dark && other) as u8;
        }
    }
    // Also the pixels at the edge of the paper, which mix paper and background.
    let background = dilate(&background, 5, 5);
    let color = color.map(|v| v as u8);
    for ((p, &b), &beside) in crop.data.chunks_exact_mut(3).zip(&background.data).zip(&beside.data) {
        if b & beside != 0 {
            p.copy_from_slice(&color);
        }
    }
}

/// Crops a BGR image to the paper. Returns the crop and its top left corner in the image, or None when the image is
/// kept as it is.
pub fn autocrop(image: &Image) -> Option<(Image, Point)> {
    let (width, height) = (image.width as i32, image.height as i32);
    let gray = bgr_to_gray(image);
    // The most common value of the first channel; the lowest one of equals.
    let mut histogram = [0u32; 256];
    for row in image.data.chunks_exact(image.stride().max(1)) {
        on_its_own(|| row.chunks_exact(3).for_each(|p| histogram[p[0] as usize] += 1));
    }
    let dominant = (0..256).rev().max_by_key(|&v| histogram[v])? as i32;
    let thresh = threshold_binary(&gray, dominant - 30, 255);
    drop(gray);
    let eroded = erode(&close(&thresh, 7, 7), 9, 9);

    let mut biggest: Option<(f64, Vec<Point>)> = None;
    for contour in find_external_contours(&eroded) {
        let area = contour_area(&contour);
        if area > biggest.as_ref().map_or(0.0, |b| b.0) {
            biggest = Some((area, contour));
        }
    }
    let (_, contour) = biggest?;
    let r = bounding_rect(&contour);
    // Without a large contour, the picture is taken to have no page borders.
    if (r.width as f64) < width as f64 * 0.25 || (r.height as f64) < height as f64 * 0.25 {
        return None;
    }

    // A sample of the paper is enough to know its colour: every tenth pixel above the threshold.
    let mut paper = Vec::new();
    let mut count = 0usize;
    for y in r.y as usize..(r.y + r.height) as usize {
        let (from, to) = (r.x as usize, (r.x + r.width) as usize);
        on_its_own(|| {
            for (p, &t) in image.row(y)[from * 3..to * 3].chunks_exact(3).zip(&thresh.row(y)[from..to]) {
                if t > 0 {
                    if count.is_multiple_of(10) {
                        paper.extend_from_slice(p);
                    }
                    count += 1;
                }
            }
        });
    }
    let paper_chromaticity = median_chromaticity(paper.chunks_exact(3))?;

    // The contour was eroded: a margin keeps staffs at the edge of the paper.
    let margin = (width.max(height) / 100).max(5);
    let (x0, y0) = ((r.x - margin).max(0), (r.y - margin).max(0));
    let (x1, y1) = ((r.x + r.width + margin).min(width), (r.y + r.height + margin).min(height));
    let r = Rect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
    let r = keep_sides_with_paper(image, r, paper_chromaticity);
    if r == (Rect { x: 0, y: 0, width, height }) {
        return None;
    }
    let mut crop = image.crop(r);
    let sheet: Vec<Point> = contour.iter().map(|p| Point { x: p.x - r.x, y: p.y - r.y }).collect();
    remove_surroundings(&mut crop, &sheet, &paper, paper_chromaticity);
    Some((crop, Point { x: r.x, y: r.y }))
}
