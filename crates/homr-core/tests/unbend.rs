//! Flattens made-up photos of bent pages. The bend and the camera are known exactly, so each point of the result can be
//! taken back to the paper: rows must be level there, and columns evenly spaced.
mod common;
mod recorded;
use homr_core::*;
use std::cell::RefCell;

const WIDTH: usize = 1000;
const HEIGHT: usize = 1400;

/// Two staffs a system, with notes and slanted beams.
fn page() -> Image {
    let mut page = Image::filled(WIDTH, HEIGHT, 1, 235);
    let mut dot = |x: i32, y: i32| page.data[y as usize * WIDTH + x as usize] = 40;
    for top in (120..1250).step_by(95) {
        for line in 0..5 {
            (90..910).for_each(|x| dot(x, top + 10 * line));
            (90..910).for_each(|x| dot(x, top + 10 * line + 1));
        }
        for (n, x) in (130..880).step_by(37).enumerate() {
            let y = top + (n as i32 * 7 + top) % 9 * 5;
            (-6..=6).for_each(|dx| (-4..=4).for_each(|dy| dot(x + dx, y + dy)));
            (0..30).for_each(|dy| dot(x + 6, y - dy));
            if n % 3 == 0 {
                (0..37).for_each(|dx| (0..5).for_each(|dy| dot(x + 6 + dx, y - 30 + dy - dx / 3)));
            }
        }
    }
    page
}

/// A sheet that is bent from left to right, and the camera above it. Lengths are in widths of the sheet.
struct Scene {
    /// For points along the sheet, their place across the picture and their distance from the camera.
    places: Vec<(f64, f64)>,
}

const PIECES: usize = 2000;
const DISTANCE: f64 = 1.6;
/// The size of the photo in pixels, and how many of them the sheet's width takes at `DISTANCE`.
const PHOTO: (usize, usize) = (1920, 2700);
const SCALE: f64 = 1700.0;

impl Scene {
    /// `angle` is the slope of the paper, in radians, from its left edge at 0 to the right one at 1.
    fn new(angle: impl Fn(f64) -> f64) -> Self {
        let (mut x, mut depth) = (0.0, 0.0);
        let mut points = vec![(x, depth)];
        for i in 0..PIECES {
            let a = angle((i as f64 + 0.5) / PIECES as f64);
            x += a.cos() / PIECES as f64;
            depth -= a.sin() / PIECES as f64;
            points.push((x, depth));
        }
        let mean = |f: fn(&(f64, f64)) -> f64| points.iter().map(f).sum::<f64>() / points.len() as f64;
        let (x, depth) = (mean(|p| p.0), mean(|p| p.1));
        let place = |p: &(f64, f64)| ((p.0 - x) / (DISTANCE + p.1 - depth), DISTANCE + p.1 - depth);
        Scene { places: points.iter().map(place).collect() }
    }

    /// Where a point of the photo is on the paper.
    fn on_paper(&self, x: f64, y: f64) -> (f64, f64) {
        let focal = SCALE * DISTANCE;
        let (x, y) = ((x - PHOTO.0 as f64 / 2.0) / focal, (y - PHOTO.1 as f64 / 2.0) / focal);
        let i = self.places.partition_point(|p| p.0 < x).clamp(1, PIECES);
        let (a, b) = (self.places[i - 1], self.places[i]);
        let part = (x - a.0) / (b.0 - a.0);
        let depth = a.1 + part * (b.1 - a.1);
        ((i as f64 - 1.0 + part) / PIECES as f64, y * depth + HEIGHT as f64 / WIDTH as f64 / 2.0)
    }

    fn photo(&self, page: &Image) -> Image {
        let mut data = Vec::with_capacity(PHOTO.0 * PHOTO.1 * 3);
        for y in 0..PHOTO.1 {
            for x in 0..PHOTO.0 {
                let (px, py) = self.on_paper(x as f64, y as f64);
                let (px, py) = (px * WIDTH as f64 - 0.5, py * WIDTH as f64 - 0.5);
                let inside = px >= 0.0 && py >= 0.0 && px < (WIDTH - 1) as f64 && py < (HEIGHT - 1) as f64;
                let value = if inside {
                    let (left, top) = (px as usize, py as usize);
                    let (right, down) = (px - left as f64, py - top as f64);
                    let at = |dx, dy| page.data[(top + dy) * WIDTH + left + dx] as f64;
                    let mix = |dy| at(0, dy) * (1.0 - right) + at(1, dy) * right;
                    mix(0) * (1.0 - down) + mix(1) * down
                } else {
                    // Nothing sets the paper apart from what is around it, as in a book.
                    235.0
                };
                data.extend([value as u8; 3]);
            }
        }
        Image::new(PHOTO.0, PHOTO.1, 3, data)
    }
}

/// How far the rows are from level and the columns from evenly spaced, in widths of the sheet.
fn errors(to_paper: impl Fn(f64, f64) -> (f64, f64)) -> (f64, f64) {
    let (mut level, mut even) = (0.0f64, 0.0f64);
    for y in (0..PHOTO.1).step_by(50) {
        let row: Vec<_> = (0..PHOTO.0)
            .step_by(40)
            .map(|x| (x as f64, to_paper(x as f64, y as f64)))
            .filter(|(_, (px, py))| (0.1..0.9).contains(px) && (0.13..1.22).contains(py))
            .collect();
        if row.len() < 20 {
            continue;
        }
        let (first, last) = (row[0], row[row.len() - 1]);
        let middle = row.iter().map(|r| r.1 .1).sum::<f64>() / row.len() as f64;
        for (x, (px, py)) in &row {
            level = level.max((py - middle).abs());
            let expected = first.1 .0 + (x - first.0) / (last.0 - first.0) * (last.1 .0 - first.1 .0);
            even = even.max((px - expected).abs());
        }
    }
    assert!(level > 0.0, "no rows");
    (level, even)
}

#[test]
fn bent_pages() {
    use std::f64::consts::TAU;
    type Angle = fn(f64) -> f64;
    let shapes: [(&str, Angle); 5] = [
        ("middle nearer", |t| 0.6 - 1.2 * t),
        ("middle further", |t| 1.2 * t - 0.6),
        ("from the spine of a book", |t| 0.9 * (-5.0 * t).exp()),
        ("to the spine of a book", |t| -0.9 * (5.0 * t - 5.0).exp()),
        ("wave", |t| 0.5 * (TAU * t).sin()),
    ];
    let page = page();
    std::thread::scope(|scope| {
        for (name, angle) in shapes {
            let page = &page;
            scope.spawn(move || {
                let scene = Scene::new(angle);
                let before = errors(|x, y| scene.on_paper(x, y));
                let photo = scene.photo(page);
                assert!(straighten(&photo).is_none(), "{name}: has edges");
                let flat = unbend(&photo).unwrap_or_else(|| panic!("{name} was not flattened"));
                assert_eq!(flat.image.width, 1920);
                let after = errors(|x, y| {
                    let (x, y) = flat.to_photo.point_in_photo((x, y));
                    scene.on_paper(x, y)
                });
                println!("{name}: rows {:.4} -> {:.4}, columns {:.4} -> {:.4}", before.0, after.0, before.1, after.1);
                assert!(before.0 > 0.01, "{name} is flat: {before:?}");
                assert!(after.0 < 0.005, "{name}: {after:?}");
                assert!(after.1 < 0.03, "{name}: {after:?}");
            });
        }
    });
}

/// A page that takes half of the photo is brought nearer, and its points are still found on the whole photo.
#[test]
fn pages_far_away() {
    let scene = Scene::new(|t| 0.6 - 1.2 * t);
    let near = scene.photo(&page());
    let (width, height, left, top) = (3600, 4600, 1100, 700);
    let mut photo = Image::filled(width, height, 3, 235);
    for y in 0..near.height {
        let start = ((y + top) * width + left) * 3;
        photo.data[start..start + near.width * 3].copy_from_slice(near.row(y));
    }
    let flat = unbend(&photo).expect("a bent page");
    let to_paper = |x: f64, y: f64| {
        let (x, y) = flat.to_photo.point_in_photo((x, y));
        scene.on_paper(x - left as f64, y - top as f64)
    };
    let (level, even) = errors(to_paper);
    println!("far away: rows {level:.4}, columns {even:.4}");
    assert!(level < 0.005 && even < 0.03, "{level} {even}");
    let middle = flat.image.height as f64 / 2.0;
    let across = to_paper(1900.0, middle).0 - to_paper(20.0, middle).0;
    assert!(across < 1.2, "{across} of the paper's width is seen");
}

#[test]
fn flat_pages_stay_as_they_are() {
    assert!(unbend(&Scene::new(|_| 0.0).photo(&page())).is_none());
}

/// The middle of a flat page, tilted. The page is repeated to the sides, to fill the photo.
fn tilted(page: &Image, degrees: f64, width: usize, height: usize) -> Image {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = (x as f64 - width as f64 / 2.0, y as f64 - height as f64 / 2.0);
            let px = (500.0 + (dx * cos + dy * sin) / 1.2).rem_euclid(1000.0) as usize;
            // Between two rows, as the slope of lines with stairs is not found right.
            let py = (700.0 + (dy * cos - dx * sin) / 1.2).clamp(0.0, 1398.0);
            let (row, down) = (py as usize, py.fract());
            let [above, below] = [row, row + 1].map(|row| page.data[row * WIDTH + px] as f64);
            data.extend([(above * (1.0 - down) + below * down) as u8; 3]);
        }
    }
    Image::new(width, height, 3, data)
}

/// homr levels each staff itself, so a scan that is a little tilted stays as it is.
#[test]
fn only_large_tilts_are_taken_away() {
    let page = page();
    assert!(unbend(&tilted(&page, 1.0, 1920, 1600)).is_none());
    assert!(unbend(&tilted(&page, -1.0, 1920, 1600)).is_none());
    assert!(unbend(&tilted(&page, 3.0, 1920, 1600)).is_some());
}

/// The staff lines in the corners of a wide photo move far up and down, and must stay on the page.
#[test]
fn wide_photos_keep_their_corners() {
    let (width, height) = (2400, 1200);
    for degrees in [-20.0, 16.0] {
        let flat = unbend(&tilted(&page(), degrees, width, height)).expect("a tilted page");
        let mut seen = Vec::new();
        for y in (0..flat.image.height).step_by(8) {
            seen.extend((0..flat.image.width).step_by(8).map(|x| flat.to_photo.point_in_photo((x as f64, y as f64))));
        }
        for corner in [(30.0, 30.0), (2370.0, 30.0), (30.0, 1170.0), (2370.0, 1170.0)] {
            let nearest = seen.iter().map(|p| (p.0 - corner.0).hypot(p.1 - corner.1)).fold(f64::INFINITY, f64::min);
            assert!(nearest < 20.0, "{degrees}: {corner:?} is {nearest} away");
        }
    }
}

/// One shape does not fit both pages of an open book, though it does each of them.
#[test]
fn two_pages_stay_as_they_are() {
    let page = page();
    let near = Scene::new(|t| 0.6 - 1.2 * t).photo(&page);
    assert!(unbend(&near).is_some());
    // The margins beside the spine are mostly hidden in it.
    let part = |x| near.crop(homr_cv::Rect { x, y: 0, width: 1700, height: PHOTO.1 as i32 });
    let (left, right) = (part(0), part(220));
    let mut data = Vec::new();
    for y in 0..PHOTO.1 {
        data.extend_from_slice(left.row(y));
        data.extend_from_slice(right.row(y));
    }
    assert!(unbend(&Image::new(3400, PHOTO.1, 3, data)).is_none());
}

/// A large photo with a bent page at its top left.
fn on_a_table(width: usize, height: usize) -> Image {
    let near = Scene::new(|t| 0.6 - 1.2 * t).photo(&page());
    let mut photo = Image::filled(width, height, 3, 235);
    for y in 0..near.height {
        let start = (y + 100) * width * 3;
        photo.data[start..start + near.width * 3].copy_from_slice(near.row(y));
    }
    photo
}

/// The table beside a page may have a grain that looks like a few pieces of lines. It is no second page.
#[test]
fn a_page_on_a_table_with_a_grain() {
    let width = 3800;
    let mut photo = on_a_table(width, 3600);
    for i in 0..60 {
        let (x, y) = (2100 + i * 379 % 1500, 20 + i * 997 % 3500);
        for row in y..y + 5 {
            photo.data[(row * width + x) * 3..(row * width + x + 150) * 3].fill(60);
        }
    }
    assert!(unbend(&photo).is_some());
}

/// Where the lines of a single page are too steep to be found is no gap between two pages.
#[test]
fn a_page_that_is_bent_and_tilted_much() {
    let page = page();
    let (width, height) = (1500, 2000);
    let mut data = Vec::with_capacity(width * height * 3);
    let (sin, cos) = 10f64.to_radians().sin_cos();
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = ((x as f64 - 750.0) / 1.5, (y as f64 - 1000.0) / 1.5);
            let px = dx * cos + dy * sin + 500.0;
            let bend = -0.12 * 1000.0 * (std::f64::consts::PI * px / 1000.0).cos();
            let py = dy * cos - dx * sin + 700.0 - bend;
            let inside = (0.0..999.0).contains(&px) && (0.0..1398.0).contains(&py);
            let at = |row: usize| page.data[row * WIDTH + px as usize] as f64;
            let value =
                if inside { at(py as usize) * (1.0 - py.fract()) + at(py as usize + 1) * py.fract() } else { 235.0 };
            data.extend([value as u8; 3]);
        }
    }
    assert!(unbend(&Image::new(width, height, 3, data)).is_some());
}

/// Lines that do not follow the shape of the page may be staffs too, and are not cut off.
#[test]
fn lines_of_another_shape_are_kept() {
    let width = 3800;
    let mut photo = on_a_table(width, 4800);
    let point = (1500, 4600);
    for line in 0..30 {
        for x in 300..1700 {
            let y = 3000 + line * 45 + (x - 300) * 3 / 10;
            for row in y..y + 6 {
                photo.data[(row * width + x) * 3..(row * width + x + 1) * 3].fill(40);
            }
        }
    }
    let flat = unbend(&photo).expect("a bent page");
    let to_photo = |x: usize, y: usize| flat.to_photo.point_in_photo((x as f64, y as f64));
    let places = (0..flat.image.height).step_by(8).flat_map(|y| (0..flat.image.width).step_by(8).map(move |x| (x, y)));
    let nearest = places.map(|(x, y)| to_photo(x, y)).map(|p| (p.0 - point.0 as f64).hypot(p.1 - point.1 as f64));
    assert!(nearest.fold(f64::INFINITY, f64::min) < 30.0);
}

/// Where no staffs are found on the straightened page, it is read again in another way, and at last as given.
#[test]
fn a_page_without_staffs_is_read_again_as_given() {
    /// A network that sees only background.
    struct Nothing;
    impl Networks for Nothing {
        async fn run(&self, _: Network, _: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
            let mut data = vec![0.0; 6 * 320 * 320];
            data[..320 * 320].fill(1.0);
            Ok(vec![Tensor { dims: vec![1, 6, 320, 320], data }])
        }
        async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
            panic!("nothing to read")
        }
    }
    #[derive(Default)]
    struct Seen(RefCell<Vec<Stage>>, RefCell<Vec<(Stage, bool)>>);
    impl Monitor for Seen {
        fn wants_pictures(&self) -> bool {
            true
        }
        fn picture(&self, picture: StepPicture) {
            self.1.borrow_mut().push((picture.stage, picture.corners.is_some()));
        }
        fn progress(&self, stage: Stage, done: usize, _: usize) {
            if done == 0 {
                self.0.borrow_mut().push(stage);
            }
        }
    }
    let read = |photo: &Image| {
        let seen = Seen::default();
        let result = recorded::finish(read_page(photo, &Nothing, &seen, ReadOptions::default(), &[]));
        assert_eq!(result.err(), Some(Error::NoStaffs));
        (seen.0.into_inner(), seen.1.into_inner())
    };
    use Stage::*;
    let once = [Prepare, Segmentation, Staffs];
    let bent = Scene::new(|t| 0.6 - 1.2 * t).photo(&page());
    let (stages, pictures) = read(&bent);
    // The first is the search for the edges of the paper, the last says that the page is read as given.
    let bent_only = [&[Straighten, Straighten], &once[..], &[Straighten], &once[..]].concat();
    assert_eq!(stages, bent_only);
    // Flattened by its staff lines, so without corners.
    let shown = [(Prepare, false), (Segmentation, false)];
    assert_eq!(pictures, [&[(Straighten, false)], &shown[..], &shown[..]].concat());
    let flat = Scene::new(|_| 0.0).photo(&page());
    let as_given = [&[Straighten; 3], &once[..]].concat();
    assert_eq!(read(&flat), (as_given, shown.to_vec()));

    // A sheet on a dark table, straightened by its edges. Nothing on it is bent, so then it is read as given.
    let (width, height) = (1600, 2000);
    let mut sheet = Image::filled(width, height, 3, 50);
    for y in 200..1800 {
        let from = 250 + y / 20;
        sheet.data[(y * width + from) * 3..(y * width + from + 1050) * 3].fill(235);
    }
    let (stages, pictures) = read(&sheet);
    assert_eq!(stages, [&[Straighten], &once[..], &[Straighten, Straighten], &once[..]].concat());
    assert_eq!((pictures[0], pictures.len()), ((Straighten, true), 5));
}

/// Low strips of a tilted page: at the sides the lines lie far beyond the picture.
#[test]
fn tilted_strips() {
    let page = page();
    let mut flattened = 0;
    for height in [500, 620, 800] {
        for degrees in [8, 15, 21, 25, 28] {
            if let Some(flat) = unbend(&tilted(&page, degrees as f64, 2000, height)) {
                let points = [(0.0, 0.0), (1919.0, 0.0), (0.0, flat.image.height as f64)];
                assert!(points.iter().all(|&p| flat.to_photo.point_in_photo(p).1.is_finite()));
                flattened += 1;
            }
        }
    }
    assert!(flattened > 0);
}

/// Pictures without staffs, of any shape, must neither be flattened nor panic.
#[test]
fn odd_pictures() {
    for (w, h) in
        [(0, 0), (1, 1), (1, 5000), (800, 1), (801, 2), (5000, 3), (900, 40), (900, 230), (800, 3300), (1000, 1000)]
    {
        for value in [0, 255] {
            assert!(unbend(&Image::filled(w, h, 3, value)).is_none(), "{w}x{h}");
        }
        let mut seed = 1u32;
        let noise = (0..w * h * 3).map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as u8
        });
        assert!(unbend(&Image::new(w, h, 3, noise.collect())).is_none(), "noise {w}x{h}");
    }
}
