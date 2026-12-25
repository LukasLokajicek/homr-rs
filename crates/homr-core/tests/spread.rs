//! Finds the fold in made-up pictures of open books and reads their pages one after the other. Pages are drawn turned
//! around the middle of the picture, so it is known where the fold is.
mod common;
mod recorded;
use homr_core::*;
use recorded::finish;
use std::cell::RefCell;

const SIZE: (usize, usize) = (3000, 2200);
const PAPER: u8 = 225;

struct Book {
    /// Where the music of each page starts and ends, from the fold.
    pages: Vec<(f64, f64)>,
    degrees: f64,
    /// How dark the fold is.
    fold: Option<u8>,
}

impl Book {
    fn photo(&self) -> Image {
        let (sin, cos) = self.degrees.to_radians().sin_cos();
        let mut data = Vec::with_capacity(SIZE.0 * SIZE.1 * 3);
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let (dx, dy) = (x as f64 - SIZE.0 as f64 / 2.0, y as f64 - SIZE.1 as f64 / 2.0);
                let (across, down) = (dx * cos + dy * sin, dy * cos - dx * sin);
                data.extend([self.at(across, down); 3]);
            }
        }
        Image::new(SIZE.0, SIZE.1, 3, data)
    }

    fn at(&self, across: f64, down: f64) -> u8 {
        if let Some(dark) = self.fold.filter(|_| across.abs() < 6.0) {
            return dark;
        }
        let on_page = self.pages.iter().any(|(from, to)| (from..to).contains(&&across));
        // Five lines each 150 pixels.
        let in_staff = (down + 850.0).rem_euclid(150.0);
        let on_line = in_staff < 75.0 && in_staff % 15.0 < 3.0;
        if on_page && down.abs() < 850.0 && on_line {
            40
        } else {
            PAPER
        }
    }

    /// How far the fold found is from the real one at the ends of the music, in pixels.
    fn error(&self) -> f64 {
        let fold = find_fold(&self.photo()).unwrap_or_else(|| panic!("no fold at {} degrees", self.degrees));
        let lean = self.degrees.to_radians().tan();
        let off = |y: f64| {
            let found = fold.top + (fold.bottom - fold.top) * y / SIZE.1 as f64;
            (found - (SIZE.0 as f64 / 2.0 - lean * (y - SIZE.1 as f64 / 2.0))).abs()
        };
        off(250.0).max(off(1950.0))
    }
}

const PAGES: [(f64, f64); 2] = [(-1150.0, -120.0), (120.0, 1150.0)];

#[test]
fn finds_the_fold_of_an_open_book() {
    for degrees in [0.0, 3.0, -8.0, 14.0] {
        // At the fold, or somewhere in the gap where it can't be seen.
        for (fold, most) in [(Some(120), 12.0), (None, 100.0)] {
            let error = Book { pages: PAGES.to_vec(), degrees, fold }.error();
            println!("{degrees} degrees, {fold:?}: {error:.1}");
            assert!(error < most, "{degrees} degrees, {fold:?}: {error} pixels off");
        }
    }
}

#[test]
fn single_pages_have_none() {
    let none = |pages: &[(f64, f64)]| {
        let photo = Book { pages: pages.to_vec(), degrees: 1.0, fold: None }.photo();
        assert_eq!(find_fold(&photo), None, "{pages:?}");
    };
    none(&[(-1150.0, 1150.0)]);
    none(&[(-700.0, 700.0)]);
    // A gap at the side, as beside an indented line, and one too narrow for the margins of two pages.
    none(&[(-1150.0, -900.0), (-700.0, 1150.0)]);
    none(&[(-1150.0, -15.0), (15.0, 1150.0)]);
    // Too narrow for pages.
    none(&[(-300.0, -60.0), (60.0, 300.0)]);
    assert_eq!(find_fold(&Image::filled(3000, 2200, 3, PAPER)), None);
    for (width, height) in [(1, 1), (900, 3), (3, 900), (900, 900)] {
        assert_eq!(find_fold(&Image::filled(width, height, 3, 0)), None);
    }
}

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

/// What the monitor is told: the halves, and between them the stages.
#[derive(Default)]
struct Seen(RefCell<Vec<Result<Half, Stage>>>);

impl Monitor for Seen {
    fn half(&self, half: Half) {
        self.0.borrow_mut().push(Ok(half));
    }

    fn progress(&self, stage: Stage, done: usize, _: usize) {
        if done == 0 {
            self.0.borrow_mut().push(Err(stage));
        }
    }
}

#[test]
fn reads_the_left_page_and_then_the_right_one() {
    let photo = Book { pages: PAGES.to_vec(), degrees: 0.0, fold: Some(120) }.photo();
    let read = |straighten: bool| {
        let seen = Seen::default();
        let info = finish(Piece::new(ReadOptions { straighten }).read(&photo, &Nothing, &seen)).unwrap();
        assert_eq!((info.staves, info.straightened), (0, None));
        (info.fold, seen.0.into_inner())
    };
    let (fold, seen) = read(true);
    let shares = fold.unwrap().shares(SIZE.0);
    assert!((shares[0][0] - 0.5).abs() < 0.01 && (shares[1][0] - 0.5).abs() < 0.01, "{shares:?}");
    use Stage::*;
    let page = |is_right| {
        [
            Ok(Half { is_right, fold: shares }),
            Err(Straighten),
            Err(Straighten),
            Err(Straighten),
            Err(Prepare),
            Err(Segmentation),
            Err(Staffs),
        ]
    };
    assert_eq!(seen, [&[Err(Straighten), Err(Straighten)], &page(false)[..], &page(true)[..]].concat());
    // As native homr does.
    assert_eq!(read(false), (None, vec![Err(Prepare), Err(Segmentation), Err(Staffs)]));
}
