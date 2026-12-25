//! Turns made-up pages that lie on their side or upside down.
mod common;
mod recorded;
use homr_core::*;
use recorded::finish;
use std::cell::{Cell, RefCell};

const SIZE: (usize, usize) = (1920, 2500);
const LINE: u8 = 120;
const CLEF: u8 = 0;

/// Staffs over the whole page, with a clef where each starts.
fn page() -> Image {
    let mut data = Vec::with_capacity(SIZE.0 * SIZE.1 * 3);
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            let in_staff = (y as i32 - 200).rem_euclid(300);
            let staff = (200..1800).contains(&x) && (200..2300).contains(&y);
            let clef = staff && (230..290).contains(&x) && !(110..290).contains(&in_staff);
            let line = staff && in_staff < 84 && in_staff % 20 < 4;
            data.extend(
                [if clef {
                    CLEF
                } else if line {
                    LINE
                } else {
                    255
                }; 3],
            );
        }
    }
    Image::new(SIZE.0, SIZE.1, 3, data)
}

/// Sees staff lines and clefs by how dark they are, and is of no more use after that.
struct ByColour {
    clefs: bool,
    tiles: Cell<usize>,
}

impl Networks for ByColour {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        if network != Network::Segmentation {
            return Err(Error::Network("enough".into()));
        }
        self.tiles.set(self.tiles.get() + 1);
        let tile = &inputs[0].1.data;
        let pixels = 320 * 320;
        let mut data = vec![0.0; 6 * pixels];
        for i in 0..pixels {
            let value = tile[i];
            let class = if value < 60.0 && self.clefs {
                3
            } else if value < 200.0 {
                4
            } else {
                0
            };
            data[class * pixels + i] = 1.0;
        }
        Ok(vec![Tensor { dims: vec![1, 6, 320, 320], data }])
    }

    async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
        Err(Error::Network("enough".into()))
    }
}

#[derive(Default)]
struct Turns(RefCell<Vec<u8>>);

impl Monitor for Turns {
    fn turn(&self, quarters: u8) {
        self.0.borrow_mut().push(quarters);
    }
}

/// How a photo was turned, how it ended, and how many tiles were segmented.
fn turns(photo: &Image, clefs: bool, straighten: bool) -> (Vec<u8>, Option<Error>, usize) {
    let turns = Turns::default();
    let networks = ByColour { clefs, tiles: Cell::new(0) };
    let read = finish(Piece::new(ReadOptions { straighten }).read(photo, &networks, &turns));
    (turns.0.into_inner(), read.err(), networks.tiles.get())
}

#[test]
fn turns_pictures_clockwise() {
    let image = Image::new(3, 2, 1, vec![1, 2, 3, 4, 5, 6]);
    let turned = |quarters| {
        let turned = turn(&image, quarters);
        (turned.width, turned.height, turned.data)
    };
    assert_eq!(turned(0), (3, 2, vec![1, 2, 3, 4, 5, 6]));
    assert_eq!(turned(1), (2, 3, vec![4, 1, 5, 2, 6, 3]));
    assert_eq!(turned(2), (3, 2, vec![6, 5, 4, 3, 2, 1]));
    assert_eq!(turned(3), (2, 3, vec![3, 6, 2, 5, 1, 4]));
}

#[test]
fn finds_which_way_is_up() {
    let page = page();
    let enough = Some(Error::Network("enough".into()));
    // Turned by so much, it is first tried as it is or from its side, and turned over if that is upside down.
    for (quarters, expected) in [(0, vec![0]), (1, vec![1, 3]), (2, vec![0, 2]), (3, vec![1])] {
        let (turned, error, _) = turns(&turn(&page, quarters), true, true);
        assert_eq!((turned, error), (expected, enough.clone()), "{quarters}");
    }
    // As native homr does.
    let (turned, error, _) = turns(&turn(&page, 2), true, false);
    assert_eq!((turned, error), (vec![], enough));
}

#[test]
fn sees_at_the_top_that_a_page_is_upside_down() {
    let page = page();
    let (_, _, once) = turns(&page, true, true);
    let (turned, _, tiles) = turns(&turn(&page, 2), true, true);
    assert_eq!(turned, [0, 2]);
    assert!(tiles > once && tiles <= once * 3 / 2, "{tiles} tiles instead of {once}");
}

#[test]
fn only_staff_lines_tell_of_the_side() {
    let page = page();
    assert!(!is_sideways(&page) && is_sideways(&turn(&page, 1)) && is_sideways(&turn(&page, 3)));
    for (width, height) in [(1, 1), (900, 3), (3, 900), (900, 900), (3000, 2000)] {
        assert!(!is_sideways(&Image::filled(width, height, 3, 255)));
    }
}
