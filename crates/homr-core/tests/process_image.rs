//! Reads whole pages from the picture to the MusicXML, with the networks' answers replayed from the recordings of
//! native homr, and compares the MusicXML with homr's.
mod common;
mod recorded;
use common::*;
use homr_core::layout::{count_measures, count_quarters};
use homr_core::music_xml_generator::{generate_xml, last_time_signatures};
use homr_core::relieur::process_concat;
use homr_core::transformer::vocabulary::EncodedSymbol;
use homr_core::xml::Element;
use homr_core::*;
use homr_testdata::{recorded_pages, Stage as Recording};
use recorded::{finish, Recorded};
use std::cell::{Cell, RefCell};
use std::path::Path;

const AS_HOMR: ReadOptions = ReadOptions { straighten: false };

fn photo(folder: &Path) -> Image {
    image(Recording::load(folder, "prepare").array("input"))
}

/// A clock that goes on by a second whenever it is asked.
#[derive(Default)]
struct Watch {
    time: Cell<f64>,
    seen: RefCell<Vec<(Stage, usize, usize)>>,
}

impl Monitor for Watch {
    fn now(&self) -> f64 {
        self.time.set(self.time.get() + 1.0);
        self.time.get()
    }

    fn progress(&self, stage: Stage, done: usize, total: usize) {
        self.seen.borrow_mut().push((stage, done, total));
    }
}

#[test]
#[ignore = "needs recordings of photos"]
fn whole_photos_give_homrs_music_xml() {
    use Stage::*;
    let notes = on_all_pages(|folder| {
        let what = folder.display().to_string();
        let networks = Recorded::new(folder);
        let watch = Watch::default();
        let (xml, info) = finish(read_page(&photo(folder), &networks, &watch, AS_HOMR, &[])).unwrap();
        networks.assert_all_read();
        let expected = Recording::load(folder, "pageXml").record("xml").field("xml").str().to_string();
        assert!(xml.serialize(false) == expected, "{what}: another MusicXML");

        let staffs = networks.staffs_read.get();
        // All recorded pages have grand staffs only.
        assert_eq!((info.staves, info.lines.len()), (2 * staffs, staffs), "{what}");
        assert!(info.lines.windows(2).all(|w| w[0].bounds.bottom < w[1].bounds.top), "{what}");
        assert!(info.lines.iter().all(|l| l.bounds.left > 0.0 && l.bounds.right < 1.0), "{what}");
        // A staff has 4 spaces, and the photos are as high as 5792 pixels.
        let height = (info.lines[0].bounds.bottom - info.lines[0].bounds.top) * 5792.0;
        assert!(info.staff_space > 15.0 && height > 8.0 * info.staff_space, "{what}: {}", info.staff_space);
        assert_eq!(info.quarters, count_quarters(&xml, &[]));
        let stages = [Prepare, Segmentation, Staffs, Parsing, MusicXml];
        assert_eq!(info.seconds, stages.map(|stage| (stage, 1.0)));
        assert!(info.straightened.is_none());

        let seen = watch.seen.into_inner();
        let tiles = 6 * Recording::load(folder, "prepare").array("clahe").shape[0].div_ceil(320);
        let mut parts = vec![(Prepare, 0, 1)];
        parts.extend((0..tiles).map(|i| (Segmentation, i, tiles)));
        parts.push((Staffs, 0, 1));
        parts.extend((0..staffs).map(|i| (Parsing, i, staffs)));
        parts.push((MusicXml, 0, 1));
        assert_eq!(seen, parts, "{what}");
        xml.iter("note").len()
    });
    println!("notes: {notes:?}");
    assert!(notes.iter().all(|&n| n > 200));
}

/// The MusicXML of a recorded page after others.
fn page_after(folder: &Path, before: &[Element]) -> Element {
    let staffs: Vec<Vec<EncodedSymbol>> =
        Recording::load(folder, "pageXml").record("staffs").list(|staff| staff.list(encoded_symbol));
    let inherited = before.last().map_or(Vec::new(), last_time_signatures);
    generate_xml(&Default::default(), &staffs, "", &inherited).unwrap()
}

/// A host whose networks see only background.
struct Nothing;

impl Networks for Nothing {
    async fn run(&self, network: Network, _: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        assert_eq!(network, Network::Segmentation);
        let mut data = vec![0.0; 6 * 320 * 320];
        data[..320 * 320].fill(1.0);
        Ok(vec![Tensor { dims: vec![1, 6, 320, 320], data }])
    }

    async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
        panic!("nothing to read")
    }
}

#[test]
fn a_blank_page_alone_gives_no_piece() {
    let mut piece = Piece::new(ReadOptions::default());
    assert_eq!(finish(piece.read(&Image::filled(600, 800, 3, 255), &Nothing, &())).unwrap().staves, 0);
    assert_eq!(piece.finish(), Err(Error::NoStaffs));
}

#[test]
#[ignore = "needs recordings of photos"]
fn joins_pages_and_skips_blank_ones() {
    let pages = recorded_pages();
    let blank = Image::filled(600, 800, 3, 255);
    /// A host whose networks fail.
    struct Broken;
    impl Networks for Broken {
        async fn run(&self, _: Network, _: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
            Err(Error::Network("broken".into()))
        }
        async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
            Err(Error::Network("broken".into()))
        }
    }

    let mut piece = Piece::new(AS_HOMR);
    let first = finish(piece.read(&photo(&pages[0]), &Recorded::new(&pages[0]), &())).unwrap();
    let skipped = finish(piece.read(&blank, &Nothing, &())).unwrap();
    assert_eq!((skipped.staves, skipped.lines.len(), skipped.quarters), (0, 0, first.quarters));
    let failed = finish(piece.read(&blank, &Broken, &()));
    assert!(matches!(failed, Err(Error::Network(why)) if why == "broken"));
    let last = finish(piece.read(&photo(&pages[1]), &Recorded::new(&pages[1]), &())).unwrap();

    let mut expected = vec![page_after(&pages[0], &[])];
    expected.push(page_after(&pages[1], &expected));
    assert_eq!(last.lines[0].measure, count_measures(&expected[0]));
    let quarters = count_quarters(&expected[1], &last_time_signatures(&expected[0]));
    assert_eq!(last.quarters, first.quarters + quarters);
    assert_eq!(piece.finish().unwrap().serialize(true), process_concat(&expected).unwrap().serialize(true));
}

/// A photo of a sheet with marks at known places: where the prepared page shows them, and where they are on the photo.
#[test]
fn points_go_back_through_the_straightening() {
    let (width, height) = (1400, 1800);
    let mut photo = Image::filled(width, height, 3, 60);
    let fill = |photo: &mut Image, corners: &[(i32, i32)], value: u8| {
        let mut mask = Image::filled(width, height, 1, 0);
        let points: Vec<Point> = corners.iter().map(|&(x, y)| Point { x, y }).collect();
        homr_cv::fill_poly(&mut mask, &[&points], 1);
        for (p, _) in photo.data.chunks_exact_mut(3).zip(&mask.data).filter(|(_, &m)| m > 0) {
            p.fill(value);
        }
    };
    fill(&mut photo, &[(200, 150), (1250, 210), (1180, 1650), (120, 1560)], 235);
    let marks = [(400, 400), (1000, 450), (650, 900), (350, 1350), (1000, 1400)];
    for (x, y) in marks {
        fill(&mut photo, &[(x - 9, y - 9), (x + 9, y - 9), (x + 9, y + 9), (x - 9, y + 9)], 20);
    }

    let straight = straighten(&photo).expect("a clear sheet");
    let prepared = prepare(&straight.image).unwrap();
    let to_photo = undo_prepare(&prepared, Some(Box::new(move |(x, y)| straight.point_in_photo(x, y))));
    let page = &prepared.preprocessed;
    let mut found = 0;
    for contour in homr_cv::find_external_contours(&homr_cv::threshold_binary_inv(page, 100, 255)) {
        let r = homr_cv::bounding_rect(&contour);
        let edge = r.x < 60 || r.y < 60 || r.x + r.width > page.width as i32 - 60;
        if r.width < 15 || r.height < 15 || edge || r.y + r.height > page.height as i32 - 60 {
            continue;
        }
        let (x, y) = to_photo((r.x as f64 + (r.width - 1) as f64 / 2.0, r.y as f64 + (r.height - 1) as f64 / 2.0));
        let near = marks.iter().any(|m| (m.0 as f64 - x).hypot(m.1 as f64 - y) < 2.0);
        assert!(near, "{x} {y} is no mark");
        found += 1;
    }
    assert_eq!(found, marks.len());
}
