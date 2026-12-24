//! Compares the way from the segmentation to staffs with native homr on made-up input, bit by bit
//! (tools/make_detection_cases.py).
mod common;
use common::image;
use homr_core::find_peaks::{find_peaks, PeakOptions};
use homr_core::model::{InputPredictions, Staff, StemDirection, SymbolOnStaff};
use homr_core::noise_filtering::filter_predictions;
use homr_core::*;
use homr_cv::RotatedRect;
use homr_testdata::{read_npz, Array};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::pin;
use std::sync::OnceLock;
use std::task::{Context, Poll, Waker};

fn data() -> &'static BTreeMap<String, Array> {
    static DATA: OnceLock<BTreeMap<String, Array>> = OnceLock::new();
    // DETECTION_CASES can name a file with other random cases.
    DATA.get_or_init(|| match std::env::var_os("DETECTION_CASES") {
        Some(file) => read_npz(Path::new(&file)),
        None => read_npz(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/detection.npz")),
    })
}

/// The numbered cases of a group.
fn cases(group: &'static str, one_of_its_arrays: &str) -> impl Iterator<Item = impl Fn(&str) -> &'static Array> {
    let count = (0..).take_while(|i| data().contains_key(&format!("{group}/{i}/{one_of_its_arrays}"))).count();
    assert!(count > 0);
    (0..count).map(move |i| move |name: &str| &data()[&format!("{group}/{i}/{name}")])
}

#[test]
fn finds_peaks() {
    let array = |name: &str| &data()[&format!("peaks/{name}")];
    let (signals, answers) = (array("signals").f64(), array("answers").i32());
    let (mut signals, mut answers) = (&signals[..], &answers[..]);
    let options = array("options").f64();
    for (lengths, options) in array("lengths").i32().chunks_exact(2).zip(options.chunks_exact(3)) {
        let (signal, answer);
        (signal, signals) = signals.split_at(lengths[0] as usize);
        (answer, answers) = answers.split_at(lengths[1] as usize);
        let [height, distance, prominence] = [0, 1, 2].map(|i| Some(options[i]).filter(|v| !v.is_nan()));
        let peaks = find_peaks(signal, PeakOptions { height, distance, prominence });
        assert_eq!(peaks.iter().map(|&p| p as i32).collect::<Vec<_>>(), answer, "{options:?} {signal:?}");
    }
}

#[test]
fn blanks_noise() {
    for case in cases("noise", "staff") {
        let [staff, original, gray] = ["staff", "color", "gray"].map(|name| image(case(name)));
        let page = InputPredictions {
            original,
            preprocessed: gray.clone(),
            notehead: gray.clone(),
            symbols: gray.clone(),
            staff,
            clefs_keys: gray.clone(),
            stems_rest: gray,
        };
        let result = filter_predictions(page.clone()).unwrap();
        let kept = case("kept").u8();
        let masks = |p: &InputPredictions| {
            [&p.original, &p.preprocessed, &p.notehead, &p.symbols, &p.staff, &p.clefs_keys, &p.stems_rest]
                .map(Image::clone)
        };
        for (before, after) in masks(&page).iter().zip(&masks(&result)) {
            let c = before.channels;
            let expected: Vec<u8> = before.data.iter().enumerate().map(|(i, v)| v * kept[i / c].min(1)).collect();
            assert!(after.data == expected);
        }
        assert!(clean_predictions(page).unwrap().staff == image(case("filtered_staff")));
    }
}

#[test]
fn refuses_a_page_too_small_for_a_grid() {
    let blank = Image::filled(19, 300, 1, 0);
    let page = InputPredictions {
        original: blank.clone(),
        preprocessed: blank.clone(),
        notehead: blank.clone(),
        symbols: blank.clone(),
        staff: blank.clone(),
        clefs_keys: blank.clone(),
        stems_rest: blank,
    };
    assert_eq!(filter_predictions(page).unwrap_err(), Error::Shape { width: 19, height: 300 });
}

/// The network of the script: its scores are small whole numbers, many of them equal.
struct FakeNetwork {
    tiles: Cell<usize>,
    channels: usize,
}

impl Networks for FakeNetwork {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        assert_eq!(network, Network::Segmentation);
        let [("input", tile)] = &inputs[..] else { panic!("other inputs") };
        assert_eq!(tile.dims, [1, 3, 320, 320]);
        let channels: Vec<&[f32]> = tile.data.chunks_exact(320 * 320).collect();
        assert!(channels.len() == 3 && channels[0] == channels[1] && channels[0] == channels[2]);
        let number = self.tiles.replace(self.tiles.get() + 1);
        let score = |c: usize, i: usize| {
            let (x, y) = (i % 320, i / 320);
            ((channels[0][i] as usize * (c + 3) + 7 * c * x + 5 * c * y + 11 * c * number) % 17) as f32
        };
        let data = (0..self.channels).flat_map(|c| (0..320 * 320).map(move |i| (c, i))).map(|(c, i)| score(c, i));
        Ok(vec![Tensor { dims: vec![1, 6, 320, 320], data: data.collect() }])
    }

    async fn read_staff(&self, _: Tensor) -> Result<DecodedStaff, Error> {
        panic!("not part of the segmentation")
    }
}

/// Runs a future that never waits.
fn finish<T>(future: impl Future<Output = T>) -> T {
    match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("it waits"),
    }
}

#[test]
fn segments_in_tiles() {
    for case in cases("tiles", "page") {
        let page = image(case("page"));
        let color = Image::filled(page.width, page.height, 3, 7);
        let networks = FakeNetwork { tiles: Cell::new(0), channels: 6 };
        let result = finish(segment(&networks, color.clone(), page.clone())).unwrap();
        assert!(result.original == color && result.preprocessed == page);
        let classes = case("classes").u8();
        let masks =
            [&result.stems_rest, &result.notehead, &result.clefs_keys, &result.staff, &result.symbols].into_iter();
        for (mask, class) in masks.zip(1..) {
            assert_eq!((mask.width, mask.height), (page.width, page.height));
            assert!(mask.data.iter().zip(classes).all(|(&m, &c)| m == (c == class) as u8), "class {class}");
        }
    }
}

#[test]
fn reports_an_output_of_another_size() {
    let page = Image::filled(320, 320, 1, 0);
    let networks = FakeNetwork { tiles: Cell::new(0), channels: 5 };
    let result = finish(segment(&networks, page.clone(), page));
    assert!(matches!(result, Err(Error::Network(_))));
}

fn rect_values(r: &RotatedRect) -> [f64; 5] {
    [r.center.0, r.center.1, r.size.0, r.size.1, r.angle]
}

/// What the script writes for each symbol.
fn symbol_values(staff: usize, symbol: &SymbolOnStaff) -> Vec<f64> {
    let (x, y) = symbol.center();
    let (is_note, bounds, note) = match symbol {
        SymbolOnStaff::BarLine(bar_line) => (0.0, bar_line.bounds.rect, [0.0; 7]),
        SymbolOnStaff::Note(note) => {
            let [a, b, c, d, e] = note.stem.as_ref().map_or([f64::NAN; 5], |stem| rect_values(&stem.rect));
            let direction = match note.stem_direction {
                None => 0.0,
                Some(StemDirection::Up) => 1.0,
                Some(StemDirection::Down) => 2.0,
            };
            (1.0, note.notehead.rect, [note.position as f64, a, b, c, d, e, direction])
        }
    };
    [&[staff as f64, is_note, x, y][..], &rect_values(&bounds), &note].concat()
}

#[test]
fn detects_staffs_on_made_up_pages() {
    for (i, case) in cases("pages", "masks").enumerate() {
        let masks = image(case("masks"));
        let mask = |bit: u8| {
            let data = masks.data.iter().map(|v| v >> bit & 1).collect();
            Image::new(masks.width, masks.height, 1, data)
        };
        let page = InputPredictions {
            original: mask(7),
            preprocessed: mask(7),
            clefs_keys: mask(0),
            notehead: mask(1),
            staff: mask(2),
            stems_rest: mask(3),
            symbols: mask(4),
        };
        let lengths = case("lengths").i32();
        let staffs: Vec<Staff> = match detect_single_staffs(&page) {
            Err(_) if lengths.is_empty() => continue,
            result => result.unwrap_or_else(|e| panic!("page {i}: {e}")),
        };
        assert_eq!(staffs.iter().map(|s| s.grid.len() as i32).collect::<Vec<_>>(), lengths, "page {i}");
        let same = |actual: Vec<f64>, expected: Vec<f64>, what: &str| {
            assert_eq!(actual.len(), expected.len(), "page {i}: number of {what}");
            let differs = actual.iter().zip(&expected).position(|(a, b)| a != b && !(a.is_nan() && b.is_nan()));
            if let Some(at) = differs {
                panic!("page {i}: value {at} of the {what} is {}, expected {}", actual[at], expected[at]);
            }
        };
        let points = staffs.iter().flat_map(|s| &s.grid);
        let points = points.flat_map(|p| [&[p.x][..], &p.y, &[p.angle, p.average_unit_size]].concat()).collect();
        same(points, case("points").f64(), "points");
        let symbols = staffs.iter().enumerate().flat_map(|(i, s)| s.symbols.iter().map(move |x| symbol_values(i, x)));
        same(symbols.flatten().collect(), case("symbols").f64(), "symbols");
    }
}

#[test]
fn says_when_a_page_has_no_staff() {
    let blank = || Image::new(640, 640, 1, vec![0; 640 * 640]);
    let page = InputPredictions {
        original: blank(),
        preprocessed: blank(),
        clefs_keys: blank(),
        notehead: blank(),
        staff: blank(),
        stems_rest: blank(),
        symbols: blank(),
    };
    assert!(matches!(detect_single_staffs(&page), Err(homr_core::Error::NoStaffs)));
}
