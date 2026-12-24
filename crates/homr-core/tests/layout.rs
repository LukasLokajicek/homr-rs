//! Compares the layout with homr-web's on random input (tools/make_layout_cases.mjs), and the cases of its
//! layout.test.ts.
mod common;
use common::*;
use homr_core::layout::*;
use homr_core::model::{MultiStaff, Staff, StaffPoint};
use homr_core::music_xml_generator::TimeSignature;
use homr_core::point_mapping::{chain, undo_crop, undo_resize, PointF};
use homr_core::xml::{parse, Element};
use homr_core::Image;
use homr_testdata::{Record, Stage};
use std::sync::{Arc, OnceLock};

/// The recorded cases, each with its values.
fn cases<const N: usize>(name: &str) -> Vec<[Record<'static>; N]> {
    static DATA: OnceLock<Stage> = OnceLock::new();
    let data = DATA.get_or_init(|| Stage::from_json(include_str!("data/layout.json")));
    let cases = data.record(name).list(|r| r.items().try_into().ok().expect("as many values in each case"));
    assert!(!cases.is_empty());
    cases
}

fn numbers<const N: usize>(r: Record) -> [f64; N] {
    r.list(|v| v.f64()).try_into().expect("as many numbers")
}

fn whole(r: Record) -> usize {
    r.i32() as usize
}

#[test]
fn random_strips() {
    let mut seen = 0;
    for [shape, bounds, starts, offset, lines, strips] in cases("strips") {
        let [width, height, channels] = numbers(shape).map(|v| v as usize);
        let data = (0..width * height * channels).map(|at| (at * 7 + (at >> 8)) as u8).collect();
        let bounds = bounds.list(|b| {
            let [top, bottom, left, right] = numbers(b);
            Bounds { top, bottom, left, right }
        });
        let actual = lines_of(&bounds, &starts.list(whole), whole(offset));
        let expected = lines.list(|line| {
            let [measure, top, bottom, left, right] = numbers(line);
            LineLayout { measure: measure as usize, bounds: Bounds { top, bottom, left, right } }
        });
        assert_eq!(actual, expected);
        let sum = |bytes: &[u8]| {
            bytes.iter().enumerate().fold(0, |s, (at, &b)| (s * 31 + b as usize + (at & 3)) % 1_000_003) as f64
        };
        let actual: Vec<[f64; 6]> = strips_of(&Image::new(width, height, channels, data), &actual)
            .iter()
            .map(|s| [s.measure as f64, s.top, s.bottom, s.width as f64, s.height as f64, sum(&s.data)])
            .collect();
        assert_eq!(actual, strips.list(numbers::<6>));
        seen += actual.len();
    }
    assert!(seen > 100);
}

#[test]
fn random_pages() {
    for [xml, carried, measures, quarters, starts] in cases("pages") {
        let page = parse(xml.str()).unwrap();
        let carried: Vec<Option<TimeSignature>> = carried.list(|t| {
            let time = t.some()?.list(|v| v.str().to_string());
            Some((time[0].clone(), time[1].clone()))
        });
        assert_eq!(count_measures(&page), whole(measures));
        assert_eq!(count_quarters(&page, &carried), quarters.f64(), "{}", xml.str());
        assert_eq!(line_starts(&page), starts.list(whole));
    }
}

#[test]
fn random_texts() {
    for [items, viewport, expected] in cases("texts") {
        let items = items.list(|item| {
            let [text, transform, width] = item.items()[..] else { panic!("not a text") };
            PdfText { text: text.str().to_string(), transform: numbers(transform), width: width.f64() }
        });
        let [width, height, scale, transform] = viewport.items()[..] else { panic!("not a viewport") };
        let (width, height, scale) = (width.f64(), height.f64(), scale.f64());
        let actual = text_items_of(&items, &Viewport { width, height, scale, transform: numbers(transform) });
        assert_all(&actual, &expected.items(), "text", |a, e, what| {
            let [text, left, top, width, height] = e.items()[..] else { panic!("not a text") };
            assert_eq!(a.text, text.str());
            for (a, e) in [(a.left, left), (a.top, top), (a.width, width), (a.height, height)] {
                assert_close(a, e.f64(), 1e-12, what);
            }
        });
    }
}

fn line(measure: usize, top: f64, left: f64) -> LineLayout {
    LineLayout { measure, bounds: Bounds { top, bottom: top + 0.05, left, right: 0.95 } }
}

/// Every pixel is blue = its row, green = 1 and red = 2.
fn rows(width: usize, height: usize) -> Image {
    Image::new(width, height, 3, (0..height).flat_map(|y| [y as u8, 1, 2].repeat(width)).collect())
}

#[test]
fn cuts_out_the_space_above_the_first_an_indented_and_a_distant_line() {
    let lines = [line(0, 0.1, 0.05), line(3, 0.25, 0.05), line(6, 0.4, 0.15), line(9, 0.55, 0.05), line(12, 0.8, 0.05)];
    let strips = strips_of(&rows(100, 200), &lines);
    let places: Vec<_> =
        strips.iter().map(|s| (s.measure, (s.top * 1000.0).round(), (s.bottom * 1000.0).round())).collect();
    assert_eq!(places, [(0, 0.0, 100.0), (6, 300.0, 400.0), (12, 600.0, 800.0)]);
    assert_eq!((strips[0].width, strips[0].height, strips[0].data.len()), (100, 20, 100 * 20 * 4));
    assert_eq!(strips[0].data[..4], [2, 1, 0, 255]);
    assert_eq!(strips[1].data[..4], [2, 1, 60, 255]);
    assert_eq!(strips[1].data[(19 * 100 + 50) * 4 + 2], 79);
}

#[test]
fn makes_strips_of_a_large_picture_smaller_and_reads_gray_ones() {
    let strips = strips_of(&rows(4000, 10), &[line(0, 0.5, 0.05)]);
    assert_eq!((strips[0].width, strips[0].height), (2000, 3));
    let gray = Image::new(10, 10, 1, vec![200; 100]);
    assert_eq!(strips_of(&gray, &[line(0, 0.5, 0.05)])[0].data[..4], [200, 200, 200, 255]);
    // No room above the line, no lines, no picture.
    assert_eq!(strips_of(&rows(100, 200), &[line(0, 0.0, 0.05)]), []);
    assert_eq!(strips_of(&gray, &[]), []);
    assert_eq!(strips_of(&Image::new(0, 0, 3, Vec::new()), &[line(0, 0.5, 0.05)]), []);
}

/// The top staff of a bent page is an arc on the photo, whose middle is lower than its ends.
#[test]
fn bounds_of_a_bent_staff() {
    let point = |x| StaffPoint::new(x, vec![200.0, 210.0, 220.0, 230.0, 240.0], 0.0).unwrap();
    let staff = Staff::new(vec![point(100.0), point(900.0)]).unwrap();
    let (top, bottom, left, right) = (staff.min_y, staff.max_y, staff.min_x, staff.max_x);
    let middle = (left + right) / 2.0;
    let half = (right - left) / 2.0;
    let arc = |(x, y): PointF| (x, y + 100.0 * (1.0 - ((x - middle) / half).powi(2)));
    let bounds = system_bounds(&[MultiStaff::new(vec![Arc::new(staff)], Vec::new(), true)], arc, 1000, 1000);
    assert_close(bounds[0].top, top / 1000.0, 1e-9, "top");
    assert_close(bounds[0].bottom, (bottom + 100.0) / 1000.0, 1e-9, "bottom");
}

/// As homr-web's processImage.ts puts them together, with the staffs of real photos.
#[test]
#[ignore = "needs recordings of photos"]
fn lines_of_whole_photos() {
    let lines = on_all_pages(|page| {
        let systems = Stage::load(page, "repaired");
        let name = systems.json.as_object().unwrap().keys().next().unwrap().clone();
        let systems = systems.record(&name).list(multi_staff);
        let xml: Element = parse(Stage::load(page, "pageXml").record("xml").field("xml").str()).unwrap();
        // A crop at (10, 20) of a page twice as large.
        let to_page = chain(vec![Box::new(undo_resize((2000, 3000), (1000, 1500))), Box::new(undo_crop(10.0, 20.0))]);
        let bounds = system_bounds(&systems, to_page, 4000, 8000);
        let first = &systems[0].staffs[0];
        assert_close(bounds[0].left, (first.min_x * 2.0 + 10.0) / 4000.0, 1e-12, "left");
        assert_close(bounds[0].bottom, (first.max_y * 2.0 + 20.0) / 8000.0, 1e-12, "bottom");
        let starts = line_starts(&xml);
        let lines = lines_of(&bounds, &starts, 0);
        assert!(lines.windows(2).all(|w| w[0].measure < w[1].measure && w[0].bounds.top <= w[1].bounds.top));
        assert!(count_quarters(&xml, &[]) >= count_measures(&xml) as f64);
        (systems.len(), starts.len(), lines.len())
    });
    println!("systems, line starts, lines: {lines:?}");
    assert!(lines.iter().all(|&(systems, starts, lines)| lines == systems.min(starts) && lines > 1));
}
