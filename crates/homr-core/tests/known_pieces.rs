//! Reads homr-web's generated test pieces, whose right notes are known: from the pictures over homr's masks to the
//! MusicXML, with the networks' answers replayed from recordings of native homr (tools/make_known_pieces.py). So these
//! tests also find mistakes which homr itself would make.
mod common;
mod recorded;
use common::image;
use homr_core::fraction::Fraction;
use homr_core::layout::{count_measures, count_quarters};
use homr_core::xml::{parse, Element};
use homr_core::{Image, PageInfo, Piece, ReadOptions};
use homr_testdata::Stage;
use recorded::{finish, Recorded};
use std::path::{Path, PathBuf};

/// Where a note starts and how long it is in quarters, its staff, its pitch, and its ties.
type Sound = (Fraction, Fraction, String, String, Vec<String>);

/// The notes and rests of each measure of each part, however the file orders and measures them.
fn music(xml: &Element) -> Vec<Vec<Vec<Sound>>> {
    let number = |e: &Element, tag: &str| e.find_text(tag).parse::<i64>().unwrap_or(0);
    let part = |part: &Element| {
        let mut divisions = 1;
        let measure = |measure: &Element| {
            let (mut now, mut start, mut sounds) = (0, 0, Vec::new());
            for element in &measure.children {
                match &*element.tag {
                    "attributes" => {
                        divisions = Some(number(element, "divisions")).filter(|&d| d > 0).unwrap_or(divisions)
                    }
                    "backup" => now -= number(element, "duration"),
                    "forward" => now += number(element, "duration"),
                    "note" => {
                        let duration = number(element, "duration");
                        if element.find("chord").is_none() {
                            start = now;
                            now += duration;
                        }
                        let pitch = element.find("pitch").map_or("rest".to_string(), |pitch| {
                            format!(
                                "{}{}{:+}",
                                pitch.find_text("step"),
                                pitch.find_text("octave"),
                                number(pitch, "alter")
                            )
                        });
                        let staff = Some(element.find_text("staff")).filter(|s| !s.is_empty()).unwrap_or("1");
                        let mut ties: Vec<_> =
                            element.find_all("tie").map(|t| t.get("type").unwrap().to_string()).collect();
                        ties.sort();
                        let quarters = |time| Fraction::new(time, divisions);
                        sounds.push((quarters(start), quarters(duration), staff.to_string(), pitch, ties));
                    }
                    _ => {}
                }
            }
            sounds.sort();
            sounds
        };
        part.find_all("measure").map(measure).collect()
    };
    xml.find_all("part").map(part).collect()
}

fn folder(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pages").join(name)
}

fn picture(page: &Path) -> Image {
    image(Stage::load(page, "prepare").array("input"))
}

/// Reads all pages of a piece. The notes must be the right ones, and the MusicXML that of homr.
fn read(name: &str, pages: usize, notes: usize) -> (Element, Vec<PageInfo>) {
    let folder = folder(name);
    let mut piece = Piece::new(ReadOptions { straighten: false });
    let mut infos = Vec::new();
    for page in 1..=pages {
        let page = folder.join(page.to_string());
        let networks = Recorded::new(&page);
        infos.push(finish(piece.read(&picture(&page), &networks, &())).unwrap());
        networks.assert_all_read();
    }
    let xml = piece.finish().unwrap();
    let file = |name: &str| parse(&std::fs::read_to_string(folder.join(name)).unwrap()).unwrap();
    let (actual, right) = (music(&xml), music(&file("answer.musicxml")));
    assert_eq!(actual.len(), right.len(), "parts of {name}");
    for (p, (actual, right)) in actual.iter().zip(&right).enumerate() {
        assert_eq!(actual.len(), right.len(), "measures of part {p} of {name}");
        for (m, (actual, right)) in actual.iter().zip(right).enumerate() {
            assert_eq!(actual, right, "part {p}, measure {m} of {name}");
        }
    }
    assert_eq!(right.iter().flatten().flatten().count(), notes, "{name}");
    assert!(parse(&xml.serialize(true)).unwrap() == file("homr.musicxml"), "{name}: other MusicXML than homr's");
    (xml, infos)
}

#[test]
fn reads_triplets() {
    let (xml, _) = read("triplets", 1, 64);
    assert!(xml.iter("time-modification").len() > 10);
}

#[test]
fn reads_two_voices_on_a_staff() {
    let (xml, _) = read("two-voices", 1, 40);
    let voice = |number| xml.iter("voice").iter().filter(|v| v.text.as_deref() == Some(number)).count();
    assert!(voice("1") > 5 && voice("2") > 5);
}

/// As homr-web's wholePieces.test.ts: where each line is on its page, and which measure of the piece starts it.
#[test]
fn reads_two_pages() {
    let (xml, infos) = read("two-pages", 2, 169);
    let [first, second] = &infos[..] else { panic!("two pages") };
    assert_eq!((first.lines.len(), second.lines.len()), (8, 3));
    let starts: Vec<usize> = infos.iter().flat_map(|page| &page.lines).map(|line| line.measure).collect();
    assert!(starts[0] == 0 && starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
    assert!(starts[starts.len() - 1] < count_measures(&xml));
    // The second page shows no time signature: its length counts in that of the first.
    assert!(0.0 < first.quarters && first.quarters < second.quarters);
    assert_eq!(second.quarters, count_quarters(&xml, &[]));
    for page in &infos {
        assert!(page.lines.windows(2).all(|w| w[0].bounds.top < w[1].bounds.top));
        for line in &page.lines {
            let b = &line.bounds;
            assert!(
                0.0 < b.top
                    && b.top < b.bottom
                    && b.bottom < 1.0
                    && 0.0 <= b.left
                    && b.left < b.right
                    && b.right <= 1.0
            );
        }
    }
}
