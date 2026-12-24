//! Compares the MusicXML of whole photos with what native homr wrote from the same tokens, and that of random tokens,
//! joined pages and parsed documents with native homr and Python (tools/make_music_xml_cases.py).
mod common;
use common::*;
use homr_core::music_xml_generator::*;
use homr_core::relieur::process_concat;
use homr_core::transformer::vocabulary::{EncodedSymbol, Token};
use homr_core::xml::{parse, Element};
use homr_core::Error;
use homr_testdata::{private_file, read_npz, recorded_pages, Record, Stage};
use std::path::Path;
use std::sync::OnceLock;

fn data() -> &'static Stage {
    static DATA: OnceLock<Stage> = OnceLock::new();
    DATA.get_or_init(|| cases_in(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/music_xml.npz")))
}

fn cases_in(file: &Path) -> Stage {
    Stage::from_json(std::str::from_utf8(read_npz(file)["cases"].u8()).unwrap())
}

/// Says where two documents differ, as they are long.
fn assert_xml(actual: &str, expected: &str, what: &str) {
    if actual != expected {
        let same = actual.bytes().zip(expected.bytes()).take_while(|(a, b)| a == b).count();
        let around = |text: &str| {
            let bytes = &text.as_bytes()[same.saturating_sub(300)..text.len().min(same + 200)];
            String::from_utf8_lossy(bytes).into_owned()
        };
        panic!("{what} differs at {same}:\n{}\n\nexpected:\n{}", around(actual), around(expected));
    }
}

fn times(r: Record) -> Vec<Option<TimeSignature>> {
    let time = |t: Record| {
        let [beats, beat_type] = t.items()[..] else { panic!("not a time signature") };
        (beats.str().to_string(), beat_type.str().to_string())
    };
    r.some().map_or(Vec::new(), |r| r.list(|t| t.some().map(time)))
}

fn symbol(tokens: Vec<String>) -> EncodedSymbol {
    let [rhythm, pitch, lift, articulation, slur, position]: [Token; 6] =
        tokens.into_iter().map(Token::from).collect::<Vec<_>>().try_into().unwrap();
    EncodedSymbol { pitch, lift, articulation, slur, position, ..EncodedSymbol::new(rhythm) }
}

/// The page as native homr wrote it, in the recording.
fn recorded_xml(page: &Path) -> String {
    Stage::load(page, "pageXml").record("xml").field("xml").str().to_string()
}

#[test]
#[ignore = "needs recordings of private photos"]
fn whole_photos() {
    let sizes = on_all_pages(|page| {
        let recorded = Stage::load(page, "pageXml");
        let staffs: Vec<Vec<EncodedSymbol>> = recorded.record("staffs").list(|staff| staff.list(encoded_symbol));
        let inherited = times(recorded.record("inheritedTimes"));
        let xml = generate_xml(&Default::default(), &staffs, recorded.record("title").str(), &inherited).unwrap();
        let expected = recorded_xml(page);
        assert_xml(&xml.serialize(false), &expected, &page.display().to_string());
        // Joining pages starts with reading them.
        let read = parse(&expected).unwrap();
        assert_eq!(read.iter("note").len(), xml.iter("note").len());
        assert_eq!(last_time_signatures(&read), last_time_signatures(&xml));
        assert_eq!(parse(&read.serialize(true)).unwrap(), read);
        xml.iter("note").len()
    });
    println!("{} photos with {sizes:?} notes", sizes.len());
    assert!(sizes.iter().all(|&notes| notes > 50));
}

#[test]
fn random_tokens() {
    let (mut pages, mut errors) = (0, 0);
    for (i, case) in data().record("generated").items().into_iter().enumerate() {
        let [staffs, title, args, inherited, xml, last] = case.items()[..] else { panic!("not a case") };
        let staffs: Vec<Vec<EncodedSymbol>> = staffs.list(|staff| {
            staff.list(|s| {
                let [tokens, place] = s.items()[..] else { panic!("not a symbol") };
                let symbol = symbol(tokens.str().split(' ').map(str::to_string).collect());
                EncodedSymbol { image_coordinates: place.some().map(|p| p.pair()), ..symbol }
            })
        });
        let [large_page, metronome, tempo] = args.items()[..] else { panic!("not the arguments") };
        let number = |r: Record| r.some().map(|v| v.i32() as i64);
        let args =
            XmlGeneratorArguments { large_page: large_page.bool(), metronome: number(metronome), tempo: number(tempo) };
        let root = generate_xml(&args, &staffs, title.str(), &times(inherited));
        match xml.some() {
            Some(xml) => {
                let root = root.unwrap_or_else(|e| panic!("case {i}: {e}"));
                assert_xml(&root.serialize(false), xml.str(), &format!("case {i}"));
                assert_eq!(last_time_signatures(&root), times(last), "case {i}");
                pages += 1;
            }
            None => {
                assert!(matches!(root, Err(Error::Unreadable(_))), "case {i}: homr stops here");
                errors += 1;
            }
        }
    }
    println!("{pages} pages, {errors} errors");
    assert!(pages > 200 && errors > 3);
}

/// homr-web's musicXml.cases.json: what no recorded page shows.
#[test]
fn cases_of_homr_web() {
    let cases = Stage::from_json(include_str!("data/music_xml_homr_web.json"));
    let names: Vec<&String> = cases.json.as_object().unwrap().keys().collect();
    assert_eq!(names.len(), 6);
    for name in names {
        let case = cases.record(name);
        let staffs: Vec<Vec<EncodedSymbol>> =
            case.field("staffs").list(|staff| staff.list(|s| symbol(s.list(|t| t.str().to_string()))));
        let args = case.field("args").json;
        let args = XmlGeneratorArguments {
            large_page: args.get("large_page").is_some_and(|v| v.as_bool().unwrap()),
            metronome: args.get("metronome").map(|v| v.as_i64().unwrap()),
            tempo: None,
        };
        let root = generate_xml(&args, &staffs, name, &times(case.field("inherited"))).unwrap();
        assert_xml(&root.serialize(false), case.field("xml").str(), name);
    }
}

#[test]
fn a_part_without_symbols_is_in_four_four() {
    let root = generate_xml(&Default::default(), &[Vec::new()], "", &[]).unwrap();
    assert_eq!(last_time_signatures(&root), [Some(("4".to_string(), "4".to_string()))]);
}

/// homr raises KeyError: 12 for note_12G; an empty type would be invalid MusicXML.
#[test]
fn stops_on_a_grace_note_whose_length_has_no_note_type() {
    let symbols = ["clef_G2 _ _ _ _ upper", "note_12G C5 _ _ _ upper", "note_4 C4 _ _ _ upper"];
    let symbols = symbols.map(|s| symbol(s.split(' ').map(str::to_string).collect()));
    let result = generate_xml(&Default::default(), &[symbols.to_vec()], "", &[]);
    assert!(matches!(result, Err(Error::Unreadable(why)) if why.contains("note_12G")));
}

fn joined(pages: &[Element]) -> String {
    process_concat(pages).unwrap().serialize(false)
}

#[test]
#[ignore = "needs recordings of private photos"]
fn pairs_of_photos() {
    let photos: Vec<Element> = recorded_pages()
        .iter()
        // homr's own pages, with the comments relieur never sees.
        .map(|page| {
            let recorded = Stage::load(page, "pageXml");
            let staffs: Vec<Vec<EncodedSymbol>> = recorded.record("staffs").list(|staff| staff.list(encoded_symbol));
            let inherited = times(recorded.record("inheritedTimes"));
            generate_xml(&Default::default(), &staffs, recorded.record("title").str(), &inherited).unwrap()
        })
        .collect();
    let data = cases_in(&private_file("music_xml.npz"));
    let pairs = data.record("photos").items();
    for pair in &pairs {
        let [pages, expected] = pair.items()[..] else { panic!("not a pair") };
        let pages: Vec<Element> = pages.list(|i| photos[i.i32() as usize].clone());
        assert_xml(&joined(&pages), expected.str(), "a pair of photos");
    }
    assert!(pairs.len() >= photos.len());
    assert_xml(&joined(&photos), data.record("all_photos").str(), "all photos");
}

#[test]
fn small_pieces() {
    let pieces = data().record("joined").items();
    for (i, piece) in pieces.iter().enumerate() {
        let [pages, expected] = piece.items()[..] else { panic!("not a piece") };
        let pages: Vec<Element> = pages.list(|page| parse(page.str()).unwrap());
        assert_xml(&joined(&pages), expected.str(), &format!("piece {i}"));
    }
    assert!(pieces.len() >= 60);
    assert_eq!(process_concat(&[]), Err(Error::NoStaffs));
}

#[test]
fn reads_xml_as_python_does() {
    for document in data().record("documents").items() {
        let [text, expected] = document.items()[..] else { panic!("not a document") };
        let read = parse(text.str()).ok().map(|root| root.serialize(false));
        assert_eq!(read.as_deref(), expected.some().map(|e| e.str()), "{:?}", text.str());
    }
}

/// homr-web's xml.test.ts.
#[test]
fn writes_xml_as_python_does() {
    let mut root = Element::new("score-partwise");
    root.set("version", "4.0");
    root.sub("work").sub_text("work-title", "");
    root.sub("defaults");
    let measure = root.sub("part").set("id", "P1").sub("measure").set("number", 1);
    measure.sub("note").sub_text("words", "A & B <c> \"d\" 'e'");
    measure.sub("direction").set("placement", "above").set("type", "x\"y&z<");
    assert_eq!(
        root.serialize(true),
        "<?xml version='1.0' encoding='utf-8'?>\n\
         <score-partwise version=\"4.0\"><work><work-title /></work><defaults /><part id=\"P1\"><measure number=\"1\">\
         <note><words>A &amp; B &lt;c&gt; \"d\" 'e'</words></note>\
         <direction placement=\"above\" type=\"x&quot;y&amp;z&lt;\" /></measure></part></score-partwise>"
    );
}
