//! homr/music_xml_generator.py: tokens to MusicXML. The builder lays the tokens of each part out into the model, the
//! passes complete it (voices, ties, accidentals, stems, beams), and the writer writes the XML.
use crate::music_xml::builder::build_part;
use crate::music_xml::model::Metronome;
use crate::music_xml::passes::{complete, shorten_measure_rests_in_pickup};
use crate::music_xml::writer::write_part;
use crate::transformer::vocabulary::{is_lower_position, EncodedSymbol};
use crate::xml::Element;
use crate::Error;

pub use crate::music_xml::tokens::TimeSignature;

#[derive(Clone, Copy, Debug, Default)]
pub struct XmlGeneratorArguments {
    pub large_page: bool,
    /// The quarters per minute to print; none for 0.
    pub metronome: Option<i64>,
    /// The quarters per minute to play, if others than printed.
    pub tempo: Option<i64>,
}

/// `inherited_times`: the time signature in force at the end of the previous page, for each part, for a page that
/// continues a score; empty otherwise. A part that doesn't start with a time signature continues in it, instead of one
/// inferred from its measure lengths.
pub fn generate_xml(
    args: &XmlGeneratorArguments,
    staffs: &[Vec<EncodedSymbol>],
    title: &str,
    inherited_times: &[Option<TimeSignature>],
) -> Result<Element, Error> {
    let mut root = Element::new("score-partwise");
    root.set("version", "4.0");
    root.sub("work").sub_text("work-title", title);
    root.sub("identification").sub("encoding").sub_text("software", "homr");
    build_defaults(root.sub("defaults"), args);
    let has_two_staves: Vec<bool> =
        staffs.iter().map(|staff| staff.iter().any(|s| is_lower_position(&s.position))).collect();
    build_part_list(root.sub("part-list"), &has_two_staves);
    let given = |tempo: Option<i64>| tempo.filter(|&t| t != 0);
    let metronome = given(args.metronome)
        .map(|per_minute| Metronome { per_minute, tempo: given(args.tempo).unwrap_or(per_minute) });
    let mut parts = Vec::new();
    for (index, staff) in staffs.iter().enumerate() {
        let inherited = inherited_times.get(index).and_then(Option::as_ref);
        let mut part = build_part(staff, has_two_staves[index], metronome.filter(|_| index == 0), inherited)?;
        complete(&mut part);
        parts.push(part);
    }
    shorten_measure_rests_in_pickup(&mut parts);
    for (index, part) in parts.iter().enumerate() {
        write_part(root.sub("part").set("id", part_id(index)), part);
    }
    Ok(root)
}

/// The last time signature of each part, to continue a score on the next page.
pub fn last_time_signatures(root: &Element) -> Vec<Option<TimeSignature>> {
    let last = |part: &Element| {
        part.iter("time").last().map(|t| (t.find_text("beats").to_string(), t.find_text("beat-type").to_string()))
    };
    root.iter("part").into_iter().map(last).collect()
}

fn build_defaults(defaults: &mut Element, args: &XmlGeneratorArguments) {
    if args.large_page {
        let page_layout = defaults.sub("page-layout");
        page_layout.sub_text("page-height", 300);
        page_layout.sub_text("page-width", 110);
    }
}

fn part_id(index: usize) -> String {
    format!("P{}", index + 1)
}

/// Two staves are a piano's, one is a voice's.
fn build_part_list(part_list: &mut Element, has_two_staves: &[bool]) {
    for (index, &two_staves) in has_two_staves.iter().enumerate() {
        // MIDI programs count from 1: an acoustic grand piano and voice oohs.
        let (name, sound, program) = if two_staves { ("Piano", "keyboard.piano", 1) } else { ("Voice", "voice", 54) };
        let id = part_id(index);
        let instrument_id = format!("{id}-I1");
        let part = part_list.sub("score-part").set("id", id);
        part.sub_text("part-name", name);
        let instrument = part.sub("score-instrument").set("id", &instrument_id);
        instrument.sub_text("instrument-name", name);
        instrument.sub_text("instrument-sound", sound);
        let midi = part.sub("midi-instrument").set("id", &instrument_id);
        midi.sub_text("midi-channel", index + 1);
        midi.sub_text("midi-program", program);
        midi.sub_text("volume", 100);
        midi.sub_text("pan", 0);
    }
}
