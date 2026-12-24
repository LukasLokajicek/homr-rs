//! homr/music_xml/writer.py: the model to MusicXML, in the order of the MusicXML 4.0 schema.
use super::model::*;
use crate::xml::Element;
use std::collections::BTreeMap;

pub fn write_part(xml: &mut Element, part: &Part) {
    // Divisions and two staves, for the first attributes.
    let mut header = Some((part.divisions, part.has_two_staves));
    for measure in &part.measures {
        let xml = xml.sub("measure").set("number", measure.number);
        MeasureWriter { xml, cursor: 0, header: header.take() }.write(measure);
    }
}

#[derive(Clone, Copy)]
enum Entry<'a> {
    Note(&'a Note),
    Item(&'a Item),
}

impl Entry<'_> {
    /// By time, what isn't a note before the notes at its time.
    fn order(&self) -> (i64, bool) {
        match self {
            Entry::Note(note) => (note.start, true),
            Entry::Item(item) => (item.time, false),
        }
    }
}

/// Writes one voice after the other, as MusicXML readers expect: each voice in the order of time, with a backup to the
/// start of the measure before the next one and a forward over gaps. Attributes go into the first voice at their time,
/// directions into the first voice of their staff.
struct MeasureWriter<'a> {
    xml: &'a mut Element,
    cursor: i64,
    header: Option<(i64, bool)>,
}

impl MeasureWriter<'_> {
    fn write(&mut self, measure: &Measure) {
        for _ in 0..measure.new_systems {
            self.xml.sub("print").set("new-system", "yes");
        }
        write_barline(self.xml, "left", &measure.left);
        for voice in voices(measure) {
            self.move_to(0);
            let mut entries = &voice[..];
            while let Some((&first, rest)) = entries.split_first() {
                entries = rest;
                match first {
                    Entry::Note(note) => {
                        if !note.is_chord {
                            self.move_to(note.start);
                            self.cursor = note.end();
                        }
                        write_note(self.xml, note);
                    }
                    Entry::Item(first) if first.is_attribute() => {
                        // Attributes at the same time are one element.
                        let mut items = vec![first];
                        while let Some((Entry::Item(next), rest)) = entries.split_first() {
                            if !next.is_attribute() || next.time != first.time {
                                break;
                            }
                            items.push(next);
                            entries = rest;
                        }
                        self.move_to(first.time);
                        write_attributes(self.xml, &items, self.header.take());
                    }
                    Entry::Item(item) => {
                        self.move_to(item.time);
                        write_direction(self.xml, item);
                    }
                }
            }
        }
        if measure.right != Barline::default() {
            // A barline ends the measure.
            self.move_to(self.cursor.max(measure.end()));
        }
        write_barline(self.xml, "right", &measure.right);
    }

    fn move_to(&mut self, time: i64) {
        if time != self.cursor {
            let tag = if time < self.cursor { "backup" } else { "forward" };
            self.xml.sub(tag).sub_text("duration", (time - self.cursor).abs());
        }
        self.cursor = time;
    }
}

/// The notes of each voice, and the other items, in the order to write them. Voice numbers belong to the part, a voice
/// of a cross-staff beam has notes on both staves.
fn voices(measure: &Measure) -> Vec<Vec<Entry<'_>>> {
    let mut by_voice: BTreeMap<i32, Vec<Entry>> = BTreeMap::new();
    for note in &measure.notes {
        by_voice.entry(note.voice).or_default().push(Entry::Note(note));
    }
    let mut voices: Vec<Vec<Entry>> = by_voice.into_values().collect();
    if voices.is_empty() {
        voices.push(Vec::new());
    }
    let first_on = |staff: i32| {
        let is_on = |entry: &Entry| matches!(entry, Entry::Note(note) if note.staff == staff);
        voices.iter().position(|voice| voice.iter().any(is_on)).unwrap_or(0)
    };
    let first_on_staff = [first_on(1), first_on(2)];
    for item in &measure.items {
        let voice = match item.kind {
            ItemKind::Dynamics { staff, .. } | ItemKind::OctaveShift { staff, .. } => {
                first_on_staff[staff as usize - 1]
            }
            _ => 0,
        };
        voices[voice].push(Entry::Item(item));
    }
    // Stable: graces stay before their note, chord notes after their first note.
    voices.iter_mut().for_each(|voice| voice.sort_by_key(Entry::order));
    voices
}

fn write_note(parent: &mut Element, note: &Note) {
    let xml = parent.sub("note");
    if note.is_grace {
        xml.sub("grace");
    }
    if note.is_chord {
        xml.sub("chord");
    }
    match &note.pitch {
        Some(pitch) => {
            let xml = xml.sub("pitch");
            xml.sub_text("step", pitch.step);
            if let Some(alter) = pitch.alter {
                xml.sub_text("alter", alter);
            }
            xml.sub_text("octave", &pitch.octave);
        }
        None => {
            let rest = xml.sub("rest");
            if note.is_measure_rest {
                rest.set("measure", "yes");
            }
        }
    }
    if let Some(duration) = note.duration {
        xml.sub_text("duration", duration);
    }
    for tie in &note.ties {
        xml.sub("tie").set("type", tie);
    }
    xml.sub_text("voice", note.voice);
    if let Some(kind) = note.kind {
        xml.sub_text("type", kind);
    }
    for _ in 0..note.dots {
        xml.sub("dot");
    }
    if let Some(accidental) = note.accidental {
        xml.sub_text("accidental", accidental);
    }
    if let Some((actual, normal)) = note.time_modification {
        let xml = xml.sub("time-modification");
        xml.sub_text("actual-notes", actual);
        xml.sub_text("normal-notes", normal);
    }
    if let Some(stem) = note.stem {
        xml.sub_text("stem", stem);
    }
    xml.sub_text("staff", note.staff);
    for (number, beam) in &note.beams {
        xml.sub_text("beam", beam).set("number", number);
    }
    write_notations(xml, note);
    if let Some((x, y)) = note.image_position {
        xml.comment(format!(" imgpos: {x}, {y} "));
    }
}

fn write_notations(note_xml: &mut Element, note: &Note) {
    let mut xml = Element::new("notations");
    for tie in &note.ties {
        xml.sub("tied").set("type", tie);
    }
    for slur in &note.slurs {
        xml.sub("slur").set("type", slur.kind).set("number", slur.number);
    }
    for tuplet in &note.tuplets {
        xml.sub("tuplet").set("type", tuplet);
    }
    if !note.ornaments.is_empty() || note.has_tremolo {
        let ornaments = xml.sub("ornaments");
        for &tag in &note.ornaments {
            ornaments.sub(tag);
        }
        if note.has_tremolo {
            ornaments.sub_text("tremolo", 3).set("type", "single");
        }
    }
    if !note.articulations.is_empty() {
        let articulations = xml.sub("articulations");
        for &tag in &note.articulations {
            articulations.sub(tag);
        }
    }
    for &tag in &note.direct {
        xml.sub(tag);
    }
    if !xml.children.is_empty() {
        note_xml.children.push(xml);
    }
}

fn write_attributes(parent: &mut Element, items: &[&Item], header: Option<(i64, bool)>) {
    let xml = parent.sub("attributes");
    if let Some((divisions, _)) = header {
        xml.sub_text("divisions", divisions);
    }
    for item in items {
        if let ItemKind::Key { fifths } = item.kind {
            xml.sub("key").sub_text("fifths", fifths);
        }
    }
    for item in items {
        if let ItemKind::Time { beats, beat_type } = &item.kind {
            let time = xml.sub("time");
            time.sub_text("beats", beats);
            time.sub_text("beat-type", beat_type);
        }
    }
    if let Some((_, true)) = header {
        xml.sub_text("staves", 2);
        xml.sub_text("part-symbol", "brace");
    }
    for item in items {
        if let ItemKind::Clef { staff, sign, line, octave_change } = item.kind {
            let clef = xml.sub("clef").set("number", staff);
            clef.sub_text("sign", sign);
            clef.sub_text("line", line);
            if octave_change != 0 {
                clef.sub_text("clef-octave-change", octave_change);
            }
        }
    }
    for item in items {
        if let ItemKind::MultipleRest { measures } = item.kind {
            xml.sub("measure-style").sub_text("multiple-rest", measures);
        }
    }
}

/// An item which isn't an attribute.
fn write_direction(parent: &mut Element, item: &Item) {
    let direction = parent.sub("direction");
    match &item.kind {
        ItemKind::Dynamics { staff, marks } => {
            let dynamics = direction.set("placement", "below").sub("direction-type").sub("dynamics");
            for (tag, text) in marks {
                dynamics.sub(tag.clone()).text = text.clone();
            }
            direction.sub_text("staff", staff);
        }
        ItemKind::OctaveShift { staff, kind, placement } => {
            let shift = direction.set("placement", placement).sub("direction-type").sub("octave-shift");
            shift.set("type", kind).set("size", 8).set("number", staff);
            direction.sub_text("staff", staff);
        }
        ItemKind::Metronome(metronome) => {
            let xml = direction.sub("direction-type").sub("metronome");
            xml.sub_text("beat-unit", "quarter");
            xml.sub_text("per-minute", metronome.per_minute);
            direction.sub("sound").set("tempo", metronome.tempo);
        }
        _ => unreachable!("attributes have an element of their own"),
    }
}

fn write_barline(parent: &mut Element, location: &str, barline: &Barline) {
    if *barline == Barline::default() {
        return;
    }
    let xml = parent.sub("barline").set("location", location);
    if let Some(style) = barline.style {
        xml.sub_text("bar-style", style);
    }
    if let Some((kind, number)) = barline.ending {
        xml.sub("ending").set("type", kind).set("number", number);
    }
    if let Some(direction) = barline.repeat {
        xml.sub("repeat").set("direction", direction);
    }
}
