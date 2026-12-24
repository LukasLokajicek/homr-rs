//! homr/music_xml/builder.py: tokens to the model, one handler for each kind of token group.
use super::mapping::{self, Notation};
use super::model::*;
use super::tokens::*;
use crate::constants::DURATION_OF_QUARTER;
use crate::fraction::Fraction;
use crate::transformer::vocabulary::*;
use crate::Error;

fn staff_of(symbol: &EncodedSymbol) -> i32 {
    1 + is_lower_position(&symbol.position) as i32
}

/// Voice numbers count through the part: staff 1 has voices 1 to 4, staff 2 has 5 to 8.
pub fn xml_voice(staff: i32, rhythmic_layer: usize) -> i32 {
    (staff - 1) * 4 + rhythmic_layer as i32 + 1
}

fn unsupported(what: &str, token: &str) -> Error {
    Error::Unreadable(format!("unsupported {what}: {token:?}"))
}

/// What follows the first underscore, up to the next one.
fn value_of(rhythm: &str) -> Result<&str, Error> {
    rhythm.split('_').nth(1).ok_or_else(|| unsupported("symbol", rhythm))
}

/// Keeps the state between groups while it lays them out into measures.
struct PartBuilder {
    part: Part,
    lengths: Lengths,
    /// The length of a measure where the builder is, in whole notes.
    nominator: Fraction,
    beats: i64,
    time_signature_no: usize,
    volta_number: i32,
    last_volta_measure: i64,
    /// Octaves between written and sounding pitch from the clef and from octave shifts, for both staves.
    clef_octaves: [i32; 2],
    shift_octaves: [i32; 2],
    /// The staves in the order of their first shifts.
    shifted_staves: Vec<i32>,
    /// Of the current group, in divisions.
    time: i64,
    /// Measures a multi-measure rest still covers.
    rest_measures: i64,
    measure: Measure,
}

pub fn build_part(
    voice: &[EncodedSymbol],
    has_two_staves: bool,
    metronome: Option<Metronome>,
    inherited_time: Option<&TimeSignature>,
) -> Result<Part, Error> {
    let groups = group_into_chords(voice);
    let lengths = lengths_of(&groups);
    // Without a printed time signature at its start, a page continues in the previous page's one: the model reads only
    // the beat type, so an estimate from the measure lengths can't tell 2/2 from 4/4, and would bring a time change at
    // every page.
    let inherited = inherited_time
        .and_then(|time| Some((time, time_signature_length(time)?)))
        .filter(|_| !starts_with_time_signature(&groups));
    let mut builder = PartBuilder {
        part: Part { has_two_staves, measures: Vec::new(), divisions: lengths.division / 4 },
        nominator: inherited.map_or(lengths.leading, |(_, length)| length),
        lengths,
        beats: 4 * DURATION_OF_QUARTER as i64,
        time_signature_no: 0,
        volta_number: 1,
        last_volta_measure: -10,
        clef_octaves: [0; 2],
        shift_octaves: [0; 2],
        shifted_staves: Vec::new(),
        time: 0,
        rest_measures: 0,
        measure: Measure::new(1),
    };
    if let Some(metronome) = metronome {
        builder.measure.items.push(Item { time: 0, kind: ItemKind::Metronome(metronome) });
    }
    for (index, group) in groups.iter().enumerate() {
        builder.time = builder.divisions(group.start, 0);
        builder.add(group, index + 1 == groups.len())?;
    }
    builder.finish(inherited.map(|(time, _)| time))
}

impl PartBuilder {
    /// Chooses the handler for a group by its first symbol.
    fn add(&mut self, group: &Group, is_last: bool) -> Result<(), Error> {
        let symbol = &group.symbols[0];
        let starts = |prefixes: &[&str]| prefixes.iter().any(|p| symbol.rhythm.starts_with(p));
        if is_timed(symbol) {
            if group.symbols.len() == 1 && symbol.rhythm.ends_with('m') {
                self.on_multi_rest(symbol)?;
            } else {
                self.on_notes(group)?;
            }
        } else if symbol.rhythm == "measureRest" {
            self.on_measure_rest(group);
        } else if symbol.rhythm == "newline" {
            self.on_newline(is_last);
        } else if starts(&["clef"]) {
            self.on_clef(group)?;
        } else if starts(&["keySignature"]) {
            self.on_key(symbol)?;
        } else if starts(&["timeSignature"]) {
            self.on_time(symbol)?;
        } else if group.is_barline() {
            self.on_barline(&symbol.rhythm);
        } else if starts(&["voltaStart", "voltaStop", "voltaDiscontinue"]) {
            self.on_volta(&symbol.rhythm);
        } else if starts(&["dynamic", "octaveShift"]) || symbol.articulation.starts_with("dynamic") {
            for marking in &group.symbols {
                if marking.rhythm.starts_with("octaveShift") {
                    self.octave_shift(marking);
                } else {
                    self.dynamic(marking)?;
                }
            }
        }
        // homr skips other symbols too.
        Ok(())
    }

    fn finish(mut self, inherited_time: Option<&TimeSignature>) -> Result<Part, Error> {
        let last = if self.measure.notes.is_empty() { self.part.measures.pop() } else { None };
        if let Some(last) = last {
            // What the unfinished measure has is lost, but octave shifts end with the part.
            self.measure = last;
            self.stop_octave_shifts();
            self.part.measures.push(std::mem::take(&mut self.measure));
        } else {
            self.stop_octave_shifts();
            self.close_measure();
        }
        let first = &mut self.part.measures[0].items;
        if !first.iter().any(|item| matches!(item.kind, ItemKind::Time { .. })) {
            let (beats, beat_type) = match inherited_time {
                Some(time) => time.clone(),
                None => {
                    let (beats, beat_type) = time_signature_of("timeSignature/4", self.lengths.leading)?;
                    (beats.to_string(), beat_type.to_string())
                }
            };
            first.push(Item { time: 0, kind: ItemKind::Time { beats, beat_type } });
        }
        Ok(self.part)
    }

    fn push(&mut self, kind: ItemKind) {
        self.measure.items.push(Item { time: self.time, kind });
    }

    fn close_measure(&mut self) {
        self.mark_whole_measure_rests();
        let mut number = self.measure.number;
        self.part.measures.push(std::mem::take(&mut self.measure));
        // MusicXML writes a multi-measure rest as that many measures.
        for _ in 0..self.rest_measures {
            number += 1;
            let notes = self.measure_rests();
            self.part.measures.push(Measure { notes, is_rest_filler: true, ..Measure::new(number) });
        }
        self.rest_measures = 0;
        self.measure = Measure::new(number + 1);
    }

    /// The measure which a barline ends: the current one, or the last if this has no notes.
    fn ending_measure(&mut self) -> Option<&mut Measure> {
        if self.measure.notes.is_empty() {
            self.part.measures.last_mut()
        } else {
            Some(&mut self.measure)
        }
    }

    fn on_notes(&mut self, group: &Group) -> Result<(), Error> {
        for chord in group.positions() {
            self.note_chord(&chord)?;
        }
        Ok(())
    }

    fn on_multi_rest(&mut self, rest: &EncodedSymbol) -> Result<(), Error> {
        if self.measure.items.iter().any(|item| matches!(item.kind, ItemKind::MultipleRest { .. })) {
            return Ok(());
        }
        let measures = value_of(&rest.rhythm)?.replace('m', "").parse::<i32>();
        let measures = measures.map_err(|_| unsupported("rest", &rest.rhythm))?.into();
        self.push(ItemKind::MultipleRest { measures });
        if measures > 0 {
            let rests = self.measure_rests();
            self.measure.notes.extend(rests);
            self.rest_measures = measures - 1;
        }
        Ok(())
    }

    fn on_measure_rest(&mut self, group: &Group) {
        let mut staves: Vec<i32> = group.symbols.iter().map(staff_of).collect();
        staves.sort();
        for staff in staves {
            let rest = self.measure_rest(staff);
            self.measure.notes.push(rest);
        }
    }

    fn on_newline(&mut self, is_last: bool) {
        // An octave shift ends with its staff, the next staff repeats it if it continues.
        self.stop_octave_shifts();
        if !is_last {
            self.measure.new_systems += 1;
        }
    }

    fn on_clef(&mut self, group: &Group) -> Result<(), Error> {
        for clef in group.symbols.iter().filter(|s| s.rhythm.starts_with("clef")) {
            let mut sign_and_line = value_of(&clef.rhythm)?.chars();
            let (Some(sign), Some(line)) = (sign_and_line.next(), sign_and_line.next()) else {
                return Err(unsupported("clef", &clef.rhythm));
            };
            let (staff, octave_change) = (staff_of(clef), octaves_of_clef(&clef.rhythm));
            self.push(ItemKind::Clef { staff, sign, line, octave_change });
            self.clef_octaves[staff as usize - 1] = octave_change;
        }
        Ok(())
    }

    fn on_key(&mut self, key: &EncodedSymbol) -> Result<(), Error> {
        let fifths = value_of(&key.rhythm)?.parse().map_err(|_| unsupported("key signature", &key.rhythm))?;
        self.push(ItemKind::Key { fifths });
        Ok(())
    }

    fn on_time(&mut self, time: &EncodedSymbol) -> Result<(), Error> {
        let lengths = &self.lengths.measures;
        let length = lengths[self.time_signature_no.min(lengths.len() - 1)];
        self.time_signature_no += 1;
        let (beats, beat_type) = time_signature_of(&time.rhythm, length)?;
        self.beats = beats;
        self.nominator = Fraction::new(beats, beat_type);
        self.push(ItemKind::Time { beats: beats.to_string(), beat_type: beat_type.to_string() });
        Ok(())
    }

    /// Barlines and repeats. A sign which ends a measure goes to its right barline and closes it. If the measure has no
    /// notes yet (the sign is at the start of a line, or right after another one) it belongs to the measure before. The
    /// first measure is kept even without notes: it's a pickup in which this part has nothing, and dropping it would
    /// shift the part.
    fn on_barline(&mut self, rhythm: &str) {
        let is_empty = self.measure.notes.is_empty();
        if rhythm == "repeatStart" {
            // The repeated section starts with the next measure.
            if !is_empty {
                self.close_measure();
            }
            self.measure.left.repeat = Some("forward");
            return;
        }
        let is_empty_pickup = rhythm.contains("barline") && self.part.measures.is_empty();
        let ending = if is_empty_pickup { Some(&mut self.measure) } else { self.ending_measure() };
        if let Some(ending) = ending {
            match rhythm {
                "repeatEnd" | "repeatEndStart" => ending.right.repeat = Some("backward"),
                // It comes with every measure.
                "barline" => {}
                _ => ending.right.style = Some(mapping::bar_style(rhythm)),
            }
        }
        if is_empty_pickup || !is_empty {
            self.close_measure();
        }
        if rhythm == "repeatEndStart" {
            self.measure.left.repeat = Some("forward");
        }
    }

    fn on_volta(&mut self, rhythm: &str) {
        if rhythm.starts_with("voltaStart") {
            let follows = self.measure.number == self.last_volta_measure + 1;
            self.volta_number = if follows { self.volta_number + 1 } else { 1 };
            self.measure.left.ending = Some(("start", self.volta_number));
            return;
        }
        let kind = if rhythm.starts_with("voltaStop") { "stop" } else { "discontinue" };
        let ending = Some((kind, self.volta_number));
        // A stop comes after the barline which ended the volta's last measure.
        if let Some(stopped) = self.ending_measure() {
            stopped.right.ending = ending;
            self.last_volta_measure = stopped.number;
        }
    }

    fn divisions(&self, duration: Fraction, minimum: i64) -> i64 {
        (duration * Fraction::from(self.lengths.division)).trunc().max(minimum)
    }

    /// A rest which fills the measure, e.g. in a staff which is hidden in a system.
    fn measure_rest(&self, staff: i32) -> Note {
        let duration = Some(self.divisions(self.nominator, 1));
        Note { staff, voice: 1, is_measure_rest: true, duration, ..Default::default() }
    }

    /// One for each staff.
    fn measure_rests(&self) -> Vec<Note> {
        self.part.staves().map(|staff| self.measure_rest(staff)).collect()
    }

    /// A whole rest alone in its staff fills the measure in any meter, e.g. 9/8.
    fn mark_whole_measure_rests(&mut self) {
        let duration = self.divisions(self.nominator, 1);
        for staff in [1, 2] {
            let mut notes = self.measure.notes.iter_mut().filter(|n| n.staff == staff && !n.is_grace);
            let (Some(rest), None) = (notes.next(), notes.next()) else { continue };
            let is_whole_rest = rest.is_rest() && rest.kind == Some("whole") && rest.dots == 0;
            if is_whole_rest && rest.time_modification.is_none() {
                rest.is_measure_rest = true;
                rest.start = 0;
                rest.duration = Some(duration);
            }
        }
    }

    fn dynamic(&mut self, symbol: &EncodedSymbol) -> Result<(), Error> {
        let mut marks = Vec::new();
        if symbol.rhythm.starts_with("dynamic") {
            let (_, name) = symbol.rhythm.split_once('_').ok_or_else(|| unsupported("dynamic", &symbol.rhythm))?;
            // dynamic_empty is a modifier-only marking (e.g. "più"), not a MusicXML element.
            if name != "empty" {
                marks.push((name.to_string(), None));
            }
        }
        if symbol.articulation.starts_with("dynamic") {
            let modifier = symbol.articulation.split_once('_');
            let (_, name) = modifier.ok_or_else(|| unsupported("dynamic", &symbol.articulation))?;
            marks.push(("other-dynamics".to_string(), Some(name.replace("piu", "più"))));
        }
        if !marks.is_empty() {
            self.push(ItemKind::Dynamics { staff: staff_of(symbol), marks });
        }
        Ok(())
    }

    fn octave_shift(&mut self, symbol: &EncodedSymbol) {
        let staff = staff_of(symbol);
        let current = &mut self.shift_octaves[staff as usize - 1];
        if std::mem::take(current) != 0 {
            self.push(ItemKind::OctaveShift { staff, kind: "stop", placement: "above" });
        }
        let octaves = octaves_of_shift(&symbol.rhythm);
        if octaves == 0 {
            // Its end, or an unknown one, which homr skips too.
            return;
        }
        // MusicXML names the direction in which the notes are printed: 8va is down.
        let (kind, placement) = if octaves > 0 { ("down", "above") } else { ("up", "below") };
        self.push(ItemKind::OctaveShift { staff, kind, placement });
        self.shift_octaves[staff as usize - 1] = octaves;
        if !self.shifted_staves.contains(&staff) {
            self.shifted_staves.push(staff);
        }
    }

    /// Shifts stop after the last note of the current measure.
    fn stop_octave_shifts(&mut self) {
        let time = self.measure.end();
        for staff in std::mem::take(&mut self.shifted_staves) {
            if self.shift_octaves[staff as usize - 1] != 0 {
                let kind = ItemKind::OctaveShift { staff, kind: "stop", placement: "above" };
                self.measure.items.push(Item { time, kind });
            }
        }
        self.shift_octaves = [0; 2];
    }

    /// The notes of one position: a chord for each duration, rests after the notes.
    fn note_chord(&mut self, symbols: &[&EncodedSymbol]) -> Result<(), Error> {
        for (layer, (layer_duration, symbols)) in group_notes(symbols).into_iter().enumerate() {
            let (rests, notes): (Vec<_>, Vec<_>) =
                symbols.into_iter().partition(|s| s.pitch == EMPTY || s.pitch == NONOTE);
            for (i, symbol) in notes.into_iter().enumerate() {
                let note = self.note(symbol, layer, i > 0)?;
                self.measure.notes.push(note);
            }
            // A grace note without pitch would be a rest which takes no time. The dataset has a few groups with several
            // rests, take the first.
            if let Some(rest) = rests.first().filter(|_| layer_duration > Fraction::ZERO) {
                let note = self.note(rest, layer, false)?;
                self.measure.notes.push(note);
            }
        }
        Ok(())
    }

    fn note(&self, symbol: &EncodedSymbol, layer: usize, is_chord: bool) -> Result<Note, Error> {
        let staff = staff_of(symbol);
        let duration = symbol.duration();
        let has_length = duration.fraction > Fraction::ZERO;
        let mut note = Note {
            staff,
            voice: xml_voice(staff, layer),
            is_chord,
            is_grace: is_grace(symbol),
            start: self.time,
            position: Some(symbol.position.clone()),
            dots: duration.dots,
            ..Default::default()
        };
        if symbol.pitch == EMPTY {
            note.is_measure_rest = !has_length;
        } else if symbol.pitch != NONOTE {
            let octaves = self.clef_octaves[staff as usize - 1] + self.shift_octaves[staff as usize - 1];
            let sounding = transpose_octaves(&symbol.pitch, octaves);
            let step = sounding.chars().next().ok_or_else(|| unsupported("pitch", &symbol.pitch))?;
            let alter = match symbol.lift.as_ref() {
                NONOTE | EMPTY => None,
                lift => Some(mapping::lift_to_alter(lift).ok_or_else(|| unsupported("accidental", lift))?),
            };
            note.pitch = Some(Pitch { step, octave: sounding[step.len_utf8()..].to_string(), alter });
        }
        let kern = if note.is_grace {
            duration.kern
        } else if has_length {
            note.duration = Some(self.divisions(duration.fraction, 1));
            duration.kern.max(1)
        } else {
            note.duration = Some(self.beats);
            0
        };
        note.kind = Some(mapping::duration_name(kern).ok_or_else(|| unsupported("duration", &symbol.rhythm))?);
        if duration.actual_notes != duration.normal_notes {
            note.time_modification = Some((duration.actual_notes, duration.normal_notes));
        }
        let (slurs, beam) = split_slur_and_beam(&symbol.slur);
        if note.pitch.is_some() {
            // The passes complete it.
            note.beam_state = mapping::beam_state(beam);
        }
        add_articulations(&mut note, &symbol.articulation)?;
        let slurs: &[&'static str] = match slurs.as_str() {
            NONOTE | EMPTY | "" => &[],
            "slurStart" => &["start"],
            "slurStop" => &["stop"],
            "slurStart_slurStop" => &["stop", "start"],
            _ => return Err(unsupported("slur", &slurs)),
        };
        note.slurs = slurs.iter().map(|kind| Slur { kind, number: staff }).collect();
        if let Some((x, y)) = symbol.image_coordinates {
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::Unreadable("a note has no place in the image".into()));
            }
            note.image_position = Some((x.round_ties_even() as i64, y.round_ties_even() as i64));
        }
        Ok(note)
    }
}

fn add_articulations(note: &mut Note, articulations: &str) -> Result<(), Error> {
    if articulations.starts_with("dynamic") {
        return Ok(());
    }
    for token in articulations.split('_').filter(|&a| !a.is_empty() && a != NONOTE) {
        match mapping::articulation(token).ok_or_else(|| unsupported("articulation", token))? {
            Notation::Direct(tag) => note.direct.push(tag),
            Notation::Articulation(tag) => note.articulations.push(tag),
            Notation::Ornament(tag) => note.ornaments.push(tag),
            Notation::Tremolo => note.has_tremolo = true,
        }
    }
    Ok(())
}

/// By duration, the shortest first. Grace notes have none; other symbols without one are as long as the longest.
fn group_notes<'a>(notes: &[&'a EncodedSymbol]) -> Vec<(Fraction, Vec<&'a EncodedSymbol>)> {
    let longest = notes.iter().map(|n| length(n)).max().unwrap_or(Fraction::ZERO);
    let mut groups = std::collections::BTreeMap::<Fraction, Vec<&EncodedSymbol>>::new();
    for note in notes {
        let duration = match length(note) {
            _ if is_grace(note) => Fraction::ZERO,
            Fraction::ZERO => longest,
            length => length,
        };
        groups.entry(duration).or_default().push(note);
    }
    groups.into_iter().collect()
}
