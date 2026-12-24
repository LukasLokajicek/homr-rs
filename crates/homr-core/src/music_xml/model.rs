//! homr/music_xml/model.py: a typed model of MusicXML. The builder makes it from tokens, the passes complete it and the
//! writer writes it. Notes know when they start, the writer adds the backups and forwards.
//!
//! homr keeps everything of a measure in one list. Here notes, bar lines and the rest have places of their own, as
//! nothing depends on how they follow each other: the writer sorts them by time and kind.
use crate::transformer::vocabulary::Token;
use std::ops::Range;

#[derive(Clone, Debug, PartialEq)]
pub struct Pitch {
    pub step: char,
    pub octave: String,
    pub alter: Option<i32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Slur {
    pub kind: &'static str,
    pub number: i32,
}

#[derive(Clone, Debug, Default)]
pub struct Note {
    pub staff: i32,
    pub voice: i32,
    /// None for a rest.
    pub pitch: Option<Pitch>,
    /// Whether it belongs to the chord of the note before.
    pub is_chord: bool,
    pub is_grace: bool,
    pub is_measure_rest: bool,
    pub duration: Option<i64>,
    pub kind: Option<&'static str>,
    pub dots: u32,
    pub accidental: Option<&'static str>,
    /// Actual and normal notes.
    pub time_modification: Option<(i64, i64)>,
    /// Position of the model, such as upper2. None for rests which fill a measure.
    pub position: Option<Token>,
    /// The primary beam as the model predicted it.
    pub beam_state: Option<&'static str>,
    /// Level and state of each beam.
    pub beams: Vec<(usize, &'static str)>,
    pub stem: Option<&'static str>,
    /// The token doesn't tell single from two-note tremolos, scores mostly have single ones.
    pub has_tremolo: bool,
    pub ties: Vec<&'static str>,
    /// Direct children of `notations`, such as fermata.
    pub direct: Vec<&'static str>,
    pub tuplets: Vec<&'static str>,
    pub articulations: Vec<&'static str>,
    pub ornaments: Vec<&'static str>,
    pub slurs: Vec<Slur>,
    pub image_position: Option<(i64, i64)>,
    /// In divisions from the start of the measure.
    pub start: i64,
}

impl Note {
    pub fn end(&self) -> i64 {
        self.start + self.duration.unwrap_or(0)
    }

    pub fn is_rest(&self) -> bool {
        self.pitch.is_none()
    }

    pub fn is_second_voice(&self) -> bool {
        self.position.as_ref().is_some_and(|p| p.ends_with('2'))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Metronome {
    pub per_minute: i64,
    pub tempo: i64,
}

#[derive(Clone, Debug)]
pub enum ItemKind {
    Clef {
        staff: i32,
        sign: char,
        line: char,
        octave_change: i32,
    },
    Key {
        fifths: i32,
    },
    Time {
        beats: String,
        beat_type: String,
    },
    MultipleRest {
        measures: i64,
    },
    /// Tags with their texts.
    Dynamics {
        staff: i32,
        marks: Vec<(String, Option<String>)>,
    },
    OctaveShift {
        staff: i32,
        kind: &'static str,
        placement: &'static str,
    },
    Metronome(Metronome),
}

/// What isn't a note, with its time in divisions like `Note::start`.
#[derive(Clone, Debug)]
pub struct Item {
    pub time: i64,
    pub kind: ItemKind,
}

impl Item {
    /// Whether it goes into an `attributes` element.
    pub fn is_attribute(&self) -> bool {
        use ItemKind::*;
        matches!(self.kind, Clef { .. } | Key { .. } | Time { .. } | MultipleRest { .. })
    }
}

/// At most one style, ending and repeat each. Without any, there is nothing to write.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Barline {
    pub style: Option<&'static str>,
    /// Kind and number.
    pub ending: Option<(&'static str, i32)>,
    pub repeat: Option<&'static str>,
}

#[derive(Clone, Debug, Default)]
pub struct Measure {
    pub number: i64,
    pub notes: Vec<Note>,
    pub items: Vec<Item>,
    /// How often a new line of music starts in it.
    pub new_systems: usize,
    pub left: Barline,
    pub right: Barline,
    /// Added for a multi-measure rest, its voices aren't rebalanced.
    pub is_rest_filler: bool,
}

impl Measure {
    pub fn new(number: i64) -> Self {
        Measure { number, ..Default::default() }
    }

    /// Where the notes of each chord are.
    pub fn chords(&self) -> Vec<Range<usize>> {
        let mut result: Vec<Range<usize>> = Vec::new();
        for (i, note) in self.notes.iter().enumerate() {
            match result.last_mut().filter(|_| note.is_chord) {
                Some(chord) => chord.end = i + 1,
                None => result.push(i..i + 1),
            }
        }
        result
    }

    /// Where the last note ends.
    pub fn end(&self) -> i64 {
        self.notes.iter().map(Note::end).max().unwrap_or(0)
    }
}

#[derive(Clone, Debug)]
pub struct Part {
    pub has_two_staves: bool,
    /// Never empty once built.
    pub measures: Vec<Measure>,
    /// Per quarter note.
    pub divisions: i64,
}

impl Part {
    /// The numbers of the staves.
    pub fn staves(&self) -> std::ops::RangeInclusive<i32> {
        1..=if self.has_two_staves { 2 } else { 1 }
    }
}
