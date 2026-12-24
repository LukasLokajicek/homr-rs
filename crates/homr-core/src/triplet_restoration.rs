//! homr/triplet_restoration.py: restores triplets which are printed without their "3".
//!
//! Many editions print the 3 only on the first triplets of a passage, or not at all, and the transformer reads three
//! plain notes. The symbols of a measure tell which notes start together: a chord starts when the earliest note still
//! sounding ends. In music a voice carries on where its previous note ended. So in a measure where that is not so,
//! three notes in a row with the same plain value are taken as a triplet if that leaves fewer such places.
use crate::fraction::Fraction;
use crate::transformer::vocabulary::{chord_indices, EncodedSymbol};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// A note or rest of a measure.
struct Note<'a> {
    voice: &'a str,
    duration: Fraction,
    /// Its place in the list of symbols.
    index: usize,
}

type Measure<'a> = Vec<Vec<Note<'a>>>;
/// Notes, by their places in the list of symbols.
type Indices = BTreeSet<usize>;

/// The notes of three chords in a row, or of several such threes.
#[derive(Clone)]
struct Three {
    indices: Indices,
    off_beat: bool,
}

/// By the places of their chords in the measure and their note value.
type ThreesByPlace<'a> = BTreeMap<(Vec<usize>, &'a str), Three>;

/// Six eighths against a half note only meet it if both threes are triplets, so threes that follow each other directly
/// are also tried together, up to this many.
const MAX_THREES_IN_A_ROW: usize = 4;

/// Music with triplets has several. A voice of a page that shows triplets of a note value in fewer places than this
/// shows none. Threes taken together count as one place.
const MIN_TRIPLETS_ON_A_PAGE: usize = 3;

/// A "measure" longer than so many whole notes is music whose bar lines are missing.
const MAX_MEASURE_LENGTH: i64 = 2;

fn starts_with_note_or_rest(rhythm: &str) -> bool {
    rhythm.starts_with("note") || rhythm.starts_with("rest")
}

/// The kind and the value of a note or rest without dots and tuplet.
fn plain(rhythm: &str) -> Option<(&str, &str)> {
    let (kind, value) = rhythm.split_once('_')?;
    let is_plain = matches!(kind, "note" | "rest") && matches!(value, "4" | "8" | "16" | "32" | "64");
    is_plain.then_some((kind, value))
}

fn as_triplet(symbol: &EncodedSymbol) -> EncodedSymbol {
    let mut result = symbol.clone();
    if let Some((kind, value)) = plain(&symbol.rhythm) {
        let value: u32 = value.parse().expect("a plain value is a number");
        result.rhythm = format!("{kind}_{}", value * 3 / 2).into();
        result.remembered_duration = None;
    }
    result
}

fn split_into_measures(symbols: &[EncodedSymbol]) -> Vec<Measure<'_>> {
    let mut measures = vec![Vec::new()];
    for mut chord in chord_indices(symbols) {
        // As sort_token_chords.
        chord.sort_by_cached_key(|&i| Reverse(symbols[i].to_string()));
        let rhythm = &symbols[chord[0]].rhythm;
        if rhythm.contains("barline") || rhythm.contains("repeat") {
            measures.push(Vec::new());
        } else if starts_with_note_or_rest(rhythm) && !rhythm.ends_with('m') {
            let notes = chord.into_iter().filter(|&i| starts_with_note_or_rest(&symbols[i].rhythm));
            let note = |index: usize| {
                let symbol = &symbols[index];
                Note { voice: symbol.position.as_ref(), duration: symbol.duration().fraction, index }
            };
            measures.last_mut().expect("there is always a measure").push(notes.map(note).collect());
        }
    }
    measures
}

/// Times the measure the way the MusicXML generator does it, with the notes in `triplets` as members of a triplet.
/// Returns the start of every chord, with the voice and the end of each of its notes.
fn play<'a>(measure: &Measure<'a>, triplets: &Indices) -> Vec<(Fraction, Vec<(&'a str, Fraction)>)> {
    let two_thirds = Fraction::new(2, 3);
    let mut clock = Fraction::ZERO;
    let mut sounding: Vec<Fraction> = Vec::new();
    let mut result = Vec::with_capacity(measure.len());
    for chord in measure {
        let mut notes = Vec::with_capacity(chord.len());
        for note in chord {
            let played = if triplets.contains(&note.index) { note.duration * two_thirds } else { note.duration };
            if played > Fraction::ZERO {
                notes.push((note.voice, clock + played));
            }
        }
        sounding.extend(notes.iter().map(|&(_, end)| end));
        let start = clock;
        if !notes.is_empty() {
            clock = sounding.iter().copied().filter(|&end| end > clock).min().expect("the new notes end later");
            sounding.retain(|&end| end > clock);
        }
        result.push((start, notes));
    }
    result
}

/// How often a voice does not carry on exactly where its previous note ended, or ends before the measure does; and the
/// total size of these gaps.
fn count_breaks(measure: &Measure, triplets: &Indices) -> (usize, Fraction) {
    let mut end_of_voice: HashMap<&str, Fraction> = HashMap::new();
    let (mut breaks, mut size) = (0, Fraction::ZERO);
    for (start, notes) in play(measure, triplets) {
        let mut ends: HashMap<&str, Fraction> = HashMap::new();
        for (voice, end) in notes {
            let last = ends.entry(voice).or_insert(end);
            *last = end.max(*last);
        }
        for (voice, end) in ends {
            if let Some(previous) = end_of_voice.insert(voice, end).filter(|&previous| previous != start) {
                breaks += 1;
                size = size + (start - previous).abs();
            }
        }
    }
    let end_of_measure = end_of_voice.values().copied().max().unwrap_or(Fraction::ZERO);
    for end in end_of_voice.into_values().filter(|&end| end != end_of_measure) {
        breaks += 1;
        size = size + (end_of_measure - end);
    }
    (breaks, size)
}

fn length(measure: &Measure) -> Fraction {
    let ends = play(measure, &Indices::new()).into_iter().flat_map(|(_, notes)| notes).map(|(_, end)| end);
    ends.max().unwrap_or(Fraction::ZERO)
}

/// Three chords in a row in one voice which all have the same plain note value. Voices which go through the same
/// three chords with the same value form one three.
///
/// A three is off the beat if it does not start a whole number of threes into its run of equal notes. Any three notes
/// of a run close the same gap as a triplet, and this tells them apart.
fn find_single_threes<'a>(measure: &Measure, symbols: &'a [EncodedSymbol]) -> ThreesByPlace<'a> {
    let mut found = ThreesByPlace::new();
    let voices: BTreeSet<&str> = measure.iter().flatten().map(|note| note.voice).collect();
    for voice in voices {
        // The place of each chord with notes in this voice, those notes, and their value if all have the same.
        let mut chords: Vec<(usize, Vec<usize>, Option<&str>)> = Vec::new();
        for (place, chord) in measure.iter().enumerate() {
            let notes: Vec<usize> = chord.iter().filter(|n| n.voice == voice).map(|n| n.index).collect();
            let Some(&first) = notes.first() else { continue };
            let value_of = |i: usize| plain(&symbols[i].rhythm).map(|(_, value)| value);
            let value = value_of(first).filter(|&v| notes.iter().all(|&i| value_of(i) == Some(v)));
            chords.push((place, notes, value));
        }
        let mut start_of_run = 0;
        for i in 0..chords.len() {
            let value = chords[i].2;
            if i > 0 && (value.is_none() || value != chords[i - 1].2) {
                start_of_run = i;
            }
            let (Some(value), Some(three)) = (value, chords.get(i..i + 3)) else { continue };
            let in_voice: Indices = three.iter().flat_map(|(_, notes, _)| notes).copied().collect();
            let has_note = in_voice.iter().any(|&i| symbols[i].rhythm.starts_with("note"));
            if three.iter().any(|(_, _, v)| *v != Some(value)) || !has_note {
                continue;
            }
            let places = three.iter().map(|(place, _, _)| *place).collect();
            let new = Three { indices: Indices::new(), off_beat: false };
            let in_all_voices = found.entry((places, value)).or_insert(new);
            in_all_voices.indices.extend(in_voice);
            in_all_voices.off_beat |= (i - start_of_run) % 3 != 0;
        }
    }
    found
}

/// The threes of a measure, and those that follow each other directly as one.
fn find_threes(measure: &Measure, symbols: &[EncodedSymbol]) -> Vec<Three> {
    let single = find_single_threes(measure, symbols);
    let mut threes: Vec<Three> = single.values().cloned().collect();
    let mut in_a_row = single.clone();
    for _ in 1..MAX_THREES_IN_A_ROW {
        in_a_row = add_following_three(&in_a_row, &single, measure, symbols);
        threes.extend(in_a_row.values().cloned());
    }
    threes
}

/// Extends each run of threes by the three which follows it directly in the same voices.
fn add_following_three<'a>(
    in_a_row: &ThreesByPlace<'a>,
    single: &ThreesByPlace<'a>,
    measure: &Measure,
    symbols: &[EncodedSymbol],
) -> ThreesByPlace<'a> {
    let voices_of =
        |indices: &Indices| -> BTreeSet<&str> { indices.iter().map(|&i| symbols[i].position.as_ref()).collect() };
    let mut longer = ThreesByPlace::new();
    for ((places, value), three) in in_a_row {
        let voices = voices_of(&three.indices);
        let last = places[places.len() - 1];
        let sounds_in_voices = |place: &usize| measure[*place].iter().any(|note| voices.contains(note.voice));
        let Some(next_place) = (last + 1..measure.len()).find(sounds_in_voices) else { continue };
        for ((next_places, next_value), next) in single {
            if next_value == value
                && next_places[0] == next_place
                && three.indices.is_disjoint(&next.indices)
                && voices_of(&next.indices) == voices
            {
                let indices = three.indices.union(&next.indices).copied().collect();
                let key = ([&places[..], next_places].concat(), *value);
                longer.insert(key, Three { indices, off_beat: three.off_beat });
            }
        }
    }
    longer
}

/// Takes threes as triplets, the most helpful first, as long as each of them leaves fewer places in the measure where
/// a voice does not carry on.
fn choose_triplets(measure: &Measure, symbols: &[EncodedSymbol]) -> Vec<Indices> {
    let mut chosen: Vec<Indices> = Vec::new();
    let mut triplets = Indices::new();
    let mut breaks = count_breaks(measure, &triplets).0;
    if breaks == 0 || length(measure) > Fraction::from(MAX_MEASURE_LENGTH) {
        return chosen;
    }
    let threes = find_threes(measure, symbols);
    loop {
        let trials = threes.iter().filter(|three| three.indices.is_disjoint(&triplets)).map(|three| {
            let together = triplets.union(&three.indices).copied().collect();
            (count_breaks(measure, &together), three.off_beat, &three.indices)
        });
        match trials.min() {
            Some(((fewer, _), _, best)) if fewer < breaks => {
                breaks = fewer;
                triplets.extend(best);
                chosen.push(best.clone());
            }
            _ => return chosen,
        }
    }
}

/// Returns the symbols of one voice of a page with the triplets restored that were read as plain notes.
pub fn restore_unmarked_triplets(symbols: &[EncodedSymbol]) -> Vec<EncodedSymbol> {
    let measures = split_into_measures(symbols);
    let chosen: Vec<Indices> = measures.iter().flat_map(|measure| choose_triplets(measure, symbols)).collect();
    let value_of = |indices: &Indices| indices.first().and_then(|&i| plain(&symbols[i].rhythm)).map(|(_, v)| v);
    let mut shown: HashMap<Option<&str>, usize> = HashMap::new();
    for indices in &chosen {
        *shown.entry(value_of(indices)).or_default() += 1;
    }
    let triplets: Indices =
        chosen.iter().filter(|c| shown[&value_of(c)] >= MIN_TRIPLETS_ON_A_PAGE).flatten().copied().collect();
    let restored = |(i, symbol)| if triplets.contains(&i) { as_triplet(symbol) } else { symbol.clone() };
    symbols.iter().enumerate().map(restored).collect()
}
