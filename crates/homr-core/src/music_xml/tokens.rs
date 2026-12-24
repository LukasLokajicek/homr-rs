//! homr/music_xml/tokens.py: the tokens of a part as groups of symbols which start together, each with its start in the
//! measure, and the division and measure lengths found from them.
use crate::fraction::Fraction;
use crate::transformer::vocabulary::{sort_token_chords, Chord, EncodedSymbol, Token};
use crate::Error;

/// Beats and beat type.
pub type TimeSignature = (String, String);

pub fn is_timed(symbol: &EncodedSymbol) -> bool {
    symbol.rhythm.starts_with("note") || symbol.rhythm.starts_with("rest")
}

pub fn is_grace(symbol: &EncodedSymbol) -> bool {
    symbol.rhythm.contains('G')
}

/// In whole notes, 0 for grace notes.
pub fn length(symbol: &EncodedSymbol) -> Fraction {
    symbol.duration().fraction
}

/// homr's SymbolChord.
#[derive(Clone, Debug)]
pub struct Group {
    /// Never empty.
    pub symbols: Chord,
    /// In whole notes from the start of the measure.
    pub start: Fraction,
}

impl Group {
    fn new(symbols: Chord) -> Self {
        Group { symbols, start: Fraction::ZERO }
    }

    pub fn rhythm(&self) -> &str {
        &self.symbols[0].rhythm
    }

    pub fn is_barline(&self) -> bool {
        is_barline(&self.symbols[0])
    }

    pub fn is_notes(&self) -> bool {
        is_timed(&self.symbols[0]) && !self.is_multi_rest()
    }

    fn is_multi_rest(&self) -> bool {
        self.symbols.len() == 1 && self.rhythm().starts_with("rest") && self.rhythm().ends_with('m')
    }

    /// Notes and rests which take time, grace notes don't, with their lengths.
    fn timed(&self) -> Vec<(&EncodedSymbol, Fraction)> {
        let lengths = self.symbols.iter().filter(|s| is_timed(s)).map(|s| (s, length(s)));
        lengths.filter(|(_, length)| *length > Fraction::ZERO).collect()
    }

    /// The symbols of each position. Voices of only rests go first.
    pub fn positions(&self) -> Vec<Vec<&EncodedSymbol>> {
        let mut result: Vec<Vec<&EncodedSymbol>> = Vec::new();
        for symbol in &self.symbols {
            match result.iter_mut().find(|chord| chord[0].position == symbol.position) {
                Some(chord) => chord.push(symbol),
                None => result.push(vec![symbol]),
            }
        }
        result.sort_by_key(|chord| !chord.iter().all(|s| s.rhythm.starts_with("rest")));
        result
    }
}

fn is_barline(symbol: &EncodedSymbol) -> bool {
    symbol.rhythm.contains("barline") || symbol.rhythm.contains("repeat")
}

/// Groups with their start times.
pub fn group_into_chords(voice: &[EncodedSymbol]) -> Vec<Group> {
    let mut groups = split_mixed_chords(sort_token_chords(voice, false));
    set_start_times(&mut groups);
    groups
}

/// Tokens say which notes start together, not when. A group starts when the earliest still-sounding note ends (that is
/// how training data is grouped), but not before the earlier notes of its own positions (voices) have ended.
fn set_start_times(groups: &mut [Group]) {
    let mut time = Fraction::ZERO;
    let mut sounding: Vec<Fraction> = Vec::new();
    let mut voice_free: Vec<(Token, Fraction)> = Vec::new();
    for group in groups {
        if group.is_barline() {
            group.start = time;
            time = Fraction::ZERO;
            sounding.clear();
            voice_free.clear();
            continue;
        }
        let timed = if group.is_notes() { group.timed() } else { Vec::new() };
        for (position, free) in &voice_free {
            if timed.iter().any(|(s, _)| s.position == *position) {
                time = time.max(*free);
            }
        }
        sounding.retain(|&end| end > time);
        // A position can hold notes of different lengths, the shortest one frees it.
        voice_free.retain(|(position, _)| timed.iter().all(|(s, _)| s.position != *position));
        for (symbol, length) in &timed {
            let end = time + *length;
            sounding.push(end);
            match voice_free.iter_mut().find(|(position, _)| *position == symbol.position) {
                Some((_, free)) => *free = end.min(*free),
                None => voice_free.push((symbol.position.clone(), end)),
            }
        }
        let is_empty = timed.is_empty();
        group.start = time;
        if !is_empty {
            time = *sounding.iter().min().expect("the group's own notes");
            sounding.retain(|&end| end > time);
        }
    }
}

/// The transformer sometimes joins a clef, key, time signature or barline to a chord of notes, e.g. a clef change in
/// one staff on the beat where the other staff plays. Splits it: clefs, keys and time signatures go before the notes
/// (in the order they have at the start of a line), barlines and repeats after them.
fn split_mixed_chord(symbols: Chord) -> Vec<Chord> {
    let timed = symbols.iter().filter(|s| is_timed(s)).count();
    if timed == 0 || timed == symbols.len() {
        return vec![symbols];
    }
    let (notes, others): (Chord, Chord) = symbols.into_iter().partition(is_timed);
    let (after, others): (Chord, Chord) = others.into_iter().partition(is_barline);
    let mut before: Vec<(String, Chord)> = Vec::new();
    for symbol in others {
        // With a numerator, a time signature isn't its kind.
        let kind = symbol.rhythm.split(['_', '/']).next().unwrap_or_default().to_string();
        match before.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, chord)) => chord.push(symbol),
            None => before.push((kind, vec![symbol])),
        }
    }
    let order = ["clef", "keySignature", "timeSignature"];
    before.sort_by_key(|(kind, _)| order.iter().position(|k| k == kind).unwrap_or(order.len()));
    let before = before.into_iter().map(|(_, chord)| chord);
    before.chain([notes]).chain(after.into_iter().map(|s| vec![s])).collect()
}

fn split_mixed_chords(chords: Vec<Chord>) -> Vec<Group> {
    let mut result: Vec<Group> = Vec::new();
    let mut split_barline = false;
    for chord in chords {
        let is_barline = is_barline(&chord[0]);
        let parts = split_mixed_chord(chord);
        if split_barline && is_barline && parts.len() == 1 {
            // The barline split off the previous chord and this one are the same barline: keep one, preferring a repeat
            // or double barline over a plain barline.
            if parts[0][0].rhythm == "barline" && result.last().is_some_and(|last| last.rhythm() != "barline") {
                split_barline = false;
                continue;
            }
            result.pop();
        }
        split_barline = parts.len() > 1;
        result.extend(parts.into_iter().map(Group::new));
        split_barline &= result.last().is_some_and(Group::is_barline);
    }
    result
}

/// What the tokens tell about lengths, in whole notes.
pub struct Lengths {
    /// Of a whole note, so that every note is a whole number of them long.
    pub division: i64,
    /// Of a measure under each time signature, estimated from the measures up to the next one. Never empty.
    pub measures: Vec<Fraction>,
    /// Of the measures before the first time signature. They count towards it too.
    pub leading: Fraction,
}

/// homr's division_and_measure_lengths.
pub fn lengths_of(groups: &[Group]) -> Lengths {
    let mut division = 4;
    let mut segments: Vec<Vec<Fraction>> = vec![Vec::new()];
    let mut leading: Option<Vec<Fraction>> = None;
    let mut end = Fraction::ZERO;
    for group in groups {
        let is_time_signature = group.rhythm().starts_with("timeSignature");
        if group.is_notes() {
            for (_, length) in group.timed() {
                // The least common multiple.
                division *= Fraction::new(division, length.denominator()).denominator();
                end = end.max(group.start + length);
            }
        } else if is_time_signature || group.is_barline() {
            if end > Fraction::ZERO {
                segments.last_mut().unwrap().push(end);
            }
            end = Fraction::ZERO;
            if is_time_signature && leading.is_some() {
                segments.push(Vec::new());
            } else if is_time_signature {
                leading = Some(segments[0].clone());
            }
        }
    }
    if end > Fraction::ZERO {
        segments.last_mut().unwrap().push(end);
    }
    let Some(mut following) = Fraction::median(&segments.concat()) else {
        return Lengths { division, measures: vec![Fraction::ONE; segments.len()], leading: Fraction::ONE };
    };
    // A time signature without measures after it, e.g. a courtesy one at the end of a system, belongs to the measures
    // of the next one.
    let mut measures = vec![following; segments.len()];
    for (segment, length) in segments.iter().zip(&mut measures).rev() {
        following = Fraction::median(segment).unwrap_or(following);
        *length = following;
    }
    let leading = leading.and_then(|l| Fraction::median(&l)).unwrap_or(measures[0]);
    Lengths { division, measures, leading }
}

/// Beats and beat type of a time signature token, e.g. timeSignature3/4. Without a numerator, e.g. timeSignature/4, the
/// beats come from the measure length. If it's no whole number of beats, the beat type gets smaller, so that the
/// measures still fit.
pub fn time_signature_of(rhythm: &str, measure_length: Fraction) -> Result<(i64, i64), Error> {
    let wrong = || Error::Unreadable(format!("not a time signature: {rhythm}"));
    let text = rhythm.strip_prefix("timeSignature").unwrap_or(rhythm);
    let (numerator, denominator) = text.split_once('/').ok_or_else(wrong)?;
    let whole = |text: &str| text.parse::<i32>().ok().filter(|&v| v > 0).map(i64::from).ok_or_else(wrong);
    let denominator = whole(denominator)?;
    if !numerator.is_empty() {
        return Ok((whole(numerator)?, denominator));
    }
    for candidate in [denominator, 2 * denominator, 4 * denominator] {
        let beats = measure_length * Fraction::from(candidate);
        if beats.denominator() == 1 && candidate <= 16 {
            return Ok((beats.trunc().max(1), candidate));
        }
    }
    // An unusual length, likely a wrong estimate.
    Ok(((measure_length * Fraction::from(denominator)).round().max(1), denominator))
}

/// Whether a time signature comes before the first note, rest or barline.
pub fn starts_with_time_signature(groups: &[Group]) -> bool {
    let is_music = |g: &&Group| is_timed(&g.symbols[0]) || g.rhythm().starts_with("measureRest") || g.is_barline();
    groups.iter().take_while(|g| !is_music(g)).any(|g| g.rhythm().starts_with("timeSignature"))
}

/// None for one that makes no sense.
pub fn time_signature_length((beats, beat_type): &TimeSignature) -> Option<Fraction> {
    let whole = |text: &str| text.trim().parse::<i32>().ok().map(i64::from);
    Fraction::checked(whole(beats)?, whole(beat_type)?).filter(|&length| length > Fraction::ZERO)
}

/// homr's tests/test_music_xml_generator.py.
#[cfg(test)]
mod tests {
    use super::*;

    fn split<const N: usize>(chord: [&'static str; N]) -> Vec<Vec<String>> {
        let parts = split_mixed_chord(chord.map(EncodedSymbol::new).to_vec());
        parts.iter().map(|part| part.iter().map(|s| s.rhythm.to_string()).collect()).collect()
    }

    #[test]
    fn signs_go_before_the_notes_and_bar_lines_after() {
        let parts = split(["barline", "timeSignature/4", "note_4", "keySignature_1", "clef_G2", "rest_4"]);
        let expected: [&[&str]; 5] =
            [&["clef_G2"], &["keySignature_1"], &["timeSignature/4"], &["note_4", "rest_4"], &["barline"]];
        assert_eq!(parts, expected);
    }

    #[test]
    fn chords_of_one_kind_stay_whole() {
        assert_eq!(split(["clef_G2", "clef_F4"]), [["clef_G2", "clef_F4"]]);
        assert_eq!(split(["note_4", "rest_4"]), [["note_4", "rest_4"]]);
    }
}
