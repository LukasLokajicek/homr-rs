//! homr/transformer/vocabulary.py. The tokens are in vocabulary.txt, made from homr by tools/make_types_cases.py.
use crate::fraction::Fraction;
use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

/// The text of a token. Most come from the vocabulary and cost nothing to copy.
pub type Token = Cow<'static, str>;

/// Of branches that don't apply to a symbol, such as the pitch of a bar line.
pub const NONOTE: &str = ".";
/// Of decorations of a note, if there are none.
pub const EMPTY: &str = "_";
/// All rests over several measures; the digit reader finds out how many.
pub const MULTIREST: &str = "rest_2m";
/// Clefs with a small 8 below (8vb) or above (8va). Pitches are always the written ones; the MusicXML generator turns
/// them into sounding ones.
pub const OCTAVE_CLEFS: [&str; 4] = ["clef_G2_8vb", "clef_G2_8va", "clef_F4_8vb", "clef_F4_8va"];
/// An octave shift lasts until `OCTAVE_SHIFT_STOP` or the end of the staff.
pub const OCTAVE_SHIFTS: [&str; 2] = ["octaveShift_8va", "octaveShift_8vb"];
pub const OCTAVE_SHIFT_STOP: &str = "octaveShiftStop";
/// Of the primary beam of a note. Secondary beams follow from the durations.
pub const BEAMS: [&str; 3] = ["beamStart", "beamContinue", "beamStop"];
const DYNAMICS_MODIFIER: [&str; 9] =
    ["piu", "dolce", "poco", "espress", "subito", "atempo", "leggiero", "pocopiu", "sempre"];

/// The decoder's outputs, each with tokens of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Branch {
    Rhythm,
    Pitch,
    Lift,
    Articulation,
    Slur,
    Position,
}

/// The tokens of a branch in the order of their numbers.
pub fn tokens(branch: Branch) -> &'static [&'static str] {
    static TOKENS: OnceLock<Vec<Vec<&'static str>>> = OnceLock::new();
    // A line for each branch, in the order of `Branch`.
    &TOKENS
        .get_or_init(|| include_str!("vocabulary.txt").lines().map(|line| line.split_whitespace().collect()).collect())
        [branch as usize]
}

/// Octaves between written and sounding pitch, such as -1 for clef_G2_8vb.
pub fn octaves_of_clef(clef: &str) -> i32 {
    clef.ends_with("_8va") as i32 - clef.ends_with("_8vb") as i32
}

/// Octaves between written and sounding pitch, such as 1 for octaveShift_8va.
pub fn octaves_of_shift(shift: &str) -> i32 {
    (shift == "octaveShift_8va") as i32 - (shift == "octaveShift_8vb") as i32
}

/// Moves a pitch like C4 by whole octaves.
pub fn transpose_octaves(pitch: &str, octaves: i32) -> String {
    match pitch.as_bytes() {
        [_, octave @ b'0'..=b'9'] if octaves != 0 => format!("{}{}", &pitch[..1], (octave - b'0') as i32 + octaves),
        _ => pitch.to_string(),
    }
}

pub fn is_lower_position(position: &str) -> bool {
    position.starts_with("lower")
}

pub fn is_upper_or_has_no_position(position: &str) -> bool {
    !is_lower_position(position)
}

pub fn has_rhythm_symbol_a_position(rhythm: &str) -> bool {
    ["note", "rest", "clef", "dynamic", "octaveShift"].iter().any(|p| rhythm.starts_with(p))
}

/// Whether the rhythm is a note's or a rest's, which `measureRest` is not.
fn is_note_or_rest(rhythm: &str) -> bool {
    rhythm.starts_with("note") || rhythm.starts_with("rest")
}

/// The parts of joined articulations. A modifier such as dynamic_dolce is one part.
fn split_articulations(articulation: &str) -> Vec<String> {
    let mut parts = articulation.split('_').filter(|p| !p.is_empty()).peekable();
    let mut result = Vec::new();
    while let Some(part) = parts.next() {
        match parts.next_if(|next| part == "dynamic" && DYNAMICS_MODIFIER.contains(next)) {
            Some(modifier) => result.push(format!("dynamic_{modifier}")),
            None => result.push(part.to_string()),
        }
    }
    result
}

fn split_slurs(slur: &str) -> Vec<String> {
    slur.split('_').filter(|p| !p.is_empty()).map(str::to_string).collect()
}

fn join_or_empty(parts: &[String]) -> Token {
    if parts.is_empty() {
        EMPTY.into()
    } else {
        parts.join("_").into()
    }
}

/// Notes of an eighth or shorter can have a beam.
pub fn is_beamable(symbol: &EncodedSymbol) -> bool {
    symbol.rhythm.starts_with("note") && symbol.duration().kern >= 8
}

/// Splits the value of the slur branch, such as into slurStart and beamStop.
pub fn split_slur_and_beam(value: &str) -> (String, &'static str) {
    if value == NONOTE || value == EMPTY {
        return (value.to_string(), EMPTY);
    }
    let (mut slurs, mut beam) = (Vec::new(), None);
    for part in value.split('_') {
        match BEAMS.iter().find(|&&b| b == part) {
            Some(b) => beam = beam.or(Some(*b)),
            None => slurs.push(part),
        }
    }
    let slurs = slurs.join("_");
    (if slurs.is_empty() { EMPTY.to_string() } else { slurs }, beam.unwrap_or(EMPTY))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolDuration {
    /// Without dots and tuplet.
    pub base_duration: Fraction,
    pub dots: u32,
    /// So many notes of a tuplet take the time of `normal_notes`, in lowest terms.
    pub actual_notes: i64,
    pub normal_notes: i64,
    /// The length in whole notes; zero for grace notes.
    pub fraction: Fraction,
    /// The kind of note: 4 for a quarter.
    pub kern: i64,
}

impl SymbolDuration {
    pub fn new(base_duration: Fraction, dots: u32, actual_notes: i64, normal_notes: i64, kern: i64) -> Self {
        let ratio = Fraction::new(actual_notes, normal_notes);
        let half = Fraction::new(1, 2);
        let (mut fraction, mut add) = (base_duration, base_duration * half);
        for _ in 0..dots {
            fraction = fraction + add;
            add = add * half;
        }
        SymbolDuration {
            base_duration,
            dots,
            actual_notes: ratio.numerator(),
            normal_notes: ratio.denominator(),
            fraction: fraction / ratio,
            kern,
        }
    }
}

/// Reads a duration as Humdrum's **kern writes it.
fn kern_to_symbol_duration(kern: &str) -> SymbolDuration {
    if kern.ends_with('m') {
        // A rest over several measures.
        return SymbolDuration::new(Fraction::ONE, 0, 1, 1, 4);
    }
    let (digits, rest) = kern.split_at(kern.bytes().take_while(u8::is_ascii_digit).count());
    // A quarter without a number.
    let base: i64 = digits.parse().unwrap_or(4);
    let dots = rest.matches('.').count() as u32;
    if kern.contains('G') {
        // A grace note.
        return SymbolDuration::new(Fraction::ZERO, dots, 1, 1, base);
    }
    if base == 0 {
        // A rest over the whole measure.
        return SymbolDuration::new(Fraction::ONE, dots, 1, 1, base);
    }
    // Anything but a power of two is a tuplet of the next longer note.
    let normal = 1 << base.ilog2();
    SymbolDuration::new(Fraction::new(1, normal), dots, base, normal, normal)
}

/// Where a symbol is in the image given to the transformer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coordinates {
    /// From the decoder's attention, in single precision. Imprecise, as the network learned to read, not to point.
    Attention([f32; 2]),
    Point(f64, f64),
}

impl Coordinates {
    /// None for an attention with fewer than two values, which homr treats like a missing one.
    pub fn from_attention(attention: &[f32]) -> Option<Coordinates> {
        attention.get(..2).map(|v| Coordinates::Attention([v[0], v[1]]))
    }

    /// x and y, which can be NaN.
    pub fn point(&self) -> (f64, f64) {
        match *self {
            Coordinates::Attention([x, y]) => (x as f64, y as f64),
            Coordinates::Point(x, y) => (x, y),
        }
    }
}

/// A musical symbol, split into the decoder's branches. As in homr, two are equal when their six tokens are, wherever
/// they are.
///
/// homr's lists share symbols and some steps change them in place; here each list has its own.
#[derive(Clone, Debug)]
pub struct EncodedSymbol {
    pub rhythm: Token,
    pub pitch: Token,
    pub lift: Token,
    pub articulation: Token,
    pub slur: Token,
    pub position: Token,
    pub coordinates: Option<Coordinates>,
    /// The coordinates in the page as given.
    pub image_coordinates: Option<(f64, f64)>,
    /// See `remember_duration`.
    pub remembered_duration: Option<SymbolDuration>,
}

impl EncodedSymbol {
    /// A symbol with only a rhythm. For more, `EncodedSymbol { position: "upper".into(), ..EncodedSymbol::new(..) }`.
    pub fn new(rhythm: impl Into<Token>) -> Self {
        let none = Token::Borrowed(NONOTE);
        EncodedSymbol {
            rhythm: rhythm.into(),
            pitch: none.clone(),
            lift: none.clone(),
            articulation: none.clone(),
            slur: none.clone(),
            position: none,
            coordinates: None,
            image_coordinates: None,
            remembered_duration: None,
        }
    }

    fn tokens(&self) -> [&Token; 6] {
        [&self.rhythm, &self.pitch, &self.lift, &self.articulation, &self.slur, &self.position]
    }

    pub fn is_tuplet(&self) -> bool {
        self.remove_tuplet().rhythm != self.rhythm
    }

    pub fn remove_tuplet(&self) -> EncodedSymbol {
        let mut result = self.clone();
        if let Some(rhythm) = without_tuplet(&self.rhythm) {
            result.rhythm = rhythm.into();
            result.remembered_duration = None;
        }
        result
    }

    pub fn change_lift(&self, lift: impl Into<Token>) -> EncodedSymbol {
        EncodedSymbol { lift: lift.into(), ..self.clone() }
    }

    pub fn to_upper_position(&self) -> EncodedSymbol {
        let mut result = self.clone();
        if is_lower_position(&self.position) {
            result.position = self.position.replace("lower", "upper").into();
        }
        result
    }

    /// Whether the branches that apply to the rhythm have a value, and only those.
    pub fn is_valid(&self) -> bool {
        let has_position = has_rhythm_symbol_a_position(&self.rhythm);
        self.tokens()[1..].iter().all(|&t| (t != NONOTE) == has_position)
    }

    pub fn add_articulations(&self, articulations: &[&str]) -> EncodedSymbol {
        let mut all: Vec<String> = articulations.iter().map(|a| a.to_string()).collect();
        all.extend(split_articulations(&self.articulation));
        all.sort();
        EncodedSymbol { articulation: all.join("_").into(), ..self.clone() }
    }

    pub fn add_slurs(&self, slurs: &[&str]) -> EncodedSymbol {
        let mut all: Vec<String> = slurs.iter().map(|s| s.to_string()).collect();
        all.extend(split_slurs(&self.slur));
        all.sort();
        EncodedSymbol { slur: all.join("_").into(), ..self.clone() }
    }

    /// Takes off the articulations `remove` accepts. Returns those, and the symbol with the others.
    pub fn strip_articulations(&self, remove: impl Fn(&str) -> bool) -> (Vec<String>, EncodedSymbol) {
        if self.articulation == NONOTE && !has_rhythm_symbol_a_position(&self.rhythm) {
            return (Vec::new(), self.clone());
        }
        let (stripped, remaining): (Vec<_>, Vec<_>) =
            split_articulations(&self.articulation).into_iter().partition(|a| remove(a));
        (stripped, EncodedSymbol { articulation: join_or_empty(&remaining), ..self.clone() })
    }

    /// Takes off the slurs and beams `remove` accepts. Returns those, and the symbol with the others.
    pub fn strip_slurs(&self, remove: impl Fn(&str) -> bool) -> (Vec<String>, EncodedSymbol) {
        if self.slur == NONOTE && !has_rhythm_symbol_a_position(&self.rhythm) {
            return (Vec::new(), self.clone());
        }
        let (stripped, remaining): (Vec<_>, Vec<_>) = split_slurs(&self.slur).into_iter().partition(|s| remove(s));
        (stripped, EncodedSymbol { slur: join_or_empty(&remaining), ..self.clone() })
    }

    /// Keeps the duration for good, whatever becomes of the rhythm. homr does so whenever it asks a note or rest for its
    /// duration. That matters only where a rhythm changes in place afterwards, in the digit reader: a rest it has
    /// asked and then turns into `measureRest` keeps its length, one it has not asked has none.
    pub fn remember_duration(&mut self) {
        if is_note_or_rest(&self.rhythm) {
            self.remembered_duration = Some(self.duration());
        }
    }

    /// The length of a note or rest; zero for anything else.
    pub fn duration(&self) -> SymbolDuration {
        if let Some(duration) = self.remembered_duration {
            return duration;
        }
        if !is_note_or_rest(&self.rhythm) {
            return SymbolDuration::new(Fraction::ZERO, 0, 1, 1, 1);
        }
        kern_to_symbol_duration(self.rhythm.split('_').nth(1).unwrap_or(""))
    }
}

/// None if the rhythm is no tuplet.
fn without_tuplet(rhythm: &str) -> Option<String> {
    let (kind, value) = rhythm.split_once('_').filter(|(kind, _)| matches!(*kind, "note" | "rest"))?;
    let (digits, rest) = value.split_at(value.bytes().take_while(u8::is_ascii_digit).count());
    // The number of a rest over several measures, such as rest_5m, counts measures.
    if rest == "m" {
        return None;
    }
    let duration: i64 = digits.parse().ok()?;
    let duration = if duration % 3 == 0 {
        duration / 3 * 2
    } else if duration % 5 == 0 {
        duration / 5 * 4
    } else if duration % 7 == 0 {
        duration / 7 * 4
    } else {
        return None;
    };
    Some(format!("{kind}_{duration}{rest}"))
}

impl PartialEq for EncodedSymbol {
    fn eq(&self, other: &Self) -> bool {
        self.tokens() == other.tokens()
    }
}

impl Eq for EncodedSymbol {}

impl Hash for EncodedSymbol {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.tokens().hash(state)
    }
}

impl std::fmt::Display for EncodedSymbol {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.tokens().map(|t| t.as_ref()).join(" "))
    }
}

/// Symbols that start together.
pub type Chord = Vec<EncodedSymbol>;

/// Python's sorted() of symbols: by their text, the last in the alphabet first.
pub fn sort_symbols(symbols: &mut [EncodedSymbol]) {
    symbols.sort_by_cached_key(|s| std::cmp::Reverse(s.to_string()));
}

fn remove_redundant_clefs_keys_and_time_signatures(chords: &mut [Chord]) {
    let (mut clef_upper, mut clef_lower, mut key, mut time) = Default::default();
    // Whether a symbol says something new; then it is remembered.
    fn is_new(known: &mut Token, rhythm: &Token) -> bool {
        let new = known != rhythm;
        *known = rhythm.clone();
        new
    }
    for chord in chords {
        chord.retain(|symbol| {
            let rhythm = &symbol.rhythm;
            if rhythm.starts_with("clef") {
                let lower = is_lower_position(&symbol.position);
                is_new(if lower { &mut clef_lower } else { &mut clef_upper }, rhythm)
            } else if rhythm.starts_with("keySignature") {
                is_new(&mut key, rhythm)
            } else if rhythm.starts_with("timeSignature") {
                is_new(&mut time, rhythm)
            } else {
                true
            }
        });
    }
}

/// Of notes with the same pitch and position the first one stays. homr means to keep the longest, but stores that one
/// under another key and never uses it.
fn remove_duplicated_pitches(chord: &mut Chord) {
    if chord.len() <= 1 || !is_note_or_rest(&chord[0].rhythm) {
        return;
    }
    let mut known: Vec<(Token, Token)> = Vec::new();
    chord.retain(|symbol| {
        let key = (symbol.pitch.clone(), symbol.position.clone());
        let new = !known.contains(&key);
        if new {
            known.push(key);
        }
        new
    });
}

/// The places of the symbols that a `chord` token joins, each group in the order given.
pub fn chord_indices(symbols: &[EncodedSymbol]) -> Vec<Vec<usize>> {
    let mut chords: Vec<Vec<usize>> = Vec::new();
    let mut is_in_chord = false;
    for (i, symbol) in symbols.iter().enumerate() {
        if symbol.rhythm == "chord" {
            is_in_chord = true;
            continue;
        }
        match chords.last_mut().filter(|_| is_in_chord) {
            Some(chord) => {
                chord.push(i);
                is_in_chord = false;
            }
            // Before the first symbol, homr goes on waiting for a chord.
            None => chords.push(vec![i]),
        }
    }
    chords
}

fn group_into_chords(symbols: &[EncodedSymbol]) -> Vec<Chord> {
    chord_indices(symbols).iter().map(|chord| chord.iter().map(|&i| symbols[i].clone()).collect()).collect()
}

fn flatten_chords(chords: Vec<Chord>) -> Vec<EncodedSymbol> {
    let mut result = Vec::new();
    for chord in chords {
        for (i, symbol) in chord.into_iter().enumerate() {
            if i > 0 {
                result.push(EncodedSymbol::new("chord"));
            }
            result.push(symbol);
        }
    }
    result
}

/// Each with the bar line at its end.
fn group_into_measures(chords: Vec<Chord>) -> Vec<Vec<Chord>> {
    let mut measures = vec![Vec::new()];
    for chord in chords {
        let ends = chord.first().is_some_and(|s| s.rhythm.contains("barline") || s.rhythm.contains("repeat"));
        measures.last_mut().unwrap().push(chord);
        if ends {
            measures.push(Vec::new());
        }
    }
    measures.retain(|m| !m.is_empty());
    measures
}

/// The sum of the shortest notes of each chord.
fn duration_of_measure(measure: &[Chord]) -> Fraction {
    let shortest = |chord: &Chord| {
        let lengths = chord.iter().filter(|s| is_note_or_rest(&s.rhythm)).map(|s| s.duration().fraction);
        lengths.filter(|&length| length > Fraction::ZERO).min().unwrap_or(Fraction::ZERO)
    };
    measure.iter().map(shortest).sum()
}

/// The transformer adds too many tuplets: they are removed in measures shorter than the typical one.
fn fix_over_eager_tuplets(chords: Vec<Chord>) -> Vec<Chord> {
    let mut measures = group_into_measures(chords);
    let durations: Vec<Fraction> = measures.iter().map(|m| duration_of_measure(m)).collect();
    let mut sorted = durations.clone();
    sorted.sort();
    let Some(&typical) = sorted.get(sorted.len() / 2) else { return Vec::new() };
    for (measure, duration) in measures.iter_mut().zip(durations) {
        if duration < typical {
            for symbol in measure.iter_mut().flatten() {
                *symbol = symbol.remove_tuplet();
            }
        }
    }
    measures.concat()
}

/// Decided for each line of the page, as a voice can go through single staffs and grand staffs.
fn only_keep_lower_staff_if_there_is_a_clef(chords: &mut [Chord]) {
    let mut has_lower_clef = false;
    let mut line_start = 0;
    for (i, chord) in chords.iter_mut().enumerate() {
        if chord.iter().any(|s| s.rhythm == "newline") {
            has_lower_clef = false;
            line_start = i + 1;
        }
        for symbol in chord {
            // The chord with the line's end comes before the start of the next line.
            let near_the_start = i < line_start + 5;
            has_lower_clef |=
                near_the_start && symbol.rhythm.starts_with("clef") && is_lower_position(&symbol.position);
            if !has_lower_clef {
                *symbol = symbol.to_upper_position();
            }
        }
    }
}

pub fn remove_duplicated_symbols(symbols: &[EncodedSymbol], cleanup_tuplets: bool) -> Vec<EncodedSymbol> {
    let mut chords = group_into_chords(symbols);
    if cleanup_tuplets {
        chords = fix_over_eager_tuplets(chords);
        only_keep_lower_staff_if_there_is_a_clef(&mut chords);
    }
    chords.iter_mut().for_each(remove_duplicated_pitches);
    remove_redundant_clefs_keys_and_time_signatures(&mut chords);
    flatten_chords(chords)
}

/// The groups of symbols that start together, each sorted. `keep_chord_symbol` keeps the tokens that join them, which
/// are then sorted too.
pub fn sort_token_chords(symbols: &[EncodedSymbol], keep_chord_symbol: bool) -> Vec<Chord> {
    let mut chords = group_into_chords(symbols);
    for chord in &mut chords {
        if keep_chord_symbol {
            chord.extend(vec![EncodedSymbol::new("chord"); chord.len() - 1]);
        }
        sort_symbols(chord);
    }
    chords
}
