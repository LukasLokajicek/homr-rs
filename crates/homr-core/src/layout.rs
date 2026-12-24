//! homr-web's src/homr/layout.ts, not in homr: where the lines of music and the headings of a page are, and how long
//! its music is.
use crate::model::MultiStaff;
use crate::music_xml_generator::TimeSignature;
use crate::point_mapping::PointF;
use crate::xml::Element;
use crate::Image;

/// A place on a page, as shares of the page from its top left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

/// A line of music with the first measure on it, counted from 0 through the whole piece, as in its MusicXML.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineLayout {
    pub measure: usize,
    pub bounds: Bounds,
}

fn measures_of(page: &Element) -> impl Iterator<Item = &Element> {
    page.find("part").into_iter().flat_map(|part| part.find_all("measure"))
}

/// How many measures the first part of a page has.
pub fn count_measures(page: &Element) -> usize {
    measures_of(page).count()
}

/// The length of a measure in quarter notes, if the time signature makes sense.
fn quarters_of(beats: &str, beat_type: &str) -> Option<f64> {
    let number = |text: &str| text.trim().parse::<f64>().ok();
    let quarters = number(beats)? * 4.0 / number(beat_type)?;
    (quarters.is_finite() && quarters != 0.0).then_some(quarters)
}

/// How long the first part of a page is, in quarter notes, from its time signatures: enough to tell how long a piece is
/// before all of it has been read. `carried` is what the page before ended in; 4/4 when nothing is known.
pub fn count_quarters(page: &Element, carried: &[Option<TimeSignature>]) -> f64 {
    let carried = carried.first().and_then(Option::as_ref);
    let mut quarters = carried.and_then(|(beats, beat_type)| quarters_of(beats, beat_type)).unwrap_or(4.0);
    let mut total = 0.0;
    for measure in measures_of(page) {
        if let Some(time) = measure.find("attributes").and_then(|a| a.find("time")) {
            quarters = quarters_of(time.find_text("beats"), time.find_text("beat-type")).unwrap_or(quarters);
        }
        total += quarters;
    }
    total
}

/// The measures of the first part where a line starts, counted from 0 on the page. The first line starts at 0, also on
/// a page without measures.
pub fn line_starts(page: &Element) -> Vec<usize> {
    let is_start = |p: &Element| p.get("new-system") == Some("yes") || p.get("new-page") == Some("yes");
    let later = measures_of(page).enumerate().skip(1).filter(|(_, measure)| measure.find_all("print").any(is_start));
    std::iter::once(0).chain(later.map(|(i, _)| i)).collect()
}

/// The lowest and the highest value.
fn range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| (low.min(v), high.max(v)))
}

/// The edges of a staff are followed in this many steps.
const EDGE_STEPS: usize = 32;

/// Where the top staff of each system is on a page of `width` times `height`. `to_page` maps from the picture the
/// staffs were found in to the page as given.
pub fn system_bounds(
    systems: &[MultiStaff],
    to_page: impl Fn(PointF) -> PointF,
    width: usize,
    height: usize,
) -> Vec<Bounds> {
    let bounds = |system: &MultiStaff| {
        let staff = system.staffs.first()?;
        // All along the staff: on the photo of a page that was flattened, it may be tilted or bent.
        let across = (0..=EDGE_STEPS).map(|i| staff.min_x + (staff.max_x - staff.min_x) * i as f64 / EDGE_STEPS as f64);
        let edge: Vec<PointF> = across.flat_map(|x| [(x, staff.min_y), (x, staff.max_y)]).map(&to_page).collect();
        let (left, right) = range(edge.iter().map(|p| p.0));
        let (top, bottom) = range(edge.iter().map(|p| p.1));
        let (width, height) = (width as f64, height as f64);
        Some(Bounds { top: top / height, bottom: bottom / height, left: left / width, right: right / width })
    };
    systems.iter().filter_map(bounds).collect()
}

/// The lines of a page, from top to bottom, each with the first measure on it: `bounds` are of the top staff of each
/// line, and `offset` is how many measures the pages before have. Where the two disagree, the lines they share are
/// kept.
pub fn lines_of(bounds: &[Bounds], starts: &[usize], offset: usize) -> Vec<LineLayout> {
    let mut sorted = bounds.to_vec();
    sorted.sort_by(|a, b| a.top.total_cmp(&b.top));
    sorted.into_iter().zip(starts).map(|(bounds, start)| LineLayout { measure: start + offset, bounds }).collect()
}

/// A piece of a PDF's text as PDF.js's getTextContent gives it, in points from the bottom left of the page.
#[derive(Clone, Debug)]
pub struct PdfText {
    pub text: String,
    pub transform: [f64; 6],
    pub width: f64,
}

/// How a PDF page is drawn: PDF.js's PageViewport.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub width: f64,
    pub height: f64,
    pub scale: f64,
    pub transform: [f64; 6],
}

/// A piece of a PDF's text, with its place as shares of the page from its top left.
#[derive(Clone, Debug, PartialEq)]
pub struct TextItem {
    pub text: String,
    pub left: f64,
    pub top: f64,
    pub width: f64,
    pub height: f64,
}

/// The words on a PDF page, without empty ones.
pub fn text_items_of(items: &[PdfText], viewport: &Viewport) -> Vec<TextItem> {
    let view = viewport.transform;
    let place = |item: &PdfText| {
        let text = item.text.trim();
        let [_, _, c, d, x, y] = item.transform;
        let height = c.hypot(d) * viewport.scale;
        (!text.is_empty()).then(|| TextItem {
            text: text.to_string(),
            left: (x * view[0] + y * view[2] + view[4]) / viewport.width,
            top: (x * view[1] + y * view[3] + view[5] - height) / viewport.height,
            width: item.width * viewport.scale / viewport.width,
            height: height / viewport.height,
        })
    };
    items.iter().filter_map(place).collect()
}

/// The part of a picture page above a line of music, where its heading would be printed, for text recognition.
#[derive(Clone, Debug, PartialEq)]
pub struct Strip {
    /// The measure that starts the line below.
    pub measure: usize,
    /// Where the strip is, as shares of the page from its top. It spans the whole width.
    pub top: f64,
    pub bottom: f64,
    pub width: usize,
    pub height: usize,
    /// RGBA, as ImageData has it.
    pub data: Vec<u8>,
}

/// A line that starts this much further in than the usual line of its page, in page widths, is indented.
const INDENT: f64 = 0.01;
/// A line with this much more space above it than usual, in stave heights, may start something new.
const MORE_SPACE: f64 = 0.5;
/// Text recognition reads headings well at this width; wider strips take longer for nothing.
const WIDEST: usize = 2000;

fn middle(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// JavaScript's Math.round: halves go up.
fn round(value: f64) -> i64 {
    let floor = value.floor();
    floor as i64 + (value - floor >= 0.5) as i64
}

/// The strips above the lines of a page where a title or a heading may be: above the first line, an indented line and a
/// line with more space above it than the others. Each runs from the line above, or the top of the page.
pub fn strips_of(image: &Image, lines: &[LineLayout]) -> Vec<Strip> {
    let usual_left = middle(lines.iter().map(|line| line.bounds.left).collect());
    let usual_gap = middle(lines.windows(2).map(|w| w[1].bounds.top - w[0].bounds.bottom).collect());
    let mut strips = Vec::new();
    for (i, LineLayout { measure, bounds }) in lines.iter().enumerate() {
        let top = if i == 0 { 0.0 } else { lines[i - 1].bounds.bottom };
        let more_space = MORE_SPACE * (bounds.bottom - bounds.top);
        let is_apart = lines.len() > 2 && bounds.top - top - usual_gap >= more_space;
        if i == 0 || is_apart || bounds.left - usual_left > INDENT {
            strips.extend(strip(image, *measure, top, bounds.top));
        }
    }
    strips
}

/// None if there is no room between `top` and `bottom`. Where they reach beyond the page, the strip is black.
fn strip(image: &Image, measure: usize, top: f64, bottom: f64) -> Option<Strip> {
    let (from, to) = (round(top * image.height as f64), round(bottom * image.height as f64));
    if to <= from {
        return None;
    }
    let step = image.width.div_ceil(WIDEST).max(1);
    let (width, height) = (image.width.div_ceil(step), ((to - from) as usize).div_ceil(step));
    let mut data = Vec::with_capacity(width * height * 4);
    for y in (from..to).step_by(step) {
        let row = usize::try_from(y).ok().filter(|&y| y < image.height).map(|y| image.row(y));
        for x in (0..image.width).step_by(step) {
            let at = x * image.channels;
            // BGR to RGB; a gray picture has one channel.
            let [r, g, b] = match row {
                Some(row) if image.channels == 3 => [row[at + 2], row[at + 1], row[at]],
                Some(row) => [row[at]; 3],
                None => [0; 3],
            };
            data.extend([r, g, b, 255]);
        }
    }
    Some(Strip { measure, top, bottom, width, height, data })
}
