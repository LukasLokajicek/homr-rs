//! homr/main.py: process_image and run_homr, with what homr-web's src/homr/processImage.ts adds to them: where the
//! lines of music are, how long the music is and where the time goes. Left out: the detection of titles.
use crate::layout::{count_measures, count_quarters, line_starts, lines_of, system_bounds, LineLayout};
use crate::model::{InputPredictions, Staff};
use crate::music_xml_generator::{generate_xml, last_time_signatures, TimeSignature};
use crate::numpy::median;
use crate::point_mapping::{chain, undo_crop, undo_resize, PointF, PointMapping};
use crate::relieur::process_concat;
use crate::segmentation::{segment_looking, tile_count};
use crate::spread::{find_fold, Cut, Fold};
use crate::staff_parsing::parse_staffs;
use crate::staff_relations::relate_staffs;
use crate::step_pictures::{self, StepPicture};
use crate::system_repair::repair_systems;
use crate::turn::{is_sideways, start_with_clefs, turn};
use crate::xml::Element;
use crate::*;
use homr_cv::transform_point;
use std::cell::Cell;

/// The steps of reading a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Straighten,
    Prepare,
    Segmentation,
    Staffs,
    Parsing,
    MusicXml,
}

/// Pages of which fewer percent of the staffs start with a clef are also looked at upside down.
const FEWEST_CLEFS: usize = 75;

/// The same for the staffs at the top of a page, which are looked at first. So few of them may miss a clef by chance.
const FEWEST_CLEFS_AT_TOP: usize = 50;
const FEWEST_STAFFS_AT_TOP: usize = 2;

/// The caller's side of a long reading. `()` has no clock and listens to nothing.
pub trait Monitor {
    /// The time in seconds, from any start.
    fn now(&self) -> f64 {
        0.0
    }

    /// Called before each part of a stage: the segmentation has one for each tile, the parsing one for each staff, the
    /// other stages have one. A straightened page on which no staffs are found is read again, straightened in another way
    /// or as given: the stages from `Straighten` on then come again.
    fn progress(&self, _stage: Stage, _done: usize, _total: usize) {}

    /// Whether `picture` is to be called.
    fn wants_pictures(&self) -> bool {
        false
    }

    /// Called before a picture is read, if it may be turned, and again if it turns out to be upside down: it is then turned
    /// clockwise by so many right angles. All places told about after that are those on the turned picture.
    fn turn(&self, _quarters: u8) {}

    /// Called before each of the two pages of an open book is read, the left one first. All stages then come for each.
    fn half(&self, _half: Half) {}

    /// Called after `Straighten`, if it changed the page, and after `Prepare`, `Segmentation` and `Staffs`.
    fn picture(&self, _picture: StepPicture) {}
}

impl Monitor for () {}

/// One of the two pages of an open book.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Half {
    pub is_right: bool,
    /// The upper and the lower end of the fold between the pages, as shares of the picture.
    pub fold: [[f64; 2]; 2],
}

/// Tells about a page cut out of a picture as if it was read from there.
struct CutOut<'a, M> {
    monitor: &'a M,
    /// Where it starts from the left, and its width, as shares of the picture.
    left: f64,
    width: f64,
}

impl<M> CutOut<'_, M> {
    fn across(&self, x: f64) -> f64 {
        self.left + x * self.width
    }
}

impl<M: Monitor> Monitor for CutOut<'_, M> {
    fn now(&self) -> f64 {
        self.monitor.now()
    }

    fn progress(&self, stage: Stage, done: usize, total: usize) {
        self.monitor.progress(stage, done, total);
    }

    fn wants_pictures(&self) -> bool {
        self.monitor.wants_pictures()
    }

    fn picture(&self, mut picture: StepPicture) {
        picture.corners = picture.corners.map(|corners| corners.map(|[x, y]| [self.across(x), y]));
        self.monitor.picture(picture);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ReadOptions {
    /// Turns pictures that lie on their side or upside down, reads the two pages of an open book one after the other, and straightens photos of pages first, by the edges of
    /// the paper or else by the staff lines. Without it, results are those of native homr.
    pub straighten: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions { straighten: true }
    }
}

/// What reading a page found, besides its MusicXML.
#[derive(Clone, Debug, Default)]
pub struct PageInfo {
    /// By how many right angles the picture was turned clockwise before it was read. All places below are on the turned one.
    pub turned: u8,
    /// Staffs found, two for each grand staff; 0 for a page without any, which is skipped.
    pub staves: usize,
    /// The median distance between staff lines, in pixels of the page as given; 0 without staffs.
    pub staff_space: f64,
    /// The fold, if the picture is one of an open book: its two pages were read one after the other.
    pub fold: Option<Fold>,
    /// The corners of the sheet in the page as given, if it was straightened. None for an open book.
    pub straightened: Option<Corners>,
    /// Whether the page was flattened by its staff lines instead.
    pub unbent: bool,
    /// Seconds each stage took; none for a page without staffs.
    pub seconds: Vec<(Stage, f64)>,
    /// Where each line of music is on the page as given, from top to bottom, page by page in an open book, with the measure that starts it.
    pub lines: Vec<LineLayout>,
    /// How long the music of this page and the pages before is, in quarter notes.
    pub quarters: f64,
}

/// Says when a stage starts, and measures it.
struct Stages<'a, M> {
    monitor: &'a M,
    /// Whether to stop at a page that seems to be upside down.
    upright: bool,
    started: f64,
    seconds: Vec<(Stage, f64)>,
}

impl<M: Monitor> Stages<'_, M> {
    fn start(&self, stage: Stage) {
        self.monitor.progress(stage, 0, 1);
    }

    fn show(&self, picture: impl FnOnce() -> StepPicture) {
        if self.monitor.wants_pictures() {
            self.monitor.picture(picture());
        }
    }

    /// The time since the last stage ended goes to this one, also if it is done again.
    fn end(&mut self, stage: Stage) {
        let now = self.monitor.now();
        let seconds = now - self.started;
        self.started = now;
        match self.seconds.iter_mut().find(|(before, _)| *before == stage) {
            Some((_, sum)) => *sum += seconds,
            None => self.seconds.push((stage, seconds)),
        }
    }
}

/// Networks that say how far a stage is: its parts are the tiles of the segmentation, or the staffs of the transformer.
struct Counted<'a, N, M> {
    networks: &'a N,
    monitor: &'a M,
    stage: Stage,
    done: Cell<usize>,
    total: usize,
}

impl<'a, N, M: Monitor> Counted<'a, N, M> {
    fn new(networks: &'a N, monitor: &'a M, stage: Stage, total: usize) -> Self {
        Counted { networks, monitor, stage, done: Cell::new(0), total }
    }

    fn next_part(&self) {
        self.monitor.progress(self.stage, self.done.replace(self.done.get() + 1), self.total);
    }
}

impl<N: Networks, M: Monitor> Networks for Counted<'_, N, M> {
    async fn run(&self, network: Network, inputs: Vec<(&'static str, Tensor)>) -> Result<Vec<Tensor>, Error> {
        if network == Network::Segmentation {
            self.next_part();
        }
        self.networks.run(network, inputs).await
    }

    async fn read_staff(&self, image: Tensor) -> Result<DecodedStaff, Error> {
        self.next_part();
        self.networks.read_staff(image).await
    }
}

/// Takes points of a prepared page back to the page as given. `to_photo` does so from the straightened page,
/// if it was straightened.
pub fn undo_prepare(prepared: &Prepared, to_photo: Option<PointMapping<'static>>) -> PointMapping<'static> {
    let size = (prepared.preprocessed.width, prepared.preprocessed.height);
    let mut steps: Vec<PointMapping> = vec![
        Box::new(undo_resize(prepared.cropped_size, size)),
        Box::new(undo_crop(prepared.top_left.x as f64, prepared.top_left.y as f64)),
    ];
    steps.extend(to_photo);
    chain(steps)
}

/// A page brought nearer to a scan.
struct Flat {
    image: Image,
    to_photo: PointMapping<'static>,
    corners: Option<Corners>,
}

/// Straightens a page by the edges of the paper.
fn by_edges(page: &Image) -> Option<Flat> {
    let Straightened { image, corners, to_photo } = straighten(page)?;
    let to_photo = Box::new(move |(x, y)| transform_point(&to_photo, x, y));
    Some(Flat { image, to_photo, corners: Some(corners) })
}

/// Flattens a page by its staff lines.
fn by_staff_lines(page: &Image) -> Option<Flat> {
    let Unbent { image, to_photo } = unbend(page)?;
    Some(Flat { image, to_photo: Box::new(move |point| to_photo.point_in_photo(point)), corners: None })
}

/// The median distance between staff lines on the page as given, measured in the middle of each staff.
fn staff_space(staffs: &[Staff], to_page: impl Fn(PointF) -> PointF) -> f64 {
    let space = |staff: &Staff| {
        let (x, y) = ((staff.min_x + staff.max_x) / 2.0, (staff.min_y + staff.max_y) / 2.0);
        let (a, b) = (to_page((x, y)), to_page((x, y + staff.average_unit_size)));
        (b.0 - a.0).hypot(b.1 - a.1)
    };
    median(&staffs.iter().map(space).collect::<Vec<_>>())
}

/// Reads one page given in BGR. `inherited` are the time signatures the page before ends in, one for each part; none
/// for the first page. Lines and quarters are counted from the start of this page.
pub async fn read_page(
    page: &Image,
    networks: &impl Networks,
    monitor: &impl Monitor,
    options: ReadOptions,
    inherited: &[Option<TimeSignature>],
) -> Result<(Element, PageInfo), Error> {
    read_facing(page, networks, monitor, options, inherited, false).await
}

/// Reads a page. With `upright` it fails with `UpsideDown` where most staffs start without a clef.
async fn read_facing(
    page: &Image,
    networks: &impl Networks,
    monitor: &impl Monitor,
    options: ReadOptions,
    inherited: &[Option<TimeSignature>],
    upright: bool,
) -> Result<(Element, PageInfo), Error> {
    let mut stages = Stages { monitor, upright, started: monitor.now(), seconds: Vec::new() };
    if options.straighten {
        // The shape found may be wrong, and the page may be read without it.
        for flatten in [by_edges, by_staff_lines] {
            stages.start(Stage::Straighten);
            let flat = flatten(page);
            if let Some(Flat { image, corners, .. }) = &flat {
                stages.show(|| step_pictures::straightened(image, *corners, page));
            }
            stages.end(Stage::Straighten);
            if flat.is_none() {
                continue;
            }
            match read_flattened(page, flat, networks, &mut stages, inherited).await {
                Err(Error::NoStaffs) => stages.end(Stage::Staffs),
                read => return read,
            }
        }
        // Says that what was made of the page so far is of no use.
        stages.start(Stage::Straighten);
    }
    read_flattened(page, None, networks, &mut stages, inherited).await
}

/// Reads a page from its flattened picture, or as it is without one.
async fn read_flattened<M: Monitor>(
    page: &Image,
    flat: Option<Flat>,
    networks: &impl Networks,
    stages: &mut Stages<'_, M>,
    inherited: &[Option<TimeSignature>],
) -> Result<(Element, PageInfo), Error> {
    let monitor = stages.monitor;
    stages.start(Stage::Prepare);
    let given = flat.as_ref().map_or(page, |f| &f.image);
    let given_size = (given.width, given.height);
    let prepared = prepare(given)?;
    let straightened = flat.as_ref().and_then(|f| f.corners);
    let unbent = flat.is_some() && straightened.is_none();
    let to_page = undo_prepare(&prepared, flat.map(|f| f.to_photo));
    stages.show(|| {
        let (right, bottom) = (prepared.preprocessed.width as f64, prepared.preprocessed.height as f64);
        let corners = [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)];
        let cropped = (prepared.cropped_size != given_size).then(|| corners.map(|corner| to_page(corner).into()));
        step_pictures::prepared(&prepared.preprocessed, cropped, page)
    });
    stages.end(Stage::Prepare);

    let Prepared { image, preprocessed, .. } = prepared;
    let tiles = tile_count(preprocessed.width, preprocessed.height);
    let counted = Counted::new(networks, monitor, Stage::Segmentation, tiles);
    let predictions = if stages.upright {
        segment_looking(&counted, image, preprocessed, starts_upright).await?
    } else {
        segment(&counted, image, preprocessed).await?
    };
    stages.show(|| step_pictures::segmented(&predictions));
    stages.end(Stage::Segmentation);

    stages.start(Stage::Staffs);
    let predictions = clean_predictions(predictions)?;
    let staffs = detect_single_staffs(&predictions)?;
    let clefs = start_with_clefs(&staffs, &predictions.clefs_keys);
    if stages.upright && clefs < FEWEST_CLEFS {
        return Err(Error::UpsideDown(clefs));
    }
    let space = staff_space(&staffs, &to_page);
    let systems = repair_systems(relate_staffs(networks, &predictions, staffs).await?)?;
    let gray = predictions.preprocessed;
    let staffs = || systems.iter().flat_map(|system| &system.staffs);
    stages.show(|| step_pictures::staffs(&systems, gray.width, gray.height));
    let staves = staffs().map(|staff| 1 + staff.is_grandstaff as usize).sum();
    stages.end(Stage::Staffs);

    let counted = Counted::new(networks, monitor, Stage::Parsing, staffs().count());
    let voices = parse_staffs(&systems, &gray, &counted, &to_page).await?;
    stages.end(Stage::Parsing);

    stages.start(Stage::MusicXml);
    let xml = generate_xml(&Default::default(), &voices, "", inherited)?;
    let bounds = system_bounds(&systems, &to_page, page.width, page.height);
    let lines = lines_of(&bounds, &line_starts(&xml), 0);
    let quarters = count_quarters(&xml, inherited);
    stages.end(Stage::MusicXml);

    let seconds = std::mem::take(&mut stages.seconds);
    Ok((
        xml,
        PageInfo { turned: 0, staves, staff_space: space, fold: None, straightened, unbent, seconds, lines, quarters },
    ))
}

/// Fails with `UpsideDown` where the staffs at the top of a page start without a clef, so that the rest need not be
/// segmented. Gives whether they were enough to tell.
fn starts_upright(top: InputPredictions) -> Result<bool, Error> {
    let found = clean_predictions(top).and_then(|top| Ok((detect_single_staffs(&top)?, top)));
    // Nothing to see yet, or a staff cut in two that makes no sense.
    let Ok((staffs, top)) = found else { return Ok(false) };
    if staffs.len() < FEWEST_STAFFS_AT_TOP {
        return Ok(false);
    }
    match start_with_clefs(&staffs, &top.clefs_keys) {
        clefs if clefs < FEWEST_CLEFS_AT_TOP => Err(Error::UpsideDown(clefs)),
        // In between, the next row may tell.
        clefs => Ok(clefs >= FEWEST_CLEFS),
    }
}

/// What was found on the pages of one picture, taken together: none, one, or the two of an open book.
fn join(pages: Vec<PageInfo>, fold: Option<Fold>) -> PageInfo {
    let count = pages.len().max(1) as f64;
    let mut all = PageInfo { fold, ..Default::default() };
    for page in pages {
        all.staves += page.staves;
        all.staff_space += page.staff_space / count;
        all.straightened = page.straightened.filter(|_| fold.is_none());
        all.unbent |= page.unbent;
        all.lines.extend(page.lines);
        for (stage, seconds) in page.seconds {
            match all.seconds.iter_mut().find(|(before, _)| *before == stage) {
                Some((_, sum)) => *sum += seconds,
                None => all.seconds.push((stage, seconds)),
            }
        }
    }
    all
}

/// A piece, read page by page.
#[derive(Default)]
pub struct Piece {
    options: ReadOptions,
    pages: Vec<Element>,
    /// The time signatures the last page ends in: the next one goes on in them.
    times: Vec<Option<TimeSignature>>,
    measures: usize,
    quarters: f64,
}

impl Piece {
    pub fn new(options: ReadOptions) -> Self {
        Piece { options, ..Default::default() }
    }

    /// Reads the next page, given in BGR, or the next two from a picture of an open book. A page without staffs is
    /// skipped. After an error the piece is as it was before this picture.
    pub async fn read(
        &mut self,
        page: &Image,
        networks: &impl Networks,
        monitor: &impl Monitor,
    ) -> Result<PageInfo, Error> {
        if !self.options.straighten {
            return self.read_turned(page, networks, monitor, false).await;
        }
        let started = monitor.now();
        monitor.progress(Stage::Straighten, 0, 1);
        let first = is_sideways(page) as u8;
        let looked_for = monitor.now() - started;
        // Staff lines look the same upside down.
        let mut clefs = [0; 2];
        let mut read = None;
        for (i, clefs) in clefs.iter_mut().enumerate() {
            match self.read_at(page, first + 2 * i as u8, networks, monitor, true).await {
                Err(Error::UpsideDown(found)) => *clefs = found,
                result => {
                    read = Some(result);
                    break;
                }
            }
        }
        let read = match read {
            Some(read) => read,
            // Clefs are hard to see on this page: the better one of both.
            None => self.read_at(page, first + 2 * (clefs[1] > clefs[0]) as u8, networks, monitor, false).await,
        };
        let mut info = read?;
        if let Some((_, seconds)) = info.seconds.iter_mut().find(|(stage, _)| *stage == Stage::Straighten) {
            *seconds += looked_for;
        }
        Ok(info)
    }

    /// Reads a picture after turning it clockwise by so many right angles.
    async fn read_at(
        &mut self,
        page: &Image,
        quarters: u8,
        networks: &impl Networks,
        monitor: &impl Monitor,
        upright: bool,
    ) -> Result<PageInfo, Error> {
        monitor.turn(quarters);
        let info = if quarters == 0 {
            self.read_turned(page, networks, monitor, upright).await?
        } else {
            self.read_turned(&turn(page, quarters), networks, monitor, upright).await?
        };
        Ok(PageInfo { turned: quarters, ..info })
    }

    async fn read_turned(
        &mut self,
        page: &Image,
        networks: &impl Networks,
        monitor: &impl Monitor,
        upright: bool,
    ) -> Result<PageInfo, Error> {
        let started = monitor.now();
        let fold = if self.options.straighten {
            monitor.progress(Stage::Straighten, 0, 1);
            find_fold(page)
        } else {
            None
        };
        let looked_for = monitor.now() - started;
        let mut read = Vec::new();
        match fold {
            None => match read_facing(page, networks, monitor, self.options, &self.times, upright).await {
                Err(Error::NoStaffs) => {}
                result => read.push(result?),
            },
            Some(fold) => {
                for is_right in [false, true] {
                    monitor.half(Half { is_right, fold: fold.shares(page.width) });
                    let Cut { image, left } = fold.cut(page, is_right);
                    let share = |x: usize| x as f64 / page.width as f64;
                    let cut_out = CutOut { monitor, left: share(left), width: share(image.width) };
                    let times = read.last().map(|(xml, _)| last_time_signatures(xml));
                    let times = times.as_ref().unwrap_or(&self.times);
                    // The first page with staffs tells for both.
                    let upright = upright && read.is_empty();
                    match read_facing(&image, networks, &cut_out, self.options, times, upright).await {
                        Err(Error::NoStaffs) => {}
                        result => {
                            let (xml, mut info) = result?;
                            for LineLayout { bounds, .. } in &mut info.lines {
                                (bounds.left, bounds.right) =
                                    (cut_out.across(bounds.left), cut_out.across(bounds.right));
                            }
                            read.push((xml, info));
                        }
                    }
                }
            }
        }
        // From here on nothing fails.
        let infos: Vec<PageInfo> = read.into_iter().map(|(xml, info)| self.add(xml, info)).collect();
        let mut info = join(infos, fold);
        info.quarters = self.quarters;
        if let Some((_, seconds)) = info.seconds.iter_mut().find(|(stage, _)| *stage == Stage::Straighten) {
            *seconds += looked_for;
        }
        Ok(info)
    }

    /// Adds a page that was read. Its lines are then counted from the start of the piece.
    fn add(&mut self, xml: Element, mut info: PageInfo) -> PageInfo {
        info.lines.iter_mut().for_each(|line| line.measure += self.measures);
        self.measures += count_measures(&xml);
        self.quarters += info.quarters;
        self.times = last_time_signatures(&xml);
        self.pages.push(xml);
        info
    }

    /// The MusicXML of all pages; fails if none has staffs.
    pub fn finish(mut self) -> Result<Element, Error> {
        match self.pages.len() {
            // As homr leaves it: joining would remove the places of the symbols.
            1 => Ok(self.pages.remove(0)),
            _ => process_concat(&self.pages),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Bounds;

    #[test]
    fn a_page_cut_out_is_told_about_as_part_of_the_picture() {
        #[derive(Default)]
        struct Last(std::cell::RefCell<Option<StepPicture>>);
        impl Monitor for Last {
            fn picture(&self, picture: StepPicture) {
                self.0.replace(Some(picture));
            }
        }
        let last = Last::default();
        let corners = Some([[0.0, 0.1], [1.0, 0.1], [1.0, 0.9], [0.5, 0.9]]);
        let picture = StepPicture { stage: Stage::Straighten, image: None, corners, staffs: Vec::new() };
        CutOut { monitor: &last, left: 0.5, width: 0.4 }.picture(picture);
        let seen = last.0.take().unwrap().corners.unwrap();
        let expected = [[0.5, 0.1], [0.9, 0.1], [0.9, 0.9], [0.7, 0.9]];
        assert!(seen.iter().flatten().zip(expected.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-9), "{seen:?}");
    }

    #[test]
    fn both_pages_of_a_book_are_taken_together() {
        let line = |measure| LineLayout { measure, bounds: Bounds { top: 0.1, bottom: 0.2, left: 0.0, right: 0.4 } };
        let page = |staves, space, measure| PageInfo {
            staves,
            staff_space: space,
            straightened: Some([[0.0; 2]; 4]),
            seconds: vec![(Stage::Staffs, 2.0)],
            lines: vec![line(measure)],
            ..Default::default()
        };
        let fold = Fold { top: 5.0, bottom: 6.0 };
        let both = join(vec![page(2, 10.0, 0), page(4, 12.0, 7)], Some(fold));
        assert_eq!((both.staves, both.staff_space, both.straightened, both.fold), (6, 11.0, None, Some(fold)));
        assert_eq!((both.seconds, both.lines), (vec![(Stage::Staffs, 4.0)], vec![line(0), line(7)]));
        assert!(join(vec![page(2, 10.0, 0)], None).straightened.is_some());
    }
}
