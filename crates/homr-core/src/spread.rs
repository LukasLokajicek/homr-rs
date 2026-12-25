//! Finds the fold between the two pages of an open book, so that each can be read on its own. Not in homr.
//!
//! The staff lines of two pages leave a gap between them near the middle, and both sides of it have the proportions of
//! a page. In the gap the fold is a dark line between two lighter margins, though in good light it may not be seen.
use crate::numpy::median;
use crate::prepare::target_size;
use crate::unbend::{find_pieces, Piece, COLUMN_STEP, FEWEST_PIECES, NARROWEST};
use homr_cv::*;

/// The fold leans by this much from upright at most, beside what the staff lines are tilted, and the step between the
/// slopes tried. As the change of x with y.
const LEAN: f64 = 0.12;
const LEAN_STEP: f64 = 0.02;
/// The most the lines may be tilted in all.
const LARGEST_TILT: f64 = 0.35;
/// The gap takes at least this share of the width of the music.
const LEAST_GAP: f64 = 0.03;
/// It is not within this share of the width of the music from its sides.
const MIDDLE: f64 = 0.3;
/// The width of the music on a page as a share of its height.
const PROPORTIONS: (f64, f64) = (0.3, 1.6);
/// The fold is darker than the paper on both sides by this share.
const CLEAR: f64 = 0.04;

/// The line between two pages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fold {
    /// Where it meets the top and the bottom of the picture: the x there, in pixels.
    pub top: f64,
    pub bottom: f64,
}

/// A page of a spread, cut out.
pub struct Cut {
    pub image: Image,
    /// Where it starts from the left of the picture.
    pub left: usize,
}

impl Fold {
    /// Its ends as shares of the picture, from the top.
    pub fn shares(&self, width: usize) -> [[f64; 2]; 2] {
        [[self.top / width as f64, 0.0], [self.bottom / width as f64, 1.0]]
    }

    /// Cuts out the page to the left or to the right. What is beyond the fold gets the colour of the paper.
    pub fn cut(&self, spread: &Image, right: bool) -> Cut {
        let (width, height) = (spread.width as f64, spread.height as f64);
        let at = |y: usize| (self.top + (self.bottom - self.top) * (y as f64 + 0.5) / height).clamp(1.0, width - 1.0);
        let ends = [at(0), at(spread.height - 1)];
        let (from, to) = if right {
            (ends[0].min(ends[1]) as usize, spread.width)
        } else {
            (0, ends[0].max(ends[1]).ceil() as usize)
        };
        let part = Rect { x: from as i32, y: 0, width: (to - from) as i32, height: spread.height as i32 };
        let mut image = spread.crop(part);
        let paper = paper_colour(&image);
        let (stride, channels) = (image.stride(), image.channels);
        for (y, row) in image.data.chunks_exact_mut(stride).enumerate() {
            let fold = (at(y).round() as usize - from) * channels;
            let beyond = if right { &mut row[..fold] } else { &mut row[fold..] };
            beyond.chunks_exact_mut(channels).for_each(|pixel| pixel.copy_from_slice(&paper[..channels]));
        }
        Cut { image, left: from }
    }
}

/// The usual colour in the middle of a page. Most of a page is paper.
fn paper_colour(page: &Image) -> [u8; 3] {
    let mut colour = [0; 3];
    for (channel, colour) in colour.iter_mut().enumerate().take(page.channels) {
        let mut values = Vec::new();
        for y in (page.height / 3..page.height * 2 / 3).step_by(9) {
            let row = page.row(y);
            values.extend((page.width / 4..page.width * 3 / 4).step_by(9).map(|x| row[x * page.channels + channel]));
        }
        values.sort_unstable();
        *colour = values.get(values.len() / 2).copied().unwrap_or(255);
    }
    colour
}

/// A gap between the staff lines of two pages, for one slope of the fold.
struct Gap {
    /// How far the fold leans: the change of x with y.
    lean: f64,
    /// The columns it starts and ends at.
    columns: (i32, i32),
    /// The first and the last column with staff lines.
    music: (i32, i32),
}

impl Gap {
    fn size(&self) -> i32 {
        self.columns.1 - self.columns.0
    }
}

/// Points turned by a slope around the middle of the picture: how far they are across and down the page.
struct Turned {
    lean: f64,
    middle: (f64, f64),
}

impl Turned {
    fn across(&self, x: f64, y: f64) -> f64 {
        x - self.lean * (y - self.middle.1)
    }

    fn down(&self, x: f64, y: f64) -> f64 {
        y + self.lean * (x - self.middle.0)
    }
}

/// The widest gap near the middle for a fold with this slope.
fn widest_gap(pieces: &[Piece], turned: &Turned) -> Option<Gap> {
    let column = |p: &Piece| (turned.across(p.x, p.y) / COLUMN_STEP as f64).round() as i32;
    let first = pieces.iter().map(column).min()?;
    let last = pieces.iter().map(column).max()?;
    let mut counts = vec![0usize; (last - first + 1) as usize];
    pieces.iter().for_each(|p| counts[(column(p) - first) as usize] += 1);
    let mut sorted = counts.clone();
    sorted.sort_unstable();
    // Of a column of the fuller page.
    let usual = sorted[sorted.len() * 4 / 5];
    // Without what is beside the pages, such as the grain of a table.
    let from = counts.iter().position(|&n| n * 6 > usual)?;
    let to = counts.iter().rposition(|&n| n * 6 > usual)? + 1;
    let beside = ((to - from) as f64 * MIDDLE) as usize;
    let mut best = (0, 0);
    let mut start = from + beside;
    for (i, &count) in counts.iter().enumerate().take(to - beside).skip(from + beside) {
        // A few pieces between the pages may be letters or the fold itself.
        if count * 8 >= usual {
            start = i + 1;
        } else if i + 1 - start > best.1 - best.0 {
            best = (start, i + 1);
        }
    }
    let at = |i: usize| first + i as i32;
    (best.1 > best.0).then(|| Gap { lean: turned.lean, columns: (at(best.0), at(best.1)), music: (at(from), at(to)) })
}

/// Whether the music on both sides of a gap has the proportions of a page.
fn are_pages(gap: &Gap, height: f64) -> bool {
    [(gap.music.0, gap.columns.0), (gap.columns.1, gap.music.1)].iter().all(|(from, to)| {
        let width = ((to - from) * COLUMN_STEP as i32) as f64;
        (PROPORTIONS.0..=PROPORTIONS.1).contains(&(width / height))
    })
}

/// The darkest place in a gap, across the page, and how much darker than the lighter margins on both sides it is.
fn darkest(gray: &Image, gap: &Gap, turned: &Turned, rows: (f64, f64)) -> (f64, f64) {
    let step = COLUMN_STEP as i32;
    let from = gap.columns.0 * step;
    let across = from..gap.columns.1 * step;
    // The usual brightness along the fold, for each place it may be at.
    let usual: Vec<f64> = across
        .map(|x| {
            let mut seen = [0usize; 256];
            let mut count = 0;
            // As far as the music reaches at this side of the page.
            let start = rows.0 - turned.lean * (x as f64 - turned.middle.0);
            for i in 0..(rows.1 - rows.0) as usize {
                let y = start + i as f64;
                let column = (x as f64 + turned.lean * (y - turned.middle.1)).round();
                if y >= 0.0 && y < gray.height as f64 && column >= 0.0 && column < gray.width as f64 {
                    seen[gray.data[y as usize * gray.width + column as usize] as usize] += 1;
                    count += 1;
                }
            }
            let mut below = 0;
            seen.iter().position(|n| (below += n, below * 2 >= count).1).unwrap_or(0) as f64
        })
        .collect();
    let smooth: Vec<f64> = (0..usual.len())
        .map(|i| {
            let near = &usual[i.saturating_sub(2)..(i + 3).min(usual.len())];
            near.iter().sum::<f64>() / near.len() as f64
        })
        .collect();
    let darkest = (3..smooth.len() - 3).min_by(|&a, &b| smooth[a].total_cmp(&smooth[b])).unwrap();
    let lightest = |part: &[f64]| part.iter().copied().fold(1.0, f64::max);
    let margins = lightest(&smooth[..darkest]).min(lightest(&smooth[darkest + 1..]));
    ((from + darkest as i32) as f64, 1.0 - smooth[darkest] / margins)
}

/// The slope of the staff lines: the mean of both sides, which are bent in opposite ways in a book.
fn tilt(pieces: &[Piece], middle: f64) -> f64 {
    let side = |right: bool| {
        let slopes: Vec<f64> = pieces.iter().filter(|p| (p.x > middle) == right).map(|p| p.slope).collect();
        if slopes.is_empty() {
            0.0
        } else {
            median(&slopes)
        }
    };
    ((side(false) + side(true)) / 2.0).clamp(-LARGEST_TILT, LARGEST_TILT)
}

/// The fold of an open book in a picture in BGR; None for a single page.
pub fn find_fold(page: &Image) -> Option<Fold> {
    let (width, height) = target_size(page.width, page.height);
    if page.width < NARROWEST || !(width / 4..=width * 4).contains(&height) {
        return None;
    }
    let gray = resample_bicubic(&bgr_to_gray(page), width, height);
    let pieces = find_pieces(&gray);
    if pieces.len() < FEWEST_PIECES {
        return None;
    }
    let middle = (width as f64 / 2.0, height as f64 / 2.0);
    // A page turned to one side: its lines fall to the right, and its fold leans to the left.
    let upright = -tilt(&pieces, middle.0);
    let steps = (LEAN / LEAN_STEP).round() as i32;
    let turned = |lean: f64| Turned { lean, middle };
    let gaps: Vec<Gap> = (-steps..=steps)
        .filter_map(|i| on_its_own(|| widest_gap(&pieces, &turned(upright + i as f64 * LEAN_STEP))))
        .collect();
    let widest = gaps.iter().max_by_key(|gap| gap.size())?;
    let least = ((widest.music.1 - widest.music.0) as f64 * LEAST_GAP).max(2.0);
    let widest = widest.size();
    if (widest as f64) < least {
        return None;
    }

    struct Found {
        gap: Gap,
        x: f64,
        clear: f64,
    }
    let mut found = Vec::new();
    for gap in gaps.into_iter().filter(|gap| gap.size() * 10 >= widest * 7) {
        let turned = turned(gap.lean);
        let mut down: Vec<f64> = pieces.iter().map(|p| turned.down(p.x, p.y)).collect();
        down.sort_unstable_by(f64::total_cmp);
        let few = down.len() / 100;
        let rows = (down[few], down[down.len() - 1 - few]);
        if are_pages(&gap, rows.1 - rows.0) {
            let (x, clear) = on_its_own(|| darkest(&gray, &gap, &turned, rows));
            found.push(Found { gap, x, clear });
        }
    }
    let clearest = found.iter().max_by(|a, b| a.clear.total_cmp(&b.clear))?;
    let (x, lean) = if clearest.clear > CLEAR {
        (clearest.x, clearest.gap.lean)
    } else {
        // Not to be seen: the middle of the gap, with the middle one of the slopes for which it is about widest.
        let widest = found.iter().map(|f| f.gap.size()).max()?;
        let wide: Vec<&Found> = found.iter().filter(|f| f.gap.size() * 20 >= widest * 19).collect();
        let gap = &wide[wide.len() / 2].gap;
        ((gap.columns.0 + gap.columns.1) as f64 / 2.0 * COLUMN_STEP as f64, gap.lean)
    };
    let scale = page.width as f64 / width as f64;
    let at = |y: f64| (x + lean * (y - middle.1)) * scale;
    let fold = Fold { top: at(0.0), bottom: at(height as f64) };
    let inside = |x: f64| x > 0.0 && x < page.width as f64;
    (inside(fold.top) && inside(fold.bottom)).then_some(fold)
}
