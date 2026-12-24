//! homr/model.py. Left out: drawing for debugging, and what homr defines but never makes (accidentals, rests and clefs
//! found by the segmentation, dots, beams and flags of notes), or uses only for its file of staff positions.
use crate::bounding_boxes::{AngledBoundingBox, BoundingEllipse, RotatedBoundingBox};
use crate::constants::{MAX_NUMBER_OF_LEDGER_LINES, NUMBER_OF_LINES_ON_A_STAFF, STAFF_POSITION_TOLERANCE};
use crate::numpy::{mean, median};
use crate::point_mapping::PointF;
use crate::Error;
use homr_cv::Image;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The page and what the segmentation found on it, all of the same size. The masks are 0 and 1.
#[derive(Clone, Debug)]
pub struct InputPredictions {
    pub original: Image,
    pub preprocessed: Image,
    pub notehead: Image,
    pub symbols: Image,
    pub staff: Image,
    pub clefs_keys: Image,
    pub stems_rest: Image,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemDirection {
    Up,
    Down,
}

#[derive(Clone, Debug)]
pub struct Note {
    pub center: PointF,
    pub notehead: BoundingEllipse,
    /// Counted in half unit sizes, from the space below the lowest ledger line of a staff.
    pub position: i32,
    pub stem: Option<RotatedBoundingBox>,
    pub stem_direction: Option<StemDirection>,
}

impl Note {
    pub fn new(
        notehead: BoundingEllipse,
        position: i32,
        stem: Option<RotatedBoundingBox>,
        stem_direction: Option<StemDirection>,
    ) -> Self {
        Note { center: notehead.center(), notehead, position, stem, stem_direction }
    }
}

#[derive(Clone, Debug)]
pub struct BarLine {
    /// On the middle line of the staff.
    pub center: PointF,
    pub bounds: RotatedBoundingBox,
}

/// homr's symbols know where they are twice: `center` follows the staff through its transformations, the box stays in
/// the coordinates of the page.
#[derive(Clone, Debug)]
pub enum SymbolOnStaff {
    Note(Note),
    BarLine(BarLine),
}

impl SymbolOnStaff {
    pub fn center(&self) -> PointF {
        match self {
            SymbolOnStaff::Note(note) => note.center,
            SymbolOnStaff::BarLine(bar_line) => bar_line.center,
        }
    }

    pub fn transform_coordinates(&self, transformation: impl Fn(PointF) -> PointF) -> Self {
        let mut copy = self.clone();
        match &mut copy {
            SymbolOnStaff::Note(note) => note.center = transformation(note.center),
            SymbolOnStaff::BarLine(bar_line) => bar_line.center = transformation(bar_line.center),
        }
        copy
    }
}

/// The lines of a staff at one x, from the top down.
#[derive(Clone, Debug, PartialEq)]
pub struct StaffPoint {
    pub x: f64,
    pub y: Vec<f64>,
    /// In degrees.
    pub angle: f64,
    /// The mean distance of two lines.
    pub average_unit_size: f64,
}

impl StaffPoint {
    /// `y` must have 5 lines, or 10 for a grand staff.
    pub fn new(x: f64, y: Vec<f64>, angle: f64) -> Result<Self, Error> {
        if !y.len().is_multiple_of(NUMBER_OF_LINES_ON_A_STAFF) {
            return Err(Error::Unreadable("A staff must consist of 5, 10, ... lines".into()));
        }
        Ok(StaffPoint::of_whole_staffs(x, y, angle))
    }

    fn of_whole_staffs(x: f64, y: Vec<f64>, angle: f64) -> Self {
        let distances: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
        StaffPoint { x, y, angle, average_unit_size: mean(&distances) }
    }

    fn merge(&self, other: &StaffPoint) -> Result<StaffPoint, Error> {
        if (self.x - other.x).abs() > 1e-3 {
            return Err(Error::Unreadable("Can't merge points at different positions".into()));
        }
        let mut y = [&self.y[..], &other.y].concat();
        y.sort_by(f64::total_cmp);
        Ok(StaffPoint::of_whole_staffs(self.x, y, (self.angle + other.angle) / 2.0))
    }

    /// See `Note::position`.
    pub fn find_position_in_unit_sizes(&self, of: &AngledBoundingBox) -> i32 {
        let y = of.center().1;
        let (closest, distance) = self
            .y
            .iter()
            .map(|line| line - y)
            .enumerate()
            .fold((0, f64::INFINITY), |best, new| if new.1.abs() < best.1.abs() { new } else { best });
        let distance_in_unit_sizes = (2.0 * distance / self.average_unit_size).round_ties_even() as i32;
        (2 * (self.y.len() - closest) as i32 - 1).saturating_add(distance_in_unit_sizes)
    }

    pub fn transform_coordinates(&self, transformation: impl Fn(PointF) -> PointF) -> StaffPoint {
        let (x, y): (Vec<f64>, Vec<f64>) = self.y.iter().map(|&y| transformation((self.x, y))).unzip();
        StaffPoint::of_whole_staffs(mean(&x), y, self.angle)
    }
}

/// A staff, or the two of a grand staff.
#[derive(Clone, Debug)]
pub struct Staff {
    /// From left to right, never empty. The sizes below are worked out from it: make a new staff to change it.
    pub grid: Vec<StaffPoint>,
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub average_unit_size: f64,
    pub symbols: Vec<SymbolOnStaff>,
    pub is_grandstaff: bool,
}

impl Staff {
    /// A staff without symbols. homr fails without any point.
    pub fn new(grid: Vec<StaffPoint>) -> Result<Self, Error> {
        if grid.is_empty() || grid.iter().any(|p| p.y.is_empty()) {
            return Err(Error::Unreadable("A staff has no points".into()));
        }
        let ys = || grid.iter().flat_map(|p| p.y.iter().copied());
        let unit_sizes: Vec<f64> = grid.iter().map(|p| p.average_unit_size).collect();
        Ok(Staff {
            min_x: grid[0].x,
            max_x: grid[grid.len() - 1].x,
            min_y: ys().fold(f64::INFINITY, f64::min),
            max_y: ys().fold(f64::NEG_INFINITY, f64::max),
            average_unit_size: median(&unit_sizes),
            symbols: Vec::new(),
            is_grandstaff: false,
            grid,
        })
    }

    /// Whether the center of a box is on the staff or its ledger lines.
    pub fn is_on_staff_zone(&self, item: &AngledBoundingBox) -> bool {
        let (x, y) = item.center();
        let tolerance = MAX_NUMBER_OF_LEDGER_LINES as f64 * self.average_unit_size;
        self.get_at(x).is_some_and(|p| y <= p.y[p.y.len() - 1] + tolerance && y >= p.y[0] - tolerance)
    }

    /// A grand staff, where both staffs have points. Fails if there is no such place.
    pub fn merge(&self, other: &Staff) -> Result<Staff, Error> {
        // Of points that round to the same x the last one counts.
        let by_x = |staff: &Staff| -> BTreeMap<i64, StaffPoint> {
            staff.grid.iter().map(|p| (p.x.round_ties_even() as i64, p.clone())).collect()
        };
        let others = by_x(other);
        let both = by_x(self).into_iter().filter_map(|(x, p)| others.get(&x).map(|o| p.merge(o)));
        let mut result = Staff::new(both.collect::<Result<_, _>>()?)?;
        result.symbols = [&self.symbols[..], &other.symbols].concat();
        result.is_grandstaff = true;
        Ok(result)
    }

    /// The reverse of `merge`: the upper and the lower staff of a grand staff.
    pub fn split(&self) -> Option<(Staff, Staff)> {
        const LINES: usize = NUMBER_OF_LINES_ON_A_STAFF;
        let grid: Vec<&StaffPoint> = self.grid.iter().filter(|p| p.y.len() == 2 * LINES).collect();
        let part = |lines: std::ops::Range<usize>| {
            let points = grid.iter().map(|p| StaffPoint::of_whole_staffs(p.x, p.y[lines.clone()].to_vec(), p.angle));
            Staff::new(points.collect()).ok()
        };
        let (mut upper, mut lower) = (part(0..LINES)?, part(LINES..2 * LINES)?);
        let middles: Vec<f64> = grid.iter().map(|p| (p.y[LINES - 1] + p.y[LINES]) / 2.0).collect();
        let boundary = median(&middles);
        for symbol in &self.symbols {
            let staff = if symbol.center().1 < boundary { &mut upper } else { &mut lower };
            staff.symbols.push(symbol.clone());
        }
        Some((upper, lower))
    }

    /// The point closest to x, unless it is too far away.
    pub fn get_at(&self, x: f64) -> Option<&StaffPoint> {
        let closest = self.grid.iter().reduce(|a, b| if (b.x - x).abs() < (a.x - x).abs() { b } else { a })?;
        ((closest.x - x).abs() <= STAFF_POSITION_TOLERANCE).then_some(closest)
    }

    pub fn get_notes(&self) -> impl Iterator<Item = &Note> {
        self.symbols.iter().filter_map(|s| match s {
            SymbolOnStaff::Note(note) => Some(note),
            _ => None,
        })
    }

    pub fn transform_coordinates(&self, transformation: impl Fn(PointF) -> PointF) -> Staff {
        let grid = self.grid.iter().map(|p| p.transform_coordinates(&transformation)).collect();
        let mut result = Staff::new(grid).expect("a moved staff has as many points");
        result.symbols = self.symbols.iter().map(|s| s.transform_coordinates(&transformation)).collect();
        result.is_grandstaff = self.is_grandstaff;
        result
    }
}

/// A system: staffs that are played together, from the top down.
///
/// homr asks whether two staffs are the same object when it repairs systems. So systems share their staffs:
/// `Arc::ptr_eq` answers that, and copies of a system are cheap. Nothing changes a staff once it is in a system.
#[derive(Clone, Debug)]
pub struct MultiStaff {
    pub staffs: Vec<Arc<Staff>>,
    pub connections: Vec<RotatedBoundingBox>,
    /// The staff relation model is sure that these staffs belong together.
    pub certain: bool,
}

impl MultiStaff {
    pub fn new(mut staffs: Vec<Arc<Staff>>, connections: Vec<RotatedBoundingBox>, certain: bool) -> Self {
        staffs.sort_by(|a, b| a.min_y.total_cmp(&b.min_y));
        MultiStaff { staffs, connections, certain }
    }

    pub fn merge(&self, other: &MultiStaff) -> MultiStaff {
        let mut staffs: Vec<Arc<Staff>> = Vec::new();
        for staff in self.staffs.iter().chain(&other.staffs) {
            if !staffs.iter().any(|known| Arc::ptr_eq(known, staff)) {
                staffs.push(staff.clone());
            }
        }
        let mut connections: Vec<RotatedBoundingBox> = Vec::new();
        for connection in self.connections.iter().chain(&other.connections) {
            if !connections.contains(connection) {
                connections.push(connection.clone());
            }
        }
        MultiStaff::new(staffs, connections, false)
    }

    /// Each staff as a system of its own.
    pub fn break_apart(&self) -> Vec<MultiStaff> {
        self.staffs.iter().map(|staff| MultiStaff::new(vec![staff.clone()], Vec::new(), false)).collect()
    }
}
