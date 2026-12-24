//! homr/staff_regions.py: how far a staff's surroundings reach before the next staff begins.
use crate::model::{MultiStaff, Staff};

pub struct StaffRegions {
    /// Where each staff of the page is.
    staffs: Vec<Extent>,
}

struct Extent {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl StaffRegions {
    pub fn new(staffs: &[MultiStaff]) -> Self {
        let extent = |s: &Staff| Extent { min_x: s.min_x, max_x: s.max_x, min_y: s.min_y, max_y: s.max_y };
        StaffRegions { staffs: staffs.iter().flat_map(|m| &m.staffs).map(|s| extent(s)).collect() }
    }

    fn beside<'a>(&'a self, staff: &'a Staff) -> impl Iterator<Item = &'a Extent> {
        self.staffs.iter().filter(|other| !(other.min_x > staff.max_x || staff.min_x > other.max_x))
    }

    /// The lowest line of the staffs above; 0 without any.
    pub fn start_of_closest_staff_above(&self, staff: &Staff) -> f64 {
        let above = self.beside(staff).filter(|other| other.min_y < staff.min_y).map(|other| other.max_y);
        above.reduce(f64::max).unwrap_or(0.0)
    }

    /// The highest line of the staffs below; without any, more than the height of any page.
    pub fn start_of_closest_staff_below(&self, staff: &Staff) -> f64 {
        let below = self.beside(staff).filter(|other| other.max_y > staff.max_y).map(|other| other.min_y);
        below.reduce(f64::min).unwrap_or(1e12)
    }
}
