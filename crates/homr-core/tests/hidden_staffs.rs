//! Which staffs a system hides, for all systems of up to six staffs. homr tries all ways to put the staffs of a system
//! into the largest one and takes the only way that fits; homr-core looks for the earliest and the latest one.
use homr_core::model::{MultiStaff, Staff, StaffPoint};
use homr_core::staff_parsing::assign_voices;
use homr_core::system_repair::layout;
use std::sync::Arc;

/// All systems of one to `most` staffs: whether each is a grand staff.
fn layouts(most: u32) -> Vec<Vec<bool>> {
    (1..=most).flat_map(|n| (0..1 << n).map(move |bits| (0..n).map(|i| bits >> i & 1 == 1).collect())).collect()
}

fn system(layout: &[bool]) -> MultiStaff {
    let staff = |(i, &is_grandstaff): (usize, &bool)| {
        let lines = (0..5).map(|line| 100.0 * i as f64 + 10.0 * line as f64).collect();
        let mut staff = Staff::new(vec![StaffPoint::new(0.0, lines, 0.0).unwrap()]).unwrap();
        staff.is_grandstaff = is_grandstaff;
        Arc::new(staff)
    };
    MultiStaff::new(layout.iter().enumerate().map(staff).collect(), vec![], false)
}

/// homr's _slots_in_layout: tries every choice of the largest system's staffs.
fn only_choice(row: &[bool], largest: &[bool]) -> Option<Vec<usize>> {
    let choices = (0u32..1 << largest.len()).map(|c| (0..largest.len()).filter(|i| c >> i & 1 == 1).collect());
    let mut fitting = choices.filter(|slots: &Vec<usize>| slots.iter().map(|&i| largest[i]).eq(row.iter().copied()));
    fitting.next().filter(|_| fitting.next().is_none())
}

/// homr's _assign_parts for systems of different sizes.
fn expected_parts(rows: &[&Vec<bool>]) -> Option<Vec<Vec<usize>>> {
    let largest = rows.iter().max_by_key(|row| row.len()).unwrap();
    if rows.iter().any(|row| row.len() == largest.len() && row != largest) {
        return None;
    }
    rows.iter().map(|row| only_choice(row, largest)).collect()
}

/// Whether the hidden staffs of the page are clear.
fn check(rows: &[&Vec<bool>]) -> bool {
    let systems: Vec<MultiStaff> = rows.iter().map(|row| system(row)).collect();
    let (read, parts) = assign_voices(&systems);
    let layouts: Vec<Vec<bool>> = read.iter().map(layout).collect();
    let expected = expected_parts(rows);
    match &expected {
        Some(expected) => assert_eq!((layouts.iter().collect(), &parts), (rows.to_vec(), expected), "{rows:?}"),
        // Every staff is read on its own.
        None => {
            let single: Vec<Vec<bool>> = rows.iter().flat_map(|row| row.iter().map(|&s| vec![s])).collect();
            assert_eq!(layouts, single, "{rows:?}");
            assert_eq!(parts, vec![vec![0]; single.len()], "{rows:?}");
        }
    }
    expected.is_some()
}

#[test]
fn finds_hidden_staffs_of_two_systems() {
    let layouts = layouts(6);
    let (mut clear, mut unclear) = (0, 0);
    for a in &layouts {
        for b in layouts.iter().filter(|b| b.len() != a.len()) {
            *(if check(&[a, b]) { &mut clear } else { &mut unclear }) += 1;
        }
    }
    println!("{clear} pages with clear hidden staffs, {unclear} without");
    assert_eq!(clear + unclear, 126 * 126 - (1..=6).map(|n| 4_i32.pow(n)).sum::<i32>());
    assert!(clear > 500 && unclear > 5000);
}

#[test]
fn finds_hidden_staffs_of_three_systems() {
    let layouts = layouts(4);
    let mut clear = 0;
    for a in &layouts {
        for b in &layouts {
            for c in layouts.iter().filter(|c| a.len() != b.len() || c.len() != b.len()) {
                clear += check(&[a, b, c]) as usize;
            }
        }
    }
    println!("{clear} pages with clear hidden staffs");
    assert!(clear > 500);
}
