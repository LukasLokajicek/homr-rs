//! Counts the pieces of staff lines across and down pictures: turn <width> <height> <BGR bytes>...
use homr_core::{count_lines, Image};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    for photo in args[1..].chunks_exact(3) {
        let data = std::fs::read(&photo[2]).unwrap();
        let photo = Image::new(photo[0].parse().unwrap(), photo[1].parse().unwrap(), 3, data);
        let started = std::time::Instant::now();
        let (across, down) = count_lines(&photo);
        println!("{} {across} {down}", started.elapsed().as_millis());
    }
}
