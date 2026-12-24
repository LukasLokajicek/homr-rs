//! Straightens one photo for tools/straighten.py: straighten <BGR bytes> <width> <height> <file for the gray result>.
//! Prints "ok", the milliseconds, the size, the corners and the matrix, or the number of the reason and the
//! milliseconds.
use homr_core::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (width, height) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let photo = Image::new(width, height, 3, std::fs::read(&args[1]).unwrap());
    let started = Instant::now();
    let result = straighten(&photo);
    let time = started.elapsed().as_millis();
    let Some(s) = result else {
        println!("{} {time}", find_paper(&photo).unwrap_err() as usize);
        return;
    };
    let numbers = s.corners.iter().flatten().chain(&s.to_photo).map(|v| format!("{v:?}")).collect::<Vec<_>>();
    println!("ok {time} {} {} {}", s.image.width, s.image.height, numbers.join(" "));
    std::fs::write(&args[4], &s.image.data).unwrap();
}
