//! Flattens pages: unbend <width> <height> <BGR bytes> <file for the gray result>. Prints the time and the size.
use homr_core::*;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let photo = Image::new(args[1].parse().unwrap(), args[2].parse().unwrap(), 3, std::fs::read(&args[3]).unwrap());
    let edges = find_paper(&photo).is_ok();
    let started = std::time::Instant::now();
    let result = unbend(&photo);
    let time = started.elapsed().as_millis();
    let Some(u) = result else { return println!("{time} {edges} none") };
    println!("{time} {edges} {} {}", u.image.width, u.image.height);
    std::fs::write(&args[4], &u.image.data).unwrap();
    // Where a grid of points lies in the photo.
    let mut points = Vec::new();
    for y in (0..u.image.height).step_by(20) {
        for x in (0..u.image.width).step_by(20) {
            let (a, b) = u.to_photo.point_in_photo((x as f64, y as f64));
            points.extend([a as f32, b as f32].iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    std::fs::write(format!("{}.points", args[4]), points).unwrap();
}
