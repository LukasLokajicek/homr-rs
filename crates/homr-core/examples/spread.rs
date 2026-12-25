//! Finds the fold between two pages: spread <width> <height> <BGR bytes>... Prints the time and where the fold is.
use homr_core::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    for photo in args[1..].chunks_exact(3) {
        let data = std::fs::read(&photo[2]).unwrap();
        let photo = Image::new(photo[0].parse().unwrap(), photo[1].parse().unwrap(), 3, data);
        let started = std::time::Instant::now();
        let fold = find_fold(&photo);
        let time = started.elapsed().as_millis();
        match fold {
            Some(Fold { top, bottom }) => println!("{time} {top:.1} {bottom:.1}"),
            None => println!("{time} none"),
        }
    }
}
