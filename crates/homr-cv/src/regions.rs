//! connectedComponents (modules/imgproc/src/connectedcomponents.cpp).
use crate::Image;

/// The connected areas that are not zero: a label for each pixel, 0 where it is zero, and the number of labels with
/// that 0. Labels rise in the order in which a scan from the top meets the areas; OpenCV's order can differ when
/// corners connect.
pub fn connected_components(image: &Image, corners_connect: bool) -> (Vec<u32>, usize) {
    assert_eq!(image.channels, 1);
    let (w, h) = (image.width as isize, image.height as isize);
    let mut labels = vec![0u32; image.data.len()];
    let mut count = 1;
    let mut open = Vec::new();
    let neighbours: &[(isize, isize)] = &[(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
    let neighbours = &neighbours[..if corners_connect { 8 } else { 4 }];
    for start in 0..labels.len() {
        if image.data[start] == 0 || labels[start] != 0 {
            continue;
        }
        labels[start] = count;
        open.push(start);
        while let Some(i) = open.pop() {
            let (x, y) = (i as isize % w, i as isize / w);
            for (dx, dy) in neighbours {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let n = (ny * w + nx) as usize;
                if image.data[n] != 0 && labels[n] == 0 {
                    labels[n] = count;
                    open.push(n);
                }
            }
        }
        count += 1;
    }
    (labels, count as usize)
}
