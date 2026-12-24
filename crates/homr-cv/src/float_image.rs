use crate::Image;

/// An image of single-precision values, row by row, with any number of channels.
#[derive(Clone, Debug, PartialEq)]
pub struct FloatImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

impl FloatImage {
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height * channels, "{width}x{height}x{channels}");
        FloatImage { width, height, channels, data }
    }

    pub fn filled(width: usize, height: usize, channels: usize, value: f32) -> Self {
        FloatImage { width, height, channels, data: vec![value; width * height * channels] }
    }

    pub fn stride(&self) -> usize {
        self.width * self.channels
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.stride()..(y + 1) * self.stride()]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let stride = self.stride();
        &mut self.data[y * stride..(y + 1) * stride]
    }
}

impl From<&Image> for FloatImage {
    fn from(image: &Image) -> Self {
        let data = image.data.iter().map(|&v| v as f32).collect();
        FloatImage::new(image.width, image.height, image.channels, data)
    }
}
