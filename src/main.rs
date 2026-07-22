use std::str::FromStr;

/// Parse the string `s` as a coordinate pair, like `"400x600"` or `"1.0,0.5"`.
///
/// Specifically, `s` should have the form <left><sep><right>, where <sep> is
/// the character given by the `separator` argument, and <left> and <right> are both
/// strings that can be parsed by `T::from_str`.
///
/// If `s` has the proper form, return `Some<(x, y)>`. If it doesn't parse
/// correctly, return `None`.
fn parse_pair<T: FromStr>(s: &str, separator: char) -> Option<(T, T)> {
    match s.find(separator) {
        None => None,
        Some(index) => match (T::from_str(&s[..index]), T::from_str(&s[index + 1..])) {
            (Ok(l), Ok(r)) => Some((l, r)),
            _ => None,
        },
    }
}

#[test]
fn test_parse_pair() {
    assert_eq!(parse_pair::<i32>("", ','), None);
    assert_eq!(parse_pair::<i32>("10,", ','), None);
    assert_eq!(parse_pair::<i32>(",10", ','), None);
    assert_eq!(parse_pair::<i32>("10,20", ','), Some((10, 20)));
    assert_eq!(parse_pair::<i32>("10,20xy", ','), None);
    assert_eq!(parse_pair::<f64>("0.5x", 'x'), None);
    assert_eq!(parse_pair::<f64>("0.5x1.5", 'x'), Some((0.5, 1.5)));
}

use image::ColorType;
use image::png::PNGEncoder;
use std::fs::File;

/// Write the buffer `pixels`, whose dimensions are given by `bounds`, to the
/// file named `filename`.
fn write_image(
    filename: &str,
    pixels: &[u8],
    bounds: (usize, usize),
) -> Result<(), std::io::Error> {
    let output = File::create(filename)?;

    let encoder = PNGEncoder::new(output);
    encoder.encode(
        &pixels,
        bounds.0 as u32,
        bounds.1 as u32,
        ColorType::Gray(8),
    )?;

    Ok(())
}

use std::env;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn mandelbrot(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        width: u32,
        height: u32,
        max_iter: u8,
        mut out: DisjointSlice<u8>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;

        let total_pixels = width * height;
        if i >= total_pixels {
            return;
        }

        let col = i % width;
        let row = i / width;

        let c_re = x0 + (x1 - x0) * col as f32 / width as f32;
        let c_im = y0 + (y1 - y0) * row as f32 / height as f32;

        let mut z_re = 0.0f32;
        let mut z_im = 0.0f32;
        let mut z_re2 = 0.0f32;
        let mut z_im2 = 0.0f32;
        let mut iter = 0u8;

        while z_re2 + z_im2 <= 4.0 && iter < max_iter {
            z_im = 2.0f32 * z_re * z_im + c_im;
            z_re = z_re2 - z_im2 + c_re;
            z_re2 = z_re * z_re;
            z_im2 = z_im * z_im;
            iter += 1;
        }

        if let Some(out_elem) = out.get_mut(idx) {
            *out_elem = max_iter - iter;
        }
    }
}

fn render_mandelbrot_by_cuda(
    bounds: (usize, usize),
    upper_left: (f32, f32),
    lower_right: (f32, f32),
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let x0 = upper_left.0;
    let y0 = upper_left.1;
    let x1 = lower_right.0;
    let y1 = lower_right.1;
    let width = bounds.0 as u32;
    let height = bounds.1 as u32;
    let max_iter = 255u8;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx)?;

    let num_pixels = (bounds.0 * bounds.1) as usize;
    let mut dev_out = unsafe { DeviceBuffer::<u8>::uninitialized_async(&stream, num_pixels) }?;
    unsafe {
        module.mandelbrot(
            &stream,
            LaunchConfig::for_num_elems(num_pixels as u32),
            x0,
            y0,
            x1,
            y1,
            width,
            height,
            max_iter,
            &mut dev_out,
        )
    }?;

    let host_out = dev_out.to_host_vec(&stream)?;

    Ok(host_out)
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() != 5 {
        eprintln!("Usage: {} FILE PIXELS UPPERLEFT LOWERRIGHT", args[0]);
        eprintln!(
            "Example: {} mandel.png 1000x750 -1.20,0.35 -1,0.20",
            args[0]
        );
        std::process::exit(1);
    }

    let bounds = parse_pair(&args[2], 'x').expect("error parsing image dimensions");
    let upper_left = parse_pair(&args[3], ',').expect("error parsing upper left corner point");
    let lower_right = parse_pair(&args[4], ',').expect("error parsing lower right corner point");

    let pixels =
        render_mandelbrot_by_cuda(bounds, upper_left, lower_right).expect("rendering failed");

    write_image(&args[1], &pixels, bounds).expect("error writing PNG file");
}
