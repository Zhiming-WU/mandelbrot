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

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::safe::Ptx;

fn render_mandelbrot_by_cuda(
    bounds: (usize, usize),
    upper_left: (f32, f32),
    lower_right: (f32, f32),
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    // Currently could not find ways to load cubin/fatbin with cudarc 0.19.8
    let module = ctx.load_module(Ptx::from_file("mandelbrot.ptx"))?;

    let mandel_fn = module.load_function("mandelbrot")?;
    let mut builder: cudarc::driver::LaunchArgs<'_> = stream.launch_builder(&mandel_fn);

    let num_pixels = (bounds.0 * bounds.1) as usize;
    let mut dev_output = stream.alloc_zeros::<u8>(num_pixels)?;
    let x0 = upper_left.0;
    let y0 = upper_left.1;
    let x1 = lower_right.0;
    let y1 = lower_right.1;
    let width = bounds.0 as u32;
    let height = bounds.1 as u32;
    let max_iter = 255u8;
    builder.arg(&x0);
    builder.arg(&y0);
    builder.arg(&x1);
    builder.arg(&y1);
    builder.arg(&width);
    builder.arg(&height);
    builder.arg(&max_iter);
    builder.arg(&mut dev_output);

    let launch_config = LaunchConfig::for_num_elems(num_pixels as u32);
    unsafe {
        builder.launch(launch_config)?;
    }
    let host_output: Vec<u8> = stream.clone_dtoh(&dev_output)?;

    Ok(host_output)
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
