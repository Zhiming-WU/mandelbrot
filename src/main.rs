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

/// Given the row and column of a pixel in the output image, return the
/// corresponding point on the complex plane.
///
/// `bounds` is a pair giving the width and height of the image in pixels.
/// `pixel` is a (column, row) pair indicating a particular pixel in that image.
/// The `upper_left` and `lower_right` parameters are points on the complex
/// plane designating the area our image covers.
/*fn pixel_to_point(
    bounds: (usize, usize),
    pixel: (usize, usize),
    upper_left: Complex<f64>,
    lower_right: Complex<f64>,
) -> Complex<f64> {
    let (width, height) = (
        lower_right.re - upper_left.re,
        upper_left.im - lower_right.im,
    );
    Complex {
        re: upper_left.re + pixel.0 as f64 * width / bounds.0 as f64,
        im: upper_left.im - pixel.1 as f64 * height / bounds.1 as f64, // Why subtraction here? pixel.1 increases as we go down,
                                                                       // but the imaginary component increases as we go up.
    }
}*/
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
use cudarc::nvrtc::compile_ptx;

// 按一维映射(blockIdx等固有变量只有x有效)
/* const MANDELBROT_KERNEL: &str = r#"
extern "C" __global__ void mandelbrot(
    float x0, float y0, float x1, float y1,
    unsigned int width, unsigned int height, unsigned char max_iter,
    unsigned char* output
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_pixels = width * height;
    if (idx >= total_pixels) return;
    unsigned int col = idx % width;
    unsigned int row = idx / width;
    /*unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= width || row >= height) return;*/
    
    float cx = x0 + (x1 - x0) * (float)col / (float)width;
    float cy = y0 + (y1 - y0) * (float)row / (float)height;
    
    float zx = 0.0f, zy = 0.0f;
    unsigned char iter = 0;
    while (zx * zx + zy * zy < 4.0f && iter < max_iter) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        if ((zx2 + zy2) >= 4.0f) {
            break;
        }
        zy = 2.0f * zx * zy + cy;
        zx = zx2 - zy2 + cx;
        iter++;
    }
    output[row * width + col] = max_iter - iter;
}
"#;

fn render_mandelbrot_by_cuda(
    bounds: (usize, usize),
    upper_left: (f32, f32),
    lower_right: (f32, f32),
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let ptx = compile_ptx(MANDELBROT_KERNEL)?;
    let module = ctx.load_module(ptx)?;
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
}*/

//按二维映射(blockIdx等固有变量x和y都有效)
const MANDELBROT_KERNEL: &str = r#"
extern "C" __global__ void mandelbrot(
    float x0, float y0, float x1, float y1,
    unsigned int width, unsigned int height, unsigned char max_iter,
    unsigned char* output
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= width || row >= height) return;
    
    float cx = x0 + (x1 - x0) * (float)col / (float)width;
    float cy = y0 + (y1 - y0) * (float)row / (float)height;
    
    float zx = 0.0f, zy = 0.0f;
    unsigned char iter = 0;
    while (zx * zx + zy * zy < 4.0f && iter < max_iter) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        if ((zx2 + zy2) >= 4.0f) {
            break;
        }
        zy = 2.0f * zx * zy + cy;
        zx = zx2 - zy2 + cx;
        iter++;
    }
    output[row * width + col] = max_iter - iter;
}
"#;

fn render_mandelbrot_by_cuda(
    bounds: (usize, usize),
    upper_left: (f32, f32),
    lower_right: (f32, f32),
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let ptx = compile_ptx(MANDELBROT_KERNEL)?;
    let module = ctx.load_module(ptx)?;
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

    let block_dim = (16, 16, 1);
    let grid_dim = (
        (width + 16 - 1) / 16,
        (height + 16 - 1) / 16,
        1,
    );
    let launch_config = LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    };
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
