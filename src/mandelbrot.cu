extern "C" __global__ void mandelbrot(float x0, float y0, float x1, float y1,
                                      unsigned int width, unsigned int height,
                                      unsigned char max_iter,
                                      unsigned char *output) {
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int total_pixels = width * height;
  if (idx >= total_pixels)
    return;
  unsigned int col = idx % width;
  unsigned int row = idx / width;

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