# Step 01 — Project setup, I/O, CPU baseline

Context: read ROADMAP.md first and follow its Global rules.

## Tasks
1. Create the repo layout from ROADMAP.md, a Makefile (nvcc, `-O2`, `-arch=$(ARCH)` variable, targets: all, clean, bench) and `cuda_utils.h` with `CUDA_CHECK` macro.
2. `io_pgm.h`: read/write P5 PGM (handle comments in header). Return width, height, `std::vector<unsigned char>`.
3. `tools/convert.py` and `tools/gen_images.py` to produce test images in `images/in/`:
   - natural photo (converted to grayscale), synthetic pattern with sharp edges (checkerboard + circles + lines), noisy image (gaussian noise).
   - odd size 1001x777 versions of each, plus 16x16 debug image.
   - 512, 1024, 2048, 4096 square versions for the size experiment.
4. `cpu_ref.cpp`: `gaussian_blur_cpu(in,out,w,h,ksize)` (3/5/7, clamp-to-edge, normalized float kernel) and `sobel_cpu(in,out,w,h)`.
5. `main.cu` CLI: `./pipeline --in img.pgm --ksize 5 --mode cpu --out-prefix images/out/name` writes `*_blur.pgm` and `*_edges.pgm`.
6. Print the 16x16 case values for hand inspection (`--debug`).

## Done when
- [ ] `make` builds with no warnings.
- [ ] CPU blur+Sobel outputs look correct visually on all 3 image types.
- [ ] Borders verified on the 16x16 image by hand (clamp-to-edge).
- [ ] You can explain the convolution loop and the border logic out loud.
