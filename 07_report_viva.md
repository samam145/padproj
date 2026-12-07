# Step 07 — README, report, AI usage, viva

## Tasks
1. `README.md`: requirements, build (`make ARCH=sm_XX`), run examples, how to reproduce experiments and plots, folder structure.
2. Report (PDF, 6-10 pages) in this order: title page (members + roll numbers + date) · introduction · design and implementation (thread/block mapping, halo diagram, memory hierarchy) · experimental setup (GPU, CUDA version, flags, images, method) · results (correctness + all 5 experiments) · profiling analysis · discussion/conclusion · contribution statement.
   Write the discussion and analysis paragraphs yourselves; use AI only for layout, LaTeX/Word formatting, and proofreading.
3. `AI_USAGE.md` + a short "Acknowledgments" section in the report stating which tools (Antigravity/Gemini) helped with what. The handout requires acknowledgment of AI-assisted code.
4. Package: single compressed folder with source, sample images (in/out), report PDF, .nsys-rep files.
5. Viva prep: write 15 questions each member should answer, e.g. why is the grid rounded up, why must halo corners be loaded, why constant memory for coefficients, why is tiling less useful at 3x3, what did Nsight show, why did 32x32 win/lose, what is the break-even size.
6. Demo script (5 min): build -> run on one image -> show verification -> show speedup table -> show Nsight screenshot.

## Final checklist
- [ ] Builds from clean on the lab machine.
- [ ] 3+ test images, odd size tested, max diff reported.
- [ ] Submitted before 19/12/2026.
