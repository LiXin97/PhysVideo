# m-new tracker + temporal gate: every constant. Set on the EXP-074 tune set only; holdout never read.
Candidate = the commit that contains this file. Gate VERSION `mnew-gate-0.3`.

| file | constant | value | role |
|---|---|---|---|
| edge.py | N_RAYS | 64 | rays per circle fit |
| edge.py | OUTER_FRAC | 0.5 | outermost-peak significance fraction |
| edge.py | POL_LO, POL_HI | 0.95, 1.08 | polish window (x r) for the outer edge |
| edge.py | ray_edges lo/hi/step/min_contrast | 0.7 / 1.35 / 0.25 / 2.0 | ray search band (x r0), px step, gray-level contrast |
| edge.py | refine iters / refine_center iters | 4 / 3 | IRLS / Gauss-Newton iterations |
| candidates.py | hough max_n | 40 | Hough proposals per frame |
| candidates.py | motion thr / dedupe min_sep | 12.0 / 0.6 | frame-difference threshold, merge distance (x r) |
| candidates.py | frame_candidates min_support / min_cover | 0.45 / 0.5 | edge support and angular cover to keep a candidate |
| candidates.py | background step | 2 | temporal median over every 2nd frame |
| candidates.py | fg_proposals thr | 7.0 | foreground threshold (gray levels) |
| candidates.py | template_proposals k / max_sqdiff | 3 / 0.12 | masked template matches per frame / max normalised sq. diff |
| tracking.py | LAMBDA, MISS, KMAX | 4.0, 2.5, 8 | DP edge-score weight, missing cost, candidates per frame |
| tracking.py | JUMP_R, ORDER_PEN | 3.2, 8.0 | jump penalty onset (radii/frame), ordering-flip penalty |
| tracking.py | GONE, GONE_ENTER | 0.6, 4.0 | absorbing "gone" state costs |
| tracking.py | radius window | [0.6, 1.6] x scale | candidate radius band after the fg-circle scale stage |
| tracking.py | gap fill / pass-2 | <=6 frames, score>=0.6, >=5 frames, support>=0.4, shift<0.5 r | gap interpolation and pinned-radius refit |
| tracking.py | _fg_fraction thr | 5.0 | foreground test for extras |
| scale.py | KS_POST / MAX_SPREAD | (3, 4, 5) / 0.04 | contact-geometry scale (EXP-074b): post-impact frames per estimate (median), max relative spread between them |
| scale.py | REST_N / ONSET_PX,R,K / MIN_PRE | 4 / 1.5, 0.1, 2 / 4 | rest points, onset test, pre-impact frames |
| tracking.py | GEO_W / GEO_LO,HI | 1.0 / 0.8, 1.6 | clip scale = GEO_W x geometry + (1-GEO_W) x larger per-ball edge scale (edge scale is the fallback); geometry ignored outside the band |
| tracking.py | GHOST_N / GHOST_R | 3 / 1.2 | (v6) a ball-shaped hole left in the temporal median where a tracked ball first rested is not an extra ball for `duplicate_or_split`: candidates within GHOST_R x r of a ball's first-GHOST_N-frame position are ignored. orig-only: tune P5 33/34 (c2 .85), C3 38/39; old-holdout dev P5 82/84 (c2 .84), C3 89/93 |
| tracking.py | SCALE_MODE | "max" | clip scale = larger of r_px/d_m over the two balls; r = d_m x scale for both |
| timegate.py | min_presence / max_gap | 0.85 / 4 | presence, longest gap |
| timegate.py | max_jump_r | 3.5 | identity_jump (radii per frame) |
| timegate.py | min_sup_pin / max_lowsup_frac | 0.5 / 0.25 | appearance_mismatch |
| timegate.py | max_r_cv | 0.2 | radius_unstable (on r_raw) |
| timegate.py | extra_frames (+ fg fraction 0.4) | 3 | duplicate_or_split |
| timegate.py | exit_r / border_r | 2.5 / 0.5 | exit vs out_of_frame |
| timegate.py | size_tau | 0.15 | size_ratio_mismatch: abs(log((r1/r2)/(d1/d2))) |
| timegate.py | exch_ratio / exch_min_r | 0.5 / 1.5 | identity_exchange: cross/own displacement, own > 1.5 (r1+r2) |

Tune results of this candidate (video mode, all perturbation copies): P5 c1 33/33, c2 0.825, c3 0.09 %, c4 0.9375, c5 pass;
C3 c1 36/39 (0.923), c2 0.975, c3 0.07 %, c4 0.9625, c5 pass.
