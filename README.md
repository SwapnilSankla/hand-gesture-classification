This is the code repository for building an end to end pipeline of detecting the hand in the given image and then classifying the hand position into a gesture.

## Gesture Lab

From the repository root with the saved experiment checkpoints under `artifacts/`, run:

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.live_demo
```

Open [Gesture Lab](http://127.0.0.1:8000), then use **Start camera** or **Upload image**. The camera preview plays continuously. Inference processes one frame at a time. The prediction panel draws the hand box on the analyzed frame beside the live preview. An uploaded photo shows its own box. It shows separate timings for detection and classification. Frames stay on the local machine. Use `--port` to change the port or `--artifacts` to point to another copy of the saved checkpoints.

The recognition path uses the Experiment 9 detector and its fourth refinement pass, crops the resulting hand box, and runs the Track B RBF SVM with pixels, HOG, and position-specific finger spacing, trained on annotated and detector-generated crops. Use `--classifier spacing` to compare with the preceding finger-spacing SVM while using the same detector and camera rejection threshold. The models expect one visible hand. In camera mode, a hand-presence check runs before gesture classification. A rejected frame shows **No confident hand detected**, with no gesture label or hand box. Uploaded photos retain the full experimental pipeline. Camera mode scans a smaller frame with a reduced candidate budget and classifies the resulting crop from the original camera frame. Uploaded photos use the full detector. On 80 held-out photos resized to webcam dimensions, median inference dropped from 794 ms to 410 ms, and 90th-percentile latency dropped from 906 ms to 482 ms. On this subset, gesture accuracy was 72.50% in both modes and mean box IoU was 0.7216 with the full detector and 0.6772 in camera mode.

### Camera hand rejection

```sh
uv run --locked python -m hand_gesture_classification.calibrate_hand_gate
```

The gate combines scores already computed for the winning camera candidate. Its negative examples are crops outside the annotated hand region and clearly mislocalized boxes on hand-present frames. It uses no Track B predictions. Calibration uses person-disjoint fitting and threshold groups. The default threshold targets 97% retention of usable hand boxes on calibration. On 120 held-out photos and 120 background views from those photos, it kept **97/100** hand boxes with IoU ≥ 0.50 and rejected **107/120** background views. The original, stricter threshold kept 84/100 hand boxes and rejected 117/120 background views. The relaxed threshold rejected **7/11** boxes below 0.25 IoU on hand-present photos, compared with 10/11 for the stricter threshold. These background views approximate webcam negatives. They do not measure rejection on arbitrary gestures or real no-hand video.

The calibration command writes `artifacts/camera_hand_gate/{gate,metrics}.json`. The demo loads the selected gate shipped with the package.

### Paired pipeline evaluation

```sh
uv run --locked python -m hand_gesture_classification.evaluate_pipeline
```

The evaluation uses the same 2,000 held-out photos as Experiment 9 and its saved detected boxes. Both arms run the original annotated-only Track B classifier and differ only in crop coordinates.

| Input to Track B | Gesture accuracy | Macro-F1 |
| --- | ---: | ---: |
| Annotated hand crop | 96.20% | 0.9613 |
| Track A detected hand crop | 76.95% | 0.7685 |

Track B reached 92.78% accuracy on the 1,191 photos with detected-box IoU ≥ 0.75. The aggregate results and accuracy by IoU band are saved to `artifacts/gesture_pipeline/metrics.json`.

## Track A baseline

Extract the course's Track A data as shown in the Track B instructions below. Run the following from the repository root.

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.train_track_a \
  --train-photos 10000 --test-photos 400 --mining-workers 6 \
  --output-dir artifacts/track_a_10000
```

The reference run uses 10,000 training photos and 400 local test photos from the same person-grouped split as Track B. It trains `LinearSVC(C=0.01)` on HOG features, adds up to three distinct false positives per training photo as hard negatives, and retrains once. At inference, it downsamples images by 1.25 at each pyramid level and scans with a 16-pixel stride, sharing the HOG blocks of overlapping windows at the same scale. It suppresses overlapping detections and scores the highest-confidence box with a positive SVM margin. Missed detections score zero.

Use `--train-photos N` or `--test-photos N` to change the sample sizes. Use `--test-photos 0` to score the entire local test split. That run takes longer because the detector scans each full photo. The `--data-dir` and `--output-dir` flags work as they do for Track B.

Use `--mining-workers N` to scan training photos in parallel during hard-negative mining. The default is one worker. Parallel mining preserves the order of the training examples returned to the SVM.

The output directory contains the model, aggregate metrics, and `local_predictions.csv` with each local test photo's box and IoU. The CSV is for inspecting errors locally. The CLI defaults to 400 training photos and 400 local test photos and writes to `artifacts/track_a_baseline/` when run without flags.

All three runs used the same 400 local test photos and the same detector settings. Each larger training sample included the photos from the preceding run.

| Training photos | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.75 | Missed detections |
| ---: | ---: | ---: | ---: | ---: |
| 400 | 0.008249 | 4 | 1 | 384 |
| 1,200 | 0.006978 | 3 | 1 | 383 |
| 10,000 (reference) | 0.007044 | 3 | 0 | 383 |

The 10,000-photo run mined 29,444 hard negatives and took about 9 minutes on an Apple M1 Pro with 16 GB of RAM using six mining workers.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a \
  --train-photos 1200 --test-photos 400 --output-dir artifacts/track_a_1200
```

### Class weighting experiment

Use the same 10,000 training photos, 400 local test photos, and `C=0.01` as the Track A reference. Set `class_weight="balanced"` for the initial fit and the fit after hard-negative mining. The first model also determines which false positives are available to mine.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a \
  --train-photos 10000 --test-photos 400 --mining-workers 6 \
  --class-weight balanced --output-dir artifacts/track_a_10000_balanced
```

The run reports the IoU of returned detections and the IoU of the top-ranked window at any SVM score. A missed detection contributes zero to the returned-box mean. The top-ranked metric measures how well the model orders its candidate windows before the cutoff.

| Metric on the same 400 local test photos | Unweighted | Balanced |
| --- | ---: | ---: |
| Returned-box mean IoU | 0.0070 | **0.0632** |
| Returned box at IoU ≥ 0.5 | 3 | **20** |
| Missed detections | 383 | **105** |
| Top-ranked mean IoU before cutoff | **0.0932** | 0.0858 |
| Top-ranked box at IoU ≥ 0.5 before cutoff | **32** | 27 |

Class weighting increased the number of photos with a returned box from 17 to 295. The unweighted model ranked slightly better windows first before applying the cutoff. The runs mined 29,444 and 29,999 hard negatives, respectively.

### Scanner-aligned positive windows

Use the same photos and balanced SVM settings. Keep the original hand crops and add up to three windows per training photo from the scanner's 64 × 64 window positions and pyramid levels. Require IoU ≥ 0.5 with the annotated hand and choose the windows with the highest overlap. These extra positives use the same HOG blocks as the scanner.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a \
  --train-photos 10000 --test-photos 400 --mining-workers 6 \
  --class-weight balanced --aligned-positives \
  --output-dir artifacts/track_a_10000_aligned
```

| Metric on the same 400 local test photos | Balanced, original positives | Balanced, extra scanner-aligned positives |
| --- | ---: | ---: |
| Returned-box mean IoU | 0.0632 | **0.1320** |
| Returned box at IoU ≥ 0.5 | 20 | **50** |
| Missed detections | 105 | **0** |
| Top-ranked mean IoU before cutoff | 0.0858 | **0.1320** |
| Top-ranked box at IoU ≥ 0.5 before cutoff | 27 | **50** |

The run added 27,534 scanner-aligned positives from 9,342 of the 10,000 training photos. Both models used the same SVM settings and mining procedure. Each model mined its own false positives.

### Color segmentation and contours

Threshold YCbCr chroma channels, clean the mask with morphological opening and closing, and extract a bounding box and shape measurements from each connected region. Fit a random-forest regressor on contour geometry from the same 10,000 training photos to rank regions by their expected overlap with the hand box.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a_contours
```

| Detector on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 | Missed detections |
| --- | ---: | ---: | ---: |
| HOG + balanced SVM with scanner-aligned positives | **0.1320** | **12.50% (50/400)** | **0** |
| Color segmentation + contour ranker | 0.0840 | 6.75% (27/400) | 52 |

Choosing the best contour box using the ground truth would reach IoU ≥ 0.5 on 34 of 400 photos. This diagnostic measures the limit of the candidate boxes produced by this mask, independently of how the model ranks them.

#### Colour, morphology, and contour comparisons

Split the 10,000 training photos by person again. Fit each contour ranker on the same 3,000 inner training photos and score it on the same 600 inner validation photos. Select by mean IoU at each stage, refit on all 10,000 training photos, and evaluate on the 400 local test photos.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_contour_stages
```

The runner writes settings, individual validation scores, test predictions, and failure slices under `artifacts/track_a_contour_stages/`. Candidate coverage is the share of photos with at least one contour box at IoU ≥ 0.5. Lighting is grouped by mean grayscale intensity inside the annotated hand box. Background variation is grouped by the grayscale standard deviation outside that box, which is a proxy that also includes other visible objects.

| Stage | Configuration | Validation mean IoU | Validation share at IoU ≥ 0.5 | Candidate coverage |
| --- | --- | ---: | ---: | ---: |
| Colour | Original YCbCr | 0.0651 | 4.00% | 5.50% |
| Colour | RGB | 0.0865 | 4.67% | 7.00% |
| Colour | HSV | 0.1088 | 5.83% | 8.67% |
| Colour | Wider YCbCr | 0.0355 | 1.83% | 2.83% |
| Colour | Tighter YCbCr | **0.1192** | 6.83% | 9.33% |
| Morphology | Raw mask | 0.1323 | 7.33% | 10.00% |
| Morphology | Opening only | **0.1334** | 7.83% | 10.83% |
| Morphology | Opening plus stronger closing | 0.1118 | 6.00% | 8.67% |
| Contours | Allow smaller components | 0.1316 | 7.67% | 10.83% |
| Contours | 10% box padding per side | 0.1109 | 6.17% | 9.17% |
| Contours | Omit contour compactness from the ranker | **0.1373** | 8.17% | 10.83% |

The refit contour model scored **0.1689 mean IoU** and **12.75% at IoU ≥ 0.5** on the 400 local test photos. The original contour model scored 0.0840 and 6.75%. The fine-HOG classifier scored 0.2804 and 28.25% on the same photos.

Of the 349 contour failures at IoU 0.5, 16 photos had no box, 325 had boxes that all fell below 0.5, and eight had a qualifying box ranked lower. Small hands had mean IoU 0.1357 across 135 photos, and large hands had mean IoU 0.2094 across 45. The gallery shows masks that merge the hand with similar-coloured backgrounds, plus examples where the ranker selects a face or a background region.

### Top-20 HOG box reranker

The original detector returns the window with the highest SVM margin. The reranker rescans the same test photo with that detector and chooses among up to 20 candidates after non-maximum suppression. It predicts IoU from pooled HOG histograms in nine spatial regions, the SVM margin and rank, and normalized box location and size.

The reranker trains on candidates from three person-grouped folds inside the same 10,000 Track A training photos. Each fold detector uses scanner-aligned positives, balanced class weights, and one round of hard-negative mining from its training people. Only its predictions for held-out people become examples for the reranker.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a
```

The command loads `artifacts/track_a_10000_aligned/model.joblib` for the local test evaluation. It writes the fitted reranker and paired predictions to `artifacts/track_a_reranked/`.

| Selection on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Highest SVM margin | 0.1320 | 12.50% (50/400) |
| Highest predicted IoU from the reranker | **0.2598** | **25.00% (100/400)** |
| Highest annotated IoU in the shortlist | 0.4735 | 49.25% (197/400) |

The reranker fit on 199,950 candidates from the fold-held-out photos. It moved 56 local test photos above the 0.5 IoU threshold and six below it. The last row measures how much overlap the shortlist can offer when the annotation is available.

#### Rerank by the chance of reaching IoU 0.5

Keep the same shortlist, person-grouped folds, and 88 ranking features. Train a gradient-boosted classifier on whether each candidate reaches IoU ≥ 0.5 and choose the candidate with the highest predicted probability for that label.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a \
  --objective iou-at-least-half --output-dir artifacts/track_a_reranked_classifier
```

The runner saves the fold-held-out features and annotated IoUs in `training_candidates.npz` with the trained model and local test predictions.

| Reranker on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Predict IoU with a regressor | 0.2598 | 25.00% (100/400) |
| Predict IoU ≥ 0.5 with a classifier | **0.2739** | **28.50% (114/400)** |

Both runs used 199,950 candidates generated from the same person-grouped folds. Of those, 5,251 qualified as positives for the classifier. On the local test split, the classifier moved 27 photos above the 0.5 IoU threshold and 13 below it. The same top-20 shortlist contained a qualifying box on 197 photos.

#### Finer spatial HOG for the threshold classifier

Keep all 49 HOG block locations in a 7 × 7 grid, with nine orientations at each location. This supplies 441 HOG values and the same seven SVM and box-geometry values as the 88-feature classifier. Use the same top-20 shortlist, person-grouped folds, and IoU threshold labels.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a \
  --objective iou-at-least-half --hog-grid 7 \
  --output-dir artifacts/track_a_reranked_fine_hog
```

| HOG grid | Ranking features | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: | ---: |
| 3 × 3 pooled | 88 | 0.2739 | **28.50% (114/400)** |
| 7 × 7 | 448 | **0.2804** | 28.25% (113/400) |

Both runs used the same 199,950 fold-held-out candidates and the same local test shortlists. The finer grid increased mean IoU by 0.0065 and produced one fewer box at IoU ≥ 0.5.

#### Pairwise ranking of the same top-20 boxes

Reuse the 448-feature cache from the finer-HOG run. Each photo is one ranking group. An XGBoost ranker learns to place candidates with IoU ≥ 0.5 above the other candidates in the same group. The original HOG detector supplies the exact same shortlist for evaluation.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_pairwise
```

The runner writes the native XGBoost model, metrics, and local predictions under `artifacts/track_a_reranked_pairwise/`.

| Method on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Pointwise classifier, 3 × 3 HOG | 0.2739 | **28.50% (114/400)** |
| Pointwise classifier, 7 × 7 HOG | **0.2804** | 28.25% (113/400) |
| Pairwise ranker, 7 × 7 HOG | 0.2494 | 26.75% (107/400) |

The pairwise ranker reused all 199,950 fold-held-out candidate rows across 10,000 photo groups. The 7 × 7 pointwise classifier retained the highest mean IoU.

#### Expand the HOG shortlist to 50 boxes

Retrain the 7 × 7 gradient-boosted classifier with up to 50 boxes per training photo. Use the same person-grouped folds, 448 features, detector, and IoU ≥ 0.5 labels. The top 20 boxes remain a prefix of each expanded shortlist.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a \
  --objective iou-at-least-half --hog-grid 7 --shortlist-size 50 \
  --output-dir artifacts/track_a_reranked_top50
```

| Shortlist on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 | Photos with a qualifying candidate |
| --- | ---: | ---: | ---: |
| Top 20 | 0.2804 | 28.25% (113/400) | 197/400 |
| Top 50 | **0.2894** | **29.75% (119/400)** | **235/400** |

The expanded model trained on 493,351 fold-held-out candidates. The 199,950 original training vectors and IoU labels matched exactly when selecting the top-20 prefix. On local test, 21 photos moved above IoU 0.5 and 15 moved below it.

#### Relax non-maximum suppression for the top 50

Apply IoU thresholds of 0.3 and 0.5 to identical SVM-scored windows for each fold-held-out photo. Compare candidate coverage within each person-grouped fold. Train the same classifier and 448 features on the 0.5 shortlists, and evaluate on the same 400 local test photos as the original top-50 model.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a \
  --objective iou-at-least-half --hog-grid 7 --shortlist-size 50 --nms-iou 0.5 \
  --output-dir artifacts/track_a_reranked_top50_nms50
```

| Held-out training fold | Photos | Qualifying candidate at NMS 0.3 | Qualifying candidate at NMS 0.5 |
| --- | ---: | ---: | ---: |
| 1 | 3,334 | 2,060 | 2,405 |
| 2 | 3,333 | 2,035 | 2,417 |
| 3 | 3,333 | 1,996 | 2,389 |
| Total | 10,000 | 60.91% | **72.11%** |

| Top-50 reranker on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 | Candidate coverage |
| --- | ---: | ---: | ---: |
| NMS 0.3 | 0.2894 | 29.75% (119/400) | 58.75% (235/400) |
| NMS 0.5 | **0.3060** | **34.00% (136/400)** | **71.25% (285/400)** |

The NMS 0.5 reranker trained on 499,693 fold-held-out candidates. On local test, 47 photos moved above the 0.5 IoU threshold and 30 moved below it.

#### Refine the selected hand box

Keep the HOG detector, NMS 0.5, and top-50 reranker fixed. Reconstruct the cached fold-held-out boxes and verify their IoUs against the training annotations. Use candidates with IoU ≥ 0.25 to fit four gradient-boosted regressors for center offsets and log-size changes. Limit movement to half a box dimension per axis and size changes to one-half through twice the original dimensions. Clip the refined box to the photo.

```sh
uv run --locked python -m hand_gesture_classification.refine_track_a_boxes
```

The command checks each original selection against the stored reranker output and saves paired predictions and the fitted regressors in `artifacts/track_a_refined/`.

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Fixed reranker, original box | 0.3060 | 34.00% (136/400) |
| Same selection after box refinement | **0.3515** | **42.00% (168/400)** |

The refiner trained on 35,845 fold-held-out candidates. Refinement moved 42 photos above the 0.5 IoU threshold and ten below it. A paired bootstrap resampling people gave a 95% interval of +0.0341 to +0.0570 for the mean-IoU gain.

#### Refine the shortlist before ranking

Reuse the NMS 0.5 top-50 candidate cache. Fit each fold's box refiner on candidates from the other folds and generate post-refinement IoU targets for its held-out people. Train a gradient-boosted regressor on these targets using the same 448 HOG, SVM, and geometry inputs. On local test, apply the saved full-training refiner to the fixed detector's shortlist and choose the box with the highest predicted post-refinement IoU.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_refined
```

The command reproduces the original rank-then-refine result and writes the paired comparison to `artifacts/track_a_reranked_after_refinement/`.

| Selection on the same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Threshold classifier, then refine the selected box | **0.3515** | **42.00% (168/400)** |
| Refine all boxes, then rank by predicted refined IoU | 0.3056 | 32.00% (128/400) |
| Best refined candidate, selected using the annotation | 0.6294 | 82.00% (328/400) |

The new regressor trained on 499,693 post-refinement IoU targets. Each target came from a refiner fit without that photo's fold. The new selection moved 15 photos above the threshold and 55 below it. The threshold classifier followed by refinement remains the strongest result on this split.

#### Add tall and wide HOG proposals

Around each cached square window, generate two rectangles with width-to-height ratios of 0.67 and 1.50. Preserve the center and area before clipping to the image. Compare square and expanded candidate coverage on the same person-grouped training folds. On those fold-held-out photos, compute HOG on each rectangular crop after resizing it to 64 × 64. The new model includes the seed window's SVM score and rank, the candidate geometry, and the aspect ratio.

The training run keeps all square boxes and rectangular positives. It also includes up to 12 nearby negative rectangles and 12 sampled background rectangles per photo. Fit the IoU-threshold classifier and box refiner on the combined candidates. At test time, rank all available boxes and refine the selected one.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_rectangles
```

The runner keeps the original square detector fixed, verifies the saved square-pipeline predictions, and writes the comparison to `artifacts/track_a_rectangles/`.

On the three person-grouped training folds, allowing rectangular boxes increased best-available mean IoU from 0.5549 to 0.5953 and candidate coverage from 72.11% to 77.73% at IoU ≥ 0.5.

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Square shortlist, rank then refine | **0.3515** | **42.00% (168/400)** |
| Square and rectangular shortlist, rank then refine | 0.3290 | 40.50% (162/400) |
| Best available expanded refined box, selected using the annotation | 0.6629 | 85.00% (340/400) |

The expanded model trained on 499,693 square candidates and 189,905 rectangular candidates. It increased the best available refined overlap, while the square pipeline remained the stronger end-to-end model on this split.

#### Match rectangle training weights to candidate frequency

Keep the square detector, rectangle candidates, and fitted rectangle refiner. Retrain the ranking classifier with all positive rectangles and a uniform sample of up to 12 rectangles per photo in each negative IoU band. Give each sampled negative weight equal to the number of eligible rectangles in its band divided by the number sampled. Square boxes and positive rectangles have weight one.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_rectangles \
  --weighted-reference artifacts/track_a_rectangles \
  --output-dir artifacts/track_a_rectangles_weighted
```

The runner checks that the test IDs and the best available raw and refined IoUs match the saved rectangle run on every photo.

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Square pipeline | **0.3515** | 42.00% (168/400) |
| Unweighted rectangle pipeline | 0.3290 | 40.50% (162/400) |
| Weighted rectangle pipeline, same refiner | 0.3507 | **44.00% (176/400)** |

The weighted rectangle positive rate was 1.68%, matching the full rectangle candidate pool. The reranker chose rectangles on 234 of 400 photos, compared with 386 for the original rectangle model. The two rectangle runs had identical candidate coverage and identical saved refiner parameters.

#### Rank with several IoU thresholds

Reuse the weighted rectangle sample, the fitted IoU ≥ 0.50 classifier, and the box refiner. Fit three more classifiers at IoU thresholds of 0.10, 0.25, and 0.75. Approximate expected IoU by integrating the four predicted threshold probabilities with linear interpolation between thresholds.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_rectangles \
  --ordinal-reference artifacts/track_a_rectangles_weighted \
  --output-dir artifacts/track_a_rectangles_ordinal
```

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Square pipeline | **0.3515** | 42.00% (168/400) |
| Weighted rectangle pipeline, IoU ≥ 0.50 classifier | 0.3507 | **44.00% (176/400)** |
| Weighted rectangle pipeline, four thresholds | 0.3064 | 36.00% (144/400) |

The four-threshold model reused the original 0.50 classifier and refiner. The training candidate counts, fold coverage, weight-adjusted positive rate, and local test candidate coverage matched the weighted single-threshold run.

#### Add colour and contour cues to the weighted classifier

Use the tuned YCbCr mask to add three ranking features for each existing box. Measure the mask fraction inside the box, the fraction in a band that extends 20% beyond each side, and the maximum IoU with a contour box. Keep the weighted sample, detector, candidate boxes, person-grouped folds, and IoU ≥ 0.5 labels. The saved refiner still receives the original 449 features.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_rectangles \
  --colour-reference artifacts/track_a_rectangles_weighted \
  --output-dir artifacts/track_a_rectangles_colour
```

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Square pipeline | 0.3515 | 42.00% (168/400) |
| Weighted rectangle classifier | 0.3507 | 44.00% (176/400) |
| Weighted rectangle classifier with colour and contour cues | **0.3983** | **47.75% (191/400)** |

Adding the three cues moved 47 photos above IoU 0.5 and 32 below it. A paired bootstrap resampling people gave a 95% interval of +0.0211 to +0.0744 for the mean-IoU gain over the weighted rectangle classifier. Candidate coverage and the refiner matched the weighted run.

#### Upweight high-scoring wrong boxes

Train a temporary reranker on two of the three person-grouped folds and score the third. On each held-out photo, flag the top-scoring box if it falls below IoU 0.5 and another sampled candidate reaches IoU 0.5. Repeat for all three folds. Multiply each flagged box's existing sample weight by three, then train the final reranker on all 10,000 training photos. The flags use IoU before refinement, which matches the classifier's training label.

```sh
uv run --locked python -m hand_gesture_classification.rerank_track_a_rectangles \
  --hard-negative-reference artifacts/track_a_rectangles_colour \
  --output-dir artifacts/track_a_rectangles_hard_negatives
```

| Same 400 local test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Weighted rectangle classifier with colour and contour cues | 0.3983 | 47.75% (191/400) |
| Same classifier with hard-negative weights | **0.4085** | **52.50% (210/400)** |

The three folds flagged 1,097, 1,089, and 1,106 candidates. On the local test set, 34 photos moved above the IoU threshold and 15 moved below it. The paired 95% bootstrap interval resampling people was −0.0114 to +0.0320 for the mean-IoU change. The refiner and per-photo candidate coverage matched the colour-cue run.

#### Compare both saved rerankers on 2,000 fresh test photos

Exclude everyone who appeared in the original 400-photo test from the existing person-disjoint local test split. Use seed 42 to draw 2,000 photos from the remaining pool. Score both saved rerankers on the same candidate boxes, colour cues, and box refiner.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_rerankers
```

The comparison writes aggregate metrics and paired per-photo scores to `artifacts/track_a_reranker_comparison_2000/`.

| Same 2,000 local test photos from 1,109 users | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Colour and contour cues | 0.4267 | 52.70% (1,054/2,000) |
| Colour and contour cues with hard-negative weights | **0.4309** | **53.05% (1,061/2,000)** |

Hard-negative weighting raised mean IoU by 0.0042 and the qualifying share by 0.35 percentage points. Of the 223 photos that changed sides of the threshold, 115 improved and 108 fell below it. The paired 95% bootstrap interval for the mean-IoU change was −0.0045 to +0.0129 when resampling users.

#### Train Track A on the full training split

Run the 2,000-photo comparison above to save its exact test manifest and the 10,000-photo model's scores. Then train and evaluate the same pipeline using all 65,656 photos from the person-disjoint training split.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a_full
```

The runner saves HOG windows, mined negatives, candidate features, fitted models, and test predictions in `artifacts/track_a_full/`. Rerun the same command and output directory to resume from the saved batches and fitted stages. Use `--workers` to limit parallel feature extraction. The full output includes `model.joblib`, `predictions.csv`, and `metrics.json`.

The full-data detector fits the same balanced, regularized squared-hinge objective as the smaller linear SVM using a streaming optimizer. Background windows use a deterministic random seed per photo so batches can be resumed independently. The reranker and refiner keep their existing features, labels, and settings. Feature batches live on disk. The reranker reads a disk-backed feature matrix and applies the fitted histogram bins in chunks.

| Training photos | Mean IoU on the same 2,000 test photos | Share at IoU ≥ 0.5 |
| ---: | ---: | ---: |
| 10,000 | 0.4309 | 53.05% (1,061/2,000) |
| 65,656 | **0.4434** | **55.15% (1,103/2,000)** |

The full-data run completed on the Mac CPU. Mean IoU rose by 0.0125, with a paired 95% bootstrap interval of +0.0022 to +0.0227 when resampling test users. The share at IoU ≥ 0.5 rose by 2.10 percentage points. Of the 332 photos that switched sides of the threshold, 187 moved above it and 145 fell below it.

#### Compare original and refined crops for IoU scoring

Reuse the full-run candidate cache. Train fold-specific copies of the box refiner on overlapping cached candidates from the other folds. These copies provide post-refinement IoU targets for the same 10,000 training photos for both scorers. Both regressors use the same candidate weights, detector and geometry values, HOG transform, and colour cues. One computes its image features on the original crop and the other on the corrected crop.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_refined_crops
```

The test uses the frozen full-data detector, proposals, and refiner for all three ranking methods. It matches the original test manifest and checks that the current model and best available refined boxes reproduce the full run's per-photo IoUs. Checkpoints and paired scores are in `artifacts/track_a_refined_crops/`.

| Scorer on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Current full-data threshold classifier | **0.4434** | **55.15% (1,103/2,000)** |
| Post-refinement IoU regressor, original crop | 0.3885 | 45.75% (915/2,000) |
| Post-refinement IoU regressor, corrected crop | 0.4360 | 52.80% (1,056/2,000) |

Both regressors trained on the same 689,012 candidates. Refreshing the crop gained 0.0475 mean IoU and 7.05 percentage points at the threshold. The paired 95% user-bootstrap interval for mean IoU was +0.0378 to +0.0575 versus the original-crop regressor and −0.0176 to +0.0029 versus the current full-data classifier.

#### Train the corrected-crop scorer on all 65,656 photos

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_refined_crops --full-training
```

The full run reuses the same fold refiners and complete feature batches from the 10,000-photo comparison when their source model and split match. It computes only corrected-crop features for the remaining cached proposals, keeps the same regression settings and candidate weights, and bins a disk-backed matrix in batches. The saved full-data detector and inference refiner are shared by both ranking methods on the exact same 2,000 test photos. Results are in `artifacts/track_a_refined_crops_full/`.

| Scorer on the same 2,000 test photos | Training photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: | ---: |
| Current threshold classifier | 65,656 | **0.4434** | **55.15% (1,103/2,000)** |
| Corrected-crop IoU regressor | 10,000 | 0.4360 | 52.80% (1,056/2,000) |
| Corrected-crop IoU regressor | 65,656 | 0.4357 | 52.50% (1,050/2,000) |

The full regressor used 4,525,609 candidates. Compared with the current classifier, 160 photos crossed above the IoU threshold and 213 fell below it. The paired 95% user-bootstrap interval for the mean-IoU difference was −0.0181 to +0.0029. The full regressor also scored 0.0003 lower in mean IoU than the 10,000-photo regressor on this test set.

#### Add a second pass for box edges

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_edge_refinement
```

Use the full corrected-crop feature cache and the fold-specific first-pass refiners. Train on first-pass boxes that overlap the annotation by at least 0.25 IoU. Four regressors predict left, top, right, and bottom offsets from the corrected-crop features. Horizontal offsets are fractions of the first-pass width, and vertical offsets are fractions of its height. Each edge can move by up to 25% of that dimension.

The test run keeps the original proposal and classifier pick for each of the same 2,000 photos. It applies the extra pass to every candidate, compares the box selected by the fixed classifier, and measures the highest achievable IoU within each version of the shortlist. Checkpoints and paired scores are in `artifacts/track_a_edge_refinement/`.

| Refiner on the same 2,000 test photos | Selected mean IoU | Selected share at IoU ≥ 0.5 | Best available mean IoU |
| --- | ---: | ---: | ---: |
| Current one-pass refiner | 0.4434 | 55.15% (1,103/2,000) | 0.6844 |
| One extra edge-refinement pass | **0.4807** | **59.20% (1,184/2,000)** | **0.7288** |

The edge regressors trained on 781,830 first-pass boxes from 62,134 photos. The extra pass moved 97 selected boxes above the IoU threshold and 16 below it. The paired 95% user-bootstrap interval for the selected mean-IoU gain was +0.0345 to +0.0403. Best available mean IoU rose by 0.0444, and 1,798 photos had a candidate at IoU ≥ 0.5, up from 1,744.

#### Add a third pass from two-pass crops

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_edge_refinement --third-pass
```

Fit a copy of the second-pass edge regressors for each fold using candidates from the other folds. Use these copies with the corresponding first-pass refiners to create two-pass training boxes. Keep candidates with IoU of at least 0.25 after each training pass, then extract fresh HOG and colour features around the two-pass box and learn a new set of edge offsets. Keep the same 25% per-edge movement limit.

On the same 2,000 test photos, use the saved first and second passes and keep the original classifier's candidate index. Verify that both earlier stages reproduce their saved results. Checkpoints and paired scores are in `artifacts/track_a_edge_refinement_third/`.

| Refiner on the same 2,000 test photos | Selected mean IoU | Selected share at IoU ≥ 0.5 | Best available mean IoU |
| --- | ---: | ---: | ---: |
| Two passes | 0.4807 | 59.20% (1,184/2,000) | 0.7288 |
| Three passes | **0.4990** | **60.35% (1,207/2,000)** | **0.7511** |

The third-pass regressors trained on 773,968 two-pass boxes from 61,985 photos. The third pass moved 29 selected boxes above the threshold and six below it. The paired 95% user-bootstrap interval for the selected mean-IoU gain was +0.0168 to +0.0198. Best available mean IoU rose by 0.0223, and 1,816 photos had a candidate at IoU ≥ 0.5, up from 1,798.

#### Blend the current classifier with final-crop IoU

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_final_crop_blend
```

Train an IoU regressor on cached proposals from 10,000 training photos. Generate the final boxes with person-held-out copies of all three refinement passes and compute HOG and colour features around the final box. The target is its IoU with the annotated box.

Use 1,000 photos from other training users to tune the weight in `classifier probability + weight × predicted final IoU`. Use the held-out detector, classifier, and refiners to score tuning photos. Freeze the chosen weight before evaluating the same 2,000 test photos with the saved detector, proposals, and refiners. The test checks that the classifier baseline and best available box IoUs match the saved three-pass run. Checkpoints and paired scores are in `artifacts/track_a_final_crop_blend/`.

| Scoring the same three-pass boxes on 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Current classifier | 0.4990 | 60.35% (1,207/2,000) |
| Classifier probability + 2 × predicted final IoU | **0.5207** | **62.30% (1,246/2,000)** |

The final-crop regressor trained on 689,012 candidates. The tuning set selected a weight of 2, raising tuning mean IoU from 0.4881 to 0.5317. On the test set, 147 photos moved above the threshold and 108 fell below it. The paired 95% user-bootstrap interval for the mean-IoU gain was +0.0117 to +0.0320. Best available mean IoU remained 0.7511 because both scorers used the same boxes.

#### Add context around the final crop

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_final_crop_blend --context
```

Append 441 HOG features and three colour and contour cues from a crop centred on the final box with twice its width and height, clipped to the image. Keep the previous 452 features and fit the same regressor with the same candidate weights and final IoU targets. The run reuses the fold refiners and checks the original features, weights, and targets against the tight-crop training cache.

Choose the blend weight using the same nine settings on the same 1,000 tuning photos. Compare with the saved tight-crop blend on the same 2,000 test photos. The detector, proposals, and all three refinement passes are fixed. Checkpoints and paired scores are in `artifacts/track_a_final_crop_context/`.

| Scorer on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Tight-crop blend | 0.5207 | 62.30% (1,246/2,000) |
| Tight crop plus 2× context | **0.5586** | **67.55% (1,351/2,000)** |

Both scorers selected a blend weight of 2. The context features raised mean IoU by 0.0379, with a paired 95% user-bootstrap interval of +0.0283 to +0.0471. Of the photos that changed sides of the threshold, 165 moved above it and 60 fell below it. Best available mean IoU remained 0.7511.

#### Add coarse context from a 4× crop

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_final_crop_blend --far-context
```

Keep the 896 tight and 2× features and append 84 from a crop four times as wide and tall as the final box, clipped to the image. Pool the 4× HOG into a 3×3 spatial grid with nine orientations per cell, and add the same three colour and contour cues. Reuse the existing 2× training features, candidate weights, and IoU targets. Tune the blend weight on the same 1,000 photos and compare both scorers on the same 2,000 test photos with all three box refiners fixed. Checkpoints and scores are in `artifacts/track_a_final_crop_far/`.

| Scorer on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Tight crop + 2× context | 0.5586 | 67.55% (1,351/2,000) |
| Tight crop + 2× and 4× context | 0.5593 | 67.80% (1,356/2,000) |

Both scorers selected a blend weight of 2. The 4× context gained 0.0007 mean IoU, with a paired 95% user-bootstrap interval of −0.0054 to +0.0069. Of the photos that crossed the threshold, 62 moved above it and 57 fell below it. Best available mean IoU remained 0.7511. The 2× scorer remains the default for comparison because this run found little evidence of a gain from the additional crop.

#### Add colour contours to the proposal shortlist

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_contour_proposals
```

Use the existing tuned YCbCr mask and its saved geometry ranker to generate contour boxes. Keep up to ten per photo after removing boxes with IoU ≥ 0.70 against a raw HOG proposal or a higher-ranked contour. Preserve all HOG square windows and replace the lowest-ranked HOG rectangle variants with the contours for a same-budget comparison.

Measure the best available box on the same 2,000 test photos with raw contours and with contours passed through the three saved refiners. To refine a contour, compute its own HOG and geometry and borrow scanner metadata from the most overlapping square, or the closest square centre when there is no overlap. Also measure adding the refined contours without replacements to see whether dropping HOG candidates costs coverage. The experiment measures candidate quality using the annotations. It does not fit a new mixed-shortlist ranker. Checkpoints and scores are in `artifacts/track_a_contour_proposals/`.

| Proposal list on the same 2,000 test photos | Best available mean IoU | Photos with a candidate at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Current HOG proposals after three passes | 0.7511 | 90.80% (1,816/2,000) |
| Replace low-ranked HOG rectangles with raw contours | **0.7574** | **91.75% (1,835/2,000)** |
| Replace low-ranked HOG rectangles with refined contours | 0.7556 | 91.60% (1,832/2,000) |
| Keep all HOG proposals and add refined contours | 0.7567 | **91.75% (1,835/2,000)** |

The same-budget raw contour variant recovered 23 of 184 HOG misses and lost four previously covered photos. Its best available mean IoU rose by 0.0063, with a paired 95% user-bootstrap interval of +0.0044 to +0.0083. It replaced about six rectangle candidates per photo on average within the existing budget of about 150.

#### Train one reranker for HOG and raw contour boxes

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_mixed_reranker
```

Train on the same 10,000 photos used for the existing context scorer. Reuse held-out HOG crops, IoUs, and sampling weights. Generate raw contour proposals with a separate geometry ranker trained outside each photo's person fold. Apply the same replacement rule to the cached HOG rows, keeping all square windows and replacing the lowest-ranked rectangle variants.

The regressor sees tight and 2× crop features, a contour flag, and separate score columns for HOG classifier probability and contour geometry predicted IoU. It learns the IoU of the final three-pass HOG box or the raw contour box and picks the highest predicted IoU. On the same 2,000 test photos, compare against the frozen context scorer and verify both shortlist ceilings. The output also counts contour picks and recoveries among the 23 photos where the original shortlist had no good box and the mixed shortlist did.

| Reranker on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Best available mean IoU |
| --- | ---: | ---: | ---: |
| Existing 2× context blend on HOG | 0.5586 | 67.55% (1,351/2,000) | 0.7511 |
| Mixed HOG and raw-contour IoU regressor | 0.5599 | 68.40% (1,368/2,000) | 0.7574 |

The mixed scorer trained on 741,207 candidates, including 62,696 contours. It selected a contour on 21 test photos. Three of those picks reached IoU 0.5, including one of the 23 recoverable photos. The paired 95% user-bootstrap interval for the mean-IoU change was −0.0064 to +0.0092. Overall, 97 photos moved above the threshold and 80 moved below it.

#### Add pairwise ranking on the three-pass boxes

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_final_pairwise
```

Reuse the 2× context feature cache and the final IoUs from 10,000 person-held-out training photos. Give XGBoost the photo ID as its ranking group and use IoU in 0.05 steps as graded relevance. The pairwise objective compares boxes within a photo and samples pairs around its five highest-scored candidates. Train with the cached candidate rows and equal photo-group weights.

Turn the pairwise output into a within-photo percentile and add it to the frozen 2× context blend. Choose its weight by mean IoU on the same 1,000 tuning photos, then compare on the same 2,000 test photos. The detector, proposals, all three refinement passes, and the existing blend remain fixed. The run verifies the baseline score and best available candidate IoU on both sets. Checkpoints and paired predictions are in `artifacts/track_a_final_pairwise/`.

| Scorer on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Existing 2× context blend | 0.5586 | 67.55% (1,351/2,000) |
| Existing blend + pairwise percentile | 0.5613 | 67.60% (1,352/2,000) |

The pairwise model trained on 689,012 candidates. Tuning selected a pairwise weight of 1, raising tuning mean IoU from 0.5526 to 0.5624. On the test set, 39 photos moved above the threshold and 38 moved below it. The paired 95% user-bootstrap interval for the mean-IoU change was −0.0023 to +0.0079. Best available mean IoU remained 0.7511.

#### Compare initial HOG detectors with and without 2× context

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_detector_context
```

Run a matched 10,000-photo detector pilot. Both arms use the same padded and scanner-aligned positives, random backgrounds, and regularized balanced linear SVM with `C=0.01`. Mine up to three false positives per preliminary detector per photo, take the union, and give both final fits those same negatives. The context detector adds 54 features to HOG. It pools YCbCr, horizontal and vertical edge strength, and gradient magnitude over a 3×3 grid in a neighbourhood twice the window size.

Use the same window grid, positive-margin filter, NMS at 0.5, and top-50 shortlist. Report top-1, top-5, and top-50 recall at IoU ≥ 0.5 on the same 2,000 held-out photos. For the refined-box diagnostic, expand both shortlists with the same rectangle variants and apply the three frozen HOG refiners to every candidate. Measure the best box using annotations and report threshold recoveries and losses. Checkpoints and paired scores are in `artifacts/track_a_detector_context/`.

| Metric on the same 2,000 test photos | HOG | HOG + 2× context |
| --- | ---: | ---: |
| Top-1 recall at IoU ≥ 0.5 | 15.50% (310/2,000) | **24.35% (487/2,000)** |
| Top-5 recall at IoU ≥ 0.5 | 35.00% (700/2,000) | **49.45% (989/2,000)** |
| Top-50 recall at IoU ≥ 0.5 | 75.70% (1,514/2,000) | **84.65% (1,693/2,000)** |
| Best refined mean IoU | 0.7475 | **0.7737** |
| Photos with a refined candidate at IoU ≥ 0.5 | 90.75% (1,815/2,000) | **93.30% (1,866/2,000)** |

Both fits used the same 137,534 initial windows and 39,785 mined windows. At top 50, context recovered 252 photos and lost 73. After refinement it recovered 100 and lost 49. Best refined mean IoU rose by 0.0262, with a paired 95% user-bootstrap interval of +0.0207 to +0.0318. The context pilot also recovered 99 of the 184 misses from the saved full-data HOG shortlist. These results measure the candidate pool using annotations.

#### Refit the reranker for the initial context detector

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_context_detector_rerank
```

Fit the 2× context detector on the other person folds for each of the same 10,000 detector-pilot training photos. Each fold repeats the pilot's shared hard-negative mining procedure with preliminary HOG and context models. Generate training candidates with the held-out detector and the saved fold refiners. Refit the threshold classifier, including its held-out hard-negative weights, and the final-box IoU scorer with tight and 2× features.

Choose the blend weight on 1,000 photos from training users absent from the detector and reranker fit. Keep the saved context detector and all three full-data refiners fixed for testing. Compare against the saved 2× context blend on the same 2,000 test photos and check that the best available box scores match the detector pilot. Checkpoints and paired scores are in `artifacts/track_a_context_detector_rerank/`.

| Pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Best available mean IoU |
| --- | ---: | ---: | ---: |
| HOG detector + existing 2× context blend | 0.5586 | 67.55% (1,351/2,000) | 0.7511 |
| HOG + 2× detector context + refitted blend | **0.5817** | **71.85% (1,437/2,000)** | **0.7737** |

The new ranking models trained on 703,801 candidates. The tuning set selected a blend weight of 2. On test, mean IoU rose by 0.0231, with a paired 95% user-bootstrap interval of +0.0137 to +0.0330. Of the photos that crossed IoU 0.5, 184 moved above it and 98 fell below it. The best available candidates matched the detector pilot per photo.

#### Compare boosted trees with the context SVM

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_detector
```

Train a 200-tree XGBoost classifier on the same 177,319 contextual windows and balanced class weights as the SVM. Use the same HOG and 2× features, window grid, positive-margin filter, NMS, and top-50 shortlist. Apply the frozen three-pass refiner and compare its best available box using annotations. The refiner receives each detector's own margins, so this also checks how the existing box models transfer to boosted scores.

Record scan time per photo, including feature extraction, scoring, and NMS, with image decoding and box refinement excluded. Alternate detector order and run both on the same Mac with the same worker count. Predictions and checkpoints are in `artifacts/track_a_boosted_detector/`.

| Metric on the same 2,000 test photos | Context SVM | Boosted context detector |
| --- | ---: | ---: |
| Top-1 recall at IoU ≥ 0.5 | 24.35% | **41.55%** |
| Top-5 recall at IoU ≥ 0.5 | 49.45% | **68.65%** |
| Top-50 recall at IoU ≥ 0.5 | 84.65% | **89.95%** |
| Best refined mean IoU | 0.7737 | **0.7914** |
| Photos with a refined candidate at IoU ≥ 0.5 | 93.30% (1,866/2,000) | **95.25% (1,905/2,000)** |
| Median scan time | **195 ms** | 213 ms |

Boosting recovered 182 top-50 square-window misses and lost 76 previous hits. After refinement, it recovered 77 photos and lost 38. The paired 95% user-bootstrap interval for the best refined mean-IoU gain was +0.0124 to +0.0230. Median scan time rose by about 17 ms on the six-worker Mac run. The best available box uses the annotations to choose a candidate.

#### Compare 10,000-photo and full-data boosted detectors end to end

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank --full-training
```

Fit boosted copies of the detector for each person fold and generate proposals for the same 10,000 reranker-training photos. Refit the original-window classifier and the final 2× crop IoU scorer. Choose their blend weight on the same separate 1,000 photos using held-out detectors and refiners for both arms. Use the fixed full-data refiners and the same 2,000 photos for the test.

The full-data run reuses the pilot window banks and adds the other 55,656 training photos. It generates additional hard negatives with the same frozen preliminary miners, including the held-out miners for each fold. It streams feature batches from disk into a quantized training matrix with the same tree settings and class weighting. The `--external-memory` option also keeps the quantized matrix on disk. The reranker, tuning and test photo counts stay fixed so the comparison measures increasing detector training data. Checkpoints and scores are in `artifacts/track_a_boosted_rerank/` and `artifacts/track_a_boosted_rerank_full/`.

| Pipeline on the same 2,000 test photos | Detector training photos | Mean IoU | Share at IoU ≥ 0.5 | Best available mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Context SVM + refitted blend | 10,000 | 0.5817 | 71.85% (1,437/2,000) | 0.7737 |
| Boosted detector + refitted blend | 10,000 | 0.6069 | 75.40% (1,508/2,000) | 0.7914 |
| Boosted detector + refitted blend | 65,656 | **0.6147** | **76.05% (1,521/2,000)** | **0.7958** |

The boosted pilot's blend weight was 2. Its mean-IoU gain over the context SVM had a paired 95% user-bootstrap interval of +0.0150 to +0.0353. It gained 186 threshold passes and lost 115, for a net gain of 71.

The full-data detector used 1,164,601 labeled windows and selected a blend weight of 4. On the same test photos it gained 0.0078 mean IoU over the boosted pilot, with a paired 95% user-bootstrap interval of +0.0007 to +0.0148 and a net increase of 13 photos at IoU ≥ 0.5. Using the annotations to choose the best refined candidate would give 0.7958 mean IoU, with at least one candidate at IoU ≥ 0.5 on 1,920 of the 2,000 photos.

Of the full-data blend's 479 misses at IoU ≥ 0.5, 399 had a qualifying box available and 80 had none. At IoU ≥ 0.75, 640 photos had a qualifying box that the blend passed over and 542 had none.

#### Measure a separate vote from the boosted detector

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank --full-training --detector-score-blend
```

Run the flag against a completed boosted blend. Omit `--full-training` for the 10,000-photo arm. Keep both trained scores and all candidate boxes fixed. Add a weight times the within-photo percentile of the original boosted detector margin. A square and its rectangle variants share the same detector margin. Tune the extra weight on the same 1,000 photos, including zero in the grid, and compare the selected result on the same 2,000 photos. Scores are in the completed run's `detector_score/` directory.

Tuning chose zero for the pilot (0.6071 mean IoU) and 0.0625 for the full-data detector (0.6081, up from 0.6065 with zero). The full-data setting had the highest tuning score and reached 0.6151 mean IoU and 76.05% at IoU ≥ 0.5 on the test set. The test gain in mean IoU was +0.0004, with a paired 95% user-bootstrap interval of −0.0005 to +0.0014. The original full-data blend remains the reference.

#### Scale the reranker to 30,000 photos

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank \
  --full-training --reranker-training-photos 30000
```

Start with the completed full-data run. Keep its detector, proposal settings, refiners, and person folds fixed. Retain the original 10,000 reranker photos and add 20,000 photos from training users outside the existing tuning set. Reuse the reference's complete candidate batches and build new batches with the person-held-out models. Refit the classifier, its hard-negative miners, and the final-crop IoU scorer. Select the blend weight on the same 1,000 tuning photos and compare against the 10,000-photo reranker on the same 2,000 test photos. The report checks that the best available IoU matches the reference per photo and counts misses recovered and hits lost at IoU ≥ 0.5. Checkpoints, predictions, and metrics are saved in `artifacts/track_a_boosted_rerank_full_30000/`.

| Reranker training photos | Blend weight | Tuning mean IoU | Test mean IoU | Test share at IoU ≥ 0.5 |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 4 | 0.6065 | 0.6147 | 76.05% (1,521/2,000) |
| 30,000 | 2 | 0.6128 | 0.6172 | 76.60% (1,532/2,000) |

Of the 30,000 training photos, 29,981 yielded candidates, for a total of 2,108,639 boxes. The larger reranker recovered 65 test misses and lost 54 hits. Its mean-IoU gain was +0.0025, with a paired 95% user-bootstrap interval of −0.0031 to +0.0080. Best available mean IoU remained 0.7958. Among the larger model's 468 misses at IoU ≥ 0.5, 388 had a qualifying box available.

#### Compare final-box selection rules

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank \
  --full-training --reranker-training-photos 30000 --selection-trials
```

Start with the completed 30,000-photo reranker. Cache the refined boxes and both trained scores once per photo. Compare a shallow tree that selects a blend weight, a geometric vote from boxes derived from distinct detector windows, and a learned correction on the top 20 boxes. Train and score the learned rules in person-grouped folds within the same 1,000 tuning photos. Select settings by tuning mean IoU and fit the chosen learned rules on all tuning photos before applying them to the 2,000 test photos. The default command checks that the fixed blend and the best available IoU match the saved reranker per photo. Add `--tune-only` to measure the tuning results without scoring the test set. Checkpoints and paired results are in the completed run's `selection_trials/` directory.

On the tuning photos, using the annotations to pick among blend weights 1, 2, and 4 would yield 0.6380 mean IoU, compared with 0.6128 for the fixed weight of 2. It would recover 32 additional overlaps at IoU ≥ 0.5. The adaptive tree's held-out tuning score was 0.6126. The geometric vote peaked at the top of the initial weight grid, so the search added 0.6, 0.8, and 1.2 before scoring the test photos.

| Selection rule | Tuning mean IoU | Test mean IoU | Test share at IoU ≥ 0.5 | Misses recovered | Hits lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed blend | 0.6128 | 0.6172 | 76.60% | | |
| Adaptive blend weight | 0.6126 | 0.6160 | 76.40% | 7 | 11 |
| Geometric vote | **0.6194** | **0.6231** | **77.20%** | 50 | 38 |
| Learned score correction | 0.6162 | 0.6191 | 76.70% | 9 | 7 |

The geometric vote added 0.0059 mean IoU over the fixed blend on the test photos, with a paired 95% user-bootstrap interval of +0.0007 to +0.0112. Test best available mean IoU remained 0.7958. The vote uses mean overlap with up to five proposals from different seed windows and adds it to the blend score with the tuning-selected weight of 1.2.

#### Refine the geometric vote's winning box

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_vote_fusion
```

Start with the cached selection trial. Leave the detector, candidate boxes, and winning index fixed. Average the corners of the geometric vote's neighbors from distinct detector windows, weighting each by its IoU with the winner. The tuning grid includes zero movement. The 1,000 tuning photos selected a minimum neighbor IoU of 0.55 and movement halfway toward the weighted average, raising tuning mean IoU from 0.6194 to 0.6237.

| Selection on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Geometric vote | 0.6231 | 77.20% (1,544/2,000) | 41.60% (832/2,000) |
| Geometric vote + fusion | **0.6269** | **78.20% (1,564/2,000)** | **42.20% (844/2,000)** |

Fusion gained 0.0038 mean IoU, with a paired 95% user-bootstrap interval of +0.0019 to +0.0057. At IoU ≥ 0.5 it recovered 40 misses and lost 20 hits. At IoU ≥ 0.75 it recovered 100 and lost 88. Per-photo boxes and scores are in the completed reranker's `vote_fusion/` directory.

#### Test edge snapping after box fusion

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fusion_edge_snap
```

Start with the saved fusion run. Search for a parallel grayscale edge near each side of the fused box. A candidate edge must have a gradient in the direction perpendicular to the side and meet the strength cutoff along at least 40% of the middle of the side being checked. Tune the search width and strength on the same 1,000 photos, including zero movement. The tuning set preferred zero movement at 0.6237 mean IoU. The best moving setting used a search radius of 4% of the box dimension and a minimum gradient of 0.06 on intensities scaled to [0, 1]. It scored 0.6221 on tuning.

| Method on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Box fusion | **0.6269** | **78.20% (1,564/2,000)** | **42.20% (844/2,000)** |
| Box fusion + best moving edge snap | 0.6255 | 78.05% (1,561/2,000) | 41.75% (835/2,000) |

The edge snap moved 431 boxes. It reduced mean IoU by 0.0014, with a paired 95% user-bootstrap interval for the change of −0.0018 to −0.0010. Keep box fusion as the reference. Coordinates and paired scores are in the completed reranker's `fusion_edge_snap/` directory.

#### Rescore the five strongest fused boxes

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_boosted_rerank \
  --full-training --reranker-training-photos 30000 --fused-shortlist
```

Start with the completed box fusion run. Keep the detector, refiners, and original geometric vote fixed. Take the five highest voting boxes from distinct detector windows, apply the existing fusion rule to each, and recompute the crop score from each fused box and its 2× context. Keep the pre-fusion geometry features that the crop model was trained to use. An update weight of zero reproduces the saved fused winner. An update weight of one replaces the original crop score and retains the classifier and geometric agreement scores.

On the 1,000 tuning photos, the best fused alternative was available at a mean IoU of 0.6888, compared with 0.6237 for the fused winner. Selecting it with the annotations would rescue 77 misses at IoU ≥ 0.5 and 108 at IoU ≥ 0.75. The crop scorer chose update weight 1.0 on tuning and reached 0.6269 mean IoU. Checkpoints, selected boxes, and paired scores are in the reranker run's `fused_shortlist/` directory.

| Method on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Fusion of the geometric vote's winner | **0.6269** | **78.20% (1,564/2,000)** | **42.20% (844/2,000)** |
| Fresh crop score on the five fused boxes | 0.6234 | 77.75% (1,555/2,000) | 41.55% (831/2,000) |

Rescoring changed 327 winners and reduced mean IoU by 0.0034, with a paired 95% user-bootstrap interval for the change of −0.0063 to −0.0009. The best of the five fused boxes had 0.6865 mean IoU when chosen using the annotations. Retain fusion of the geometric vote's winner as the reference.

#### Train a boosted detector on direct rectangular windows

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_direct_rectangles
```

The detector scans aspect ratios 0.5, 0.67, 1, 1.5, and 2 on the existing image pyramid at an 8-pixel stride. Its handcrafted features pool YCbCr, gradient magnitude, and six unsigned gradient orientations over a 4×4 grid. The first 24 trees screen the dense windows, and the full booster scores the best 128 windows per scale and aspect ratio before nonmaximum suppression. Train on the original 10,000-photo sample and mine false positives from 768 eligible photos per detector. Fit separate detectors for the three person-held-out folds.

Measure whether the first 5 and first 50 windows after nonmaximum suppression include a raw box at IoU ≥ 0.5 on the same 1,000 tuning photos. Compare to the 10,000-photo and 65,656-photo HOG boosters using the corresponding held-out detector for each person. Refit both reranker scores on new proposals for the same 10,000 training photos. Keep the existing refiners, geometric vote, and box fusion. Choose the blend on tuning and compare with the existing fusion pipeline on the same 2,000 person-held-out test photos. Checkpoints and predictions are in `artifacts/track_a_direct_rectangles/`.

| Detector | Detector training sample | Top-5 coverage at IoU ≥ 0.5 | Top-50 coverage at IoU ≥ 0.5 | Top-50 best mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Contextual HOG boost | 10,000 | 68.8% | 89.5% | 0.6102 |
| Contextual HOG boost | 65,656 | 67.8% | 88.4% | 0.6120 |
| Direct rectangular boost | 10,000 | **71.7%** | **93.2%** | **0.6610** |

These are raw-window scores on the 1,000 tuning photos before reranking or box refinement. The training sample column gives the size of the detector's training pool. Each person is scored by the corresponding fold detector trained on the other two folds.

| Pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Full-data HOG detector + box fusion | 0.6269 | 78.20% (1,564/2,000) | 42.20% (844/2,000) |
| Direct rectangles + refitted reranker + box fusion | 0.6250 | 77.90% (1,558/2,000) | 41.45% (829/2,000) |

The direct reranker used 500,000 boxes and selected a blend weight of 1.0. Mean IoU changed by −0.0019, with a paired 95% user-bootstrap interval of −0.0108 to +0.0070. At IoU ≥ 0.5, it recovered 119 misses and lost 125 hits. The notebook's IoU function reproduced both scores per photo.

The direct detector found stronger raw windows on tuning, but the best refined box averaged 0.7735 there, versus 0.7964 for full-data HOG. The direct pipeline refines 50 windows. The HOG pipeline expands its squares into rectangle variants before refinement. Keep the existing HOG and fusion pipeline as the reference.

#### Combine HOG and direct rectangles within 150 proposals

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_combined_proposals
```

Keep both detectors, all three refiners, the geometric vote, and box fusion fixed. Give up to 50 of the HOG reference's 150 refinement slots to direct rectangular windows. Fill the other slots with HOG windows and their rectangle variants in seed-rank order. Give both fitted scores the detector source alongside the existing within-detector rank. Reuse the person-held-out feature caches for the original 10,000 training photos and retain the original weights on the sampled HOG proposals. Person-grouped reranker folds mine hard negatives before the final classifier fit.

Choose the crop-score weight on the same 1,000 tuning photos and compare against the HOG and fusion reference on the same 2,000 person-held-out test photos. The report records the count of proposals per source and guarantees a maximum of 150 per photo. Checkpoints and predictions are saved under `artifacts/track_a_combined_proposals/`.

The combined reranker fit 1,014,840 candidates. Tuning selected a crop-score weight of 1.0 and reached 0.6353 mean IoU, up from 0.6237 for HOG and fusion. The best available refined candidate reached 0.8130 mean IoU on tuning. The maximum was 150 proposals per photo on both tuning and test.

| Pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| HOG + box fusion | 0.6269 | 78.20% (1,564/2,000) | 42.20% (844/2,000) |
| HOG + direct rectangles + shared reranker + box fusion | **0.6383** | **79.75% (1,595/2,000)** | **43.00% (860/2,000)** |

The gain was +0.0114 mean IoU, with a paired 95% user-bootstrap interval of +0.0048 to +0.0180. At IoU ≥ 0.5 the combined model recovered 90 misses and lost 59 hits. Direct rectangles supplied 974 of the final 2,000 winning seeds. Using the annotations to choose the best available refined box would reach 0.8116 mean IoU. The notebook's IoU function reproduced both scored pipelines per photo.

#### Add a photo-grouped graded ranker to the combined pipeline

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_combined_proposals --graded-ranker
```

Start with the completed combined run. Train an XGBoost NDCG ranker on the cached final-crop and context features, grouping candidates by training photo. The relevance grade is the floor of 20 times the IoU after refinement, with possible grades from 0 to 20. Use linear gains and give each photo group equal weight. Both detectors, the 150-box budget, refiners, existing blend, and fusion settings stay fixed.

Add the graded score as a within-photo percentile to the existing geometric vote. Keep the original fusion neighbors and choose the added score's weight on the same 1,000 tuning photos, including zero. If zero wins, test the best nonzero setting as a diagnostic. Replay the existing fused boxes and candidate ceiling per photo before comparing on the same 2,000 test photos. Checkpoints and paired predictions are in the combined run's `graded_ranker/` directory.

The ranker trained on 1,014,840 candidates in 10,000 photo groups. On tuning, the fixed blend with fusion scored 0.6353. The best nonzero weight was 0.0625 and scored 0.6351, so tuning retained the fixed blend. Using the annotations to select a refined box before fusion gave 0.7053 mean IoU among the current top five, 0.7649 among the top 20, and 0.8130 across the full proposal pool.

| Pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Combined proposals + shared reranker + box fusion | 0.6383 | 79.75% (1,595/2,000) | 43.00% (860/2,000) |
| Combined pipeline + graded vote at 0.0625 | 0.6387 | 79.75% (1,595/2,000) | 42.95% (859/2,000) |

The nonzero weight changed 48 final boxes. The mean-IoU change was +0.0004 with a paired 95% user-bootstrap interval of −0.0007 to +0.0015. The notebook's IoU reproduced both scores per photo. Keep the tuning-selected zero weight as the reference.

#### Train a challenger with a local hand-colour boundary cue

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_combined_proposals --challenger
```

Keep the combined detector, 150-box budget, refiner, and fusion settings fixed. For each proposed winner, apply the existing fusion rule and train a regressor to predict its IoU gain over the geometric vote's fused winner. Build the training comparisons with fold-held-out detectors and refiners on 3,000 photos from people outside the combined reranker's training and tuning sets. Include every alternative and normalize its training weight by the number of alternatives on that photo.

Compare a challenger using geometry and existing scores with the same challenger plus a colour cue. Estimate foreground chroma from the geometric winner's center and background chroma from its surrounding ring. Measure the estimated foreground likelihood in strips just inside and outside each alternative's four sides. Both regressors choose the minimum predicted gain needed to switch on the same 1,000 tuning photos, including an option to keep all original picks. On the same 2,000 test photos, compare all three IoU metrics and count how often choices from rank 21 or lower improve or worsen overlap. Feature caches and paired scores are in the combined run's `challenger/` directory.

The training set had 2,584 people and yielded 437,024 alternatives. On tuning, the geometry and score challenger selected a predicted gain threshold of 0.10 and reached 0.6366 mean IoU. The colour challenger selected zero as its threshold and reached 0.6370. The fixed combined pipeline scored 0.6353. A threshold of zero still requires a positive predicted gain to switch.

| Method on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 | Winners originally ranked 21 or lower |
| --- | ---: | ---: | ---: | ---: |
| Fixed combined pipeline | 0.6383 | 79.75% (1,595/2,000) | 43.00% (860/2,000) | 0 |
| Geometry and score challenger | 0.6402 | 79.95% (1,599/2,000) | 43.10% (862/2,000) | 12 |
| Challenger with colour | 0.6418 | 80.10% (1,602/2,000) | 43.95% (879/2,000) | 173 |

The geometry and score challenger changed 35 winning proposals. Its 12 deep picks improved six photos, worsened four, and tied two. The colour challenger changed 1,686 winning proposals. Its 173 deep picks improved 68 photos, worsened 80, and tied 25, for a mean change of −0.0171 on that subset. Its overall gain of +0.0035 had a paired 95% user-bootstrap interval of −0.0005 to +0.0076. The notebook's IoU reproduced the scores from the saved box coordinates. Keep the fixed combined pipeline as the reference.

#### Refit the final box correction with combined winners fixed

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_combined_proposals --last-refiner
```

Use the first two existing refinement passes to generate training boxes from the combined pool. The detector and those refiners leave out each training person's fold. The 3,000 training photos come from people outside the combined reranker's training and tuning sets. Train four regressors on fresh crop features, normalized box geometry, pixel aspect ratio, and detector source. Their targets are center shifts relative to the two-pass box size and log width and height changes. Retain boxes at IoU ≥ 0.25 for fitting and give each contributing photo equal total weight.

Replay the original last pass and reranker to freeze the winning proposal, its fusion neighbors and their weights. Compare the original box with the new correction at strengths from zero to one. Select by winning-box mean IoU on the same 1,000 tuning photos and track the best available refined IoU across all proposals before fusion. Report both quantities on the same 2,000 test photos, along with the shares at IoU ≥ 0.5 and IoU ≥ 0.75. Checkpoints and paired predictions are in the combined run's `last_refiner/` directory.

The replacement trained on 126,282 eligible proposals from 2,973 of the 3,000 photos. On tuning, strength zero retained the highest winning-box mean IoU, 0.6353, and the highest best-available mean IoU, 0.8130. A full replacement scored 0.6221 and 0.7974. The best moving setting used strength 0.25 and scored 0.6347 and 0.8114. The test comparison uses that moving setting as a diagnostic of the attempted correction.

| Method on the same 2,000 test photos | Winning-box mean IoU | Best available mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: | ---: |
| Existing last pass | **0.6383** | **0.8116** | **79.75%** (1,595/2,000) | **43.00%** (860/2,000) |
| Refitted last pass at strength 0.25 | 0.6367 | 0.8092 | 79.65% (1,593/2,000) | 42.75% (855/2,000) |

The winning-box change was −0.0015, with a paired 95% user-bootstrap interval of −0.0022 to −0.0009. Best available mean IoU fell by 0.0024. The notebook's IoU reproduced the winning-box scores per photo. Keep the existing last pass.

#### Add a learned hand-foreground vote

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_combined_proposals --foreground-map
```

Train a patch classifier on up to 3,000 photos from people outside the combined reranker's training set and both evaluation sets. The annotations supply weak labels: the center of a hand box provides foreground samples whose chroma fits the center better than the surrounding ring. Regions outside a padded box provide background examples, including chroma-matched hard negatives. The classifier uses local YCbCr means, luminance variation, and pooled gradients at four scales. It predicts across the photo before any box is chosen.

Give existing refined proposals an extra vote based on foreground density inside versus just outside the box and on overlap with the foreground map. Keep the detector, candidate budget, refinement passes, existing vote, and fusion settings fixed. On the same 1,000 tuning photos, compare the best available IoU in the top five and top 20. For settings that improve either shortlist's best available mean IoU, choose the weight with the highest final winning-box mean IoU on tuning. Evaluate the same 2,000 test photos only if a weight clears that shortlist check. Checkpoints and results are under the combined run's `foreground_map/` directory.

Of the 3,000 training photos, 2,854 supplied sufficiently clear examples. They yielded 61,858 foreground and 136,992 background patches. Tuning selected a vote weight of 0.25 and raised winning-box mean IoU from 0.6353 to 0.6364.

| Refined shortlist on the 1,000 tuning photos | Best top-5 mean IoU | Top-5 coverage at IoU ≥ 0.5 | Best top-20 mean IoU | Top-20 coverage at IoU ≥ 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Combined ranking | 0.7053 | 86.7% | 0.7649 | 91.0% |
| Combined ranking + foreground vote | 0.7076 | 86.7% | 0.7659 | 91.1% |

| Method on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Combined pipeline | 0.6383 | 79.75% (1,595/2,000) | 43.00% (860/2,000) |
| Combined pipeline + foreground vote | **0.6417** | **80.20% (1,604/2,000)** | **43.10% (862/2,000)** |

The foreground vote changed 190 output boxes. The mean-IoU gain was +0.0034, with a paired 95% user-bootstrap interval of +0.0002 to +0.0067. At IoU ≥ 0.5 it recovered 21 misses and lost 12 hits. At IoU ≥ 0.75 it recovered 10 and lost eight. The notebook's IoU reproduced both scores per photo, and per-photo candidate counts and best available IoUs matched the fixed combined pipeline.

#### Scale the combined detector, shared reranker, and foreground map

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_full_combined
```

Fit the final direct rectangle detector, shared reranker, and foreground map on the full 65,656-photo training split. During tuning, remove all 2,660 photos from the 949 tuning people. Train direct fold detectors for out-of-fold reranker features with those people excluded, and use the existing person-held-out HOG detector and refiners. The 1,000 tuning photos select the crop-score and foreground-score weights. Freeze both weights before fitting the final shared reranker and foreground map with the additional photos and evaluating on the same 2,000 test photos.

The run reuses the original direct detector's complete window batches and the complete HOG candidate batches from its 30,000-photo reranker experiment. To keep the full reranker feasible on the Mac, sample up to 28 proposals per detector source and photo across four IoU bands. Preserve the original HOG sampling weights and adjust each retained box's weight for its probability of selection. Inference keeps the original 150-proposal budget, HOG detector, refinement passes, geometric vote, and fusion rule.

The command resumes from `artifacts/track_a_full_combined/`. Use `--prepare-only` to checkpoint just the direct detector fits. After initialization, the independent foreground feature cache can be built with `--foreground-patches-only`.

The final direct detector fit 2,295,988 windows. All 65,656 training photos contributed to the shared reranker's 1,871,533 training proposals. The foreground model extracted 4,273,150 usable patches from 62,481 photos. Tuning on the 1,000 fixed photos selected a crop weight of 4 and a foreground weight of 1, with mean IoU 0.6420. The final models used these locked weights and the same 150-proposal inference budget.

| Method on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Combined pipeline with foreground vote | 0.6417 | **80.20%** (1,604/2,000) | 43.10% (862/2,000) |
| Combined pipeline with full-data fits | **0.6432** | 79.25% (1,585/2,000) | **45.25%** (905/2,000) |

The mean-IoU gain was +0.0015, with a paired 95% user-bootstrap interval of −0.0044 to +0.0076. The full-data fit had 19 fewer passes at IoU ≥ 0.5 and 43 more at IoU ≥ 0.75. Best available mean IoU across the full proposal pool was 0.8112. The notebook's IoU function reproduced both pipelines' per-photo scores.

#### Compare fine direct-detector channels and a larger hard-negative bank

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fine_detector
```

Use the same 62,996-photo pool and person folds as the full-data tuning fits. Compare the saved 4×4 direct detector with an 8×8 version that divides gradient strength by its local 11-pixel mean plus a floor. The matched-bank arm keeps the 8-pixel scan, aspect ratios, original sampled windows, 200-tree booster, mining threshold, and 768 mining photos per fold. The second arm adds 2,304 distinct mining photos per fold using the same preliminary detector and reuses the first bank. That comparison changes only the hard-negative bank size.

Apply the existing three refinement passes to the five best detector proposals and preserve their detector order. Measure the refined first pick and the best available refined box among those five on the same 1,000 tuning photos. This comparison uses no reranker, fusion, or test photos. Checkpoints and per-photo boxes are in `artifacts/track_a_fine_detector/`.

The coarse and fine detectors use the same 2,196,168 labeled base windows across the 62,996-photo pool. At the matched mining budget, the fine detector improved refined top-1 mean IoU by 0.0427 and best-of-top-five mean IoU by 0.0279. The paired 95% user-bootstrap intervals were +0.0236 to +0.0618 and +0.0147 to +0.0415, respectively.

| Direct detector on the same 1,000 tuning photos | Refined top-1 mean IoU | Best-of-top-five refined mean IoU |
| --- | ---: | ---: |
| Coarse 4×4 detector | 0.3788 | 0.6042 |
| Fine 8×8 + normalized gradients, matched mining budget | 0.4216 | 0.6321 |
| Fine 8×8 + normalized gradients, larger hard-negative bank | **0.4783** | **0.6625** |

The larger bank grew from about 6,100 to 24,500 hard-negative windows per fold. It added 0.0568 refined top-1 mean IoU and 0.0304 best-of-top-five mean IoU over the matched-bank fine detector. The paired 95% user-bootstrap intervals were +0.0414 to +0.0724 and +0.0209 to +0.0401. The notebook's IoU reproduced all 6,000 saved box scores.

#### Use the fine direct detector in the full combined pipeline

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fine_combined
```

Keep the full-data combined reference's HOG detector, three refiners, foreground models, geometric vote, fusion rule, and 150-proposal budget. Reuse its sampled HOG training rows and their weights. Generate new direct rows with the fine, larger-bank detector from each person's held-out fold. Train new shared classifier and crop scores on those combined proposals. Preserve the same IoU bands and candidate sample weighting used by the full-data reference.

Use the 62,996-photo fit to select the crop-score and foreground-score weights on the same 1,000 tuning photos. Apply the locked weights to the final models fitted on all 65,656 training photos, with the fine direct detector mining 3,072 eligible photos. Score the same 2,000 test photos. The command resumes from `artifacts/track_a_fine_combined/`. Use `--prepare-only` to cache the shared reranker's proposal features independently.

All 65,656 photos contributed to the 1,885,145 shared-reranker training proposals. The fine detector fit 2,314,429 windows, and tuning selected a crop-score weight of 2 and foreground weight of 0.5. Winning-box mean IoU on tuning rose from 0.6420 to 0.6475. Best available refined mean IoU was essentially flat at 0.8108 for the previous combined pipeline and 0.8107 for the fine detector variant.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Previous combined pipeline | 0.6432 | 79.25% (1,585/2,000) | **45.25%** (905/2,000) |
| Fine direct detector + refitted shared reranker | **0.6449** | **80.90%** (1,618/2,000) | 44.60% (892/2,000) |

The fine combined pipeline gained 0.0018 mean IoU, with a paired 95% user-bootstrap interval of −0.0038 to +0.0072. At IoU ≥ 0.5 it recovered 78 misses and lost 45 hits, a net gain of 33. At IoU ≥ 0.75 it recovered 98 and lost 111. Best available mean IoU was 0.8114, compared with 0.8112 for the reference. The notebook's IoU reproduced both pipelines' per-photo scores, and both respected the 150-proposal budget.

#### Verify Track A crops with Track B features

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance
```

Reuse the fine combined pipeline's detectors, 150-box budget, three refiners, foreground scores, geometric vote, and fusion settings. Sample 3,000 photos from training people outside tuning and test. Generate candidates with each training person's fold-held-out detectors and refiners. Within each detector source and refined IoU band, take up to two high-ranked boxes and two randomly sampled deeper boxes. This includes well-aligned crops, partial hands, and high-scoring background.

Train an XGBoost regressor to predict candidate IoU from Track B's 28 × 28 grayscale pixels and 64 × 64 HOG with an 8 × 8 cell grid. Each contributing photo gets equal total training weight. Add the predicted IoU to the existing selector's score with a weight chosen by fused-box mean IoU on the same 1,000 tuning photos. Record the best refined-box IoU in the baseline top 5, 20, 50, and up to 150 candidates before fusion. If zero weight wins tuning, test the strongest nonzero setting as a diagnostic and retain zero as the tuning choice.

The runner checks the original selections, candidate counts, and best available IoUs on both evaluation sets. It writes the verifier, tuning coverage, paired test box coordinates, and test metrics in `artifacts/track_a_hand_appearance/`.

The verifier fit 75,619 crops from 3,000 photos and 1,840 people. Tuning selected an appearance weight of 4, improving fused-box mean IoU from 0.6475 to 0.6534.

| Number of baseline-ranked candidates on the same 1,000 tuning photos | Best available mean IoU | Photos with a candidate at IoU ≥ 0.5 | Photos with a candidate at IoU ≥ 0.75 |
| ---: | ---: | ---: | ---: |
| 5 | 0.7177 | 87.3% | 60.2% |
| 20 | 0.7689 | 91.4% | 71.4% |
| 50 | 0.8002 | 95.0% | 75.2% |
| Up to 150 | 0.8107 | 96.9% | 76.0% |

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Fine combined pipeline | 0.6449 | 80.90% (1,618/2,000) | 44.60% (892/2,000) |
| Fine combined + Track B appearance verifier (`w=4`) | **0.6557** | **82.00% (1,640/2,000)** | **47.10% (942/2,000)** |

The verifier gained +0.0107 mean IoU (95% user-bootstrap CI: +0.0058 to +0.0158), recovering 63 misses and losing 41 at IoU ≥ 0.5, and recovering 78 and losing 28 at IoU ≥ 0.75.

#### Scale appearance verifier capacity (`n_estimators=400`, `max_depth=6`)

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance \
  --n-estimators 400 --max-depth 6 --learning-rate 0.05 --subsample 0.8 \
  --reuse-training-dir artifacts/track_a_hand_appearance \
  --output-dir artifacts/track_a_hand_appearance_xgb400
```

Increasing the verifier's tree capacity and subsampling on the same 75,619 cached crops raised tuning mean IoU from 0.6534 to 0.6592 (at `w=4`) and test mean IoU to **0.6635**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Fine combined + baseline verifier (`n=160, d=5`) | 0.6557 | 82.00% (1,640/2,000) | 47.10% (942/2,000) |
| Fine combined + deeper verifier (`n=400, d=6`) | **0.6635** | **83.05% (1,661/2,000)** | **47.40% (948/2,000)** |

The deeper verifier gained +0.0186 mean IoU over the fine combined baseline (95% user-bootstrap CI: +0.0127 to +0.0244), recovering 82 misses and losing 39 at IoU ≥ 0.5, and recovering 83 and losing 27 at IoU ≥ 0.75.

#### Include foreground and appearance scores in geometric voting and box fusion

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance \
  --unified-voting \
  --reuse-verifier artifacts/track_a_hand_appearance_xgb400 \
  --reuse-training-dir artifacts/track_a_hand_appearance \
  --n-estimators 400 --max-depth 6 --learning-rate 0.05 --subsample 0.8 \
  --output-dir artifacts/track_a_hand_appearance_unified_vote
```

Reusing the deeper verifier, including both `foreground` and `verifier` inside `distinct_seed_voters`, `photo_support`, and `fuse_candidate` raised tuning mean IoU from 0.6592 to 0.6659 (at `w=2`) and test mean IoU to **0.6686**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Fine combined + deeper verifier (`n=400, d=6`) | 0.6635 | 83.05% (1,661/2,000) | 47.40% (948/2,000) |
| Unified voting + box fusion (`w=2`) | **0.6686** | **83.50% (1,670/2,000)** | **48.70% (974/2,000)** |

Unified voting gained +0.0237 mean IoU over the fine combined baseline (95% user-bootstrap CI: +0.0181 to +0.0294), recovering 87 misses and losing 35 at IoU ≥ 0.5, and recovering 124 and losing 42 at IoU ≥ 0.75.

#### Scale the appearance verifier to 10,000 photos (`n_estimators=600`, `max_depth=7`)

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance \
  --train-photos 10000 --n-estimators 600 --max-depth 7 \
  --learning-rate 0.05 --subsample 0.8 --unified-voting \
  --output-dir artifacts/track_a_hand_appearance_10k
```

Scaling the appearance verifier from 3,000 photos (75,619 crops) to 10,000 photos (251,485 crops from 4,121 people) with 600 depth-7 trees raised tuning mean IoU from 0.6659 to **0.6847** (at `w=4`) and test mean IoU to **0.6826**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Unified voting + 3k verifier (`n=400, d=6`) | 0.6686 | 83.50% (1,670/2,000) | 48.70% (974/2,000) |
| Unified voting + 10k verifier (`n=600, d=7`) | **0.6826** | **85.35% (1,707/2,000)** | **51.40% (1,028/2,000)** |

The 10k verifier gained +0.0377 mean IoU over the fine combined baseline (95% user-bootstrap CI: +0.0304 to +0.0448), recovering 129 misses and losing 40 at IoU ≥ 0.5, and recovering 179 and losing 43 at IoU ≥ 0.75. Deep picks (`rank > 20`) improved 72 photos and worsened 36.

#### Increase 10k appearance verifier capacity (`n_estimators=1200`, `max_depth=8`)

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance \
  --train-photos 10000 --n-estimators 1200 --max-depth 8 \
  --learning-rate 0.04 --subsample 0.8 --unified-voting \
  --reuse-training-dir artifacts/track_a_hand_appearance_10k \
  --output-dir artifacts/track_a_hand_appearance_10k_1200
```

Increasing tree capacity on the same 251,485 cached crops raised tuning mean IoU from 0.6847 to **0.6891** (at `w=4`) and test mean IoU to **0.6917**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Unified voting + 10k verifier (`n=600, d=7`) | 0.6826 | 85.35% (1,707/2,000) | 51.40% (1,028/2,000) |
| Unified voting + 10k verifier (`n=1200, d=8`) | **0.6917** | **86.10% (1,722/2,000)** | **52.45% (1,049/2,000)** |

The deeper 10k verifier gained +0.0468 mean IoU over the fine combined baseline (95% user-bootstrap CI: +0.0394 to +0.0544), recovering 139 misses and losing 35 at IoU ≥ 0.5, and recovering 191 and losing 34 at IoU ≥ 0.75. Deep picks (`rank > 20`) improved 78 photos and worsened 23.

#### Train a 24-feature meta-ranker over all candidate signals

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_meta_ranker
```

Train an `XGBRegressor` meta-ranker on 441,370 candidates from 3,000 leakage-free photos (disjoint from the 10,000 verifier photos, tuning, and test), combining the classifier, final-crop, foreground, 10k appearance verifier, detector margin, detector source, box geometry, cluster neighbor support, and within-photo z-scores. Tuning selected a meta-score blend weight of 4.0, raising tuning mean IoU from 0.6891 to **0.6919** and test mean IoU to **0.6953**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Unified voting + 10k verifier (`n=1200, d=8`) | 0.6917 | 86.10% (1,722/2,000) | 52.45% (1,049/2,000) |
| Meta-ranker over all signals (`w=4`) | **0.6953** | **86.60% (1,732/2,000)** | **52.60% (1,052/2,000)** |

The meta-ranker gained +0.0035 mean IoU over the 10k verifier (95% user-bootstrap CI: +0.0008 to +0.0063), recovering 29 misses and losing 19 at IoU ≥ 0.5.

#### Scale the appearance verifier to 25,000 photos (`n_estimators=1600`, `max_depth=8`)

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_hand_appearance \
  --train-photos 25000 --n-estimators 1600 --max-depth 8 \
  --learning-rate 0.04 --subsample 0.8 --unified-voting \
  --output-dir artifacts/track_a_hand_appearance_25k
```

Scaling the appearance verifier to 25,000 photos (628,493 crops from 7,283 people) with 1,600 depth-8 trees raised tuning mean IoU from 0.6891 to **0.6966** (at `w=8.0`) and test mean IoU to **0.7021**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Unified voting + 10k verifier (`n=1200, d=8`) | 0.6917 | 86.10% (1,722/2,000) | 52.45% (1,049/2,000) |
| Unified voting + 25k verifier (`n=1600, d=8`) | **0.7021** | **87.75% (1,755/2,000)** | **54.55% (1,091/2,000)** |

The 25k verifier gained +0.0572 mean IoU over the fine combined baseline (95% user-bootstrap CI: +0.0491 to +0.0656), recovering 178 misses and losing 41 at IoU ≥ 0.5, and recovering 248 and losing 49 at IoU ≥ 0.75. Deep picks (`rank > 20`) improved 173 photos and worsened 53.

#### Combine the 25k verifier with a 5,000-photo meta-ranker

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_meta_ranker \
  --verifier-dir artifacts/track_a_hand_appearance_25k --verifier-photos 25000 \
  --verifier-weight 8.0 --train-photos 5000 \
  --output-dir artifacts/track_a_meta_ranker_25k
```

Training the 24-feature meta-ranker on 734,183 candidates from 5,000 leakage-free photos (disjoint from the 25,000 verifier photos, tuning, and test) selected a meta-score blend weight of 8.0, raising tuning mean IoU from 0.6966 to **0.7002** and test mean IoU to **0.7066**.

| Full-data pipeline on the same 2,000 test photos | Mean IoU | Share at IoU ≥ 0.5 | Share at IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Unified voting + 25k verifier (`w=8`) | 0.7021 | 87.75% (1,755/2,000) | 54.55% (1,091/2,000) |
| + 5k meta-ranker (`w=8`) | **0.7066** | **87.85% (1,757/2,000)** | **54.65% (1,093/2,000)** |

The meta-ranker gained +0.0044 mean IoU over the 25k verifier (95% user-bootstrap CI: +0.0020 to +0.0071), recovering 18 misses and losing 16 at IoU ≥ 0.5.

#### Experiment 8 — Tune box fusion for the 25k verifier and 5k meta-ranker

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_meta_ranker \
  --verifier-dir artifacts/track_a_hand_appearance_25k --verifier-photos 25000 \
  --verifier-weight 8.0 --train-photos 5000 \
  --output-dir artifacts/track_a_meta_ranker_25k --tune-fusion
```

Use the completed Experiment 7 checkpoints. Keep the 150-candidate budget, detector, refined boxes, meta-ranker winners, and distinct-window voters. Select the minimum overlap for fusion neighbors and the fraction of the move toward their weighted average on the same 1,000 tuning photos. Include the previous settings and a no-fusion comparison. Freeze the chosen settings for the 2,000-photo test. The runner checks the saved Experiment 7 boxes and writes paired predictions and metrics under `artifacts/track_a_meta_ranker_25k/fusion_tuning/`.

The grid covered 37 settings. The existing threshold of 0.55 and movement fraction of 0.50 won at 0.7002 mean IoU on tuning. The strongest alternative scored 0.7000 with a threshold of 0.60 and the same movement fraction. Disabling fusion scored 0.6967.

On the same 2,000 test photos, the replay reproduced all Experiment 7 boxes and stayed within the 150-candidate budget. The notebook's IoU reproduced **0.7066 mean IoU**, **87.85% (1,757/2,000) at IoU ≥ 0.50**, and **54.65% (1,093/2,000) at IoU ≥ 0.75**.

#### Experiment 9 — Refine the fused winning box with a fourth edge pass

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fourth_pass
```

Sample 3,000 photos from people absent from both the 25k appearance verifier and the 5k meta-ranker training samples. Refit the supporting classifier, crop scorer, and foreground map on cached features from 16,000 photos outside those people. Run the fixed appearance verifier and meta-ranker on proposals from person-held-out detectors and first three refinement passes. Train on the fused winners with IoU at least 0.25.

Extract fresh HOG and colour cues from the winning box and a 1.5× context crop. Fit four regressors for the left, top, right, and bottom edge displacements, clipped to 25% of the input box width or height per edge. Choose the correction strength using the saved Experiment 7 winners on the same 1,000 tuning photos. Evaluate the locked strength using the saved winners on the same 2,000 test photos. If tuning selects zero strength, compare the strongest nonzero setting as a diagnostic. Results and checkpoints are under `artifacts/track_a_fourth_pass/`.

The fourth pass fit on 2,801 qualifying winners from 3,000 photos and 2,677 people. Tuning selected full correction strength, raising mean IoU from 0.7002 to 0.7193.

| Pipeline on the same 2,000 test photos | Mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Experiment 7 fused winner | 0.7066 | 87.85% (1,757/2,000) | 54.65% (1,093/2,000) |
| Fused winner and fourth edge pass | **0.7210** | **88.90% (1,778/2,000)** | **59.55% (1,191/2,000)** |

The paired mean-IoU gain was +0.0144, with a 95% bootstrap interval by user of +0.0117 to +0.0172. At IoU ≥ 0.75, the fourth pass moved 176 photos above the threshold and 78 below it. The notebook's IoU function reproduced every saved test score.

#### Experiment 10 — Rerank distinct candidates after the fourth pass

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fourth_pass_rerank
```

On the same 1,000 tuning photos, rank the fixed candidate shortlist as in Experiment 7 and retain one candidate per detector window. Apply the same fusion rule and fourth pass to the first 20. Measure the best available IoU among the first 5 and 20, starting with the saved Experiment 9 winner. Keep the detector, proposal budget, and fusion voters fixed.

If the best available top-five mean IoU exceeds the existing winner by at least 0.01, train an XGBoost regressor on the first five candidates generated for the same 3,000 person-held-out training photos as Experiment 9. Generate the fourth-pass outputs with models refit outside each training person's fold. Use fresh crop features, predicted edge movements, and the frozen meta-ranker signals to estimate final IoU. Select the score weight by mean IoU on the same 1,000 tuning photos. If zero weight wins, report the strongest nonzero setting on test as a diagnostic. Results are in `artifacts/track_a_fourth_pass_rerank/`.

| Distinct candidates on the same 1,000 tuning photos | Best available mean IoU | Photos with a candidate at IoU ≥ 0.50 | Photos with a candidate at IoU ≥ 0.75 |
| ---: | ---: | ---: | ---: |
| 1 | 0.7193 | 87.80% | 60.10% |
| 5 | 0.7617 | 91.30% | 69.30% |
| 20 | 0.8085 | 95.70% | 76.50% |

The scorer trained on 15,000 candidates from 2,677 people. Tuning selected a weight of 2 and moved the mean IoU from 0.7193 to 0.7201.

| Pipeline on the same 2,000 test photos | Mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Experiment 9 fourth-pass winner | **0.7210** | **88.90% (1,778/2,000)** | **59.55% (1,191/2,000)** |
| Rerank the top five after the fourth pass | 0.7206 | 88.75% (1,775/2,000) | 59.50% (1,190/2,000) |

The reranker changed the winning candidate on 88 test photos. The paired mean-IoU change was −0.0004, with a 95% bootstrap interval by user of −0.0014 to +0.0007. The notebook's IoU function reproduced both sets of test scores. Experiment 9 remains the reference.

#### Experiment 11 — Correct the fourth-pass winner with edge profiles

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fifth_pass
```

Reuse the person-held-out winners from Experiment 10's cross-fitted fourth-pass models. Keep boxes with IoU of at least 0.25 for training. At 13 positions across each edge, measure the change in luminance, chroma, and the existing foreground mask. Summarize each signal over the full edge and over four segments. Fit four regressors for the normalized displacements of the four sides.

Keep the original candidate picks and fusion. Tune the fraction of the predicted correction to apply on the same 1,000 photos, including zero. Compare the locked setting on the same 2,000 photos against the submitted fourth-pass model. The runner records the strongest nonzero setting as a diagnostic if tuning selects zero. Outputs are in `artifacts/track_a_fifth_pass/`.

The regressors fit 2,804 qualifying cross-fitted winners. Tuning selected a correction strength of 0.75, improving mean IoU from 0.7193 to 0.7387.

| Same 2,000 Track A test photos | Mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Fourth-pass winner | 0.7210 | 88.90% (1,778/2,000) | 59.55% (1,191/2,000) |
| Winner with fifth-pass edge profiles | **0.7429** | **89.80% (1,796/2,000)** | **65.70% (1,314/2,000)** |

The mean IoU gain was +0.0219, with a paired 95% bootstrap interval by user of +0.0199 to +0.0238. At IoU ≥ 0.75, 162 photos crossed the threshold and 39 dropped below it. The notebook's IoU function reproduced both sets of scores.

#### Experiment 12 — Rerank the top 20 after the fifth pass

```sh
uv run --locked python -m hand_gesture_classification.compare_track_a_fourth_pass_rerank --fifth-pass
```

Replay the fixed detector and fusion. Apply the fourth and fifth passes to candidates from up to 20 distinct detector windows. Measure the best mean IoU achievable among the first 5 and 20 on the same 1,000 tuning photos. The current winner is the first candidate and is checked against the saved fifth-pass output.

If the top 20 provide at least 0.01 mean IoU of headroom, train on the same 3,000 person-held-out photos with both refiners cross-fitted by person. Predict each alternative's final IoU gain over the current winner using edge profiles, correction offsets, and ranking signals. Give every photo equal training weight. Tune the minimum predicted gain for switching, including disabled switches. If tuning selects disabled, score the best enabled setting as a diagnostic. Outputs are in `artifacts/track_a_fifth_pass_rerank/`.

| Same 1,000 Track A tuning photos | Best mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Current fifth-pass pick | 0.7387 | 88.80% | 65.30% |
| Best of the top 5 with hindsight | 0.7835 | 91.90% | 73.80% |
| Best of the top 20 with hindsight | 0.8310 | 96.30% | 81.90% |

The scorer fit 57,000 alternatives from 3,000 photos and 2,677 people. Tuning selected disabled switches at 0.738744 mean IoU. The best enabled setting switched whenever it predicted a positive gain and reached 0.738708. It changed 590 picks, improving 286 and worsening 271, with 33 ties.

| Same 2,000 Track A test photos | Mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
| --- | ---: | ---: | ---: |
| Current fifth-pass pick | **0.7429** | **89.80% (1,796/2,000)** | **65.70% (1,314/2,000)** |
| Allow switches for predicted positive gain (diagnostic) | 0.7417 | 89.30% (1,786/2,000) | 65.65% (1,313/2,000) |

The diagnostic switched 1,191 picks, including 420 from ranks 6–20. Its mean IoU change was −0.0012, with a paired 95% bootstrap interval by user of −0.0038 to +0.0015. Running the notebook's IoU function on both sets of saved predictions reproduced the scores for all 2,000 photos. Keep the existing fifth-pass picker.

## Track B baseline

### 1. Prepare the data

From the repository root, check that `uv` is installed with `uv --version`. The project pins Python 3.14 in `.python-version`.

Extract the course's **Track A** dataset into the layout below. The Track B baseline uses the Track A annotations to crop the labeled training photos.

```text
dataset/track_a_data/
├── train.csv
└── photos/
    └── train/
        └── <image_id>.jpg
```

### 2. Install dependencies and run the baseline

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.train_track_b
```

If you extracted the dataset elsewhere, append `--data-dir /path/to/track_a_data` to the training command. Use `--output-dir /path/to/output` to save a run in a different directory.

### 3. Check the results

The run holds out roughly 20% of people for the local test split and samples 10,000 photos from the remaining people. It prints local test macro-F1 and accuracy. The reference run scored **0.7119 macro-F1** and **0.7146 accuracy** on 16,844 local test photos.

By default, the command writes these files under `artifacts/track_b_baseline/`:

- `model.joblib` contains the fitted scaler and classifier.
- `metrics.json` contains the split counts, per-class scores, confusion matrix, and timings.

Running again with the same output directory replaces those files.

### Full training split experiment

Train on all 65,656 training photos and score on the same 16,844 local test photos as the baseline. This run uses the same features and classifier settings and writes to a separate directory.

```sh
uv run --locked python -m hand_gesture_classification.train_track_b \
  --train-photos 0 --output-dir artifacts/track_b_full
```

| Training photos | Local test macro-F1 | Local test accuracy | SVM fit time | Prediction time per crop |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.7119 | 71.46% | 13 s | 2.27 ms |
| 65,656 | 0.8142 | 81.60% | 11 min 56 s | 11.47 ms |

Prediction times exclude image loading and feature extraction. Both runs were measured on an Apple M1 Pro with 16 GB of RAM.

### Classifier comparison

Compare linear SVM, RBF SVM, random forest, and k-NN on the same baseline sample of 10,000 photos. The comparison uses three stratified, person-grouped folds inside the training split. SVM and k-NN fit their pixel scaler separately within each fold. The local test split is reserved for the final comparison.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b
```

The runner saves fold-average macro-F1, accuracy, fit time, and the tested settings to `artifacts/track_b_comparison/metrics.json`. Use `--jobs 1` to run folds serially.

| Classifier | Settings | Mean macro-F1 | Mean accuracy | Mean fit time per fold |
| --- | --- | ---: | ---: | ---: |
| RBF SVM | `C=4`, `gamma="scale"` | **0.7310** | **73.21%** | 12.03 s |
| RBF SVM (baseline settings) | `C=1`, `gamma="scale"` | 0.6813 | 68.36% | 13.33 s |
| Random forest | 120 trees, unlimited depth, minimum leaf size 1 | 0.6203 | 62.52% | 7.63 s |
| k-NN | 7 neighbors, distance weighting | 0.5533 | 56.02% | 0.04 s |
| Linear SVM | `C=0.01` | 0.5221 | 53.05% | 23.69 s |

The table shows the highest-macro-F1 configuration for each family and the original RBF settings for comparison. Fit times come from the concurrent run and exclude prediction and image preprocessing.

### Full training split with the selected RBF setting

The cross-validation comparison selected `C=4`. To fit that setting on all 65,656 training photos and evaluate it on the same local test split as the `C=1` reference, run the following command.

```sh
uv run --locked python -m hand_gesture_classification.train_track_b \
  --train-photos 0 --c 4 --output-dir artifacts/track_b_full_c4
```

| RBF setting | Local test macro-F1 | Local test accuracy | Correct predictions |
| --- | ---: | ---: | ---: |
| `C=1`, `gamma="scale"` | 0.8142 | 81.60% | 13,745 |
| `C=4`, `gamma="scale"` | **0.8463** | **84.75%** | **14,276** |

Both models used the same 65,656 training photos and 16,844 local test photos. The `C=4` model classified 531 additional photos correctly and improved F1 for all 15 gestures.

### Feature comparison at 28 × 28

The feature comparison uses the same 10,000 crops and person-grouped folds as the classifier comparison. All three runs use `StandardScaler` and RBF SVM with `C=4` and `gamma="scale"`. HOG uses 7 × 7 pixel cells, 2 × 2 cell blocks, and nine orientation bins.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_features
```

| Representation | Features | Mean macro-F1 | Mean accuracy | Confusions among `one`, `peace`, and `two_up` |
| --- | ---: | ---: | ---: | ---: |
| Pixels | 784 | 0.7310 | 73.21% | 467 |
| HOG | 324 | 0.8618 | 86.16% | 304 |
| Pixels + HOG | 1,108 | **0.8744** | **87.43%** | **295** |

The confusion counts use one held-out prediction per image across the three folds. The runner saves the individual fold scores and confusion matrices to `artifacts/track_b_features/metrics.json`.

### Full training split with pixels and HOG

Train the combined 1,108-feature representation with the same RBF SVM settings as the full-data pixel-only `C=4` model.

```sh
uv run --locked python -m hand_gesture_classification.train_track_b \
  --train-photos 0 --c 4 --features pixels-hog \
  --output-dir artifacts/track_b_full_c4_pixels_hog
```

| Representation | Local test macro-F1 | Local test accuracy | Correct predictions | Confusions among `one`, `peace`, and `two_up` |
| --- | ---: | ---: | ---: | ---: |
| Pixels | 0.8463 | 84.75% | 14,276 | 517 |
| Pixels + HOG | **0.9349** | **93.56%** | **15,760** | **283** |

Each model used the same 65,656 training photos and 16,844 local test photos. Scoring a crop with the saved combined model requires the same pixel and HOG feature extraction used for training.

### HOG resolution experiment

Inspecting `one` and `two_up` mistakes showed examples where adjacent fingers became hard to distinguish at 28 × 28. This experiment keeps the 784 raw pixel features, RBF SVM settings, 10,000-photo sample, and person-grouped folds fixed while changing the HOG input resolution and cell grid.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_features \
  --compare-hog-resolution --output-dir artifacts/track_b_hog_resolution
```

| HOG input | HOG cell grid | Total features | Mean macro-F1 | Mean accuracy | `one` and `two_up` confusions |
| --- | --- | ---: | ---: | ---: | ---: |
| 28 × 28 | 4 × 4 | 1,108 | 0.8744 | 87.43% | 143 |
| 64 × 64 | 4 × 4 | 1,108 | 0.8989 | 89.89% | 127 |
| 64 × 64 | 8 × 8 | 2,548 | **0.9350** | **93.49%** | **105** |

### Full training split with higher-resolution HOG

Fit the 2,548-feature configuration on all 65,656 training photos. The pixel features still come from the 28 × 28 crop. The HOG features come from a 64 × 64 crop divided into an 8 × 8 grid of cells.

```sh
uv run --locked python -m hand_gesture_classification.train_track_b \
  --train-photos 0 --c 4 --features pixels-hog64 \
  --output-dir artifacts/track_b_full_c4_hog64
```

| HOG input and cell grid | Local test macro-F1 | Local test accuracy | Correct predictions | `one` ↔ `two_up` errors | SVM prediction time per crop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28 × 28, 4 × 4 grid | 0.9349 | 93.56% | 15,760 | 147 | 10.96 ms |
| 64 × 64, 8 × 8 grid | **0.9675** | **96.79%** | **16,303** | **99** | 21.67 ms |

Both models used the same training and local test photos. The finer HOG grid classified 543 more photos correctly and improved per-class F1 for all 15 gestures. Prediction times were measured on the M1 Pro and exclude image preprocessing and feature extraction.

### RBF SVM tuning with higher-resolution HOG

Compare `C` values of 2, 4, 8, and 16 with `gamma` values of `"scale"`, `0.0002`, and `0.0008`. The search uses the same 10,000 photos and person-grouped folds as the feature comparison and ranks settings by mean macro-F1.

```sh
uv run --locked python -m hand_gesture_classification.tune_track_b_hog64
```

The runner saves results for all 12 configurations to `artifacts/track_b_hog64_tuning/metrics.json`.

| `C` | `gamma="scale"` | `gamma=0.0002` | `gamma=0.0008` |
| ---: | ---: | ---: | ---: |
| 2 | 0.932718 | 0.925344 | 0.921740 |
| 4 | **0.934951** | 0.932572 | 0.922055 |
| 8 | 0.934743 | 0.933068 | 0.922055 |
| 16 | 0.934945 | 0.932657 | 0.922055 |

Each entry is the mean macro-F1 across the three folds. `C=4`, `gamma="scale"` scored highest, and `C=16` with the same gamma gave the same mean accuracy of 93.49%. The selected settings match the existing model trained on all 65,656 photos, whose local test accuracy is 96.79% and macro-F1 is 0.9675.

### Crop rotation and translation experiment

Add one extra view for a seeded quarter of each fold's training crops. Apply a random rotation up to 10° and a shift of up to 3 pixels per axis on the prepared 64 × 64 image. Use the same 28 × 28 pixels, 64 × 64 HOG, `C=4`, `gamma="scale"`, and unmodified scoring crops in both runs.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_augmentation
```

| Training crops | Mean macro-F1 | Mean accuracy | `one` ↔ `two_up` errors |
| --- | ---: | ---: | ---: |
| Original crops | **0.93495** | **93.49%** | 105 |
| Original crops plus rotations and shifts | 0.93462 | 93.46% | 101 |

The augmented run added 1,666 views per fold. It reduced the targeted errors by four, while overall scores were effectively tied. The original-crop model remains the full-data reference at 96.79% local test accuracy. Detailed fold scores are in `artifacts/track_b_hog64_augmentation/metrics.json`.

### PCA feature reduction

Compare 512, 1,024, and 2,048 PCA components with the original 2,548 pixel and HOG features. Fit the scaler and PCA only on each fold's training crops. Use the same 10,000 photos, person-grouped folds, and RBF SVM settings for each configuration.

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_pca
```

The comparison saves fold accuracy, macro-F1, and explained variance to `artifacts/track_b_hog64_pca/metrics.json`.

| SVM inputs | Mean macro-F1 | Mean accuracy | Mean variance retained |
| ---: | ---: | ---: | ---: |
| 2,548 (original) | 0.93495 | 93.49% | 100% |
| 512 | **0.93573** | **93.57%** | 95.18% |
| 1,024 | 0.93505 | 93.50% | 99.05% |
| 2,048 | 0.93505 | 93.50% | 99.95% |

The 512-component model scored highest across the three folds. Run the full-data comparison with:

```sh
uv run --locked python -m hand_gesture_classification.train_track_b \
  --train-photos 0 --c 4 --features pixels-hog64 --pca-components 512 \
  --output-dir artifacts/track_b_full_c4_hog64_pca512
```

| SVM inputs | Local test macro-F1 | Local test accuracy | Correct predictions | Prediction time per crop | Model file |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,548 (original) | 0.9675 | 96.79% | 16,303 | 21.67 ms | 496 MiB |
| 512 (PCA) | 0.9676 | 96.80% | 16,305 | 4.80 ms | 104 MiB |

Both models used the same 65,656 training photos and 16,844 local test photos. The 512-component model retains 94.56% of the full training split's standardized feature variance. Prediction time includes the scaler and PCA where applicable, with image preprocessing and feature extraction measured separately.

### Train Track B on annotated and detector-generated crops

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_detector_crops
```

Keep the 2,548 input features and RBF SVM settings (`C=4`, `gamma="scale"`). Use all 65,656 annotated Track B training crops. Reuse Experiment 10's person-held-out Track A boxes on 3,000 training photos. Select up to two crops per photo with IoU ≥ 0.50, skipping a second box if its overlap with the first exceeds 0.85. The detected crops from one photo share a total sample weight of one, equal to the weight of its annotated crop.

Compare both classifiers on the 16,844 annotated crops from the original Track B test split and the same 2,000 detected crops from Experiment 9. Track A supplies the same saved boxes to both models. Feature caches, the fitted SVM, metrics, and paired predictions are stored under `artifacts/track_b_detector_crops/`.

The mixed model added 3,651 detector crops from 2,696 photos. Its full-data SVM fit took about 15 minutes locally.

| Test crops | Photos | Annotated-only accuracy | Mixed accuracy | Annotated-only macro-F1 | Mixed macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Annotated Track B test split | 16,844 | 96.79% | 96.82% | 0.9675 | 0.9679 |
| Fixed Track A detected test crops | 2,000 | 76.95% | 78.65% | 0.7685 | 0.7860 |

On the detected crops, the mixed model fixed 50 errors and introduced 16, a net gain of 34 correct gestures. The paired 95% bootstrap interval by user for the accuracy gain was +0.93 to +2.51 percentage points. The gain was largest for boxes with IoU from 0.50 to below 0.75, where accuracy rose from 66.78% to 70.02%. On the annotated test split, the +0.036-point change had an interval of −0.090 to +0.162 percentage points.

### Measure finger spacing and finer orientation features

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_finger_features
```

Use the same 10,000 training photos and three person-grouped folds as the Track B tuning experiments. Refit the mixed-crop SVM recipe in each fold. All arms use the same annotated samples, qualifying detector crops from those same training photos, weights, and SVM settings. Score on annotated crops from the fold's held-out people.

Compare the current 2,548 features with two alternatives. Append 144 gradient correlation features to measure the distance between opposite edges across six widths and three inclinations, or compute HOG on a 96 × 96 crop to preserve finer local orientations. Save per-photo predictions, mean fold metrics, and counts for `one` versus `two_up` and `peace` versus `two_up` in `artifacts/track_b_finger_features/`.

The mixed-crop checkpoint's annotated-test errors included 43 `one` crops predicted as `two_up`, 53 in the reverse direction, 37 `peace` crops predicted as `two_up`, and 26 in the reverse direction. In a 20-crop review, touching or overlapping fingers made some `two_up` examples look like `one`. Separation and tilt varied among the `peace` and `two_up` examples.

| Features on the same three folds | Mean accuracy | Mean macro-F1 | `one` ↔ `two_up` | `peace` ↔ `two_up` |
| --- | ---: | ---: | ---: | ---: |
| Current pixels + HOG64 | 93.68% | 0.9369 | 109 | 48 |
| Pixels + HOG64 + edge spacing | **94.26%** | **0.9427** | **97** | **39** |
| Pixels + HOG96 | 93.74% | 0.9374 | 101 | 45 |

The spacing features improved accuracy on all three folds. The paired accuracy change was +0.58 percentage points, with a 95% bootstrap interval by user of +0.33 to +0.83 points.

### Full-data evaluation of finger-spacing features

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_detector_crops --finger-spacing
```

Add the 144 edge-spacing features to the mixed-crop model with the same 65,656 annotated crops, 3,651 person-held-out detector crops, weights, and SVM settings. Load the mixed model's saved per-photo predictions as the paired reference and verify their photo identities and metrics. Score the new model on the original 16,844 annotated crops and the same 2,000 detected crops. Outputs are under `artifacts/track_b_detector_crops_spacing/`.

| Test crops | Photos | Current accuracy | With spacing | Current macro-F1 | With spacing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Annotated Track B test split | 16,844 | 96.82% | **97.25%** | 0.9679 | **0.9721** |
| Fixed Track A detected test crops | 2,000 | 78.65% | **79.10%** | 0.7860 | **0.7905** |

The annotated split gained 71 correct predictions, with a paired 95% bootstrap interval by user of +0.24 to +0.61 percentage points. The `one` ↔ `two_up` confusion fell from 96 to 77 and `peace` ↔ `two_up` fell from 63 to 48. The detected split gained nine correct predictions, with an interval of −0.22 to +1.12 percentage points.

### Evaluate a four-gesture specialist

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_specialist
```

Refit the current mixed-crop spacing model on the established 10,000-photo person-grouped folds. Fit a second SVM on `one`, `two_up`, `peace`, and `rock` using those same features and training people. Allow an override when the main classifier's two highest scores are both in that group and the specialist agrees with the runner-up. Learn the maximum score gap from a person-disjoint split within each fold. Include a threshold of zero, which disables overrides.

If the nested fold comparison improves accuracy, fit the final specialist on the four gestures from the full training split. Lock the threshold using the inner splits and compare against the saved spacing model on both fixed test sets. Outputs are under `artifacts/track_b_specialist/`.

| Classifier on the same person-grouped folds | Mean accuracy | Mean macro-F1 | `one` ↔ `two_up` | `peace` ↔ `two_up` |
| --- | ---: | ---: | ---: | ---: |
| Spacing model | **94.26%** | **0.9427** | **97** | **39** |
| Spacing model with specialist | 94.18% | 0.9419 | 99 | 40 |

Two inner splits selected zero. The remaining fold selected a score gap of 1.10 and changed 17 predictions, ending with eight fewer correct. The pooled inner splits selected zero, so the experiment ended at the fold comparison. The spacing model's full test reference is 97.25% accuracy on annotated crops and 79.10% on detected crops.

### Preserve where finger-edge spacing occurs

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_finger_features --spatial-spacing
```

The current spacing model pools each opposite-edge signal across the width of one of four vertical regions. The new arm keeps those features and adds 432 values for the left, center, and right of each region. A pair of edges contributes to the region containing its midpoint. Keep the same 10,000 photos, person-grouped folds, detector crops, per-photo weights, and RBF SVM settings. Outputs are in `artifacts/track_b_spatial_spacing/`.

| Features on the same three folds | Mean accuracy | Mean macro-F1 | `one` ↔ `two_up` | `peace` ↔ `two_up` |
| --- | ---: | ---: | ---: | ---: |
| Current finger spacing | 94.26% | 0.9427 | 97 | 39 |
| Current features plus position-specific spacing | **94.69%** | **0.9470** | **82** | **35** |

The augmented representation improved all three folds and correctly classified 43 more crops. The paired accuracy gain was +0.43 percentage points, with a 95% bootstrap interval by user of +0.18 to +0.67 points. The baseline reproduced the previous finger-spacing prediction for every photo.

### Full-data evaluation of position-specific spacing

```sh
uv run --locked python -m hand_gesture_classification.compare_track_b_detector_crops --spatial-spacing
```

Refit the mixed-crop SVM on the same 65,656 annotated crops and 3,651 person-held-out detector crops, with the 432 position-specific features appended to the original spacing representation. Keep crop weights, `C=4`, and `gamma="scale"`. The comparison verifies the identities and metrics of the spacing model's saved predictions, then scores the new classifier on the same 16,844 annotated and 2,000 detected test crops. Outputs are under `artifacts/track_b_detector_crops_spatial_spacing/`.


| Test crops | Photos | Current accuracy | Position-specific spacing | Current macro-F1 | Position-specific macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Annotated Track B test split | 16,844 | 97.25% | **97.44%** | 0.9721 | **0.9741** |
| Fixed Track A detected test crops | 2,000 | 79.10% | **79.80%** | 0.7905 | **0.7980** |

The annotated split gained 33 correct predictions. The paired 95% user-bootstrap interval was +0.05 to +0.34 percentage points. On annotated crops, `one` ↔ `two_up` dropped from 77 to 69 errors and `peace` ↔ `two_up` dropped from 48 to 40. The detected split gained 14 correct predictions, with an interval of +0.05 to +1.35 percentage points. Its corresponding pair counts were 19 to 19 and 9 to 10.

### Train Track B on the Kaggle crop recipe

```sh
uv run --locked python -m hand_gesture_classification.train_track_b_course_crops
```

Train a separate Track B model for the Kaggle input format. Use the 65,656 annotated training photos and turn each into a 64 × 64 RGB crop with the course's supplied `dataset/track_b_data/crop_recipe.py`. Keep the position-specific spacing features, scaler, and RBF SVM settings. The comparison feeds identically prepared crops from the 16,844 original person-held-out photos to both the current Gesture Lab classifier and the new course-crop model. It also reports the same 2,000-photo subset used to diagnose the crop mismatch. Model, feature checkpoints, paired predictions, and metrics are under `artifacts/track_b_course_crops/`.

| Person-held-out test crops made with the course recipe | Gesture Lab accuracy | Course-trained accuracy | Gesture Lab macro-F1 | Course-trained macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| All 16,844 Track B test photos | 94.06% | **97.11%** | 0.9403 | **0.9707** |
| Same 2,000-photo crop-diagnostic subset | 93.30% | **96.55%** | 0.9324 | **0.9649** |

On the full split, training with the course recipe fixed 638 errors and introduced 125, for 513 additional correct predictions. The paired 95% accuracy interval by user was +2.68 to +3.41 percentage points. The checkpoint also produced allowed labels on four supplied Kaggle-format PNGs. These measured scores use local annotations.

## Kaggle prediction packages

With the fitted checkpoints and competition data on disk, use Python 3.14 and the pinned dependencies in `requirements.txt`. Build both evaluator ZIPs with:

```sh
uv run --locked python package_submissions.py
```

Each ZIP has its own `predict.py`, requirements, source, and Track A or Track B model files. Extract it into a separate directory, install the requirements, and point the predictor at that track's dataset directory containing `test/` and `sample_submission.csv`.

```sh
python -m pip install -r requirements.txt
python predict.py --data-dir /path/to/track_data --limit 3 --output smoke.csv
python predict.py --data-dir /path/to/track_data --output submissions.csv
```

Track A runs the full fourth-pass hand detector and writes `id,x,y,w,h` in normalized coordinates. Track B classifies the provided crops with the course-trained model and writes `id,label`. Run each archive with its own dataset. The predictor checks the template IDs, box bounds, and label vocabulary, and resumes interrupted batches for the same inputs and output path. Increase `--workers` to parallelize inference when memory allows.
