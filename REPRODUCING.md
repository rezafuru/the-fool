# Reproduce FOOL

Run both commands from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/). Replace `dota` with the suite you want.

```sh
uv run prepare.py --suite dota
uv run run_experiments.py --suite dota
```

| Suite | What runs | Inputs |
|---|---|---|
| `smoke` (default) | One epoch each for YOLOv8m and FOOL-M | Five DOTA scenes and one synthetic codec scene, automatic |
| `detector` | YOLOv8m on 18 classes, 10 epochs, batch 16, `freeze=5` | Automatic |
| `dota` | Detector and FOOL-M | Automatic, with the [SpaceNet-7](https://spacenet.ai/sn7-challenge/) training sample (CC BY-SA 4.0) for the codec |
| `all` | Detector, four FOOL sizes, three SVBI baselines, 11 ablations and nine restoration runs | Additional images below |

[DOTA-v2.0](https://captain-whu.github.io/DOTA/dataset.html) is for academic use. Allow 22.5 GB for the full download plus space for extraction and tiles. Preparation caches 512 × 512 tiles and five-frame groups under `work/prepared/`. Repeat the training command to resume. Use `--root PATH` on both commands to put everything on another drive.

## Additional images for `all`

Put independent RGB8 training scenes in the following folders, or pass `--aux /path/to/rgb` to `prepare.py` to use one replacement collection. Use unique filenames within each source.

```text
work/raw/aux/
  floodnet/  airbus_aircraft_detection/  DLR_AerialCrowdDataset/
  hrplanesv2_train/  oil_tanks/  rare_planes/  spacenet-6/  spacenet-7/  spacenet-8/
```

For bitrate evaluation, put [xView](https://xviewdataset.org/) RGB TIFFs in `work/raw/xview/` and [SpaceNet-3](https://spacenet.ai/spacenet-roads-dataset/) RGB or eight-band PS-MS TIFFs in `work/raw/spacenet3/`. No labels are needed. An optional `val.txt` in each folder lists one scene name per line without the extension. Otherwise the script selects 10% of scenes with seed 42.

## Results and reuse

- `work/results/<suite>/` contains `summary.csv` and `weights/`. The `detector` suite exports `weights/detector-*.pt` as a replacement for `yolov8m-dota2-tiled_filtered_512x512.pt`.
- Predictive loss is the drop in mAP50 in percentage points on the same frames. Bitrate counts the encoded bytes.
- Add `--only FOOL-S` to both commands to run one recipe and its dependencies. Use `--dry-run` to list jobs and inputs.
- Add `--detector /path/to/best.pt` to both commands to reuse a trained DOTA YOLOv8m. To evaluate an exported set without training, add `--eval-only --weights /path/to/weights` to both commands. Use trusted checkpoints.

These recipes reconstruct the training procedure. The original filtered detector, restoration encoder and exact auxiliary scene lists are unavailable.
