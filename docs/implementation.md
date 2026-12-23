# Implementation and experiment records

## Source mapping

The two custom modules were selected from the `custom_imports` of the seed experiments. The original registry names remain accepted by the plugin. For an old config, replace the private import paths and dataset type with those in this release. Full-model tensor keys retain the `backbone.` and `decode_head.` prefixes.

| Research source relative to MMSegmentation | Release code |
| --- | --- |
| `mmseg/models/backbones/self_net/pv_hv_struct_mamba_hvk5.py` · `PV_MambaNet_HVStruct_2282_hvks` | [PVStructEncoder](../pvstruct_mamba/encoder.py) |
| `mmseg/models/backbones/vmamba.py` · `SS2D`, `LayerNorm2d`, `light_FFN_Fusion` | [SS2D](../pvstruct_mamba/ss2d.py) and [LightFFN](../pvstruct_mamba/encoder.py) |
| `mmseg/models/backbones/csm_triton.py` and `csms6s.py` | [Scan operators](../pvstruct_mamba/scan.py) |
| `mmseg/models/self_decode/pv_app_decoder_head_abalation.py` · `PVAPPDecoderHead_abalation` | [SGF, SF and DAP](../pvstruct_mamba/decoder.py) |
| `mmseg/datasets/{pv01,H_RPVS,pv03_512}.py` | [PVTileDataset and model registrations](../pvstruct_mamba/mmseg_plugin.py) |
| `configs/_base_/datasets`, `configs/_base_/schedules` and the seed configs | [Portable configurations](../configs) |

The encoder uses the effective experiment depths `(2, 2, 4, 2)` and widths `(32, 64, 128, 256)`. The old class name contains `2282` and its constructor defaulted to a deeper third stage. The active configs override those defaults. All four release configs use directional kernel size 5 as selected in Table 9, C3.

Only the active network path is included. The projection and FFN operators retain the original tensor layouts and initialization order. The original unconditional Triton dependency for cross-scan and cross-merge has been replaced with equivalent PyTorch indexing. The reference recurrence is chunked at 256 time steps without resetting its hidden state. The optional compiled selective scan keeps the original oflex and Mamba calling conventions. This implementation has not been benchmarked against the FPS in the article.

## Configuration evidence

- **H-RPVS** follows the seed 2 configuration saved in run `20260904_012607`. It retains the decoder feature maps and uses the ordinary whole-image test pipeline. The release uses the local plugin, `PVTileDataset` and relative paths. All configurations set `load_from = None` and `resume = False`. Fresh training starts from random initialization. Evaluation requires an explicit local `--checkpoint`.
- **PV01** follows `PVStruct-Mamba_20260817_seed3_test/PVStruct-Mamba_20260817_seed_test.py`. The 9,700-step run uses seed 3 and validates every 97 steps. It keeps DAP active with `p1_with_refine=False` and `return_p1_scheduler=False`. Its 10,147,331 parameters round to 10.15 M. The previous `pv01_no_refine.py` entry point inherits this configuration. Changing the seed alone leaves the architecture unchanged.
- **PV03** follows `PVStruct-Mamba_20260817_test_PV03_seed0_test/PVStruct-Mamba_20260817_seed_test_PV03.py`. It uses seed 0 and enables both `p1_with_refine` and `return_p1_scheduler`. The training loop lasts 138,000 steps with validation every 1,380 steps. PolyLR ends at 88,000 as recorded. The test split uses `img_dir/test` and `ann_dir/test`. For rooftop-only results, restrict the foreground evaluator to known rooftop test filenames.

The two saved files specify `resume=True`. The release sets it to `False` to prevent automatic checkpoint discovery. Pass `--resume` only to continue your own training. The ordinary test pipelines use a single scale and report mIoU. The optional multi-scale and horizontal-flip TTA definitions are retained.

The optional refinement has 18,048 parameters. A checkpoint trained with it has keys starting with `decode_head.adaptive_p1.refine.`. The tensor `backbone.stage1.0.op.h_branch.dw.weight` identifies the directional kernel width. The inference and export commands use both checks and load the state strictly. Loading a mismatched model with missing layers would change the predictions.

## Paper notation and executed operations

The implementation preserves the source computation where the paper presents a different formula or schematic.

| Paper location | Operation in the training source |
| --- | --- |
| Fig. 3 and Section 2.3.1 | SS2D uses `v05_noz`, state size 16, expansion ratio 1, four directions and no separate z gate. The adaptive gate over the three branches remains active. |
| Eq. 12 | SF derives channel and spatial gates from `low + up` and refines `low + up * channel_gate * spatial_gate`. |
| Eqs. 13–15 | DAP projects and resizes F1, concatenates it with the SF output and reduces the channels. A one-channel spatial convolution with sigmoid and a channel scheduler gate a learned detail projection. Its scalar starts at 1. The optional final refinement is controlled separately. |
| Eq. 17 | The original config uses MMSegmentation's softmax `DiceLoss` with `naive_dice=False`, a squared denominator. Both loss weights are 1. To experiment with the linear denominator, override `model.decode_head.loss_decode.1.naive_dice=True`. |
| Section 3.2 | Each training recipe uses 100 validation intervals and an infinite sampler. Batch size 4 is for one process. Repeating the experiment on multiple ranks with 4 samples per rank changes the effective batch size. |

H-RPVS and PV03 set `return_p1_scheduler=True` to retain detached SGF, SF, DAP and aligned features for the latest evaluation pass in `model.decode_head._last_scheduler`. PV01 disables this feature. The tensors do not participate in training.

## Boundary evaluation

[The mask evaluation script](../tools/evaluate_masks.py) implements Eqs. 19–25. It pools counts across the selected images. It takes a one-pixel inner boundary by eroding with a 3×3 square and treating the space outside the tile as background. Dilation uses a Euclidean disk with radius 3 for PV01, 2 for H-RPVS and 1 for PV03. The erosion, disk and aggregation conventions are explicit choices for this implementation. They have not been verified against the original metric code or per-seed predictions.

Use ordinary masks without ignored pixels. In this standalone evaluator 0/255 masks denote black background and white PV. MMSegmentation training instead reserves 255 as the ignore value. The standalone script does not remove invalid pixels introduced by rotated-image padding.

## Validation scope

- PyTorch 2.1.1 CPU, MMEngine 0.10.7, MMCV 2.1.0 and MMSegmentation 1.2.2 were used for source comparisons. The reference used the original encoder, decoder and VMamba operations with the repository's PyTorch scan functions selected directly, omitting CUDA-only dispatch, unused imports and unrelated registrations.
- With a fixed seed both models had identical initialization and all 882 state entries matched strictly, or 870 with final DAP refinement disabled. For one synthetic 256×256 RGB tensor per variant the largest absolute difference in the upsampled logits was below `3e-8`. The standalone and plugin outputs matched exactly in the comparison.
- CPU inference returned finite 256×256 and 512×512 outputs. One synthetic training iteration with 32×32 inputs exercised CE, Dice, validation, best-checkpoint saving, reload, testing and weight export. The two prediction routes returned identical masks for the two synthetic test tiles.
- A small GPU forward and backward check used PyTorch 2.4.1 and the PyTorch recurrence. The optional compiled CUDA kernels, original trained checkpoints, full training runs and published accuracy values were not validated in these checks.
