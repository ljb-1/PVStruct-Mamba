# Copyright (c) OpenMMLab. All rights reserved.
# Portable H-RPVS test snapshot from 20260904_012607, seed 2.
# The plugin registers the original encoder and decoder names.
default_scope = 'mmseg'
custom_imports = dict(imports=['pvstruct_mamba.mmseg_plugin'], allow_failed_imports=False)
randomness = dict(seed=2, deterministic=False, diff_rank_seed=False)
launcher = 'none'
resume = False
work_dir = 'work_dirs/hrpvs/seed2/test'
load_from = None

dataset_type = 'PVTileDataset'
data_root = 'data/H-RPVS'
crop_size = (256, 256)
metainfo = dict(classes=('background', 'PV'), palette=[[0, 0, 0], [255, 255, 255]])
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor', bgr_to_rgb=True,
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
    pad_val=0, seg_pad_val=255, size=crop_size)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(type='PV_MambaNet_HVStruct_2282_hvks', depths=(2, 2, 4, 2),
                  hv_kernel_size=5),
    decode_head=dict(
        type='PVAPPDecoderHead_abalation', in_channels=[32, 64, 128, 256],
        in_index=[0, 1, 2, 3], channels=128, decoder_channels=128, num_classes=2,
        fusion43_type='sgf', fusion32_type='sf', use_adaptive_p1=True,
        p1_reduction=4, p1_with_refine=True, p1_init_scale=1.0,
        return_p1_scheduler=True, dropout_ratio=0.1, norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_name='loss_ce',
                 loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=False, loss_name='loss_dice',
                 loss_weight=1.0)]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='RandomResize', scale=crop_size, ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=crop_size, keep_ratio=True),
    dict(type='LoadAnnotations', reduce_zero_label=False),
    dict(type='PackSegInputs')]

train_dataloader = dict(
    batch_size=4, num_workers=2, persistent_workers=False,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(type=dataset_type, data_root=data_root, pipeline=train_pipeline,
                 data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train')))
val_dataloader = dict(
    batch_size=4, num_workers=2, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root=data_root, pipeline=test_pipeline,
                 data_prefix=dict(img_path='img_dir/val/', seg_map_path='ann_dir/val')))
test_dataloader = dict(
    batch_size=1, num_workers=0, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root=data_root, pipeline=test_pipeline,
                 data_prefix=dict(img_path='img_dir/test', seg_map_path='ann_dir/test')))

# The recorded run uses test_pipeline. The TTA definitions were present but inactive.
img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
tta_model = dict(type='SegTTAModel')
tta_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='TestTimeAug', transforms=[
        [dict(type='Resize', scale_factor=r, keep_ratio=True) for r in img_ratios],
        [dict(type='RandomFlip', direction='horizontal', prob=p) for p in (0.0, 1.0)],
        [dict(type='LoadAnnotations')],
        [dict(type='PackSegInputs')]])]

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-4, betas=(0.9, 0.999), weight_decay=0.01))
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=1500, end=88000, by_epoch=False)]
train_cfg = dict(type='IterBasedTrainLoop', max_iters=88000, val_interval=880)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'], keep_results=True,
                      output_dir='predictions/hrpvs/seed2')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=880,
                    save_best='mIoU', rule='greater', max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
env_cfg = dict(cudnn_benchmark=True,
               mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='SegLocalVisualizer', name='visualizer', vis_backends=vis_backends)
log_processor = dict(by_epoch=False)
log_level = 'INFO'
