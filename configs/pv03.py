# Copyright (c) OpenMMLab. All rights reserved.
# PV03_512 seed 0. The release starts from scratch unless --resume is requested.
_base_ = './_base_/common.py'
randomness = dict(seed=0, deterministic=False, diff_rank_seed=False)
work_dir = 'work_dirs/pv03/seed0/test'
dataset_type = 'PVTileDataset'
data_root = 'data/PV03_512'
metainfo = dict(classes=('background', 'PV'), palette=[[0, 0, 0], [255, 255, 255]])
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(p1_with_refine=True, return_p1_scheduler=True))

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
    dataset=dict(type=dataset_type, data_root=data_root, metainfo=metainfo,
                 pipeline=train_pipeline,
                 data_prefix=dict(img_path='img_dir/train', seg_map_path='ann_dir/train')))
val_dataloader = dict(
    batch_size=4, num_workers=2, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root=data_root, metainfo=metainfo,
                 pipeline=test_pipeline,
                 data_prefix=dict(img_path='img_dir/val', seg_map_path='ann_dir/val')))
test_dataloader = dict(
    batch_size=1, num_workers=0, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root=data_root, metainfo=metainfo,
                 pipeline=test_pipeline,
                 data_prefix=dict(img_path='img_dir/test', seg_map_path='ann_dir/test')))

train_cfg = dict(type='IterBasedTrainLoop', max_iters=138000, val_interval=1380)
default_hooks = dict(checkpoint=dict(interval=1380))
# The recorded schedule ends at 88,000 even though training runs for 138,000 steps.
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=1500, end=88000, by_epoch=False)]
