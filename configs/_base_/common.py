# Copyright (c) OpenMMLab. All rights reserved.
# Shared settings from the PV01 seed 3 and PV03 seed 0 experiment files.
default_scope = 'mmseg'
custom_imports = dict(imports=['pvstruct_mamba.mmseg_plugin'], allow_failed_imports=False)
launcher = 'none'
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor', bgr_to_rgb=True,
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
    pad_val=0, seg_pad_val=255)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(type='PV_MambaNet_HVStruct_2282_hvks', depths=(2, 2, 4, 2),
                  hv_kernel_size=5),
    decode_head=dict(
        type='PVAPPDecoderHead_abalation', in_channels=[32, 64, 128, 256], in_index=[0, 1, 2, 3],
        channels=128, decoder_channels=128, num_classes=2,
        fusion43_type='sgf', fusion32_type='sf', use_adaptive_p1=True,
        p1_reduction=4, p1_init_scale=1.0, dropout_ratio=0.1,
        norm_cfg=norm_cfg, align_corners=False,
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_name='loss_ce',
                 loss_weight=1.0),
            dict(type='DiceLoss', use_sigmoid=False, loss_name='loss_dice',
                 loss_weight=1.0)]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-4, betas=(0.9, 0.999), weight_decay=0.01))

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

# Ordinary evaluation uses test_pipeline. These optional TTA steps stay inactive.
img_ratios = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
tta_model = dict(type='SegTTAModel')
tta_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='TestTimeAug', transforms=[
        [dict(type='Resize', scale_factor=r, keep_ratio=True) for r in img_ratios],
        [dict(type='RandomFlip', direction='horizontal', prob=p) for p in (0.0, 1.0)],
        [dict(type='LoadAnnotations')],
        [dict(type='PackSegInputs')]])]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, save_best='mIoU',
                    rule='greater', max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
env_cfg = dict(cudnn_benchmark=True,
               mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='SegLocalVisualizer', name='visualizer', vis_backends=vis_backends)
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
