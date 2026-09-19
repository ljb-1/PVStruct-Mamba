_base_ = [
    '../_base_/datasets/H_RPVS.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/HRPVS_schedule_88000.py'
]

# ==========================================================
# 导入自定义 backbone
# ==========================================================
custom_imports = dict(
    imports=['mmseg.models.backbones.self_net.pv_hv_struct_mamba_hvk5',
             'mmseg.models.self_decode.pv_app_decoder_head_abalation'],
    allow_failed_imports=False
)

# ==========================================================
# 数据集信息
# ==========================================================
metainfo = dict(
    classes=('background', 'PV'),
    palette=[[0, 0, 0], [255, 255, 255]]
)

# ==========================================================
# 基本设置
# ==========================================================
norm_cfg = dict(type='BN', requires_grad=True)

crop_size = (256, 256)

randomness = dict(
    seed=4,
    deterministic=False,
    diff_rank_seed=False
)

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size
)

# ==========================================================
# 模型结构
# ==========================================================
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,

    # Backbone
    backbone=dict(
        type='PV_MambaNet_HVStruct_2282_hvks',
        hv_kernel_size=5,
        depths=(2, 2, 4, 2),
        

    ),

    # ======================================================
    # Decoder (FPNHead)
    # ======================================================
    decode_head=dict(
        type='PVAPPDecoderHead_abalation',#UPerHead  FPNHead
        in_channels=[32, 64, 128, 256],
        in_index=[0, 1, 2, 3],
        channels=128,
        decoder_channels=128,
        p1_reduction=4,
        p1_with_refine=True,
        p1_init_scale=1.0,
        return_p1_scheduler=True,
        fusion43_type='sgf',
        fusion32_type='sf',
        use_adaptive_p1=True,
        num_classes=2,
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_name='loss_ce',
                loss_weight=1.0
            ),
            dict(
                type='DiceLoss',
                use_sigmoid=False,
                loss_name='loss_dice',
                loss_weight=1.0 # 主力压制正负样本极度不平衡
            )
        ]
    ),



    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# ==========================================================
# Optimizer
# ==========================================================
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=6e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )
)

# ==========================================================
# Learning Rate Schedule
# ==========================================================
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-6,
        by_epoch=False,
        begin=0,
        end=1500
    ),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=0.9,
        begin=1500,
        end=88000,
        by_epoch=False
    )
]

# ==========================================================
# Dataloader
# ==========================================================
train_dataloader = dict(
    batch_size=4,
    num_workers=2
)

val_dataloader = dict(
    batch_size=4,
    num_workers=2
)

test_dataloader = dict(
    batch_size=1,
    num_workers=0
)