WORDS = ["configs/rtmdet/rtmdet-ins_s_8xb32-300e_coco.py", 
            "checkpoints/rtmdet-ins_s_8xb32-300e_coco_20221121_212604-fdc5d7ec.pth",
            "--cfg-options", 
            "test_dataloader.batch_size=4", "val_dataloader.batch_size=4",
            "test_dataloader.num_workers=4", "val_dataloader.num_workers=4",

            "test_dataloader.dataset.ann_file=/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json",
            "test_dataloader.dataset.data_prefix.img=/root/datasets/soohwan/soohwan_datasets/COCOA/val2014/",
            "test_evaluator.ann_file=/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json",
            
            "val_dataloader.dataset.ann_file=/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json",
            "val_dataloader.dataset.data_prefix.img=/root/datasets/soohwan/soohwan_datasets/COCOA/val2014/",
            "val_evaluator.ann_file=/root/datasets/soohwan/soohwan_datasets/COCOA/COCO_amodal_val2014_with_classes_converted_like_coco.json"
        ]


print(" ".join(WORDS))
