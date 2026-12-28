# MVTec AD with the MuSc-based pipeline
python examples/Anocalib_main.py --config ./configs/muscbase_mvtec.yaml \
--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad --class_name ALL \
--dtd_path ./data/dtd/images \
--device 0 --output_dir ./output/muscbase_mvtec --vis False

# To test a single category (e.g. bottle), replace --class_name ALL with --class_name bottle
