# MVTec AD with the CLIP-based pipeline
python examples/Anocalib_main.py --config ./configs/clipbase_mvtec.yaml \
--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad --class_name ALL \
--dtd_path ./data/dtd/images \
--device 0 --output_dir ./output/clipbase_mvtec --vis False

# See the README for alternative prompt features in models/prompts.
# To test a single category (e.g. bottle), replace --class_name ALL with --class_name bottle
