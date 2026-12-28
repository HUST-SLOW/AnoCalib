# VisA with the CLIP-based pipeline
python examples/Anocalib_main.py --config ./configs/clipbase_visa.yaml \
--data_path ./data/visa/ --dataset_name visa --class_name ALL \
--dtd_path ./data/dtd/images \
--device 0 --output_dir ./output/clipbase_visa --vis False

# See the README for alternative prompt features in models/prompts.
# To test a single category (e.g. candle), replace --class_name ALL with --class_name candle
