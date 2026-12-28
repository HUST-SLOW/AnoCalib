# VisA with the MuSc-based pipeline
python examples/Anocalib_main.py --config ./configs/muscbase_visa.yaml \
--data_path ./data/visa/ --dataset_name visa --class_name ALL \
--dtd_path ./data/dtd/images \
--device 0 --output_dir ./output/muscbase_visa --vis False

# To test a single category (e.g. candle), replace --class_name ALL with --class_name candle
