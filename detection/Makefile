PYTHON ?= ../.venv/bin/python
LABELS_DIR ?= ../runs/false_positive_filter/labels
MODEL_DIR ?= ../runs/false_positive_filter/model
RAW_DIR ?= ../training_data/raw_data
DOWNLOAD_WORKERS ?= 4

.PHONY: help table1-windows download-table1 extract-table1 catalog label auto-review export-labels train pipeline

help:
	@printf '%s\n' \
	  'Targets:' \
	  '  make -C detection table1-windows' \
	  '  make -C detection download-table1' \
	  '  make -C detection extract-table1' \
	  '  make -C detection catalog' \
	  '  make -C detection label' \
	  '  make -C detection auto-review' \
	  '  make -C detection export-labels' \
	  '  make -C detection train' \
	  '  make -C detection pipeline'

table1-windows:
	mkdir -p "$(LABELS_DIR)"
	"$(PYTHON)" labeling/build_table1_event_windows.py \
	  --output-csv "$(LABELS_DIR)/table1_event_windows.csv"

download-table1: table1-windows
	"$(PYTHON)" labeling/download_table1_event_files.py \
	  --event-windows-csv "$(LABELS_DIR)/table1_event_windows.csv" \
	  --output-dir "$(RAW_DIR)" \
	  --workers "$(DOWNLOAD_WORKERS)" \
	  --manifest-out ../training_data/download_manifest_table1.csv \
	  --missing-manifest-out ../training_data/download_manifest_table1_missing.csv

extract-table1: download-table1
	mkdir -p "$(LABELS_DIR)/table1_event_samples"
	"$(PYTHON)" labeling/extract_table1_event_windows.py \
	  --raw-dir "$(RAW_DIR)" \
	  --event-windows-csv "$(LABELS_DIR)/table1_event_windows.csv" \
	  --output-dir "$(LABELS_DIR)/table1_event_samples" \
	  --manifest-out "$(LABELS_DIR)/table1_event_samples_manifest.csv" \
	  --target-sample-rate 25 \
	  --channel-selection evenly-spaced-15

catalog: extract-table1
	"$(PYTHON)" labeling/generate_candidate_catalog.py \
	  --manifest "$(LABELS_DIR)/table1_event_samples_manifest.csv" \
	  --output-csv "$(LABELS_DIR)/candidate_catalog.csv" \
	  --p-threshold 1.5 \
	  --s-threshold 0.05 \
	  --min-channels-with-support 2 \
	  --min-interpick-distance 0.05

label: catalog
	"$(PYTHON)" labeling/label_candidate_catalog.py \
	  --candidate-csv "$(LABELS_DIR)/candidate_catalog.csv" \
	  --event-windows-csv "$(LABELS_DIR)/table1_event_windows.csv" \
	  --output-csv "$(LABELS_DIR)/candidate_catalog_labeled.csv" \
	  --review-queue-csv "$(LABELS_DIR)/candidate_catalog_review_queue.csv" \
	  --refined-reference-csv "$(LABELS_DIR)/reference_events_refined.csv"

auto-review: label
	"$(PYTHON)" labeling/auto_review_candidate_labels.py \
	  --candidate-csv "$(LABELS_DIR)/candidate_catalog_labeled.csv" \
	  --output-review-csv "$(LABELS_DIR)/candidate_catalog_auto_review.csv" \
	  --summary-json "$(LABELS_DIR)/auto_review_summary.json"

export-labels: auto-review
	"$(PYTHON)" labeling/export_labeled_training_set.py \
	  --candidate-csv "$(LABELS_DIR)/candidate_catalog_labeled.csv" \
	  --review-csv "$(LABELS_DIR)/candidate_catalog_auto_review.csv" \
	  --output-csv "$(LABELS_DIR)/training_labels.csv"

train: export-labels
	mkdir -p "$(MODEL_DIR)"
	"$(PYTHON)" cli/train_false_positive_filter.py \
	  --features-csv "$(LABELS_DIR)/training_labels.csv" \
	  --output-dir "$(MODEL_DIR)" \
	  --model-type random_forest

pipeline: export-labels
	@printf '%s\n' 'Auto-reviewed labels written to $(LABELS_DIR)/training_labels.csv.'
	@printf '%s\n' 'Optional audit file: $(LABELS_DIR)/candidate_catalog_auto_review.csv'
	@printf '%s\n' 'Then run: make -C detection train'
