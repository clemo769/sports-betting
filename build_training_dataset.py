import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

# Load prediction cutoffs
with open('data/processed/prediction_cutoffs.json', 'r') as f:
    prediction_cutoffs_json = json.load(f)

# Convert to dictionary with match_id as key and prediction_cutoff as value
prediction_cutoffs = {match_id: cutoff for match_id, cutoff in prediction_cutoffs_json.items()}

# Determine label_cutoff (2 hours after the latest prediction_cutoff)
latest_cutoff = max(prediction_cutoffs.values())
label_cutoff = datetime.fromisoformat(latest_cutoff) + timedelta(hours=2)
label_cutoff = label_cutoff.replace(tzinfo=timezone.utc).isoformat()

# Set version parameters
feature_version = "elo-form-v1"
schema_version = "feature-schema-v1"
feature_generation_version = "test-build"

# Get database URL from .env
import os
database_url = os.getenv("TEST_DATABASE_URL")

# Build dataset
from src.features.training_data import build_as_of_training_dataset_from_database

out_path = Path("data/processed/training_dataset.parquet")
dataset = build_as_of_training_dataset_from_database(
    out_path=out_path,
    prediction_cutoffs=prediction_cutoffs,
    label_cutoff=label_cutoff,
    feature_version=feature_version,
    schema_version=schema_version,
    feature_generation_version=feature_generation_version,
    database_url=database_url,
)

print(f"Dataset built successfully!")
print(f"Rows generated: {len(dataset)}")
print(f"Output file: {out_path}")
print(f"Dataset size: {out_path.stat().st_size / (1024 * 1024):.2f} MB")