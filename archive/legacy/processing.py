import json
import logging
from typing import Any

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def process_racket_data(input_json_path: str, output_csv_path: str) -> pd.DataFrame:
    """Loads, processes, and saves racket data from a JSON file to a CSV.

    Args:
        input_json_path (str): The file path for the raw input JSON file.
        output_csv_path (str): The file path where the cleaned CSV file
                               should be saved.
    Returns:
        None: This function does not return a value. It creates a file as a
              side effect.
    """
    logger = logging.getLogger(__name__)

    logger.info(f"Starting to process file: {input_json_path}")

    with open(input_json_path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    log_data_entries: list[dict[str, Any]] = data["log"]["entries"]
    racquet_data: list[dict[str, Any]] = []

    for entry in log_data_entries:
        text_response: str = entry["response"]["content"]["text"]
        if text_response.startswith('{"pcode":"'):
            racquet_data.append(json.loads(text_response))

    df = pd.DataFrame(racquet_data)
    df = df.drop_duplicates().reset_index(drop=True)
    df.to_csv(output_csv_path, index=False)
    logger.info(f"Data successfully processed and saved to '{output_csv_path}'.")

    return df
