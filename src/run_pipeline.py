"""
Pipeline runner that executes all 5 stages sequentially.
"""

from pathlib import Path
import sys
import time

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils import setup_logger
from src.data.make_dataset import main as data_main
from src.features.remove_outliers import main as outlier_main
from src.features.build_features import main as feature_main
from src.models.train_model import main as train_main
from src.visualization.visualize import main as viz_main


logger = setup_logger(__name__)

stages = [
    {"name": "Data Processing",     "fn": data_main,    "desc": "Load and process raw sensor data"},
    {"name": "Outlier Removal",     "fn": outlier_main, "desc": "Detect and remove outliers"},
    {"name": "Feature Engineering", "fn": feature_main, "desc": "Create advanced features"},
    {"name": "Model Training",      "fn": train_main,   "desc": "Train and evaluate models"},
    {"name": "Visualization",       "fn": viz_main,     "desc": "Generate visualizations"},
]


def main() -> None:
    try:
        logger.info("\n" + "=" * 60)
        logger.info("FITNESS TRACKER PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Total Stages: {len(stages)}")
        logger.info("=" * 60 + "\n")

        pipeline_start = time.time()
        failed = []

        for i, stage in enumerate(stages, 1):
            logger.info(f"\n>>> Stage {i}/{len(stages)}")
            logger.info("=" * 60)
            logger.info(f"STAGE: {stage['name']}")
            logger.info(f"Description: {stage['desc']}")
            logger.info("=" * 60)

            start = time.time()
            try:
                stage["fn"]()
                elapsed = time.time() - start
                logger.info(f"[OK] {stage['name']} completed in {elapsed:.2f} seconds")
            except Exception as e:
                elapsed = time.time() - start
                logger.error(f"[FAIL] {stage['name']} failed after {elapsed:.2f} seconds")
                logger.error(f"Error: {e}", exc_info=True)
                failed.append(stage["name"])
                logger.error(f"\nPipeline stopped due to failure in: {stage['name']}")
                sys.exit(1)

        total = time.time() - pipeline_start
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total time: {total:.2f} seconds ({total / 60:.2f} minutes)")
        logger.info(f"Stages completed: {len(stages) - len(failed)}/{len(stages)}")

        if failed:
            logger.warning(f"Failed stages: {', '.join(failed)}")
            logger.info("=" * 60 + "\n")
            sys.exit(1)

        logger.info("Status: ALL STAGES COMPLETED SUCCESSFULLY")
        logger.info("=" * 60 + "\n")
        logger.info("Pipeline completed successfully!")
        logger.info("Check the following directories for outputs:")
        logger.info("  - data/interim/ for processed data")
        logger.info("  - models/ for trained models")
        logger.info("  - reports/figures/ for visualizations")

    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
