import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import INTERIM_DATA_DIR, PROCESSED_DATA_FILE, FIGURES_DIR, FIGURE_SIZE, FIGURE_DPI
from utils import setup_logger

logger = setup_logger(__name__)


def main() -> None:
    figures_path = FIGURES_DIR
    figures_path.mkdir(parents=True, exist_ok=True)

    input_file = INTERIM_DATA_DIR / PROCESSED_DATA_FILE
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return

    logger.info("Loading data...")
    df = pd.read_pickle(input_file)

    mpl.style.use("seaborn-v0_8-deep")
    mpl.rcParams["figure.figsize"] = FIGURE_SIZE
    mpl.rcParams["figure.dpi"] = FIGURE_DPI

    logger.info("Generating exercise plots...")
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        fig, ax = plt.subplots()
        plt.plot(subset["acc_y"].reset_index(drop=True), label=label)
        plt.legend()
        plt.title(f"{label} - Full Duration")
        plt.savefig(figures_path / f"{label}_full.png")
        plt.close()

    for label in df["label"].unique():
        subset = df[df["label"] == label]
        fig, ax = plt.subplots()
        plt.plot(subset[:100]["acc_y"].reset_index(drop=True), label=label)
        plt.legend()
        plt.title(f"{label} - First 100 Samples")
        plt.savefig(figures_path / f"{label}_short.png")
        plt.close()

    logger.info("Generating combo plots...")
    labels = df["label"].unique()
    participants = df["participant"].unique()
    for label in labels:
        for participant in participants:
            combined_plot_df = (
                df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
            )
            if len(combined_plot_df) > 0:
                fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
                combined_plot_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
                combined_plot_df[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])
                ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
                ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
                ax[1].set_xlabel("samples")
                output_path = figures_path / f"{label.title()} ({participant}).png"
                plt.savefig(output_path)
                plt.close()
                logger.info(f"Saved {output_path}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
