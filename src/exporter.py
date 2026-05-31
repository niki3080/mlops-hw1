import logging
import os
import json
import matplotlib.pyplot as plt
from datetime import datetime


logger = logging.getLogger(__name__)

def make_output_path(output_dir, source_file_path, prefix, extension, run_id=None):
    timestamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    source_filename = os.path.splitext(os.path.basename(source_file_path))[0]
    output_filename = f"{prefix}_{timestamp}_{source_filename}.{extension}"
    return os.path.join(output_dir, output_filename), output_filename


def export_predictions(submission, output_dir, source_file_path, run_id=None):
    output_path, output_filename = make_output_path(
        output_dir=output_dir,
        source_file_path=source_file_path,
        prefix="predictions",
        extension="csv",
        run_id=run_id,
    )

    submission.to_csv(output_path, index=False)

    logger.info('Predictions saved to: %s', output_filename)
    return output_path


def export_feature_importances(feature_importances, output_dir, source_file_path, top_n=5, run_id=None):
    output_path, output_filename = make_output_path(
        output_dir=output_dir,
        source_file_path=source_file_path,
        prefix=f"feature_importances_top_{top_n}",
        extension="json",
        run_id=run_id,
    )

    with open(output_path, 'w') as file:
        json.dump(feature_importances, file, indent=4)

    logger.info('Feature importances saved to: %s', output_filename)
    return output_path


def export_score_density_plot(fig, output_dir, source_file_path, run_id=None):
    output_path, output_filename = make_output_path(
        output_dir=output_dir,
        source_file_path=source_file_path,
        prefix="score_density",
        extension="png",
        run_id=run_id,
    )

    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    logger.info('Score density plot saved to: %s', output_filename)
    return output_path