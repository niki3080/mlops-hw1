import os
import sys
import time
import logging
from datetime import datetime

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

sys.path.append(os.path.abspath('./src'))
from preprocessing import load_train_data, run_preproc
from scorer import make_pred, MODEL_THRESHOLD
from loader import load_input_file
from feature_importance import get_top_feature_importances
from plot_score_density import build_score_density_plot
from exporter import export_predictions, export_feature_importances, export_score_density_plot


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


INPUT_DIR = '/app/input'
OUTPUT_DIR = '/app/output'


class ProcessingService:
    def __init__(self):
        logger.info('Initializing ProcessingService...')
        self.input_dir = INPUT_DIR
        self.output_dir = OUTPUT_DIR
        self.train = load_train_data()
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            # One timestamp for all exports
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

            logger.info('Starting input loading')
            input_df = load_input_file(file_path)

            logger.info('Starting preprocessing')
            processed_df = run_preproc(self.train, input_df)
            
            # Submission
            logger.info('Starting scoring')
            submission, scores = make_pred(processed_df, file_path)
            
            logger.info('Saving submission file')
            export_predictions(submission, self.output_dir, file_path, run_id=run_id)

            # Feature importances
            logger.info('Calculating top-5 feature importances')
            feature_importances = get_top_feature_importances(processed_df.columns, top_n=5)

            logger.info('Saving feature importances json')
            export_feature_importances(feature_importances, self.output_dir, file_path, run_id=run_id)

            # Scores density plot
            logger.info('Plotting scores density')
            score_density_plot = build_score_density_plot(scores, threshold=MODEL_THRESHOLD)

            logger.info('Saving scores density plot')
            export_score_density_plot(score_density_plot, self.output_dir, file_path, run_id=run_id)

        except Exception as e:
            logger.error('Error processing file %s: %s', file_path, e, exc_info=True)
            return


class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.debug('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)


if __name__ == "__main__":
    logger.info('Starting ML scoring service...')
    service = ProcessingService()
    observer = Observer()
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info('File observer started')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()