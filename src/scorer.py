import pandas as pd
import logging
from catboost import CatBoostClassifier

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')


# Import model
model = CatBoostClassifier()
model.load_model('./models/my_catboost.cbm')


# Define optimal threshold
MODEL_THRESHOLD = 0.98
logger.info('Pretrained model imported successfully...')


# Get scores
def get_scores(dt):
    return model.predict_proba(dt)[:, 1]


# Make prediction
def make_pred(dt, path_to_file):
    scores = get_scores(dt)

    # Make submission dataframe
    submission = pd.DataFrame({
        'index':  pd.read_csv(path_to_file).index,
        'prediction': (scores > MODEL_THRESHOLD).astype(int)
    })
    logger.info('Prediction complete for file: %s', path_to_file)

    # Return submission and predicted probabilities
    return submission, scores
