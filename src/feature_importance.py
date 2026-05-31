import logging

from scorer import model

# Настройка логгера
logger = logging.getLogger(__name__)

def get_top_feature_importances(feature_names, top_n=5):
    importances = model.get_feature_importance()

    feature_importances = dict(zip(feature_names, importances))
    top_features = dict(
        sorted(
            feature_importances.items(),
            key=lambda item: item[1],
            reverse=True
        )[:top_n]
    )

    logger.info('Top-%s feature importances calculated', top_n)
    return top_features
