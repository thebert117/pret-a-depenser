"""Journalisation structurée : une ligne JSON par événement.

Cloud Run envoie la sortie standard à Cloud Logging, qui lit automatiquement le JSON
(champs "severity" et "message" reconnus, le reste est consultable et exportable).
"""
import json
import logging
import os
import sys
from datetime import datetime, timezone


class FormateurJSON(logging.Formatter):
    def format(self, record):
        entree = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "horodatage": datetime.now(timezone.utc).isoformat(),
            "revision": os.getenv("K_REVISION", "local"),  # version Cloud Run déployée
        }
        entree.update(getattr(record, "donnees", {}))
        if record.exc_info:
            entree["exception"] = self.formatException(record.exc_info)
        return json.dumps(entree, ensure_ascii=False, default=str)


def configurer_journalisation():
    gestionnaire = logging.StreamHandler(sys.stdout)
    gestionnaire.setFormatter(FormateurJSON())
    racine = logging.getLogger()
    racine.handlers = [gestionnaire]
    racine.setLevel(logging.INFO)


def journaliser(logger, message, **donnees):
    """Écrit un événement structuré (les champs de donnees deviennent des colonnes)."""
    logger.info(message, extra={"donnees": donnees})