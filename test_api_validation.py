import unittest
from unittest.mock import patch
from types import SimpleNamespace

from fastapi import HTTPException
import api


class GrainChecks(unittest.TestCase):
    def test_invalid_grain(self):
        rejected = SimpleNamespace(is_valid=False, reason="No grain found")
        with patch.object(api, "gate_model_available", return_value=True), \
                patch.object(api, "validate_rice_or_reject", return_value=rejected):
            with self.assertRaises(HTTPException) as error:
                api.check_grain(object())
            self.assertEqual(error.exception.status_code, 422)

    def test_missing_files(self):
        with patch.object(api, "missing_artifacts", return_value=["model.joblib"]):
            self.assertEqual(api.health()["status"], "missing_artifacts")
            with self.assertRaises(HTTPException) as error:
                api.require_artifacts()
            self.assertEqual(error.exception.status_code, 503)
