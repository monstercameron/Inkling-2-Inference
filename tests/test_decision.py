import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from inkling_server.app import app
from inkling_server.decision import DecisionRequest


class DecisionTests(unittest.TestCase):
    def test_invalid_choice_rejected(self):
        with self.assertRaises(ValueError):
            DecisionRequest.model_validate({"state": "hello", "questions": {"q": {"type": "choice", "criteria": {"only": "one"}}}})

    def test_http_and_mcp_share_service(self):
        payload = {"state": "hello", "questions": {"q": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}}
        expected = {"answers": {"q": {"type": "choice", "choice": "a"}}}
        with patch("inkling_server.app.decision_service") as service:
            service.decide = AsyncMock(return_value=expected)
            service.unload = AsyncMock()
            with TestClient(app) as client:
                response = client.post("/v1/systemone", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), expected)
                response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "inkling_decide", "arguments": payload}})
                self.assertFalse(response.json()["result"]["isError"])
                self.assertEqual(service.decide.await_count, 2)
                response = client.post("/v1/systemone", json=payload, headers={"Origin": "https://example.com"})
                self.assertEqual(response.status_code, 403)

if __name__ == "__main__":
    unittest.main()
