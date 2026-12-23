# Copyright 2026 Ta-Yoshua Lubuimi (DJO² IA). Licensed under the Apache License, Version 2.0.
"""Offline tests of the image estimate in the dev budget: python3 tests/test_image_budget.py"""
import json, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ci"))
from budget_proxy import Budget, IMAGE_TOKENS

URI = "data:image/png;base64," + "AAAA" * 250000
IMAGE = {"type": "image_url", "image_url": {"url": URI}}
TEXT = {"type": "text", "text": URI}


class ImageBudgetTest(unittest.TestCase):
  def check_body(self, body, count):
    budget = Budget("gemini-4-neon", 100, 1)
    budget.admit(body)
    expected = (len(body) - count * len(URI)) / 3 + count * IMAGE_TOKENS
    self.assertAlmostEqual(budget.held, budget.cost(expected, 65536))

  def test_content(self):
    for parts, count in [([TEXT], 0), ([IMAGE], 1), ([IMAGE, TEXT], 1),
                         ([IMAGE, IMAGE], 2), (URI, 0), ([None, {}], 0),
                         ([{"type": "text", "image_url": IMAGE["image_url"]}], 0)]:
      with self.subTest(case=count):
        self.check_body(json.dumps({"messages": [{"role": "user", "content": parts}]}).encode(), count)

  def test_invalid_json(self):
    self.check_body(URI.encode(), 0)


if __name__ == "__main__":
  unittest.main()
