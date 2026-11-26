"""
Test Runner for GestureFolder.

Executes all unit and integration test suites covering all 13 testing requirements:
1. Folder alphabetical sorting.
2. 1-based folder indexing.
3. Invalid folder index.
4. Empty directory.
5. Zero-finger neutral state.
6. Missing hand detection.
7. Two-hand feature extraction.
8. Incorrect feature dimensions.
9. Low-confidence predictions.
10. Stability timer reset.
11. Successful gesture lock.
12. Confirmation Yes and Cancel behavior.
13. Folder launcher error handling.
"""

import os
import sys
import unittest

# Ensure project root is on path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)


def run_tests():
    """Discover and execute all test suites."""
    print("=" * 70)
    print(" GESTUREFOLDER – AUTOMATED TEST SUITE")
    print("=" * 70)

    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover(start_dir=os.path.dirname(__file__), pattern="test_*.py")

    test_runner = unittest.TextTestRunner(verbosity=2)
    result = test_runner.run(test_suite)

    print("\n" + "=" * 70)
    print(f" TOTAL TESTS RUN: {result.testsRun}")
    print(f" SUCCESSES:      {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f" FAILURES:       {len(result.failures)}")
    print(f" ERRORS:         {len(result.errors)}")
    print("=" * 70)

    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
