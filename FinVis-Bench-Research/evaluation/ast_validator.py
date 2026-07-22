"""
AST Data Gate and Invariant Validator for FinVis-Bench.
Parses code and checks for variable array preservation and numerical drift.
"""

import ast
import math
from typing import Any, Dict, Optional
from src.utils import sanitize_matplotlib_script


class _AssignmentCollector(ast.NodeVisitor):
    """Collects literal assignments for simple variable names using AST parsing."""

    def __init__(self) -> None:
        self.assignments: Dict[str, Any] = {}

    def visit_Assign(self, node: ast.Assign) -> None:
        literal_value = self._literal_value(node.value)
        if literal_value is not None:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.assignments[target.id] = literal_value
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            literal_value = self._literal_value(node.value)
            if literal_value is not None:
                self.assignments[node.target.id] = literal_value
        self.generic_visit(node)

    @staticmethod
    def _literal_value(node: Optional[ast.AST]) -> Optional[Any]:
        if node is None:
            return None
        try:
            return ast.literal_eval(node)
        except (ValueError, SyntaxError, TypeError):
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                val = _AssignmentCollector._literal_value(node.operand)
                if val is not None:
                    try:
                        return -val
                    except Exception:
                        pass
            return None


class ASTDataValidator:
    @staticmethod
    def verify_invariants(generated_code: str, ground_truth_data: Dict[str, Any]) -> bool:
        """
        Fuzzy Contract Matching Strategy:
        Parses and evaluates the code to check if target variables are defined
        and match expected ground-truth metrics with tolerances for:
        - Float rounding differences (1% relative tolerance)
        - List type variations (e.g. 2024 vs "2024")
        - Missing value representation variations (None, NaN, nan, null)
        """
        extracted: Dict[str, Any] = {}
        try:
            import numpy as np
            import pandas as pd
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            clean_code = sanitize_matplotlib_script(generated_code)

            # Create mock namespace with show disabled
            mock_plt = plt
            mock_plt.show = lambda *args, **kwargs: None

            local_vars = {
                'np': np,
                'nan': float('nan'),
                'NaN': float('nan'),
                'pd': pd,
                'plt': mock_plt
            }
            exec(clean_code, {}, local_vars)
            extracted = local_vars
        except Exception:
            # Fallback: Parse via AST Collector if execution fails
            try:
                tree = ast.parse(generated_code)
                collector = _AssignmentCollector()
                collector.visit(tree)
                extracted = collector.assignments
            except Exception:
                return False

        # Perform fuzzy comparisons on target variables
        for variable_name, expected_value in ground_truth_data.items():
            if variable_name not in extracted:
                return False

            val = extracted[variable_name]
            if not ASTDataValidator._compare_arrays(val, expected_value):
                return False

        return True

    @staticmethod
    def _fuzzy_equal(val: Any, expected: Any) -> bool:
        def is_nan_like(x):
            if x is None:
                return True
            try:
                if math.isnan(float(x)):
                    return True
            except (ValueError, TypeError):
                pass
            if str(x).lower() in ["none", "nan", "n/a", "null"]:
                return True
            return False

        if is_nan_like(val) and is_nan_like(expected):
            return True

        if is_nan_like(val) != is_nan_like(expected):
            return False

        try:
            f_val = float(val)
            f_exp = float(expected)
            return math.isclose(f_val, f_exp, rel_tol=1e-2, abs_tol=1e-2)
        except (ValueError, TypeError):
            pass

        return str(val).strip().lower() == str(expected).strip().lower()

    @staticmethod
    def _compare_arrays(arr1: Any, arr2: Any) -> bool:
        is_list1 = isinstance(arr1, (list, tuple)) or (hasattr(arr1, '__len__') and not isinstance(arr1, (str, dict)))
        is_list2 = isinstance(arr2, (list, tuple)) or (hasattr(arr2, '__len__') and not isinstance(arr2, (str, dict)))

        if is_list1 != is_list2:
            return False

        if not is_list1:
            return ASTDataValidator._fuzzy_equal(arr1, arr2)

        l1 = list(arr1)
        l2 = list(arr2)

        if len(l1) != len(l2):
            return False

        for x, y in zip(l1, l2):
            if not ASTDataValidator._fuzzy_equal(x, y):
                return False

        return True