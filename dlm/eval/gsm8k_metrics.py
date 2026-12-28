"""Exact step-level and final-answer evaluator for GSM8K-Aug (torch-free)."""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, Sequence, Tuple

_STEP_RE = re.compile(r"(?:<<|«)\s*([^<>«»=]+?)\s*=\s*([^<>«»]+?)\s*(?:>>|»)")
_TEXT_STEP_RE = re.compile(r"[^.?!\n]+[.?!]?")
_LOGIC_TAIL_RE = re.compile(r"\b(?:is|are)\s+(not\s+)?(?:(?:a|an|the)\s+)?([^\s.?!]+)", re.I)
_NUMBER = r"(?:[-+]?\$|\$[-+]?|[-+])?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_LITERAL = re.compile(_NUMBER)
_FINAL_HASH_RE = re.compile(rf"####\s*({_NUMBER})\s*(?:####\s*)*\Z")
_FINAL_HASH_TEXT_RE = re.compile(r"####\s*([^#\n\r]+)\s*\Z")
_NUM_RE = re.compile(rf"(?<![\w.,/$+-])({_NUMBER})\s*\Z")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def parse_number(text: str) -> Optional[float]:
    """Parse a numeric string (handling commas and optional leading $)."""
    if text is None:
        return None
    if not _LITERAL.fullmatch(str(text).strip()):
        return None
    cleaned = str(text).strip().replace(",", "").replace("$", "")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def safe_eval_expr(expr: str) -> Optional[float]:
    """Safely evaluate an arithmetic expression string using Python AST."""
    if not expr or not expr.strip():
        return None
    if re.search(r"[,$\d.]+", expr) and any(
        not _LITERAL.fullmatch(part) for part in re.findall(r"[,$\d.]+", expr)
    ):
        return None
    cleaned = expr.strip().replace(",", "").replace("$", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except (SyntaxError, RecursionError):
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise OverflowError("exponent too large")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        val = _eval(tree)
        return val if math.isfinite(val) else None
    except (RecursionError, ZeroDivisionError, ValueError, TypeError, OverflowError):
        return None


def parse_decimal(text: object) -> Optional[Decimal]:
    """Parse a numeric string (commas, optional $, scientific notation) into a finite Decimal."""
    if text is None or isinstance(text, bool) or not _LITERAL.fullmatch(str(text).strip()):
        return None
    cleaned = str(text).strip().replace(",", "").replace("$", "")
    if not cleaned:
        return None
    try:
        val = Decimal(cleaned)
        return val if val.is_finite() else None
    except InvalidOperation:
        return None


def decimals_equal(
    a: Optional[Decimal],
    b: Optional[Decimal],
    abs_tol: Decimal = Decimal("1e-6"),
    rel_tol_small: Decimal = Decimal("1e-6"),
) -> bool:
    """Compare Decimals without float-precision loss on large magnitudes.

    - For |b| >= 1: checks exact ``|a - b| <= abs_tol`` (no ``rel_tol`` scaling on >1e6 numbers).
    - For b == 0: checks ``a == 0``.
    - For 0 < |b| < 1: checks ``|a - b| <= rel_tol_small * |b|``.
    """
    if a is None or b is None:
        return False
    if b == 0:
        return a == 0
    if a == b:
        return True
    if max(abs(a.adjusted()), abs(b.adjusted())) > 999000:
        return False
    diff = abs(a - b)
    if abs(b) >= 1:
        return diff <= abs_tol
    return diff <= rel_tol_small * abs(b)


def nums_equal(a: Optional[float], b: Optional[float], tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def extract_steps(text_or_steps: str | Sequence[str]) -> List[Tuple[str, str, Optional[float]]]:
    """Extract (expr, raw_val, parsed_val) tuples from a trace string or step list."""
    joined = text_or_steps if isinstance(text_or_steps, str) else " ".join(text_or_steps)
    out: List[Tuple[str, str, Optional[float]]] = []
    for expr, raw_val in _STEP_RE.findall(joined):
        out.append((expr.strip(), raw_val.strip(), parse_number(raw_val)))
    return out


def extract_final_answer_text(text: str) -> Optional[str]:
    """Extract raw numeric answer string after '####', falling back to last step/number."""
    matches = _FINAL_HASH_RE.findall(text)
    if "####" in text:
        return matches[-1] if matches else None
    steps = extract_steps(text)
    if steps and text.rstrip().endswith((">>", "»")) and parse_decimal(steps[-1][1]) is not None:
        return steps[-1][1]
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def extract_final_answer(text: str) -> Optional[float]:
    """Extract final numeric answer after '####', falling back to last step/number."""
    return parse_number(extract_final_answer_text(text))


@dataclass
class TraceEvalResult:
    answer_correct: bool
    step_exact_acc: float
    arithmetic_consistency: Optional[float]
    n_gold_steps: int
    n_pred_steps: int
    first_error_pos: int      # 0-indexed first failing step, or -1 if all gold steps match
    error_type: str           # 'none' | 'arithmetic_error' | 'wrong_operand' | 'malformed_step' | 'wrong_answer'


def _split_clean_sentences(steps_or_text: Sequence[str] | str) -> List[str]:
    joined = steps_or_text if isinstance(steps_or_text, str) else " ".join(s.strip() for s in steps_or_text if s and s.strip())
    return [
        re.sub(r"\s+", " ", m.group(0).strip().lower())
        for m in _TEXT_STEP_RE.finditer(joined)
        if m.group(0).strip()
    ]


def score_prediction(
    pred_text: str,
    gold_steps: Sequence[str],
    gold_answer: str,
    answer_only: bool = False,
) -> TraceEvalResult:
    """Evaluate one generated trace against gold <<expr=value>> steps and final answer."""
    gold_ans_dec = parse_decimal(gold_answer)
    gold_ans_val = parse_number(gold_answer)
    if gold_ans_dec is not None:
        pred_ans_text = extract_final_answer_text(pred_text)
        pred_ans_dec = parse_decimal(pred_ans_text)
        pred_ans_val = parse_number(pred_ans_text)
        answer_correct = decimals_equal(pred_ans_dec, gold_ans_dec)
    elif gold_ans_val is not None:
        pred_ans_val = extract_final_answer(pred_text)
        answer_correct = nums_equal(pred_ans_val, gold_ans_val)
    else:
        # String/text answer matching (e.g. ProsQA non-numeric tasks)
        pred_ans_val = None
        gold_clean = str(gold_answer).strip().rstrip(".").lower()
        m = _FINAL_HASH_TEXT_RE.search(pred_text)
        if m:
            pred_str = m.group(1).strip().rstrip(".").lower()
            answer_correct = (pred_str == gold_clean)
        elif "####" in pred_text:
            answer_correct = False
        else:
            words = [w.strip(".,;:?!'\"()[]{}").lower() for w in pred_text.split() if w.strip()]
            answer_correct = bool(words and words[-1] == gold_clean)

    if answer_only:
        return TraceEvalResult(
            answer_correct=answer_correct,
            step_exact_acc=1.0 if answer_correct else 0.0,
            arithmetic_consistency=None,
            n_gold_steps=0,
            n_pred_steps=0,
            first_error_pos=-1 if answer_correct else 0,
            error_type="none" if answer_correct else "wrong_answer",
        )

    gold_parsed = extract_steps(gold_steps)
    pred_parsed = extract_steps(pred_text)

    # Arithmetic consistency across all emitted steps: does expr evaluate to value?
    if pred_parsed:
        consistent = sum(
            1 for expr, _, val in pred_parsed if nums_equal(safe_eval_expr(expr), val)
        )
        arith_consistency = consistent / len(pred_parsed)
    else:
        arith_consistency = 0.0 if gold_parsed else 1.0

    n_gold = len(gold_parsed)
    n_pred = len(pred_parsed)
    if n_gold == 0:
        clean_gold = _split_clean_sentences(gold_steps)
        if clean_gold:
            pred_body = pred_text.split("###")[0].split("Answer:")[0]
            clean_pred = _split_clean_sentences(pred_body)
            matched_t = sum(1 for i, gs in enumerate(clean_gold) if i < len(clean_pred) and clean_pred[i] == gs)
            first_err = next((i for i, gs in enumerate(clean_gold) if i >= len(clean_pred) or clean_pred[i] != gs), -1)
            if first_err >= 0:
                err_t = "missing_logic_step" if first_err >= len(clean_pred) else "wrong_logic_step"
            elif len(clean_pred) > len(clean_gold):
                first_err, err_t = len(clean_gold), "extra_logic_step"
            else:
                err_t = "none" if answer_correct else "wrong_answer"
            return TraceEvalResult(
                answer_correct=answer_correct,
                step_exact_acc=matched_t / max(len(clean_pred), len(clean_gold)),
                arithmetic_consistency=None,
                n_gold_steps=len(clean_gold),
                n_pred_steps=len(clean_pred),
                first_error_pos=first_err,
                error_type=err_t,
            )
        err = "none" if answer_correct else "wrong_answer"
        return TraceEvalResult(
            answer_correct=answer_correct,
            step_exact_acc=0.0,
            arithmetic_consistency=None,
            n_gold_steps=0,
            n_pred_steps=n_pred,
            first_error_pos=-1 if answer_correct else 0,
            error_type=err,
        )

    matched = 0
    first_error_pos = -1
    error_type = "none"

    for i, (_, _, g_val) in enumerate(gold_parsed):
        if i >= n_pred:
            if first_error_pos == -1:
                first_error_pos = i
                error_type = "malformed_step"
            continue

        p_expr, _, p_val = pred_parsed[i]
        if nums_equal(p_val, g_val):
            matched += 1
        elif first_error_pos == -1:
            first_error_pos = i
            if p_val is None:
                error_type = "malformed_step"
            elif nums_equal(safe_eval_expr(p_expr), p_val):
                # Equation is self-consistent, so the mistake is wrong operand/setup
                error_type = "wrong_operand"
            else:
                error_type = "arithmetic_error"

    return TraceEvalResult(
        answer_correct=answer_correct,
        step_exact_acc=matched / n_gold,
        arithmetic_consistency=arith_consistency,
        n_gold_steps=n_gold,
        n_pred_steps=n_pred,
        first_error_pos=first_error_pos,
        error_type=error_type,
    )


def summarize_results(results: Sequence[TraceEvalResult]) -> Dict[str, object]:
    """Aggregate TraceEvalResult objects into summary metrics."""
    n = len(results)
    if n == 0:
        return {}
    err_counts = {"none": 0, "arithmetic_error": 0, "wrong_operand": 0, "malformed_step": 0}
    err_positions: List[int] = []
    for r in results:
        err_counts[r.error_type] = err_counts.get(r.error_type, 0) + 1
        if r.first_error_pos >= 0:
            err_positions.append(r.first_error_pos)
    arithmetic = [r.arithmetic_consistency for r in results if r.arithmetic_consistency is not None]
    return {
        "n": n,
        "answer_accuracy": sum(r.answer_correct for r in results) / n,
        "step_exact_accuracy": sum(r.step_exact_acc for r in results) / n,
        "arithmetic_consistency": sum(arithmetic) / len(arithmetic) if arithmetic else None,
        "n_arithmetic": len(arithmetic),
        "mean_first_error_pos": (sum(err_positions) / len(err_positions)) if err_positions else -1.0,
        "error_type_counts": err_counts,
    }


def _norm_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr).replace(",", "").replace("$", "")


def _logic_tail_value(sentence: str) -> Optional[str]:
    """Extract normalized predicate (with polarity) from a single logic step sentence."""
    matches = list(_LOGIC_TAIL_RE.finditer(sentence))
    if not matches:
        return None
    m = matches[-1]
    neg = "not " if m.group(1) else ""
    return f"{neg}{m.group(2).lower()}"


def compute_step_decodability(pred_text: str, gold_steps: Sequence[str]) -> Dict[str, object]:
    """Compare decoded latent trace against gold <<expr=val>> or logic steps for M2/M3 decodability."""
    gold_parsed = extract_steps(gold_steps)
    pred_parsed = extract_steps(pred_text)
    n_gold = len(gold_parsed)
    n_pred = len(pred_parsed)

    if n_gold == 0:
        clean_gold = _split_clean_sentences(gold_steps)
        pred_body = pred_text.split("###")[0].split("Answer:")[0]
        clean_pred = _split_clean_sentences(pred_body)
        val_m = full_m = 0
        for i, gs in enumerate(clean_gold):
            if i >= len(clean_pred):
                break
            g_tail = _logic_tail_value(gs)
            p_tail = _logic_tail_value(clean_pred[i])
            if g_tail is not None and p_tail is not None and g_tail == p_tail:
                val_m += 1
            if clean_pred[i] == gs:
                full_m += 1
        valid_t = sum(1 for ps in clean_pred if _logic_tail_value(ps) is not None)
        n_cgold = len(clean_gold)
        n_cpred = len(clean_pred)
        return {
            "n_gold_steps": n_cgold,
            "n_pred_steps": n_cpred,
            "value_matches": val_m,
            "full_step_matches": full_m,
            "valid_pred_steps": valid_t,
            "all_steps_value_match": bool(n_cgold > 0 and n_cpred == n_cgold and val_m == n_cgold),
            "all_steps_full_match": bool(n_cgold > 0 and n_cpred == n_cgold and full_m == n_cgold),
        }

    clean_trace = not _STEP_RE.sub("", pred_text.split("####", 1)[0]).strip()
    val_matches = 0
    full_matches = 0
    for i, (g_expr, _, g_val) in enumerate(gold_parsed):
        if i >= n_pred:
            break
        p_expr, _, p_val = pred_parsed[i]
        v_ok = nums_equal(p_val, g_val)
        if v_ok:
            val_matches += 1
            if clean_trace and _norm_expr(p_expr) == _norm_expr(g_expr):
                full_matches += 1

    valid_pred = sum(1 for expr, _, val in pred_parsed if clean_trace and nums_equal(safe_eval_expr(expr), val))
    return {
        "n_gold_steps": n_gold,
        "n_pred_steps": n_pred,
        "value_matches": val_matches,
        "full_step_matches": full_matches,
        "valid_pred_steps": valid_pred,
        "all_steps_value_match": bool(n_gold > 0 and n_pred == n_gold and val_matches == n_gold),
        "all_steps_full_match": bool(n_gold > 0 and n_pred == n_gold and full_matches == n_gold),
    }


def summarize_decodability(records: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """Aggregate per-step and per-problem step-level decodability rates across evaluated examples."""
    n_probs = len(records)
    tot_gold = sum(int(r["n_gold_steps"]) for r in records)
    tot_pred = sum(int(r["n_pred_steps"]) for r in records)
    tot_val = sum(int(r["value_matches"]) for r in records)
    tot_full = sum(int(r["full_step_matches"]) for r in records)
    tot_valid = sum(int(r["valid_pred_steps"]) for r in records)
    prob_val = sum(
        1
        for r in records
        if r.get(
            "all_steps_value_match",
            int(r["n_gold_steps"]) > 0
            and int(r["n_pred_steps"]) == int(r["n_gold_steps"])
            and int(r["value_matches"]) == int(r["n_gold_steps"]),
        )
    )
    prob_full = sum(
        1
        for r in records
        if r.get(
            "all_steps_full_match",
            int(r["n_gold_steps"]) > 0
            and int(r["n_pred_steps"]) == int(r["n_gold_steps"])
            and int(r["full_step_matches"]) == int(r["n_gold_steps"]),
        )
    )
    return {
        "step_value_decodability": tot_val / max(1, tot_gold),
        "full_step_decodability": tot_full / max(1, tot_gold),
        "problem_value_decodability": prob_val / max(1, n_probs),
        "problem_full_step_decodability": prob_full / max(1, n_probs),
        "valid_step_rate": tot_valid / max(1, tot_pred),
        "n_problems": n_probs,
        "n_gold_steps": tot_gold,
        "n_pred_steps": tot_pred,
    }
