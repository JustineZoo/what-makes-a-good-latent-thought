from dlm.data.gsm8k_aug import format_prompt, format_target
from dlm.eval.gsm8k_metrics import (
    compute_step_decodability,
    extract_final_answer,
    extract_steps,
    safe_eval_expr,
    score_prediction,
    summarize_results,
)


def test_safe_eval_and_parsing():
    assert safe_eval_expr("600*30/100") == 180.0
    assert safe_eval_expr("(12 + 8) / 4") == 5.0
    assert safe_eval_expr("__import__('os')") is None

    steps = extract_steps("<<600*30/100=180>> <<600*10/100=60>>\n#### 360")
    assert len(steps) == 2
    assert steps[0] == ("600*30/100", "180", 180.0)
    assert extract_final_answer("<<600-240=360>>\n#### 360") == 360.0
    assert extract_final_answer("#### $-12") == -12.0
    assert extract_final_answer("#### -$12") == -12.0
    assert extract_final_answer("#### $1,234.50") == 1234.5


def test_error_taxonomy():
    gold_steps = ["<<600*30/100=180>>", "<<600*10/100=60>>", "<<180+60=240>>", "<<600-240=360>>"]

    # 1. Exact match
    r_ok = score_prediction("<<600*30/100=180>> <<600*10/100=60>> <<180+60=240>> <<600-240=360>>\n#### 360", gold_steps, "360")
    assert r_ok.answer_correct is True
    assert r_ok.step_exact_acc == 1.0
    assert r_ok.first_error_pos == -1
    assert r_ok.error_type == "none"

    # 2. Arithmetic error at step 1 (600*10/100=70 is false arithmetic)
    r_arith = score_prediction("<<600*30/100=180>> <<600*10/100=70>> <<180+70=250>> <<600-250=350>>\n#### 350", gold_steps, "350")
    assert r_arith.first_error_pos == 1
    assert r_arith.error_type == "arithmetic_error"

    # 3. Wrong operand at step 1 (600*20/100=120 is internally valid arithmetic, wrong setup)
    r_op = score_prediction("<<600*30/100=180>> <<600*20/100=120>> <<180+120=300>> <<600-300=300>>\n#### 300", gold_steps, "300")
    assert r_op.first_error_pos == 1
    assert r_op.error_type == "wrong_operand"

    # 4. Malformed / truncated trace
    r_mal = score_prediction("The answer is 360", gold_steps, "360")
    assert r_mal.answer_correct is True
    assert r_mal.first_error_pos == 0
    assert r_mal.error_type == "malformed_step"

    summary = summarize_results([r_ok, r_arith, r_op, r_mal])
    assert summary["n"] == 4
    assert summary["error_type_counts"]["arithmetic_error"] == 1
    assert summary["error_type_counts"]["wrong_operand"] == 1
    assert summary["error_type_counts"]["malformed_step"] == 1


def test_formatting():
    p = format_prompt("Out of 600 employees...")
    assert p == "Question: Out of 600 employees...\nSolution:\n"
    assert format_target(["<<1+1=2>>"], "2", mode="cot") == "<<1+1=2>>\n#### 2"
    assert format_target(["<<1+1=2>>"], "2", mode="no_cot") == "#### 2"


def test_logic_step_decodability_adjectives_and_negation():
    gold = ["Max is a tumpus.", "Tumpuses are not wooden.", "Max is not wooden."]
    dec = compute_step_decodability(
        "Max is a tumpus. Tumpuses are not wooden. Max is not wooden.#### False",
        gold,
    )
    assert dec["valid_pred_steps"] == 3
    assert dec["value_matches"] == 3
    assert dec["all_steps_value_match"] is True

    # Negation flip should NOT count as a value match
    flipped = compute_step_decodability(
        "Max is a tumpus. Tumpuses are not wooden. Max is wooden.#### True",
        gold,
    )
    assert flipped["valid_pred_steps"] == 3
    assert flipped["value_matches"] == 2
    assert flipped["all_steps_value_match"] is False


def test_final_hash_regex_without_dollar():
    assert extract_final_answer("<<2+2=4>>\n#### 18") == 18.0
    assert extract_final_answer("<<2+2=4>>\n#### -4") == -4.0
    assert extract_final_answer("<<2+2=4>>\n#### +4") == 4.0
    assert extract_final_answer("<<2+2=4>>\n#### $18") == 18.0
    assert extract_final_answer("<<2+2=4>>\n#### -$18") == -18.0
    assert extract_final_answer("<<2+2=4>>\n#### $-18") == -18.0
    assert extract_final_answer("<<1000+234=1234>>\n#### 1,234.50") == 1234.5
    assert extract_final_answer("#### .5") == 0.5
    assert extract_final_answer("#### -.5") == -0.5
    assert extract_final_answer("<<2+2=4>> #### 4\n#### 18") == 18.0
    assert extract_final_answer("#### 18\n####") == 18.0
    assert score_prediction("<<2+2=4>>\n#### 18", ["<<2+2=4>>"], "18").answer_correct is True


def test_answer_only_logic_scoring():
    steps = ["Max is a tumpus.", "Tumpuses are not wooden.", "Max is not wooden."]
    r_ok = score_prediction("#### False", steps, "False", answer_only=True)
    assert r_ok.answer_correct is True
    assert r_ok.step_exact_acc == 1.0
    assert r_ok.arithmetic_consistency is None
    assert r_ok.n_gold_steps == 0 and r_ok.n_pred_steps == 0
    assert r_ok.first_error_pos == -1
    assert r_ok.error_type == "none"

    r_bad = score_prediction("#### True", steps, "False", answer_only=True)
    assert r_bad.answer_correct is False
    assert r_bad.step_exact_acc == 0.0
    assert r_bad.arithmetic_consistency is None
    assert r_bad.first_error_pos == 0
    assert r_bad.error_type == "wrong_answer"

    summary = summarize_results([r_ok, r_bad])
    assert summary["answer_accuracy"] == 0.5
    assert summary["error_type_counts"]["none"] == 1
    assert summary["error_type_counts"]["wrong_answer"] == 1
    assert summary["error_type_counts"]["malformed_step"] == 0

    # Default answer_only=False keeps legacy GSM8K summary keys unchanged
    gsm_res = score_prediction("<<2+2=4>>\n#### 4", ["<<2+2=4>>"], "4")
    gsm_summary = summarize_results([gsm_res])
    assert set(gsm_summary["error_type_counts"].keys()) == {
        "none",
        "arithmetic_error",
        "wrong_operand",
        "malformed_step",
    }


def test_scientific_notation_and_large_decimal_exactness():
    from decimal import Decimal
    from dlm.eval.gsm8k_metrics import decimals_equal, parse_decimal

    assert extract_final_answer("#### 1e5") == 100000.0
    assert extract_final_answer("#### -2.5E+4") == -25000.0
    assert extract_final_answer("#### $1.5e3") == 1500.0
    assert extract_final_answer("#### 2.01e-6") == 2.01e-6
    assert score_prediction("#### 1e5", [], "100000").answer_correct is True
    assert score_prediction("#### 1234567891", [], "1234567890").answer_correct is False
    assert score_prediction("#### 12345678901234567891", [], "12345678901234567890").answer_correct is False
    assert score_prediction("#### 12345678901234567890", [], "12345678901234567890").answer_correct is True
    assert score_prediction("#### 5.333333", [], "5.3333333333").answer_correct is True
    assert score_prediction("#### 0.0000020107", [], "2.0107e-6").answer_correct is True
    assert score_prediction("#### 0.000001", [], "0").answer_correct is False
    assert decimals_equal(parse_decimal("1e-7"), Decimal("0")) is False


def test_literal_boundaries_and_logic_errors():
    for malformed in ("1,2", "1/2", "1e+", "1 and 2", "1.0.1", "1$2", "1\n2"):
        assert extract_final_answer("<<0+1=1>> #### " + malformed) is None
    assert not compute_step_decodability("nonsense <<1+1=2>> extra", ["<<1+1=2>>"])["all_steps_full_match"]
    for body, kind in [("", "missing"), ("Ada is hot.", "wrong"), ("Ada is cold. Ada is hot.", "extra")]:
        result = score_prediction(body + "#### False", ["Ada is cold."], "False")
        assert result.error_type == f"{kind}_logic_step"
        assert result.arithmetic_consistency is None
        assert result.step_exact_acc < 1
    assert not score_prediction("#### True\njunk", [], "True").answer_correct


def test_logic_junk_does_not_depend_on_math_markers():
    from dlm.eval.colar_probe import has_trailing_junk
    gold = ["Ada is cold."]
    assert not has_trailing_junk("Ada is cold.", gold)
    assert has_trailing_junk("Ada is cold. Ada is cold.", gold)
    assert has_trailing_junk("Ada is cold. nonsense", gold)
