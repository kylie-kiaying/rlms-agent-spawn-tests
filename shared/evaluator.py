def evaluate_oolong_response(response: str, gold_answer: str, answer_type: str | None = None) -> dict:
    """
    Score a model response against the gold answer.
    Returns: {score, extracted, parse_confidence, correct}
    """
    response = response.strip()
    parse_confidence = "low"

    if ":" not in response:
        extracted = response if len(response) <= 40 else response.split()[-1]
    else:
        extracted = response.split(":")[-1].strip().replace("*", "").replace("[", "").replace("]", "")
        parse_confidence = "med"

    if any(kw in response for kw in ("Answer:", "Label:", "Date:")):
        parse_confidence = "high"
    if len(extracted) <= 30:
        parse_confidence = "vhigh"

    for label in ("more common", "less common", "same frequency"):
        if label in extracted.lower():
            extracted = label
            break

    score = 0.0
    try:
        gold = parse_oolong_answer(gold_answer)
        if str(extracted).lower().strip() == str(gold).lower().strip():
            score = 1.0
        elif extracted.lower() in {"more common", "less common", "same frequency"}:
            score = 1.0 if extracted.lower() in str(gold).lower() else 0.0
        elif answer_type and "NUMERIC" in answer_type:
            try:
                score = 0.75 ** abs(int(gold) - int(extracted))
            except (ValueError, TypeError):
                pass
    except Exception:
        pass

    return {"score": score, "extracted": extracted, "parse_confidence": parse_confidence, "correct": score == 1.0}