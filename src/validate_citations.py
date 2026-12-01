"""Validate citations against the context of the current RAG request."""
import re

REFUSAL = "I do not have enough information in the provided context."
UNCERTAIN = "I cannot provide a reliable answer because the source citations could not be verified."
GROUP = re.compile(r"\[([^\[\]]*)\]")
NUMBER_LIST = re.compile(r"[0-9]+(?:\s*,\s*[0-9]+)*")
RAW_ID = re.compile(r"\bwiki-[A-Za-z0-9_-]+\b", re.IGNORECASE)


def validate_citations(answer, hits):
    """Return a structured result; never expose an invalid answer as verified."""
    sources = {i: hit for i, hit in enumerate(hits, 1)}
    ids = {hit["chunk_id"] for hit in hits}
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    answer = answer.strip()
    errors = []
    numbers = []
    citations = []

    def result(status, text):
        return {"status": status, "answer": text,
                "citation_valid": status != "uncertain",
                "citations": citations if status == "answered" else [],
                "errors": errors}

    if answer == REFUSAL:
        return result("refused", REFUSAL)

    for match in GROUP.finditer(answer):
        content = match.group(1).strip()
        if not NUMBER_LIST.fullmatch(content):
            errors.append(f"Invalid citation format: {match.group(0)}")
            continue
        for token in content.split(","):
            token = token.strip()
            # Compare strings before converting: avoid enormous integers.
            number = next((i for i in sources if str(i) == token), None)
            if number is None:
                errors.append(f"Unknown source number: {token}")
            elif number not in numbers:
                numbers.append(number)
    remaining = GROUP.sub("", answer)
    if "[" in remaining or "]" in remaining:
        errors.append("Unbalanced citation brackets.")
    # Raw chunk IDs are not part of the numeric citation contract.
    for key in RAW_ID.findall(answer):
        if key not in ids:
            errors.append(f"Unknown chunk ID: {key}")
        else:
            errors.append(f"Use a numbered citation instead of chunk ID: {key}")
    if not remaining.strip():
        errors.append("Answer text is empty.")
    if not numbers:
        errors.append("No valid source citation.")
    if errors:
        return result("uncertain", UNCERTAIN)
    for number in numbers:
        hit = sources[number]
        citations.append({"number": number, "chunk_id": hit["chunk_id"],
                          "title": hit["title"], "url": hit["url"]})
    return result("answered", answer)
