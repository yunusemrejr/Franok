"""Reply-local decoding rules shared by the Franok-1 benchmark."""

TEMPERATURE = 0.4
TOP_P = 0.9
REPEAT_PENALTY = 1.1
ABSTAIN_ID = 10
ABSTAIN_THRESHOLD = 1.0
ABSTAIN_BIAS_SCALE = 0.0
STOP_IDS = frozenset((1, 2, 3))
DISALLOWED_SPECIAL_IDS = (0, 4, 5, 6, 7, 11, 12, 13, 14, 15)


def abstain_shift(uncertainty):
    if ABSTAIN_BIAS_SCALE > 0 and ABSTAIN_THRESHOLD < uncertainty <= 1.0:
        return ABSTAIN_BIAS_SCALE * (uncertainty - ABSTAIN_THRESHOLD) / (1 - ABSTAIN_THRESHOLD)
    return 0.0


def repetition_ids(reply):
    return sorted(set([token for token in reply if token >= 16][-128:]))


def blocked_ids(reply):
    if not reply:
        return []
    prefix = tuple(reply[-2:])
    blocked = {ABSTAIN_ID}
    for left, right, token in zip(reply, reply[1:], reply[2:]):
        if (left, right) == prefix:
            blocked.add(token)
    return sorted(blocked)


def apply_guards(logits, reply, uncertainty):
    """Modify one tensor of logits in place, before temperature and nucleus sampling."""
    if not reply:
        logits[ABSTAIN_ID] += abstain_shift(uncertainty)
    if repeated := repetition_ids(reply):
        values = logits[repeated]
        logits[repeated] = (values / REPEAT_PENALTY).where(values > 0, values * REPEAT_PENALTY)
    if blocked := blocked_ids(reply):
        logits[blocked] = -float('inf')


def looped(reply):
    return len(reply) >= 24 and len(set(reply[-24:])) <= 3


def empty(text):
    return all(char.isspace() or char == '`' for char in text)
