def merge_loss(rows):
    total_loss = 0
    total_tokens = 0
    for mean_loss, valid_tokens in rows:
        if valid_tokens < 0:
            raise ValueError("valid_tokens must be non-negative")
        if valid_tokens == 0:
            continue
        total_loss += mean_loss * valid_tokens
        total_tokens += valid_tokens
    if total_tokens == 0:
        raise ValueError("total valid_tokens must be greater than zero")
    return total_loss / total_tokens
