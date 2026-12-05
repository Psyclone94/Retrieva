
import tiktoken


class TokenManager:

    def __init__(self, model: str = "gpt-4o"):
        self.encoding = tiktoken.encoding_for_model(model)

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def fits_budget(self, text: str, max_tokens: int) -> bool:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")

        return self.count_tokens(text) <= max_tokens
