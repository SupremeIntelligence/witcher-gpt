class CharacterTokenizer:

    def __init__(self, text: str):

        self.chars = sorted(set(text))

        self.vocab_size = len(self.chars)

        self.stoi = {char: i for i, char in enumerate(self.chars)}

        self.itos = {i: char for i, char in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """Text to tokens"""
        return [self.stoi[char] for char in text]

    def decode(self, tokens: list[int]) -> str:
        """Tokens to text"""
        return "".join(self.itos[token] for token in tokens)
    