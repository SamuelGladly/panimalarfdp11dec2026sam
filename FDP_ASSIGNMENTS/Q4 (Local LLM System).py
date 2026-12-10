from transformers import pipeline


class LocalLLMSystem:

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.generator = pipeline(
            "text-generation", model=model_id, device="cuda"
        )

    def ask(self, user_prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "You are a clear, concise AI engineering assistant.",
            },
            {"role": "user", "content": user_prompt},
        ]
        result = self.generator(
            messages, max_new_tokens=150, do_sample=True, temperature=0.7
        )
        return result[0]["generated_text"][-1]["content"]


if __name__ == "__main__":
    llm = LocalLLMSystem()
    print(
        llm.ask(
            "Explain how Retrieval-Augmented Generation reduces hallucinations."
        )
    )