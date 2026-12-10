import math
import re


class AgenticResearchAssistant:

    def __init__(self):
        # Short-term & episodic memory
        self.memory = []
        # Available callable tools
        self.tools = {
            "calculator": self._tool_calculator,
            "paper_search": self._tool_paper_search,
        }

    def _tool_calculator(self, expression: str) -> str:
        allowed = re.sub(r"[^0-9+\-*/(). ]", "", expression)
        return str(eval(allowed))

    def _tool_paper_search(self, topic: str) -> str:
        kb = {
            "quantization": "Sub-3-bit PTQ reduces LLM memory by 4x-8x on edge GPUs.",
            "rag": "Hybrid retrieval combines sparse TF-IDF and dense embeddings.",
        }
        for key, val in kb.items():
            if key in topic.lower():
                return val
        return f"Summary note retrieved for: {topic}"

    def plan(self, goal: str) -> list[dict]:
        # Decompose high-level goal into sequential steps
        steps = []
        if any(op in goal for op in ["+", "-", "*", "/"]):
            steps.append({"action": "calculator", "query": goal})
        steps.append({"action": "paper_search", "query": goal})
        steps.append({"action": "synthesize", "query": goal})
        return steps

    def reason_and_execute(self, goal: str) -> str:
        self.memory.append({"role": "user", "content": goal})
        plan_steps = self.plan(goal)
        observations = []

        for idx, step in enumerate(plan_steps, 1):
            action = step["action"]
            if action in self.tools:
                obs = self.tools[action](step["query"])
                observations.append(f"Step {idx} [{action}]: {obs}")
                self.memory.append({"role": "tool", "content": obs})
            elif action == "synthesize":
                final_answer = (
                    f"Goal: '{goal}'\n"
                    f"Reasoning Trace:\n  " + "\n  ".join(observations) + "\n"
                    f"Memory Entries Stored: {len(self.memory)}"
                )
                self.memory.append(
                    {"role": "assistant", "content": final_answer}
                )
                return final_answer


if __name__ == "__main__":
    agent = AgenticResearchAssistant()
    print(
        agent.reason_and_execute(
            "Explain quantization and calculate 16 / 3 compression ratio"
        )
    )