
from src.rag.llm_client import GroqLLM


def main():

    llm = GroqLLM()

    response = llm.generate(
        system_prompt="You are a scientific research assistant.",
        user_prompt=(
            "Explain what lung cancer is in 3 simple sentences."
        )
    )

    print("\n========== GROQ RESPONSE ==========\n")
    print(response)


if __name__ == "__main__":
    main()
