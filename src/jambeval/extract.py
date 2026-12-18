"""Turn raw model output into a single option letter (A, B, C, D or Null)."""
import re

OPTION_PATTERN = re.compile(r"\b(A|B|C|D|Null)\b")


def strip_reasoning(text: str) -> str:
    """Drop the <think>...</think> block that DeepSeek-R1 models emit."""
    return str(text).split("</think>")[-1].strip()


def extract_option(text: str) -> str:
    """Return the first A/B/C/D/Null token in the text, or 'Null' if none."""
    match = OPTION_PATTERN.search(strip_reasoning(text))
    return match.group(1) if match else "Null"


def llm_extract(texts, model: str = "llama3.2"):
    """Second-pass extraction with a small LLM, as used for DeepSeek outputs.

    Useful when the answering model writes a sentence instead of a letter.
    Requires a running Ollama server.
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import OllamaLLM

    from .prompts import EXTRACTION_SYSTEM

    chain = ChatPromptTemplate.from_messages(
        [("system", EXTRACTION_SYSTEM), ("user", "Text: {text}")]
    ) | OllamaLLM(model=model)
    return [chain.invoke({"text": strip_reasoning(t)}) for t in texts]
