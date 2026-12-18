"""Ask an Ollama model every question in a set and save its answers.

Unlike the original notebooks, the raw output for every question is saved,
so results can be re-scored or compared later (e.g. with McNemar's test)
without re-running the model.
"""
import pandas as pd
from tqdm import tqdm

from . import prompts
from .extract import extract_option, llm_extract


def answer_questions(df: pd.DataFrame, model: str, prompting: str, subject: str,
                     image: bool = False, temperature: float | None = None,
                     llm_extraction: bool = False) -> pd.DataFrame:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import OllamaLLM

    if image and "image_text" not in df:
        raise ValueError("Image questions need an image_text column; run `jambeval ocr` first.")

    human = prompts.IMAGE_HUMAN if image else prompts.TEXT_HUMAN
    template = ChatPromptTemplate.from_messages(
        [("system", prompts.system_prompt(prompting, subject, image)), ("human", human)]
    )
    kwargs = {"model": model}
    if temperature is not None:  # original runs used Ollama defaults
        kwargs["temperature"] = temperature
    chain = template | OllamaLLM(**kwargs)

    raw = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{model} {prompting}"):
        inputs = {"questions": str(row["question"]), "options": str(row["options"])}
        if image:
            inputs["image_text"] = str(row["image_text"])
        raw.append(chain.invoke(inputs))

    out = df.drop(columns=["image_base64"], errors="ignore").copy()
    out["model"], out["prompting"], out["raw_output"] = model, prompting, raw
    to_parse = llm_extract(raw) if llm_extraction else raw
    out["prediction"] = [extract_option(t) for t in to_parse]
    return out


def ocr_images(df: pd.DataFrame, model: str = "llama3.2-vision") -> pd.DataFrame:
    """Describe each question image with a vision model (adds image_text)."""
    from langchain_core.messages import HumanMessage
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=model, temperature=0)
    texts = []
    for img in tqdm(df["image_base64"], desc=f"OCR {model}"):
        msg = llm.invoke([HumanMessage(content=[
            {"type": "text", "text": prompts.OCR_INSTRUCTION},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{img}"},
        ])])
        texts.append(msg.content)
    return df.assign(image_text=texts)
