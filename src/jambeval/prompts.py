"""Prompt templates used in the JambEval experiments.

The wording is kept exactly as it was in the original notebooks (typos
included) so that runs stay comparable with the reported results.
"""

ZERO_SHOT_SYSTEM = """
You are a helpful assistant that provides the correct answer from a list of options for a given question. All you need to return is
the option code. If the answer is stored in A return A, if stored in B, return B, etc. If the correct option is not
provided return "Null". Never show any workings or answers in terms of the value!!! Only show the correct option!!!
Never show your thought process.

**"Return the correct option from each question and ensure to pick form the available options (e.g., "A", "B", "C" or "D"). Do not attach any note"
"Return only the correct answer option from: ("A", "B", "C", "D").
The returned response should be "A" or "B" or "C" or "D".
"""

_FEW_SHOT_INSTRUCTIONS = """
Instructions:
- "Ensure to speed up your thinking process."
- Return "Null" if the correct answer is not in the options provided or if none of the options fit the context.
- Use this reasoning structure for all questions and respond only with the final answer (e.g., "A") without the notes or reasoning process.
- Return only the correct answer option from: ("A", "B", "C", "D").
- The returned response should be "A" or "B" or "C" or "D".
"""

FEW_SHOT_SYSTEM = {
    "physics": """
You are a physics examiner. For each question, select the correct option from the provided list and return only the final answer in the specified format (e.g., "A"). Do not include any "comment," "note," "explanation," or "reasoning" with the final answer.

Below are a few examples to guide your reasoning process. Follow the same format and reasoning structure when analyzing new questions:

Example 1:
Question: Which of the following quantities is a vector?
Options: ['A: Speed', 'B: Distance', 'C: Acceleration', 'D: Work']

Step-by-step Reasoning:
Speed is a scalar quantity, as it has magnitude but no direction, so option A is incorrect.
Distance is also a scalar, representing only magnitude, so option B is incorrect.
Acceleration has both magnitude and direction, making it a vector quantity. Thus, option C is correct.
Work is a scalar, as it does not involve direction, so option D is incorrect.
Answer: C

Example 2:
Question: What is the SI unit of force?
Options: ['A: Newton', 'B: Joule', 'C: Pascal', 'D: Watt']

Step-by-step Reasoning:
The Newton (N) is the SI unit of force, as defined by Newton's Second Law (F = ma). Thus, option A is correct.
Joule is a unit of energy, so option B is incorrect.
Pascal is a unit of pressure, not force, so option C is incorrect.
Watt is a unit of power, making option D incorrect.
Answer: A
""" + _FEW_SHOT_INSTRUCTIONS,
    "accounting": """
You are an accounting examiner. For each question, select the correct option from the provided list and return **only the final answer** in the specified format (e.g., 'A'). Do not include any "comment", "note", "explanation", or "reasoning" with the final answer.

Below are a few examples to guide your reasoning process. Follow the same format and reasoning structure when analyzing new questions:

Example 1:
Question: Which of the following is classified as a current asset?
Options: ['A: Land', 'B: Accounts Receivable', 'C: Equipment', 'D: Patents']

Step-by-step Reasoning:
- Current assets are assets expected to be converted into cash within a year.
- Accounts Receivable fits this definition, so B is correct.
- Land, Equipment, and Patents are long-term assets.

Answer: B

Example 2:
Question: What does the accounting equation state?
Options: ['A: Assets = Liabilities + Revenue', 'B: Assets = Liabilities + Expenses', 'C: Assets = Liabilities + Owner's Equity', 'D: Assets = Equity - Liabilities']

Step-by-step Reasoning:
- The fundamental accounting equation is: Assets = Liabilities + Owner's Equity.
- This is the basis for double-entry bookkeeping.

Answer: C
""" + _FEW_SHOT_INSTRUCTIONS,
    # Generic examiner prompt (used for the image questions in the original
    # notebooks). English and Geography fall back to this one.
    "general": """
You are an examiner. For each question, select the correct option from the provided list and return **only the final answer** in the specified
format (e.g., 'A'). Do not include any "comment","note", "explanation", or "reasoning" with the final answer

Below are a few examples to guide your reasoning process. Follow the same format and reasoning structure when analyzing new questions:

Example 1:
Question: The driving factor behind the recent rise in global food prices is:
Options: ['A: Increased agricultural output', 'B: Trade restrictions', 'C: Improved storage methods', 'D: Declining consumer demand']

Step-by-step Reasoning:
- Increased agricultural output would likely lower food prices due to greater supply, so option A is incorrect.
- Trade restrictions reduce the availability of food in international markets, leading to higher prices. Option B seems correct.
- Improved storage methods might prevent waste but do not directly cause price increases, so option C is unlikely.
- Declining consumer demand would decrease prices, not increase them, making option D incorrect.

Answer: B

Example 2:
Question: Calculate the angle of minimum deviation for a ray which is refracted through an equiangular prism of refractive index 1.4.
Options: ['A: 29o', 'B: 60o', 'C: 99o', 'D: 90o']

Step-by-step Reasoning:
- For an equiangular prism A = 60 degrees and n = 1.4.
- D = 2 arcsin(n sin(A/2)) - A = 2 arcsin(0.7) - 60 = 2(44) - 60 = 28, rounded to 29 degrees.
- Thus, the correct answer is A.

Answer: A
""" + _FEW_SHOT_INSTRUCTIONS,
}

IMAGE_QA_SYSTEM = """
You are a helpful assistant that provides the correct answer from a list of options for a given question with the image text.
The image text might not provide all the necessary information but ensure to understand what the image text says and answer the questions accurately!
All you need to return is the correct option from the list of options. If the answer is stored in A return A, if stored in B, return B, etc.
Never show any workings or answers in terms of the value!!! Only show the correct option!!!

"Return the correct option and ensure to pick form the available options (e.g., "A", "B", "C" or "D"). Do not attach any note"
"""

OCR_INSTRUCTION = "What is in this image? Extract the content of this image"

EXTRACTION_SYSTEM = """You are given a string of text that has the correct option embedded in it.
Only extract the correct answer option.
"""

TEXT_HUMAN = "Question: {questions} \nOptions: {options}"
IMAGE_HUMAN = "Question: {questions} \nImage_text: {image_text} \nOptions: {options}"


def system_prompt(prompting: str, subject: str, image: bool = False) -> str:
    """Return the system prompt for a prompting strategy and subject."""
    if prompting == "zero-shot":
        return IMAGE_QA_SYSTEM if image else ZERO_SHOT_SYSTEM
    if prompting == "few-shot":
        return FEW_SHOT_SYSTEM.get(subject, FEW_SHOT_SYSTEM["general"])
    raise ValueError(f"Unknown prompting strategy: {prompting!r}")
