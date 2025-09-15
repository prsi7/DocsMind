from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

class OrchestratorAgent:
    def __init__(self, llm):
        self.llm = llm
        self.intent_prompt = PromptTemplate(
            input_variables=["input_text"],
            template=(
                "You are an assistant that determines the user's intent based on the input text.\n"
                "Input: {input_text}\n"
                "If the input relates to PDF/document summarization or questions about documents, reply with 'Summarizer'.\n"
                "If the input relates to CSV/Excel data analysis, math, or stats, reply with 'Analyzer'.\n"
                "Otherwise, reply with 'Clarify'."
            )
        )

    def predict_intent(self, input_text: str) -> str:
        prompt = self.intent_prompt.format(input_text=input_text)
        response = self.llm.invoke(prompt)  # returns AIMessage object
        text = response.content  # Extract text from AIMessage
        intent = text.strip().lower()
        if "summarizer" in intent:
            return "Summarizer"
        if "analyzer" in intent:
            return "Analyzer"
        return "Clarify"
