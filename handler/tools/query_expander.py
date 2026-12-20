import traceback
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from utils.llm_content import extract_text_content

from config.common_settings import CommonConfig
from utils.logging_util import logger


class QueryExpander:
    def __init__(self, llm: BaseChatModel, config: Optional[CommonConfig] = None):
        self.config = config
        self.llm = llm
        self.logger = logger

    def expand_query(self, query: str) -> List[str]:
        """Alias for run(), used by DocumentRetriever."""
        return self.run(query)

    def run(self, query: str) -> List[str]:
        if self.config and self.config.get_query_config("search.query_expansion_enabled", True) is False:
            return []
        try:
            self.logger.info(f"Expanding query: {query}")
            
            # Using the original tested prompt
            prompt = f"""Generate 3 alternative search queries that are semantically similar to the original query.
            Each query should:
            - Maintain the same core intent and topic
            - Use different but related terms/synonyms
            - Be specific and searchable
            - Be a complete, well-formed question
            - Follow the same question type (if/what/how/why/when/where) as the original
            - Be approximately the same length as the original
            - Not introduce new concepts not present in the original
            
            Format rules:
            - Each query must be a single line
            - No prefixes, numbers, or bullet points
            - No explanations or additional text or numbering
            - No quotes or special characters
            - End each query with a question mark if it's a question
            
            Original query: "{query}"
            
            Return exactly 3 queries, one per line:"""

            response = extract_text_content(self.llm.invoke([HumanMessage(content=prompt)]))
            expanded_queries = [q.strip() for q in response.split('\n') if q.strip()]
            return expanded_queries[:3]  #

        except Exception as e:
            self.logger.error(f"Error in query expansion: {str(e)}, stack: {traceback.format_exc()}")
            return []

