from typing import List, Dict, Any
from dataclasses import dataclass

from config.common_settings import CommonConfig
from handler.tools.base_tool import BaseTool, ToolDescription, ToolCategory, ToolArgument
from utils.logging_util import logger

@dataclass
class CitationContext:
    """Context for citation extraction"""
    documents: List[Dict[str, Any]]
    web_results: List[Dict[str, Any]] = None

class CitationExtractor(BaseTool):
    """Extract citations from documents and web search results"""
    
    def __init__(self, config: CommonConfig):
        super().__init__(config)
        self.enabled = config.get_query_config("features.citations_enabled", True)
        self.logger = logger

    @property
    def description(self) -> ToolDescription:
        return ToolDescription(
            name="citation_extractor",
            description="Extract source citations from documents and web results, can be the last step",
            category=ToolCategory.OTHERS,
            args={
                "context": ToolArgument(
                    description="CitationContext containing documents and web results",
                    type="CitationContext",
                    example={"documents": [], "web_results": []},
                    optional=False,
                )
            },
            return_type="List[Dict[str, Any]]",
        )

    def _validate_input(self, context: CitationContext) -> bool:
        """Validate input context"""
        if not isinstance(context, CitationContext):
            self.logger.error("Invalid input: context must be CitationContext")
            return False
        if not context.documents and not context.web_results:
            self.logger.warning("Empty context: no documents or web results provided")
            return False
        return True

    @staticmethod
    def _truncate_snippet(text: str, max_chars: int = 1200) -> str:
        """Truncate snippet cleanly at word/newline boundary instead of mid-token."""
        if not text:
            return ""
        cleaned = text.strip()
        if len(cleaned) <= max_chars:
            return cleaned
        cutoff = cleaned[:max_chars]
        last_break = max(cutoff.rfind("\n"), cutoff.rfind(" "))
        if last_break > max_chars // 2:
            cutoff = cutoff[:last_break]
        return f"{cutoff.rstrip()}..."

    def run(self, context: CitationContext) -> List[Dict[str, str]]:
        """Extract citations from provided context"""
        if not self.enabled:
            return []

        try:
            if not self._validate_input(context):
                return []

            citations = []
            
            # Extract document sources with structured metadata
            if context.documents:
                for idx, doc in enumerate(context.documents, 1):
                    meta = getattr(doc, "metadata", None) or (doc.get("metadata", {}) if isinstance(doc, dict) else {})
                    source = meta.get("source")
                    if not self._is_valid_source(source):
                        continue
                    content = getattr(doc, "page_content", None) or (doc.get("page_content", "") if isinstance(doc, dict) else "")
                    citations.append({
                        "marker": idx,
                        "doc_id": meta.get("doc_id", ""),
                        "chunk_id": meta.get("chunk_id", ""),
                        "source": source,
                        "url": meta.get("url") or (source if isinstance(source, str) and source.startswith(("http://", "https://")) else None),
                        "title": meta.get("title", source),
                        "source_type": meta.get("source_type"),
                        "content_type": meta.get("content_type") or meta.get("mime_type"),
                        "page_no": meta.get("page_no"),
                        "heading_path": meta.get("heading_path", []),
                        "snippet": self._truncate_snippet(content),
                        "score": meta.get("relevance_score", meta.get("vector_score")),
                        "last_validated": meta.get("last_validated"),
                        "sensitivity": meta.get("sensitivity"),
                    })

            # Extract web sources
            if context.web_results:
                for result in context.web_results:
                    url = result.get("url") if isinstance(result, dict) else None
                    if not self._is_valid_source(url):
                        continue
                    citations.append({
                        "marker": len(citations) + 1,
                        "doc_id": "",
                        "chunk_id": "",
                        "source": url,
                        "url": url,
                        "title": result.get("title", url),
                        "source_type": "web",
                        "content_type": result.get("content_type"),
                        "page_no": None,
                        "heading_path": [],
                        "snippet": self._truncate_snippet(result.get("content", "") or ""),
                        "score": result.get("score"),
                        "last_validated": None,
                    })

            # Remove duplicates while preserving order
            unique_citations = []
            seen_keys = set()
            for citation in citations:
                key = (citation["source"], citation.get("chunk_id", ""))
                if key not in seen_keys:
                    seen_keys.add(key)
                    citation["marker"] = len(unique_citations) + 1
                    unique_citations.append(citation)

            self.logger.debug(f"Extracted {len(unique_citations)} unique citations")
            return unique_citations

        except Exception as e:
            self.logger.error(f"Error extracting citations: {str(e)}")
            return []

    def _is_valid_source(self, source: str) -> bool:
        """Validate source string"""
        if not source:
            return False
        if len(source) > 500:  # Reasonable max length for a source
            return False
        return True 