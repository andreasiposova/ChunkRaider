from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DocumentState:
    toc: List[Dict[str, Any]] = field(default_factory=list)
    current_heading: Optional[Dict[str, Any]] = None  # {id, title, level}
    sections: List[Dict[str, Any]] = field(default_factory=list)
    numbering_style: Optional[Dict[str, Any]] = None  # e.g., {"type": "zero_padded_4", "regex": "^\\d{4}$"}
    figures: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    previous_tail: Optional[str] = None  # last non-empty line from previous page
    inferred_page_labels: List[Optional[str]] = field(default_factory=list)
    document_id: Optional[str] = None
    document_title: Optional[str] = None
    toc_title_to_level: Dict[str, int] = field(default_factory=dict)
    toc_num_to_level: Dict[str, int] = field(default_factory=dict)
    document_alt_titles: List[str] = field(default_factory=list)


