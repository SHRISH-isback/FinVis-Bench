"""
Active Visualization State (AVS) Memory Manager for FinVis-Bench.
Maintains isolated state boundaries for data, aesthetic, and code layers.
"""

import json
from typing import Dict, Any, Optional, List


class ActiveVisualizationState:
    def __init__(self, cluster_id: str):
        self.cluster_id: str = cluster_id

        # Isolated state boundaries
        self.data_layer: Dict[str, Any] = {}       # Raw numeric arrays, metrics, constants
        self.aesthetic_layer: Dict[str, Any] = {}  # Chart type, colors, theme, dimensions
        self.code_layer: Optional[str] = None      # The actual executable python string

        # Metadata tracking for decay metrics
        self.current_turn: int = 0
        self.history: List[Dict[str, Any]] = []

    def update_data(self, new_data: Dict[str, Any]):
        """Explicitly mutates or appends ground-truth data matrices."""
        self.data_layer.update(new_data)
        self._record_history("data_update")

    def update_aesthetics(self, new_style: Dict[str, Any]):
        """Updates layout, themes, or visual switches without touching data."""
        self.aesthetic_layer.update(new_style)
        self._record_history("style_update")

    def set_code(self, executable_code: str):
        """Stores the compilation-ready code block."""
        self.code_layer = executable_code
        self._record_history("code_compiled")

    def increment_turn(self):
        """Advances conversational timeline tracker."""
        self.current_turn += 1

    def _record_history(self, event_type: str):
        """Snapshots internal state to track downstream drift during evaluation."""
        self.history.append({
            "turn": self.current_turn,
            "event": event_type,
            "data_snapshot": json.loads(json.dumps(self.data_layer)),
            "aesthetic_snapshot": json.loads(json.dumps(self.aesthetic_layer))
        })

    def flush_state(self):
        """Hard reset for new conversation clusters."""
        self.data_layer.clear()
        self.aesthetic_layer.clear()
        self.code_layer = None
        self.current_turn = 0
        self.history.clear()

    def to_json(self) -> dict:
        """Serializes current memory context for LLM prompt context injection."""
        return {
            "cluster_id": self.cluster_id,
            "current_turn": self.current_turn,
            "data_layer": self.data_layer,
            "aesthetic_layer": self.aesthetic_layer,
            "code_layer": self.code_layer
        }