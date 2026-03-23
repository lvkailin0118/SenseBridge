from enum import Enum

# Modality Selection
class QueryModality(Enum):
    VISUAL = 'visual'
    TACTILE = 'tactile'
    AUDIO = 'audio'

class DominatingModality(Enum):
    VISUAL = 'visual'
    TACTILE = 'tactile'
    AUDIO = 'audio'
    JOINT = 'joint_embedding'


class RetrievalModality(Enum):
    """
    Retrieval side used in Triplet loss + final evaluation.
    - fused: default VAT-CMR setting (fusion of the two non-query modalities)
    - audio/tactile/visual: single-modality retrieval baselines (Table-1 style)
    """

    FUSED = 'fused'
    VISUAL = 'visual'
    TACTILE = 'tactile'
    AUDIO = 'audio'

