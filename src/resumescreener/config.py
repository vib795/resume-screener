# src/resumescreener/config.py

from typing import Optional
from pydantic import BaseModel, Field, ConfigDict


# ---------------------------
# Component settings
# ---------------------------

class EmbedderSettings(BaseModel):
    # allow fields that start with model_
    model_config = ConfigDict(protected_namespaces=())

    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence-Transformers model for embeddings"
    )


class CrossEncoderSettings(BaseModel):
    # allow fields that start with model_
    model_config = ConfigDict(protected_namespaces=())

    enabled: bool = Field(
        default=False,
        description="Enable cross-encoder re-ranking"
    )
    model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for pair scoring"
    )
    max_pairs_per_doc: int = Field(
        default=20,
        description="Max query-doc pairs to score per candidate document"
    )
    weight: float = Field(
        default=0.30,
        description="Weight of cross-encoder score in fused total"
    )


class ChunkingSettings(BaseModel):
    enabled: bool = Field(default=False, description="Enable passage-level chunking")
    chunk_size: int = Field(default=256, description="Chunk/token size per passage")
    chunk_overlap: int = Field(default=50, description="Token overlap between passages")


class ScorerSettings(BaseModel):
    k: int = Field(default=20, description="# of nearest neighbors to retrieve/score")
    lexical: bool = Field(default=True, description="Use lexical (MinHash/Jaccard)")
    semantic: bool = Field(default=True, description="Use semantic (embeddings)")
    pii_masking: bool = Field(default=True, description="Mask PII before scoring")


# ---------------------------
# Weights & thresholds (back-compat and tuning)
# ---------------------------

class Weights(BaseModel):
    w_sem: float = Field(default=0.60, description="Weight for semantic similarity")
    w_lex: float = Field(default=0.40, description="Weight for lexical similarity")
    w_lay: float = Field(default=0.0, description="Weight for layout similarity")


class Thresholds(BaseModel):
    # Canonical names
    plagiarized: float = Field(default=0.85, description="≥ => plagiarized_likely")
    review: float = Field(default=0.30, description="≥ => needs_review (else unique)")
    near_sem: float = Field(default=0.985, description="Semantic near-duplicate guard")
    near_lex: float = Field(default=0.95, description="Lexical near-duplicate guard")

    # Back-compat aliases expected by some code paths (scorer.py etc.)
    plagiarized_fused: float = Field(default=0.85, description="Alias of 'plagiarized'")
    review_fused: float = Field(default=0.30, description="Alias of 'review'")
    near_dup_sem: float = Field(default=0.985, description="Alias of 'near_sem'")
    near_dup_lex: float = Field(default=0.95, description="Alias of 'near_lex'")



# ---------------------------
# Root app settings
# ---------------------------

class Settings(BaseModel):
    # Accept unknown keys without failing (helps during gradual migrations)
    model_config = ConfigDict(extra="ignore")

    data_dir: str = Field(default="./data", description="Data directory")
    # Optional manual override of FAISS dimension. If None, use embedder.dim
    faiss_dim: Optional[int] = Field(default=None, description="Override vector dim")

    # Nested sections
    embedder: EmbedderSettings = EmbedderSettings()
    cross_encoder: CrossEncoderSettings = CrossEncoderSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    scorer: ScorerSettings = ScorerSettings()

    # Tuning knobs
    weights: Weights = Weights()
    thresholds: Thresholds = Thresholds()

    # -------- Back-compat shims (so older code keeps working) --------
    @property
    def embedder_model(self) -> str:
        return self.embedder.model_name

    @property
    def cross_encoder_model(self) -> str:
        return self.cross_encoder.model_name


# Singleton instance used throughout the app
SETTINGS = Settings()
