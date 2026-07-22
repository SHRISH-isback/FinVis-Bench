# FinVis-Bench Task List

- `[x]` Update arXiv IDs for Laban et al. (2505.06120) and Fin-RATE (2602.07294) in Related_Work.md
- `[x]` Reframe Doc2Chart comparison to honestly position cross-document and multi-turn loops and cite Doc2Chart's limitations
- `[x]` Kill Gemini free-tier judge dependency in VisualLMMJudge and allow paid/local VLM configurations
- `[x]` Format final LaTeX draft paper using standard ACL review template style in `paper/`
- `[x]` Clean up duplicate template files to keep only final LaTeX paper files in `paper/`
- `[x]` Run a tiny pilot (5 clusters) to verify C-X-Doc2Chart prevents degradation compared to stateless baseline
- `[ ]` Scale pilot run to 100 clusters (generating and evaluating the full dataset)
- `[ ]` Plan Phase 0: Make dataset ingestion honest before scaling (cached markdown tables context injection)
- `[ ]` Plan Phase 1: Construct 100 gold-standard clusters for the October ARR submission
- `[ ]` Plan Phase 2: Run ablation studies (stateless vs context-stuffed vs AVS-only vs full C-X-Doc2Chart)
- `[ ]` Plan Phase 3: Run full multi-model evaluations
- `[ ]` Plan Phase 4: Finalize paper writing and limitations sections
