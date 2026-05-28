# WellBot

WellBot is a multimodal wellbeing and emotion-inference pipeline. It combines synthetic signals from face, voice, vitals, activity, and music interactions, stores them in PostgreSQL, fuses modality-level predictions into a single emotional state, builds a Neo4j knowledge graph, trains a heterogeneous graph neural network, and generates a short user-facing explanation.

The project is designed as an end-to-end prototype for experimenting with multimodal affective computing, graph-based reasoning, and explainable wellness recommendations.

## What It Does

- Creates PostgreSQL tables for multimodal wellbeing signals.
- Generates synthetic data for face emotions, voice emotions, vital signs, activity/mood, and music plays.
- Performs weighted fusion across modality predictions.
- Builds a Neo4j knowledge graph with users, observations, modality nodes, emotions, and temporal edges.
- Converts fused PostgreSQL data into a PyTorch Geometric `HeteroData` graph.
- Trains an HGT-based graph neural network to classify fused emotional states.
- Uses a lightweight language-model explainer to produce a simple interpretation and suggested next action.

## Architecture

```text
Synthetic Data
     |
     v
PostgreSQL Tables
     |
     v
Weighted Fusion -> fused_predictions
     |
     +------------------> Neo4j Knowledge Graph
     |
     v
PyTorch Geometric HeteroData
     |
     v
HGT Graph Neural Network
     |
     v
Emotion Prediction + LLM Explanation
```

## Repository Structure

```text
.
|-- config.py                  # PostgreSQL and Neo4j connection settings
|-- db_utils.py                # Database connection helpers and table creation
|-- generate_data.py           # Synthetic multimodal data generation
|-- fusion.py                  # Weighted multimodal emotion fusion
|-- kg_builder.py              # Neo4j knowledge graph construction
|-- gnn_dataset.py             # PostgreSQL-to-HeteroData graph conversion
|-- multimodal_inference.py    # HGT model training and LLM explanation
|-- main.py                    # End-to-end pipeline runner
`-- README.md
```

## Tech Stack

- Python
- PostgreSQL
- Neo4j
- PyTorch
- PyTorch Geometric
- Hugging Face Transformers
- pandas / NumPy
- psycopg2

## Prerequisites

Make sure the following services are installed and running:

- PostgreSQL with a database created for this project.
- Neo4j with Bolt enabled.
- Python 3.10+ recommended.

You also need Python packages similar to:

```bash
pip install psycopg2 pandas numpy torch torch-geometric neo4j transformers
```

Depending on your machine and CUDA setup, install `torch` and `torch-geometric` using the official installation instructions for your platform.

## Configuration

Database settings are read from `config.py`:

```python
POSTGRES = {
    "dbname": "wellbot",
    "user": "postgres",
    "password": "...",
    "host": "localhost",
    "port": "5432"
}

NEO4J = {
    "uri": "bolt://localhost:7687",
    "user": "neo4j",
    "password": "..."
}
```

Update these values to match your local PostgreSQL and Neo4j setup.

Important: avoid committing real database passwords or production credentials. For a public GitHub repository, consider replacing hardcoded values with environment variables.

## How To Run

Run the complete pipeline:

```bash
python main.py
```

This performs the following steps:

1. Creates PostgreSQL tables.
2. Inserts synthetic multimodal samples.
3. Fuses modality predictions into `fused_predictions`.
4. Builds or updates the Neo4j knowledge graph.
5. Builds a heterogeneous graph dataset from PostgreSQL.
6. Trains the HGT model.
7. Prints a prediction explanation.

You can also run individual stages:

```bash
python db_utils.py
python generate_data.py
python fusion.py
python kg_builder.py
python multimodal_inference.py
```

Note: `db_utils.py` defines table-creation utilities but does not call `create_tables()` by itself. Use `main.py` or call `create_tables()` from Python before generating data.

## Data Model

WellBot uses five modality tables:

- `face_emotions`
- `voice_emotion_analysis`
- `vital_signals`
- `activity_mood_tracker`
- `music_plays`

The `fusion.py` module creates records in:

- `fused_predictions`

Fusion currently uses a sliding time window and weighted majority voting. Face, voice, vital, and activity signals have full weight, while music has a lower default weight.

## Knowledge Graph

The Neo4j graph contains:

- `User`
- `Observation`
- `Face`
- `Voice`
- `Vital`
- `Activity`
- `Music`
- `Emotion`

Relationships include:

- `HAS_OBSERVATION`
- `HAS_FACE`
- `HAS_VOICE`
- `HAS_VITAL`
- `HAS_ACTIVITY`
- `HAS_MUSIC`
- `FUSED_EMOTION`
- `NEXT_OBSERVATION`

The graph builder is incremental: it checks the latest existing observation timestamp and only imports newer fused predictions.

## Model

The graph model in `multimodal_inference.py` uses:

- `HGTConv` layers for heterogeneous graph learning.
- Observation nodes as the prediction target.
- Temporal train/validation/test masks.
- Cross-entropy loss over fused emotion classes.

After training, `LLMExplainer` uses a Hugging Face text-generation pipeline with GPT-2 to turn the predicted emotional state into a short natural-language explanation.

## Current Limitations

- The data generator creates synthetic data only; real sensor/model integrations are not included.
- Configuration is currently stored in `config.py`; environment-based secrets would be safer for public or deployed use.
- The fusion logic is simple weighted majority voting.
- The LLM explanation uses GPT-2, so output quality may be limited compared with instruction-tuned models.
- There is no `requirements.txt` or automated test suite yet.

## Suggested Next Improvements

- Add a `requirements.txt` or `pyproject.toml`.
- Move credentials to environment variables.
- Add database reset/seed scripts.
- Add unit tests for fusion and dataset construction.
- Replace synthetic inputs with real multimodal inference modules.
- Improve explanation generation with a stronger instruction-tuned model.

## License

No license file is currently included. Add a license before publishing if you want others to use or contribute to the project.
