import torch
from db_utils import create_tables
from generate_data import insert_synthetic_data
from fusion import fuse_predictions
from kg_builder import build_kg
from gnn_dataset import build_hetero_from_postgres
from multimodal_inference import train_evaluate, LLMExplainer


if __name__ == "__main__":
    # Step 1: Initialize DB tables
    create_tables()

    # Step 2: Insert synthetic data (reset or accumulate as per your choice)
    insert_synthetic_data(500)

    # Step 3: Fuse predictions into single multimodal table
    fuse_predictions()

    # Step 4: Build Neo4j Knowledge Graph
    build_kg()

    # Step 5: Build HeteroData for GNN from Postgres
    kg_data, meta = build_hetero_from_postgres()

    # Step 6: Train the GNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_evaluate(kg_data, meta, device=device, target_node_type="observation")

    # Step 7: Inference + dynamic LLM explanation
    x_dict = {k: v.to(device) for k, v in kg_data.x_dict.items()}
    edge_index_dict = {k: v.to(device) for k, v in kg_data.edge_index_dict.items()}

    with torch.no_grad():
        logits = model(x_dict, edge_index_dict)
        preds = logits.argmax(dim=1)
        test_mask = kg_data["observation"].test_mask
        test_indices = test_mask.nonzero(as_tuple=False).flatten()

    llm_explainer = LLMExplainer(device=device)

    if len(test_indices) > 0:
        idx = test_indices[0].item()
        pred_label = [
            emo for emo, i in meta["emo2idx"].items() if i == preds[idx].item()
        ][0]
        rules = f"The model predicts '{pred_label}' for test sample {idx}."
        explanation = llm_explainer.explain(rules)
        print("\nUser-facing explanation / action:")
        print(explanation)
    else:
        print("No test samples found!")

    print("\nPipeline executed ✅")
