import torch
import torch.nn as nn
from torch_geometric.nn import HGTConv, Linear
from typing import Tuple
from transformers import pipeline  # Requires: pip install transformers

class SimpleHGT(nn.Module):
    def __init__(
        self,
        metadata: Tuple,
        hidden_channels: int = 64,
        out_channels: int = 32,
        heads: int = 2,
        target_node_type: str = "observation",
    ):
        super(SimpleHGT, self).__init__()
        self.metadata = metadata
        self.target_node_type = target_node_type
        self.conv1 = HGTConv(
            in_channels=-1,
            out_channels=hidden_channels,
            metadata=self.metadata,
            heads=heads,
        )
        self.conv2 = HGTConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            metadata=self.metadata,
            heads=heads,
        )
        self.proj = Linear(hidden_channels, out_channels)
        self.act = nn.ReLU()

    def _filter(self, x_dict, edge_index_dict):
        # Filter valid edge types (source and destination nodes exist)
        return {k: v for k, v in edge_index_dict.items() if k[0] in x_dict and k[2] in x_dict}

    def forward(self, x_dict, edge_index_dict):
        edge_index1 = self._filter(x_dict, edge_index_dict)
        x_dict = self.conv1(x_dict, edge_index1)
        x_dict = {k: self.act(v) for k, v in x_dict.items()}
        edge_index2 = self._filter(x_dict, edge_index_dict)
        x_dict = self.conv2(x_dict, edge_index2)
        x_dict = {k: self.act(v) for k, v in x_dict.items()}
        if self.target_node_type in x_dict:
            target_embeddings = x_dict[self.target_node_type]
        else:
            target_embeddings = list(x_dict.values())[0]
        out = self.proj(target_embeddings)
        return out

def train_evaluate(kg_data, meta, device="cpu", target_node_type="observation"):
    # Use only emo2idx as key
    if "emo2idx" in meta:
        num_classes = len(meta["emo2idx"])
    else:
        raise KeyError(f"No valid emotion index found in metadata dictionary. Keys were: {list(meta.keys())}")

    model = SimpleHGT(
        metadata=kg_data.metadata(),
        hidden_channels=64,
        out_channels=num_classes,
        heads=2,
        target_node_type=target_node_type,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    x_dict = {k: v.to(device) for k, v in kg_data.x_dict.items()}
    edge_index_dict = {k: v.to(device) for k, v in kg_data.edge_index_dict.items()}
    y = kg_data[target_node_type].y.to(device)

    train_mask = kg_data[target_node_type].train_mask.to(device)
    val_mask = kg_data[target_node_type].val_mask.to(device)
    test_mask = kg_data[target_node_type].test_mask.to(device)

    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        logits = model(x_dict, edge_index_dict)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                train_acc = (preds[train_mask] == y[train_mask]).float().mean().item()
                val_acc = (preds[val_mask] == y[val_mask]).float().mean().item()
                test_acc = (preds[test_mask] == y[test_mask]).float().mean().item()
                print(f"Epoch {epoch:03d}: Train Acc={train_acc:.3f} Val Acc={val_acc:.3f} Test Acc={test_acc:.3f} Loss={loss.item():.4f}")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        logits = model(x_dict, edge_index_dict)
        preds = logits.argmax(dim=1)
        val_acc = (preds[val_mask] == y[val_mask]).float().mean().item()
        test_acc = (preds[test_mask] == y[test_mask]).float().mean().item()
        print(f"Final Val Acc: {val_acc:.3f} | Test Acc: {test_acc:.3f}")

    return model

class LLMExplainer:
    def __init__(self, device="cpu"):
        self.generator = pipeline(
            "text-generation", model="gpt2", device=0 if device == "cuda" else -1
        )

    def explain(self, reasoning_output, context_info=None):
        prompt = (
            f"Given these observations and rules: {reasoning_output}. "
            "Explain the possible emotional state simply and suggest a next action."
        )
        reply = self.generator(prompt, max_length=70, num_return_sequences=1)[0]["generated_text"]
        return reply

if __name__ == "__main__":
    from gnn_dataset import build_hetero_from_postgres

    kg_data, meta = build_hetero_from_postgres()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_evaluate(kg_data, meta, device=device)
    explainer = LLMExplainer(device=device)

    x_dict = {k: v.to(device) for k, v in kg_data.x_dict.items()}
    edge_index_dict = {k: v.to(device) for k, v in kg_data.edge_index_dict.items()}

    model.eval()
    with torch.no_grad():
        logits = model(x_dict, edge_index_dict)
        preds = logits.argmax(dim=1)
        test_mask = kg_data["observation"].test_mask
        test_indices = test_mask.nonzero(as_tuple=False).flatten()

    if len(test_indices) > 0:
        idx = test_indices[0].item()
        pred_label = [k for k, v in meta["emo2idx"].items() if v == preds[idx].item()]
        pred_label = pred_label[0] if pred_label else "unknown"
        explanation = explainer.explain(f"The model predicts '{pred_label}' for the test sample {idx}.")
        print("Explanation:", explanation)
    else:
        print("No test samples found.")
