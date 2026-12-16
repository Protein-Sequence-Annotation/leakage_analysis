"""PSALM scan used by plot_roc_curve.py.

This is the leakage-evaluation scan: build an ESM-2 encoder plus the Pfam
head, load a state dict, decode with decoder.py, and return domain rows for
an external CatBoost tree. It does not read a PSALM-2 config.yaml.
"""

from __future__ import annotations

import pickle

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer

from decoder import annotate_domains


class PSALM(nn.Module):
    def __init__(
        self,
        model_name: str,
        output_size: int = 72229,
        use_fa: bool = False,
        freeze_esm: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.use_fa = use_fa
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        esm_cfg = AutoConfig.from_pretrained(model_name)
        if use_fa:
            from faesm.esm import FAEsmModel

            esm_cfg.use_fa = True
            self.esm_model = FAEsmModel.from_pretrained(
                model_name, config=esm_cfg, add_pooling_layer=False
            )
        else:
            from transformers import EsmModel

            self.esm_model = EsmModel.from_pretrained(
                model_name, config=esm_cfg, add_pooling_layer=False
            )

        hidden_dim = self.esm_model.config.hidden_size
        expand_dim = 2 * hidden_dim
        self.fc1 = nn.Linear(hidden_dim, expand_dim, bias=True)
        self.ln1 = nn.LayerNorm(expand_dim, esm_cfg.layer_norm_eps)
        self.fc2 = nn.Linear(expand_dim, expand_dim, bias=True)
        self.ln2 = nn.LayerNorm(expand_dim, esm_cfg.layer_norm_eps)
        self.fc3 = nn.Linear(expand_dim, output_size, bias=True)
        self.relu = nn.ReLU()

        for lin in (self.fc1, self.fc2, self.fc3):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        for ln in (self.ln1, self.ln2):
            nn.init.ones_(ln.weight)
            nn.init.zeros_(ln.bias)

        if freeze_esm:
            for param in self.esm_model.parameters():
                param.requires_grad = False

        self.none_label = None
        self.label_mapping = None
        self.inverse_label_mapping = None
        self.role_map = None

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
        hidden = self.esm_model(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        ).last_hidden_state
        x = self.ln1(self.relu(self.fc1(hidden)))
        x = self.ln2(self.relu(self.fc2(x)))
        return {"logits": self.fc3(x)}

    def infer(self, sequence: str) -> torch.Tensor:
        device = next(self.parameters()).device
        tokens = self.tokenizer(sequence, return_tensors="pt").to(device)
        self.eval()
        with torch.no_grad():
            if self.use_fa:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    output = self(**tokens)
            else:
                output = self(**tokens)
        logits = output["logits"][:, 1:-1, :].squeeze(0)
        return logits.float()

    def set_decoder_resources(self, label_mapping_path: str, transition_matrix_path: str) -> None:
        with open(label_mapping_path, "rb") as handle:
            label_mapping = pickle.load(handle)
        with open(transition_matrix_path, "rb") as handle:
            transitions = pickle.load(handle)

        none_label = label_mapping["None"]
        inverse_label_mapping = {}
        for pfam, info in label_mapping.items():
            if pfam == "None":
                inverse_label_mapping[info] = (pfam, None)
            else:
                inverse_label_mapping[info["start"]] = (pfam, "start")
                inverse_label_mapping[info["middle"]] = (pfam, "middle")
                inverse_label_mapping[info["stop"]] = (pfam, "stop")

        starts, middles, stops = [], [], []
        for idx, (_pfam, role) in inverse_label_mapping.items():
            if role == "start":
                starts.append(idx)
            elif role == "middle":
                middles.append(idx)
            elif role == "stop":
                stops.append(idx)

        edge_count = sum(len(row) for row in transitions.values())
        from_list = np.empty(edge_count, dtype=np.int64)
        to_list = np.empty(edge_count, dtype=np.int64)
        lp_list = np.empty(edge_count, dtype=np.float64)
        cursor = 0
        for source, row in transitions.items():
            for dest, log_prob in row.items():
                from_list[cursor] = source
                to_list[cursor] = dest
                lp_list[cursor] = log_prob
                cursor += 1

        families = sorted({pfam for pfam, _role in inverse_label_mapping.values() if pfam != "None"})
        pfam_to_id = {pfam: i for i, pfam in enumerate(families)}
        n_states = max(inverse_label_mapping) + 1
        state_pfam_ids = np.full(n_states, -1, dtype=np.int64)
        state_role_ids = np.full(n_states, -1, dtype=np.int8)
        role_to_id = {"start": 0, "middle": 1, "stop": 2}
        for idx, (pfam, role) in inverse_label_mapping.items():
            state_pfam_ids[idx] = pfam_to_id.get(pfam, -1)
            state_role_ids[idx] = role_to_id.get(role, -1)

        self.none_label = none_label
        self.label_mapping = label_mapping
        self.inverse_label_mapping = inverse_label_mapping
        self.role_map = {
            "start": np.array(starts, dtype=np.int64),
            "middle": np.array(middles, dtype=np.int64),
            "stop": np.array(stops, dtype=np.int64),
        }
        self.from_list = from_list
        self.to_list = to_list
        self.lp_list = lp_list
        self.id_to_pfam = families
        self.state_pfam_ids_full = state_pfam_ids
        self.state_role_ids_full = state_role_ids

    def scan(
        self,
        sequence: str,
        beam_size: int = 64,
        N: int = 1,
        score_thresh: float = 0.0,
        prior_mid_to_start: float = 3.4e-5,
        prior_stop_to_mid: float = 4.817e-3,
        prior_stop_to_start: float = 5.540e-3,
        T: float = 1.0,
        verbose: bool = False,
    ):
        if any(getattr(self, name, None) is None for name in ("inverse_label_mapping", "role_map", "none_label")):
            raise RuntimeError("Call set_decoder_resources before scan.")

        logits = self.infer(sequence)
        if T > 0.0:
            logits = logits / T
        log_probs = torch.log_softmax(logits, dim=-1)
        _original, domains, _path, _emits, num_prefilter, _sub_map = annotate_domains(
            emission_log_probs=log_probs,
            inverse_label_mapping=self.inverse_label_mapping,
            label_mapping=self.label_mapping,
            none_label=self.none_label,
            from_list=self.from_list,
            to_list=self.to_list,
            lp_list=self.lp_list,
            role_map=self.role_map,
            full_pfam_ids=self.state_pfam_ids_full,
            full_role_ids=self.state_role_ids_full,
            id_to_pfam=self.id_to_pfam,
            N=N,
            beam_size=beam_size,
            prior_mid_to_start=prior_mid_to_start,
            prior_stop_to_mid=prior_stop_to_mid,
            prior_stop_to_start=prior_stop_to_start,
        )
        kept = [row for row in domains if len(row) > 3 and float(row[3]) >= score_thresh]
        if verbose:
            print(f"{len(kept)} domains", flush=True)
        return kept, num_prefilter
