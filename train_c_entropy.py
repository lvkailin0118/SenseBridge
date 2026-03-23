from collections import defaultdict
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from load_data import get_loader
from logger import logger
from modality import DominatingModality, QueryModality, RetrievalModality
from model import CrossSensoryNetwork, TactileNetwork
from PMQA import run_pmqa


@torch.no_grad()
def _extract_embeddings(network: nn.Module, loader, device: torch.device):
    """
    Extract embeddings with network.eval() (used to export *.npy for the third stage).
    Returns: audio_dict, tactile_dict, visual_dict, fused_dict (label -> List[np.ndarray])
    """
    network.eval()

    audio_dict = defaultdict(list)
    tactile_dict = defaultdict(list)
    visual_dict = defaultdict(list)
    fused_dict = defaultdict(list)

    for audio_input, tactile_input, visual_input, targets in loader:
        audio_input = audio_input.to(device)
        tactile_input = tactile_input.to(device)
        visual_input = visual_input.to(device)
        targets = targets.to(device)

        audio_emb, tactile_emb, visual_emb, fused_emb, _ = network(audio_input, tactile_input, visual_input)

        bsz = int(targets.shape[0])
        for j in range(bsz):
            label = int(targets[j].item())
            audio_dict[label].append(audio_emb[j].detach().cpu().numpy())
            tactile_dict[label].append(tactile_emb[j].detach().cpu().numpy())
            visual_dict[label].append(visual_emb[j].detach().cpu().numpy())
            fused_dict[label].append(fused_emb[j].detach().cpu().numpy())

    return audio_dict, tactile_dict, visual_dict, fused_dict


def train_with_cross_entropy(
    query: QueryModality,
    dominating_modality: DominatingModality,
    epochs_pre: int,
    epochs_c_entropy: int,
    batch_size: int,
    results_dir: str = None,
    retrieval_modality: RetrievalModality = RetrievalModality.FUSED,
    # ------- PMRA: select Dominant once before training (fixed for stage 2) -------
    ce_auto_dominant: str = "pmqa",  # legacy code flag values
    pmqa_force_dominant: str = "none",  # none | audio | tactile | visual
    pmqa_joint_loss: bool = False,
    pmqa_warmup_steps: int = 10000,
    pmqa_similarity_metric: str = "cosine",  # cka | cosine | euclidean
    pmqa_warmup_only: bool = False,
):
    """
    Stage 2 (Cross-Entropy) training:
      - Baseline: fixed dominant; CE on dominant_logits only
      - PMRA: probe once before training to select dominant (fixed), then train as baseline

    Notes:
      - No CE-stage MAP evaluation here
      - Do not save best checkpoint; save last only (train for the full epochs_c_entropy)
    """
    base_dir = results_dir or f"Triple-CMR-query-{query.value}-dom-{dominating_modality.value}"
    c_entropy_dir = os.path.join(base_dir, f"c-entropy-results-{query.value}-query")

    # Create a directory to save your results (allow reuse if directory exists but empty)
    if os.path.isdir(c_entropy_dir):
        if any(os.scandir(c_entropy_dir)):
            raise Exception(
                f"Directory {c_entropy_dir} already exists and is not empty; "
                f"please back it up before re-running."
            )
        logger.log(f"Directory {c_entropy_dir} exists but is empty, reusing it...")
    else:
        logger.log(f"Directory {c_entropy_dir} does not exist, creating...")
        os.makedirs(c_entropy_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.log(f"Training with {device}.")

    dataloader = get_loader(batch_size)
    train_loader = dataloader["train"]
    val_loader = dataloader["test"]  # validation split

    retrieval_key = retrieval_modality.value if isinstance(retrieval_modality, RetrievalModality) else str(retrieval_modality or "fused").strip().lower()
    if retrieval_key not in {"fused", "audio", "tactile", "visual"}:
        raise ValueError("retrieval_modality must be one of: fused|audio|tactile|visual")
    if retrieval_key != "fused" and retrieval_key == str(query.value):
        raise ValueError("retrieval_modality cannot be the same as query modality in cross-modal retrieval.")

    ce_auto_dominant = str(ce_auto_dominant).strip().lower()
    if ce_auto_dominant not in {"none", "pmqa"}:
        raise ValueError("ce_auto_dominant must be one of: none|pmqa")

    pmqa_force_dominant = str(pmqa_force_dominant or "none").strip().lower()
    if pmqa_force_dominant not in {"none", "audio", "tactile", "visual"}:
        raise ValueError("pmqa_force_dominant must be one of: none|audio|tactile|visual")
    if pmqa_force_dominant != "none" and ce_auto_dominant != "pmqa":
        raise ValueError("pmqa_force_dominant is only available when ce_auto_dominant=pmqa")

    pmqa_joint_loss = bool(pmqa_joint_loss)
    pmqa_warmup_steps = int(pmqa_warmup_steps)
    if pmqa_warmup_steps <= 0:
        raise ValueError("pmqa_warmup_steps must be > 0")

    pmqa_similarity_metric = str(pmqa_similarity_metric or "cosine").strip().lower()
    if pmqa_similarity_metric not in {"cka", "cosine", "euclidean"}:
        raise ValueError("pmqa_similarity_metric must be one of: cka|cosine|euclidean")

    pmqa_warmup_only = bool(pmqa_warmup_only)
    if pmqa_warmup_only and ce_auto_dominant != "pmqa":
        raise ValueError("pmqa_warmup_only is only available when ce_auto_dominant=pmqa")

    # -------------------------- Initialize network (PMRA or tactile pretrain) --------------------------
    pmqa_record = {"enabled": False}
    tactile_network = None

    if ce_auto_dominant == "pmqa":
        # PMRA includes an equal-budget warm-up to control pretraining bias, so tactile-only pretrain is skipped here.
        logger.log("-------PMQA enabled: skipping tactile-only pretraining (epochs_pre ignored).---------")
        network = CrossSensoryNetwork(query).to(device)
        selected_dom, pmqa_record = run_pmqa(
            network=network,
            train_loader=train_loader,
            val_loader=val_loader,
            query_modality=query,
            retrieval_modality=retrieval_modality,
            device=device,
            warmup_steps=pmqa_warmup_steps,
            lr=0.001,
            log_every=100,
            similarity_metric=pmqa_similarity_metric,
        )
        suggested_dom = selected_dom
        dominating_modality = selected_dom

        if pmqa_force_dominant != "none":
            forced_dom = DominatingModality(pmqa_force_dominant)
            if retrieval_key != "fused" and str(forced_dom.value) not in {str(query.value), retrieval_key}:
                raise ValueError(
                    f"Bi-modal PMRA only supports forcing dominant to one of: {query.value}, {retrieval_key} "
                    f"(got {forced_dom.value})."
                )
            dominating_modality = forced_dom
            try:
                pmqa_record.setdefault("decision", {})
                pmqa_record["decision"]["selected_dominant_suggested"] = str(suggested_dom.value)
                pmqa_record["decision"]["selected_dominant_forced"] = str(forced_dom.value)
                pmqa_record["decision"]["selected_dominant"] = str(forced_dom.value)
                pmqa_record["decision"]["forced"] = True
            except Exception:
                # PMRA record is only for logging/debug; do not break training.
                pass
            logger.log(
                f"[PMQA] Forced dominant modality: {forced_dom.value} (PMQA suggested {suggested_dom.value})"
            )
        else:
            logger.log(f"[PMQA] Selected dominant modality: {dominating_modality.value}")

        # Bi-modal (single-modality retrieval) setting: do NOT use L_joint.
        if retrieval_key != "fused" and pmqa_joint_loss:
            logger.log(
                f"[PMQA] Bi-modal retrieval detected (query={query.value}, retrieval={retrieval_key}): "
                "disabling pmqa_joint_loss (only L_dom will be used)."
            )
            pmqa_joint_loss = False

        if pmqa_warmup_only:
            phase0_path = os.path.join(c_entropy_dir, "pmqa_phase0_metrics.json")
            phase0_payload = {
                "config": {
                    "query": str(query.value),
                    "retrieval_modality": str(retrieval_key),
                    "ce_auto_dominant": str(ce_auto_dominant),
                    "pmqa_similarity_metric": str(pmqa_similarity_metric),
                    "pmqa_warmup_steps": int(pmqa_warmup_steps),
                    "pmqa_warmup_only": bool(pmqa_warmup_only),
                    "pmqa_force_dominant": str(pmqa_force_dominant),
                },
                "pmqa": pmqa_record,
            }
            try:
                with open(phase0_path, "w") as f:
                    json.dump(phase0_payload, f, ensure_ascii=False, indent=2)
                logger.log(f"[PMQA] Warm-up-only: saved Phase0 metrics to {phase0_path}")
            except Exception as e:
                logger.log(f"[WARN] Failed to save PMQA Phase0 metrics: {e}")
            return {"pmqa_warmup_only": True, "pmqa_phase0_metrics": phase0_path}
    else:
        logger.log("-------Starting pretraining tactile branch.---------")
        tactile_network = TactileNetwork().to(device)
        pretrain_optimizer = torch.optim.Adam(tactile_network.parameters(), lr=0.001)
        pretrain_criterion = nn.CrossEntropyLoss()

        pretrain_train_losses = []
        pretrain_val_losses = []
        for epoch in range(int(epochs_pre)):
            tactile_network.train()
            total_loss = 0.0
            for _, (_, tactile_input, _, targets) in enumerate(train_loader):
                tactile_input = tactile_input.to(device)
                targets = targets.to(device)

                pretrain_optimizer.zero_grad()
                tactile_output = tactile_network.tactile_branch(tactile_input)
                logits = tactile_network.fc(tactile_output)
                loss = pretrain_criterion(logits, targets)
                total_loss += float(loss.item())
                loss.backward()
                pretrain_optimizer.step()

            train_loss = total_loss / max(len(train_loader), 1)
            pretrain_train_losses.append(train_loss)
            logger.log(f"Pretraining Epoch {epoch}, Train Loss: {train_loss}")

            tactile_network.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for _, (_, tactile_input, _, targets) in enumerate(val_loader):
                    tactile_input = tactile_input.to(device)
                    targets = targets.to(device)
                    tactile_output = tactile_network.tactile_branch(tactile_input)
                    logits = tactile_network.fc(tactile_output)
                    val_loss = pretrain_criterion(logits, targets)
                    total_val_loss += float(val_loss.item())

            val_loss = total_val_loss / max(len(val_loader), 1)
            pretrain_val_losses.append(val_loss)
            logger.log(f"Pretraining Epoch {epoch}, Validation Loss: {val_loss}")

        torch.save(tactile_network.state_dict(), os.path.join(c_entropy_dir, "tactile_model_pretrain.pth"))
        with open(os.path.join(c_entropy_dir, "pretrain_train_test_losses.json"), "w") as f:
            json.dump({"train_losses": pretrain_train_losses, "test_losses": pretrain_val_losses}, f)

        # loss plot (optional but handy)
        try:
            fig = plt.figure(figsize=(8, 5))
            plt.plot(pretrain_train_losses, label="train")
            plt.plot(pretrain_val_losses, label="val")
            plt.xlabel("epoch")
            plt.ylabel("loss")
            plt.title("Tactile pretrain loss")
            plt.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(c_entropy_dir, "tactile_pretrain_loss.png"), dpi=200)
            plt.close(fig)
        except Exception as e:
            logger.log(f"[WARN] Failed to save tactile pretrain plot: {e}")

        network = CrossSensoryNetwork(query).to(device)
        network.tactile_branch.load_state_dict(tactile_network.tactile_branch.state_dict())

    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    pmqa_enabled = (ce_auto_dominant == "pmqa")

    # -------------------------- Train & validate --------------------------
    epochs = []
    train_total_losses = []
    train_ce_losses = []
    train_joint_losses = []
    val_dom_losses = []

    # Diagnostics (not used for optimization)
    val_joint_losses = []
    val_audio_losses = []
    val_tactile_losses = []
    val_visual_losses = []

    for epoch in range(int(epochs_c_entropy)):
        network.train()
        total_loss = 0.0
        total_ce = 0.0
        total_joint = 0.0

        for audio_input, tactile_input, visual_input, targets in train_loader:
            audio_input = audio_input.to(device)
            tactile_input = tactile_input.to(device)
            visual_input = visual_input.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            audio_emb, tactile_emb, visual_emb, _, joint_logits = network(audio_input, tactile_input, visual_input)
            audio_logits, tactile_logits, visual_logits = network.classify_modalities(audio_emb, tactile_emb, visual_emb)

            if dominating_modality == DominatingModality.AUDIO:
                dom_logits = audio_logits
            elif dominating_modality == DominatingModality.TACTILE:
                dom_logits = tactile_logits
            elif dominating_modality == DominatingModality.VISUAL:
                dom_logits = visual_logits
            elif dominating_modality == DominatingModality.JOINT:
                dom_logits = joint_logits
            else:
                raise ValueError(f"Unsupported dominating_modality: {dominating_modality!r}")

            dom_loss = criterion(dom_logits, targets)
            loss = dom_loss
            total_ce += float(dom_loss.item())

            # PMRA setting: optimize joint + dominant in stage 2 so the query branch also receives gradients.
            if pmqa_enabled and pmqa_joint_loss:
                joint_loss = criterion(joint_logits, targets)
                loss = loss + joint_loss
                total_joint += float(joint_loss.item())

            total_loss += float(loss.item())
            loss.backward()
            optimizer.step()

        avg_train_total = total_loss / max(len(train_loader), 1)
        avg_train_ce = total_ce / max(len(train_loader), 1)
        avg_train_joint = total_joint / max(len(train_loader), 1)

        network.eval()
        val_dom = 0.0
        val_joint = 0.0
        val_a = 0.0
        val_t = 0.0
        val_v = 0.0
        with torch.no_grad():
            for audio_input, tactile_input, visual_input, targets in val_loader:
                audio_input = audio_input.to(device)
                tactile_input = tactile_input.to(device)
                visual_input = visual_input.to(device)
                targets = targets.to(device)

                audio_emb, tactile_emb, visual_emb, _, joint_logits = network(audio_input, tactile_input, visual_input)
                audio_logits, tactile_logits, visual_logits = network.classify_modalities(audio_emb, tactile_emb, visual_emb)

                if dominating_modality == DominatingModality.AUDIO:
                    dom_logits = audio_logits
                elif dominating_modality == DominatingModality.TACTILE:
                    dom_logits = tactile_logits
                elif dominating_modality == DominatingModality.VISUAL:
                    dom_logits = visual_logits
                else:
                    dom_logits = joint_logits

                val_dom += float(criterion(dom_logits, targets).item())
                val_joint += float(criterion(joint_logits, targets).item())
                val_a += float(criterion(audio_logits, targets).item())
                val_t += float(criterion(tactile_logits, targets).item())
                val_v += float(criterion(visual_logits, targets).item())

        avg_val_dom = val_dom / max(len(val_loader), 1)
        avg_val_joint = val_joint / max(len(val_loader), 1)
        avg_val_a = val_a / max(len(val_loader), 1)
        avg_val_t = val_t / max(len(val_loader), 1)
        avg_val_v = val_v / max(len(val_loader), 1)

        epochs.append(int(epoch))
        train_total_losses.append(float(avg_train_total))
        train_ce_losses.append(float(avg_train_ce))
        train_joint_losses.append(float(avg_train_joint))
        val_dom_losses.append(float(avg_val_dom))
        val_joint_losses.append(float(avg_val_joint))
        val_audio_losses.append(float(avg_val_a))
        val_tactile_losses.append(float(avg_val_t))
        val_visual_losses.append(float(avg_val_v))

        logger.log(
            f"Epoch {epoch}: train_total={avg_train_total:.6f} "
            f"train_ce={avg_train_ce:.6f} train_joint={avg_train_joint:.6f} "
            f"val_dom={avg_val_dom:.6f}"
        )

    # -------------------------- Save last (no best) --------------------------
    logger.log("Training completed. Saving last checkpoint and embeddings...")

    torch.save(network.state_dict(), os.path.join(c_entropy_dir, "c-entropy-model.pth"))

    (audio_train, tactile_train, visual_train, fused_train) = _extract_embeddings(network, train_loader, device)
    (audio_val, tactile_val, visual_val, fused_val) = _extract_embeddings(network, val_loader, device)

    np.save(os.path.join(c_entropy_dir, "audio_embeddings_train.npy"), dict(audio_train))
    np.save(os.path.join(c_entropy_dir, "tactile_embeddings_train.npy"), dict(tactile_train))
    np.save(os.path.join(c_entropy_dir, "visual_embeddings_train.npy"), dict(visual_train))
    np.save(os.path.join(c_entropy_dir, "fused_embeddings_train.npy"), dict(fused_train))
    np.save(os.path.join(c_entropy_dir, "audio_embeddings_test.npy"), dict(audio_val))
    np.save(os.path.join(c_entropy_dir, "tactile_embeddings_test.npy"), dict(tactile_val))
    np.save(os.path.join(c_entropy_dir, "visual_embeddings_test.npy"), dict(visual_val))
    np.save(os.path.join(c_entropy_dir, "fused_embeddings_test.npy"), dict(fused_val))

    # Backward compatibility: train/test loss
    loss_dict = {
        "train_losses": train_total_losses,
        "test_losses": val_dom_losses,  # backward-compatible key
        "val_dom_losses": val_dom_losses,
        "train_ce_losses": train_ce_losses,
        "train_joint_losses": train_joint_losses,
        "val_joint_losses": val_joint_losses,
        "val_audio_losses": val_audio_losses,
        "val_tactile_losses": val_tactile_losses,
        "val_visual_losses": val_visual_losses,
        "config": {
            "query": str(query.value),
            "retrieval_modality": str(retrieval_key),
            "dominating_modality_final": str(dominating_modality.value),
            "ce_auto_dominant": str(ce_auto_dominant),
            "pmqa_force_dominant": str(pmqa_force_dominant),
            "pmqa_joint_loss": bool(pmqa_enabled and pmqa_joint_loss),
            "pmqa_warmup_steps": int(pmqa_warmup_steps),
            "pmqa_similarity_metric": str(pmqa_similarity_metric),
            "pmqa_warmup_only": bool(pmqa_warmup_only),
            "epochs_pre": int(epochs_pre),
            "epochs_c_entropy": int(epochs_c_entropy),
            "batch_size": int(batch_size),
        },
        "pmqa": pmqa_record,
    }
    with open(os.path.join(c_entropy_dir, "c_entropy_train_test_losses.json"), "w") as f:
        json.dump(loss_dict, f)

    # Lightweight stage-2 record (keep filename for reuse in visualization scripts; no MAP evaluation)
    stage2_metrics = {
        "config": loss_dict["config"],
        "pmqa": pmqa_record,
        "epochs": epochs,
        "train_total_loss": train_total_losses,
        "train_joint_loss": train_joint_losses,
        "val_joint_loss": val_joint_losses,
        # Extra: dominant/three-modality validation CE (to inspect which is more reliable)
        "val_dom_loss": val_dom_losses,
        "val_audio_loss": val_audio_losses,
        "val_tactile_loss": val_tactile_losses,
        "val_visual_loss": val_visual_losses,
    }
    with open(os.path.join(c_entropy_dir, "c_entropy_stage2_metrics.json"), "w") as f:
        json.dump(stage2_metrics, f)

    # loss plot (optional)
    try:
        fig = plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_total_losses, label="train_total")
        if pmqa_enabled and pmqa_joint_loss:
            plt.plot(epochs, train_joint_losses, label="train_joint")
        plt.plot(epochs, val_dom_losses, label="val_dom")
        plt.plot(epochs, val_joint_losses, label="val_joint")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("CE-stage losses (last-only, no MAP eval)")
        plt.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(c_entropy_dir, "c_entropy_loss_plot.png"), dpi=200)
        plt.close(fig)
    except Exception as e:
        logger.log(f"[WARN] Failed to save CE-stage loss plot: {e}")
