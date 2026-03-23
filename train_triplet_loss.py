from evaluation import evaluate
from logger import logger
from model import EmbeddingNet, TripletLoss, TripletDataset, NUM_CLASSES
from Optimal_Transport import ClassConditionalPrototypeOTLoss
from modality import RetrievalModality

import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import time
import random

def _sample_class_conditional_ot_batch(
    query_embeddings,
    fused_embeddings,
    class_labels,
    samples_per_class,
    device,
):
    """
    Sample a small batch for class-conditional prototype OT:
    - Randomly pick several classes in class_labels (provided externally).
    - For each class, sample M=samples_per_class items from query/fused (with replacement).

    Returns:
    - q_all: [C*M, D]
    - f_all: [C*M, D]
    - class_labels: a list of length C (kept in order for later reshape and per-class loss)
    """
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be > 0.")
    if not class_labels:
        raise ValueError("Empty class_labels for prototype OT sampling.")

    q_list = []
    f_list = []
    for label in class_labels:
        if label not in query_embeddings or label not in fused_embeddings:
            raise KeyError(f"Label {label} not found in embeddings dict.")
        for _ in range(int(samples_per_class)):
            q = np.asarray(random.choice(query_embeddings[label]), dtype=np.float32)
            f = np.asarray(random.choice(fused_embeddings[label]), dtype=np.float32)
            q_list.append(q)
            f_list.append(f)

    q_all = torch.as_tensor(np.stack(q_list, axis=0), device=device, dtype=torch.float32)
    f_all = torch.as_tensor(np.stack(f_list, axis=0), device=device, dtype=torch.float32)
    return q_all, f_all, class_labels


def _build_padded_embedding_bank(embeddings_dict, all_labels, device):
    """
    Preprocess {label: List[np.ndarray] or np.ndarray} into a padded, contiguous tensor bank for GPU-side sampling.

    Returns:
    - bank: [L, max_len, D] float32 contiguous on device
    - lengths: [L] long on device (true sample count per class)
    """
    if not all_labels:
        raise ValueError("Empty all_labels for embedding bank.")

    lengths_cpu = []
    embed_dim = None
    for lbl in all_labels:
        if lbl not in embeddings_dict:
            raise KeyError(f"Label {lbl} not found in embeddings dict.")
        n = len(embeddings_dict[lbl])
        lengths_cpu.append(int(n))
        if embed_dim is None and n > 0:
            first = np.asarray(embeddings_dict[lbl][0], dtype=np.float32)
            if first.ndim != 1:
                raise ValueError("Expected each embedding to be a 1D vector.")
            embed_dim = int(first.shape[0])

    if embed_dim is None:
        raise ValueError("All classes have empty embeddings; cannot build bank.")

    lengths = torch.as_tensor(lengths_cpu, device=device, dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError("Some classes have empty embeddings; cannot sample for prototype OT.")

    max_len = int(lengths.max().item())
    L = int(len(all_labels))
    bank = torch.empty((L, max_len, embed_dim), device=device, dtype=torch.float32)

    for i, lbl in enumerate(all_labels):
        arr = np.asarray(embeddings_dict[lbl], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != embed_dim:
            raise ValueError(f"Unexpected embedding shape for label={lbl}: {arr.shape}, expected [N,{embed_dim}]")
        n = int(arr.shape[0])
        bank[i, :n].copy_(torch.from_numpy(arr).to(device=device))
        if n < max_len:
            bank[i, n:].zero_()

    return bank.contiguous(), lengths


def _sample_from_padded_bank(bank: torch.Tensor, lengths: torch.Tensor, class_indices: torch.Tensor, samples_per_class: int):
    """
    Uniform per-class sampling (with replacement) from the padded bank on GPU, without numpy/CPU randomness.

    Args:
    - bank: [L, max_len, D]
    - lengths: [L]
    - class_indices: [C] long
    - samples_per_class: M

    Returns:
    - samples: [C, M, D]
    """
    if bank.dim() != 3:
        raise ValueError("bank must be 3D [L, max_len, D].")
    if lengths.dim() != 1 or lengths.numel() != bank.size(0):
        raise ValueError("lengths must be 1D [L].")
    if class_indices.dim() != 1:
        raise ValueError("class_indices must be 1D [C].")
    M = int(samples_per_class)
    if M <= 0:
        raise ValueError("samples_per_class must be > 0.")

    class_indices = class_indices.to(device=bank.device, dtype=torch.long)
    sel_bank = bank.index_select(0, class_indices)  # [C, max_len, D]
    sel_len = lengths.index_select(0, class_indices)  # [C]
    if torch.any(sel_len <= 0):
        raise ValueError("Selected classes contain empty embeddings.")

    C = int(class_indices.numel())
    D = int(bank.size(2))

    # idx[c, m] ~ Uniform{0, ..., sel_len[c]-1} (with replacement)
    u = torch.rand((C, M), device=bank.device, dtype=torch.float32)
    idx = (u * sel_len.to(torch.float32).unsqueeze(1)).floor().to(torch.long)  # [C, M]

    idx_expand = idx.unsqueeze(-1).expand(-1, -1, D)  # [C, M, D]
    samples = sel_bank.gather(1, idx_expand)  # [C, M, D]
    return samples


def train_with_triplet_loss(
    query,
    dominating,
    epochs,
    batch_size,
    margin,
    ot_mode="proto",
    proto_num_classes=NUM_CLASSES,
    proto_k=4,
    proto_classes_per_step=8,
    proto_samples_per_class=8,
    proto_ot_weight=0.1,
    proto_local_weight=0.3,
    proto_ot_reg=0.1,
    proto_ot_num_iters=50,
    proto_warmup_epochs=1000,
    proto_learn_pi=False,
    results_dir=None,
    ce_use_last_for_triplet=False,
    retrieval_modality: RetrievalModality = RetrievalModality.FUSED,
):
    
    # Create a directory to save your results
    base_dir = results_dir or f"Triple-CMR-query-{query.value}-dom-{dominating.value}"
    TRIPLET_RESULTS_DIRECTORY = os.path.join(base_dir, f"triplet-results-{query.value}-query")

    # Create a directory to save your results (allow re-run if directory exists but is empty)
    if os.path.isdir(TRIPLET_RESULTS_DIRECTORY):
        if any(os.scandir(TRIPLET_RESULTS_DIRECTORY)):
            raise Exception(
                f"Directory {TRIPLET_RESULTS_DIRECTORY} already exists and is not empty; "
                f"please back it up before re-running."
            )
        logger.log(f"Directory {TRIPLET_RESULTS_DIRECTORY} exists but is empty, reusing it...")
    else:
        logger.log(f"Directory {TRIPLET_RESULTS_DIRECTORY} does not exist, creating...")
        os.makedirs(TRIPLET_RESULTS_DIRECTORY)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.log(f"Training with {device}.")

    # Embeddings are saved by train_c_entropy.py relative to the current working directory
    EMBEDDINGS_DIRECTORY = os.path.join(
        base_dir,
        f"c-entropy-results-{query.value}-query",
    )

    logger.log(f"Loading embeddings from: {EMBEDDINGS_DIRECTORY}")
    retrieval_key = retrieval_modality.value if isinstance(retrieval_modality, RetrievalModality) else str(retrieval_modality or "fused").strip().lower()
    logger.log(f"Triplet retrieval modality: {retrieval_key}")

    def _all_exist(paths):
        return all(os.path.isfile(p) for p in paths)

    def _emb_path(mod: str, split: str, last: bool) -> str:
        suffix = "_last" if last else ""
        if mod == RetrievalModality.FUSED.value:
            name = f"fused_embeddings_{split}{suffix}.npy"
        else:
            name = f"{mod}_embeddings_{split}{suffix}.npy"
        return os.path.join(EMBEDDINGS_DIRECTORY, name)

    base_query_train = os.path.join(EMBEDDINGS_DIRECTORY, f"{query.value}_embeddings_train.npy")
    base_retrieval_train = _emb_path(retrieval_key, "train", last=False)
    base_query_test = os.path.join(EMBEDDINGS_DIRECTORY, f"{query.value}_embeddings_test.npy")
    base_retrieval_test = _emb_path(retrieval_key, "test", last=False)
    base_paths = [base_query_train, base_retrieval_train, base_query_test, base_retrieval_test]

    last_query_train = os.path.join(EMBEDDINGS_DIRECTORY, f"{query.value}_embeddings_train_last.npy")
    last_retrieval_train = _emb_path(retrieval_key, "train", last=True)
    last_query_test = os.path.join(EMBEDDINGS_DIRECTORY, f"{query.value}_embeddings_test_last.npy")
    last_retrieval_test = _emb_path(retrieval_key, "test", last=True)
    last_paths = [last_query_train, last_retrieval_train, last_query_test, last_retrieval_test]

    use_last = False
    if bool(ce_use_last_for_triplet):
        if _all_exist(last_paths):
            use_last = True
        else:
            logger.log(
                "[WARN] --ce_use_last_for_triplet was set, but full *_last.npy files were not found; falling back to no-suffix .npy (the current CE stage saves last without suffix by default)."
            )

    if not use_last:
        if (not _all_exist(base_paths)) and _all_exist(last_paths):
            logger.log("[WARN] No-suffix CE embeddings not found; falling back to *_last.npy.")
            use_last = True

    if use_last:
        query_train_path, retrieval_train_path, query_test_path, retrieval_test_path = last_paths
        logger.log("Triplet stage will use CE-stage embeddings: *_last.npy")
    else:
        query_train_path, retrieval_train_path, query_test_path, retrieval_test_path = base_paths
        logger.log("Triplet stage will use CE-stage embeddings: no-suffix .npy")

    missing = [p for p in [query_train_path, retrieval_train_path, query_test_path, retrieval_test_path] if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("Missing CE embedding files required for the triplet stage:\n" + "\n".join(missing))

    # Load your embeddings
    query_embeddings = np.load(query_train_path, allow_pickle=True).item()
    fused_embeddings = np.load(retrieval_train_path, allow_pickle=True).item()
    query_embeddings_test = np.load(query_test_path, allow_pickle=True).item()
    fused_embeddings_test = np.load(retrieval_test_path, allow_pickle=True).item()

    logger.log(
        "Embeddings loaded. "
        f"labels={len(query_embeddings)} train_samples≈{sum(len(v) for v in query_embeddings.values())} "
        f"val_samples≈{sum(len(v) for v in query_embeddings_test.values())}"
    )

    # Instantiate your dataset and dataloader
    triplet_dataset = TripletDataset(query_embeddings, fused_embeddings)
    triplet_dataloader = DataLoader(triplet_dataset, batch_size, shuffle=True)

    # Initialize loss function
    triplet_loss = TripletLoss(margin)
    proto_ot_loss_fn = None

    if ot_mode is None:
        ot_mode = "none"
    ot_mode = str(ot_mode).strip().lower()
    if ot_mode not in {"none", "proto"}:
        raise ValueError(f"Invalid ot_mode={ot_mode!r}, expected one of: none|proto")

    if ot_mode == "proto":
        # num_classes should be >= the true number of classes in embeddings (otherwise it may go out of range).
        proto_ot_loss_fn = ClassConditionalPrototypeOTLoss(
            num_classes=int(proto_num_classes),
            num_prototypes=int(proto_k),
            embed_dim=200,
            reg=float(proto_ot_reg),
            num_iters=int(proto_ot_num_iters),
            learn_pi=bool(proto_learn_pi),
        ).to(device)
        logger.log(
            "Triplet + class-conditional prototype OT enabled: "
            f"K={proto_k}, classes/step={proto_classes_per_step}, samples/class={proto_samples_per_class}, "
            f"lambda_ot={proto_ot_weight}, lambda_local={proto_local_weight}, "
            f"reg={proto_ot_reg}, iters={proto_ot_num_iters}, warmup={proto_warmup_epochs}, learn_pi={proto_learn_pi}"
        )
    
    # Initialize model
    model = EmbeddingNet(embedding_dim=200).to(device)

    def _env_flag(name: str, default: bool = False) -> bool:
        value = os.environ.get(name)
        if value is None:
            return bool(default)
        return str(value).strip().lower() in {"1", "true", "yes", "y"}

    disable_compile = _env_flag("VAT_CMR_DISABLE_COMPILE", default=False)
    compile_mode = str(os.environ.get("VAT_CMR_COMPILE_MODE", "default")).strip() or "default"
    compile_embedding = _env_flag("VAT_CMR_COMPILE_EMBEDDING", default=True)
    compile_proto = _env_flag("VAT_CMR_COMPILE_PROTO", default=False)

    if disable_compile:
        logger.log("[INFO] torch.compile disabled by VAT_CMR_DISABLE_COMPILE; using eager mode")
    elif not hasattr(torch, "compile"):
        logger.log("[INFO] torch.compile unavailable in current torch version; using eager mode")
    else:
        try:
            import torch._dynamo as dynamo  # type: ignore
            dynamo.config.suppress_errors = True
        except Exception:
            pass

        if compile_embedding:
            try:
                model = torch.compile(model, mode=compile_mode, dynamic=False)
                logger.log(f"[INFO] torch.compile enabled for EmbeddingNet (mode={compile_mode})")
            except Exception as e:
                logger.log(f"[WARN] torch.compile failed for EmbeddingNet, fallback eager: {e}")
        else:
            logger.log("[INFO] EmbeddingNet compile disabled by VAT_CMR_COMPILE_EMBEDDING=0")

        if proto_ot_loss_fn is not None:
            if compile_proto:
                logger.log("[WARN] VAT_CMR_COMPILE_PROTO=1 is experimental and may cause unstable MAP in some torch versions")
                try:
                    proto_ot_loss_fn = torch.compile(proto_ot_loss_fn, mode=compile_mode, dynamic=False)
                    logger.log(f"[INFO] torch.compile enabled for PrototypeOT (mode={compile_mode})")
                except Exception as e:
                    logger.log(f"[WARN] torch.compile failed for PrototypeOT, fallback eager: {e}")
            else:
                logger.log("[INFO] PrototypeOT kept in eager mode for stability (safe acceleration mode)")

    # Prototype OT has additional learnable parameters and must be included in the optimizer.
    params = list(model.parameters())
    if proto_ot_loss_fn is not None:
        params += list(proto_ot_loss_fn.parameters())
    optimizer = torch.optim.Adam(params, lr=0.0001)

    # Create a directory to save your results
    results_map = {
        'fused2query': [],
        'query2fused': []
    }
    triplet_loss_save = {
        'triplet_loss': [],
        'total_loss': [],
        'ot_mode': str(ot_mode),
        'proto_num_classes': int(proto_num_classes),
        'proto_k': int(proto_k),
        'proto_classes_per_step': int(proto_classes_per_step),
        'proto_samples_per_class': int(proto_samples_per_class),
        'proto_ot_weight': float(proto_ot_weight),
        'proto_local_weight': float(proto_local_weight),
        'proto_ot_reg': float(proto_ot_reg),
        'proto_ot_num_iters': int(proto_ot_num_iters),
        'proto_warmup_epochs': int(proto_warmup_epochs),
        'proto_learn_pi': bool(proto_learn_pi),
        'ce_use_last_for_triplet': bool(ce_use_last_for_triplet),
        'proto_ot_loss_raw': [],
        'proto_ot_loss_weighted': [],
        'proto_local_loss_raw': [],
        'proto_local_loss_weighted': [],
    }
    best_map_pairs = {
        'MAP_pairs': []
    }

    # Initialize max MAP values to get best MAP results during training
    max_query2fused = 0.0
    max_fused2query = 0.0
    max_MAP_total = 0.0
    result_epoch = 0

    # Start training loop
    all_labels = sorted(list(query_embeddings.keys()))
    if proto_ot_loss_fn is not None and proto_ot_loss_fn.num_classes < len(all_labels):
        raise ValueError(
            f"proto_num_classes({proto_ot_loss_fn.num_classes}) < num_labels_in_embeddings({len(all_labels)}); "
            "set --proto_num_classes to be at least the number of classes in the dataset."
        )

    # Prototype OT: preprocess embedding dict into a GPU bank once to avoid per-step numpy/CPU sampling and stacking.
    query_bank = None
    fused_bank = None
    query_lengths = None
    fused_lengths = None
    if proto_ot_loss_fn is not None:
        query_bank, query_lengths = _build_padded_embedding_bank(query_embeddings, all_labels, device=device)
        fused_bank, fused_lengths = _build_padded_embedding_bank(fused_embeddings, all_labels, device=device)

    for epoch in range(epochs):
        epoch_start = time.time()
        total_triplet_loss = 0.0
        total_proto_ot_loss = 0.0
        total_proto_ot_weighted = 0.0
        total_proto_local_loss = 0.0
        total_proto_local_weighted = 0.0
        total_optimized_loss = 0.0

        # Prototype OT warmup factor: linearly ramp by epoch (fixed within the same epoch).
        if proto_ot_loss_fn is not None and (proto_ot_weight > 0 or proto_local_weight > 0):
            warmup_w = int(proto_warmup_epochs)
            if warmup_w > 0:
                proto_warmup_factor = min(float(epoch) / float(warmup_w), 1.0)
            else:
                proto_warmup_factor = 1.0
        else:
            proto_warmup_factor = 0.0

        for i, (anchor, positive, negative, label) in enumerate(triplet_dataloader):
            # Move to device
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # ----------------- OT / ProtoOT sampling (tensors only) -----------------
            proto_ot_raw = None
            proto_local_raw = None
            proto_class_indices = None
            proto_C = None
            proto_M = None
            q_all = None
            f_all = None
            if proto_ot_loss_fn is not None and proto_warmup_factor > 0 and (proto_ot_weight > 0 or proto_local_weight > 0):
                c_per_step = int(proto_classes_per_step)
                m_per_class = int(proto_samples_per_class)
                if c_per_step > 0 and m_per_class > 0:
                    num_labels = int(len(all_labels))
                    C = int(min(c_per_step, num_labels))
                    if C > 0:
                        proto_class_indices = torch.randperm(num_labels, device=device)[:C]  # [C]
                        q_samples = _sample_from_padded_bank(query_bank, query_lengths, proto_class_indices, m_per_class)  # [C,M,D]
                        f_samples = _sample_from_padded_bank(fused_bank, fused_lengths, proto_class_indices, m_per_class)  # [C,M,D]
                        q_all = q_samples.reshape(C * m_per_class, -1)
                        f_all = f_samples.reshape(C * m_per_class, -1)
                        proto_C = C
                        proto_M = m_per_class

            # ----------------- Single EmbeddingNet forward (avoid output buffer reuse under compile) -----------------
            forward_tensors = [anchor, positive, negative]
            split_sizes = [int(anchor.size(0)), int(positive.size(0)), int(negative.size(0))]
            if q_all is not None:
                forward_tensors.extend([q_all, f_all])
                split_sizes.extend([int(q_all.size(0)), int(f_all.size(0))])

            embeds_all = model(torch.cat(forward_tensors, dim=0))
            embeds_split = torch.split(embeds_all, split_sizes, dim=0)

            anchor_embed, positive_embed, negative_embed = embeds_split[0], embeds_split[1], embeds_split[2]

            # Compute the loss
            triplet_raw = triplet_loss(anchor_embed, positive_embed, negative_embed)
            loss = triplet_raw

            split_idx = 3

            if q_all is not None:
                q_all_embed, f_all_embed = embeds_split[split_idx], embeds_split[split_idx + 1]
                # Reshape to [C, M, D] and run batched prototype OT.
                z_q_all = q_all_embed.view(int(proto_C), int(proto_M), -1)
                z_f_all = f_all_embed.view(int(proto_C), int(proto_M), -1)
                proto_ot_raw, proto_local_raw = proto_ot_loss_fn(z_q_all, z_f_all, proto_class_indices)

                if proto_ot_weight > 0:
                    loss = loss + (float(proto_ot_weight) * proto_warmup_factor) * proto_ot_raw
                if proto_local_weight > 0:
                    loss = loss + (float(proto_local_weight) * proto_warmup_factor) * proto_local_raw
            
            # Backward pass
            loss.backward()

            # Update weights
            optimizer.step()

            total_triplet_loss += float(triplet_raw.detach().item())
            if proto_ot_raw is not None:
                total_proto_ot_loss += float(proto_ot_raw.detach().item())
                total_proto_ot_weighted += float(((float(proto_ot_weight) * proto_warmup_factor) * proto_ot_raw).detach().item())
            if proto_local_raw is not None:
                total_proto_local_loss += float(proto_local_raw.detach().item())
                total_proto_local_weighted += float(((float(proto_local_weight) * proto_warmup_factor) * proto_local_raw).detach().item())
            total_optimized_loss += float(loss.detach().item())

        denom = max(len(triplet_dataloader), 1)
        avg_triplet = total_triplet_loss / denom
        avg_proto_ot_raw = total_proto_ot_loss / denom
        avg_proto_ot_weighted = total_proto_ot_weighted / denom
        avg_proto_local_raw = total_proto_local_loss / denom
        avg_proto_local_weighted = total_proto_local_weighted / denom
        avg_total = total_optimized_loss / denom

        triplet_loss_save['triplet_loss'].append(avg_triplet)
        triplet_loss_save['proto_ot_loss_raw'].append(avg_proto_ot_raw)
        triplet_loss_save['proto_ot_loss_weighted'].append(avg_proto_ot_weighted)
        triplet_loss_save['proto_local_loss_raw'].append(avg_proto_local_raw)
        triplet_loss_save['proto_local_loss_weighted'].append(avg_proto_local_weighted)
        triplet_loss_save['total_loss'].append(avg_total)
        if epoch % 100 == 0:
            if proto_ot_loss_fn is None:
                logger.log(f"Epoch {epoch}/{epochs-1} TripletLoss={avg_triplet:.6f} time={time.time()-epoch_start:.2f}s")
            else:
                logger.log(
                    f"Epoch {epoch}/{epochs-1} TripletLoss={avg_triplet:.6f} "
                    f"ProtoOT={avg_proto_ot_raw:.6f} ProtoLocal={avg_proto_local_raw:.6f} "
                    f"Total={avg_total:.6f} time={time.time()-epoch_start:.2f}s"
                )

        if epoch % 100 == 0:
            logger.log(f"Epoch {epoch}: evaluating MAP on val split...")
            new_query_embeddings = {
                k: model(torch.as_tensor(v, device=device, dtype=torch.float32)).detach().cpu().numpy()
                for k, v in query_embeddings.items()
            }
            new_fused_embeddings = {
                k: model(torch.as_tensor(v, device=device, dtype=torch.float32)).detach().cpu().numpy()
                for k, v in fused_embeddings.items()
            }
            
            with torch.no_grad():
                new_query_embeddings_test = {
                    k: model(torch.as_tensor(v, device=device, dtype=torch.float32)).detach().cpu().numpy()
                    for k, v in query_embeddings_test.items()
                }
                new_fused_embeddings_test = {
                    k: model(torch.as_tensor(v, device=device, dtype=torch.float32)).detach().cpu().numpy()
                    for k, v in fused_embeddings_test.items()
                }

            # Evaluate embeddings with validation dataset
            MAP_fused2query, MAP_query2fused = evaluate(new_query_embeddings_test, new_fused_embeddings_test, new_query_embeddings, new_fused_embeddings)
            logger.log(f"Epoch {epoch}: MAP fused2query={MAP_fused2query:.4f}, query2fused={MAP_query2fused:.4f}")
            
            if (MAP_fused2query + MAP_query2fused) > max_MAP_total:
                max_fused2query = MAP_fused2query
                max_query2fused = MAP_query2fused
                max_MAP_total = MAP_fused2query + MAP_query2fused
                best_map_pairs['MAP_pairs'].append((epoch, MAP_fused2query, MAP_query2fused))
                np.save('{}/triplet_trained_retrieval_query_embeddings.npy'.format(TRIPLET_RESULTS_DIRECTORY), new_query_embeddings)
                np.save('{}/triplet_trained_retrieval_fused_embeddings'.format(TRIPLET_RESULTS_DIRECTORY), new_fused_embeddings)
                # state_dict keys from torch.compile may include a `_orig_mod.` prefix;
                # save the original module weights for eager loading compatibility.
                model_to_save = getattr(model, "_orig_mod", model)
                torch.save(model_to_save.state_dict(), f"{TRIPLET_RESULTS_DIRECTORY}/triplet_model_best.pth")
                # Save prototype-OT parameters separately (does not affect scripts that load triplet_model_best.pth).
                if proto_ot_loss_fn is not None:
                    proto_to_save = getattr(proto_ot_loss_fn, "_orig_mod", proto_ot_loss_fn)
                    torch.save(proto_to_save.state_dict(), f"{TRIPLET_RESULTS_DIRECTORY}/proto_ot_best.pth")
                result_epoch = epoch
            # if MAP_fused2query > max_fused2query:
            #     max_fused2query = MAP_fused2query
            #     best_map_pairs['MAP_pairs'].append((epoch, MAP_fused2query, MAP_query2fused))
            #     np.save('{}/trained_query_embeddings_{}.npy'.format(TRIPLET_RESULTS_DIRECTORY, epoch), new_query_embeddings)
            #     np.save('{}/trained_fused_embeddings_{}.npy'.format(TRIPLET_RESULTS_DIRECTORY, epoch), new_fused_embeddings)
            #     torch.save(model.state_dict(), f"{TRIPLET_RESULTS_DIRECTORY}/model_best_fused2query.pth")
                
            # if MAP_query2fused > max_query2fused:
            #     max_query2fused = MAP_query2fused
            #     best_map_pairs['MAP_pairs'].append((epoch, MAP_fused2query, MAP_query2fused))
            #     np.save('{}/trained_query_embeddings_{}.npy'.format(TRIPLET_RESULTS_DIRECTORY, epoch), new_query_embeddings)
            #     np.save('{}/trained_fused_embeddings_{}.npy'.format(TRIPLET_RESULTS_DIRECTORY, epoch), new_fused_embeddings)
            #     torch.save(model.state_dict(), f"{TRIPLET_RESULTS_DIRECTORY}/model_best_query2fused.pth")

            # Add the results to the map
            results_map['fused2query'].append(MAP_fused2query)
            results_map['query2fused'].append(MAP_query2fused)

    # Save the map results as a JSON file
    with open('{}/map_results_{}.json'.format(TRIPLET_RESULTS_DIRECTORY, epoch), 'w') as f:
        json.dump(results_map, f)
    with open('{}/triplet_loss.json'.format(TRIPLET_RESULTS_DIRECTORY), 'w') as f:
        json.dump(triplet_loss_save, f)
    with open('{}/best_map_pairs.json'.format(TRIPLET_RESULTS_DIRECTORY), 'w') as f:
        json.dump(best_map_pairs, f)

    # Plot the results
    plt.figure(figsize=(12,6))
    plt.plot(range(len(results_map['fused2query'])), results_map['fused2query'], label='Fused to Query')
    plt.plot(range(len(results_map['query2fused'])), results_map['query2fused'], label='Query to Fused')
    plt.xlabel('Triplet Loss Training Epoch')
    plt.ylabel('MAP')
    plt.legend()
    plt.title('MAP Results - Triplet Loss Training')
    plt.savefig('{}/map_plot_{}.png'.format(TRIPLET_RESULTS_DIRECTORY, epoch))
    plt.close()

    #Print best results and save them to an information file
    logger.log('MAP Fused to Query: {}'.format(max_fused2query))
    logger.log('MAP Query to Fused: {}'.format(max_query2fused))

    with open(f"{TRIPLET_RESULTS_DIRECTORY}/MAP_validation_results.txt", "w") as file:
        # Write the user's input to the file
        file.write(f"\n Validation MAP Fused to Query: {max_fused2query}")
        file.write(f"\n Validation MAP Query to Fused: {max_query2fused}")
        file.write(f"\n Saved at Epoch: {result_epoch}")

    # Plot the triplet and OT losses
    plt.figure(figsize=(12,6))
    plt.plot(range(len(triplet_loss_save['triplet_loss'])), triplet_loss_save['triplet_loss'], label='Triplet Loss (raw)')
    if ot_mode == "proto":
        plt.plot(range(len(triplet_loss_save['proto_ot_loss_raw'])), triplet_loss_save['proto_ot_loss_raw'], label='OT Loss (raw, proto)')
        plt.plot(range(len(triplet_loss_save['proto_local_loss_raw'])), triplet_loss_save['proto_local_loss_raw'], label='Local Loss (raw, proto)')
        plt.plot(range(len(triplet_loss_save['total_loss'])), triplet_loss_save['total_loss'], label='Total Loss (optimized)')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Loss', fontsize=18)
    plt.legend(fontsize=16)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.title('Triplet / OT Loss Training', fontsize=18)
    plt.savefig(f'{TRIPLET_RESULTS_DIRECTORY}/triplet_loss_plot.png')
    plt.close()

    if ot_mode == "proto":
        plt.figure(figsize=(12, 6))
        plt.plot(range(len(triplet_loss_save['proto_ot_loss_raw'])), triplet_loss_save['proto_ot_loss_raw'], label='Proto OT Loss (raw)')
        plt.plot(
            range(len(triplet_loss_save['proto_ot_loss_weighted'])),
            triplet_loss_save['proto_ot_loss_weighted'],
            label=f'Proto OT Loss (weighted, w={proto_ot_weight})',
        )
        plt.plot(range(len(triplet_loss_save['proto_local_loss_raw'])), triplet_loss_save['proto_local_loss_raw'], label='Proto Local Loss (raw)')
        plt.plot(
            range(len(triplet_loss_save['proto_local_loss_weighted'])),
            triplet_loss_save['proto_local_loss_weighted'],
            label=f'Proto Local Loss (weighted, w={proto_local_weight})',
        )
        plt.xlabel('Epoch', fontsize=18)
        plt.ylabel('Loss', fontsize=18)
        plt.legend(fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.title('Proto OT / Local Loss Training (Sinkhorn)', fontsize=18)
        plt.savefig(f'{TRIPLET_RESULTS_DIRECTORY}/proto_ot_loss_plot.png')
        plt.close()


if __name__ == '__main__':
    raise SystemExit(
        "Please run the triplet stage via main.py (main.py passes the required arguments).\n"
        "Example: python main.py --help"
    )
