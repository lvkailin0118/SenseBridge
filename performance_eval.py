import torch
import numpy as np
from collections import defaultdict
import os

from logger import logger
from load_data import get_test_loader  
from model import CrossSensoryNetwork, EmbeddingNet
from evaluation import evaluate
from modality import RetrievalModality

def test_set_performance_evaluate(
    query,
    dominating_modality,
    results_dir=None,
    ce_use_last_for_triplet=False,
    retrieval_modality: RetrievalModality = RetrievalModality.FUSED,
):

    logger.log("Start final performance evaluation on a test set.")
    
    base_dir = results_dir or f"Triple-CMR-query-{query.value}-dom-{dominating_modality.value}"

    # Initialize results directory
    FINAL_EVALUATION_RESULTS_DIRECTORY = os.path.join(base_dir, "performance-evaluation-results")

    #Create a directory to save your results
    if os.path.exists(FINAL_EVALUATION_RESULTS_DIRECTORY): 
        raise Exception(f"Directory {FINAL_EVALUATION_RESULTS_DIRECTORY} already exists, please check for existing results.")
    
    logger.log(f"Directory {FINAL_EVALUATION_RESULTS_DIRECTORY} does not exist, creating...")
    os.makedirs(FINAL_EVALUATION_RESULTS_DIRECTORY)

    C_ENTROPY_RESULTS_DIRECTORY = os.path.join(base_dir, f"c-entropy-results-{query.value}-query")
    TRIPLET_RESULTS_DIRECTORY = os.path.join(base_dir, f"triplet-results-{query.value}-query")

    # Load saved model paths (current CE stage saves last without suffix by default; compatible with legacy *_last).
    base_ce_model = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, "c-entropy-model.pth")
    last_ce_model = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, "c-entropy-model-last.pth")

    use_last = False
    if bool(ce_use_last_for_triplet):
        if os.path.isfile(last_ce_model):
            use_last = True
        else:
            logger.log(
                "[WARN] --ce_use_last_for_triplet was set, but c-entropy-model-last.pth was not found; falling back to c-entropy-model.pth."
            )

    if not use_last:
        if (not os.path.isfile(base_ce_model)) and os.path.isfile(last_ce_model):
            logger.log("[WARN] c-entropy-model.pth not found; falling back to c-entropy-model-last.pth.")
            use_last = True

    saved_c_entropy_model_path = last_ce_model if use_last else base_ce_model
    if not os.path.isfile(saved_c_entropy_model_path):
        raise FileNotFoundError(f"CE-stage model file not found: {saved_c_entropy_model_path}")
    saved_triplet_model_path_query_fused = f"{TRIPLET_RESULTS_DIRECTORY}/triplet_model_best.pth"

    # Device to cuda
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = CrossSensoryNetwork(query).to(device)
    # Compatibility: newer CrossSensoryNetwork has extra unimodal classifier heads; old checkpoints may miss these keys.
    state = torch.load(saved_c_entropy_model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.log(f"[load_state_dict strict=False] missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    # Initialize test dataloader
    batch_size = 5  
    dataloader = get_test_loader(batch_size)
    test_loader = dataloader['test']

    # Dictionaries to save embeddings
    audio_embeddings_test = defaultdict(list)
    tactile_embeddings_test = defaultdict(list)
    visual_embeddings_test = defaultdict(list)
    fused_embeddings_test = defaultdict(list)

    # Inference loop
    with torch.no_grad():
        for i, (audio_input, tactile_input, visual_input, targets) in enumerate(test_loader):
            audio_input, tactile_input, visual_input, targets = audio_input.to(device), tactile_input.to(device), visual_input.to(device), targets.to(device)

            # Get outputs and embeddings
            audio_output, tactile_output, visual_output, attention_out, _ = model(audio_input, tactile_input, visual_input)

            for j in range(audio_output.shape[0]):
                label = targets[j].item()
                audio_embeddings_test[label].append(audio_output[j].cpu().numpy())
                tactile_embeddings_test[label].append(tactile_output[j].cpu().numpy())
                visual_embeddings_test[label].append(visual_output[j].cpu().numpy())
                fused_embeddings_test[label].append(attention_out[j].cpu().numpy())

    # Save the intermediate state of embeddings
    np.save(os.path.join(f"{FINAL_EVALUATION_RESULTS_DIRECTORY}","audio_embeddings_test_c_entropy.npy"), dict(audio_embeddings_test))
    np.save(os.path.join(f"{FINAL_EVALUATION_RESULTS_DIRECTORY}","tactile_embeddings_test_c_entropy.npy"), dict(tactile_embeddings_test))
    np.save(os.path.join(f"{FINAL_EVALUATION_RESULTS_DIRECTORY}","visual_embeddings_test_c_entropy.npy"), dict(visual_embeddings_test))
    np.save(os.path.join(f"{FINAL_EVALUATION_RESULTS_DIRECTORY}","fused_embeddings_test_c_entropy.npy"), dict(fused_embeddings_test))


    # Initialize triplet model
    model = EmbeddingNet(embedding_dim=200).to(device)
    model.load_state_dict(torch.load(saved_triplet_model_path_query_fused, map_location=device))
    model.eval()

    # Produce final query embeddings from test set
    retrieval_key = retrieval_modality.value if isinstance(retrieval_modality, RetrievalModality) else str(retrieval_modality or "fused").strip().lower()
    if retrieval_key == RetrievalModality.FUSED.value:
        retrieval_test_file = "fused_embeddings_test_c_entropy.npy"
    else:
        retrieval_test_file = f"{retrieval_key}_embeddings_test_c_entropy.npy"

    query_embeddings = np.load(
        os.path.join(FINAL_EVALUATION_RESULTS_DIRECTORY, f"{query.value}_embeddings_test_c_entropy.npy"),
        allow_pickle=True,
    ).item()
    fused_embeddings = np.load(os.path.join(FINAL_EVALUATION_RESULTS_DIRECTORY, retrieval_test_file), allow_pickle=True).item()
    
    with torch.no_grad():
        new_query_embeddings = {
            k: model(torch.as_tensor(np.asarray(v), device=device, dtype=torch.float32)).detach().cpu().numpy()
            for k, v in query_embeddings.items()
        }
        new_fused_embeddings = {
            k: model(torch.as_tensor(np.asarray(v), device=device, dtype=torch.float32)).detach().cpu().numpy()
            for k, v in fused_embeddings.items()
        }

    # Load retrieval space embeddings
    base_query_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, f"{query.value}_embeddings_train.npy")
    if retrieval_key == RetrievalModality.FUSED.value:
        base_fused_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, "fused_embeddings_train.npy")
    else:
        base_fused_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, f"{retrieval_key}_embeddings_train.npy")
    last_query_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, f"{query.value}_embeddings_train_last.npy")
    if retrieval_key == RetrievalModality.FUSED.value:
        last_fused_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, "fused_embeddings_train_last.npy")
    else:
        last_fused_path = os.path.join(C_ENTROPY_RESULTS_DIRECTORY, f"{retrieval_key}_embeddings_train_last.npy")

    if bool(use_last):
        query_path = last_query_path if os.path.isfile(last_query_path) else base_query_path
        fused_path = last_fused_path if os.path.isfile(last_fused_path) else base_fused_path
    else:
        query_path = base_query_path if os.path.isfile(base_query_path) else last_query_path
        fused_path = base_fused_path if os.path.isfile(base_fused_path) else last_fused_path

    if not (os.path.isfile(query_path) and os.path.isfile(fused_path)):
        raise FileNotFoundError(
            "Missing CE embeddings required for final performance evaluation:\n"
            + f"- query: {query_path}\n"
            + f"- fused: {fused_path}"
        )

    logger.log(
        "Final performance evaluation will use CE-stage embeddings: "
        + ("*_last.npy" if ("_last.npy" in query_path) else "no-suffix .npy")
    )

    retrieval_query_embeddings = np.load(query_path, allow_pickle=True).item()
    retrieval_fused_emebddings = np.load(fused_path, allow_pickle=True).item()

    with torch.no_grad():
        new_retrieval_query_embeddings = {
            k: model(torch.as_tensor(np.asarray(v), device=device, dtype=torch.float32)).detach().cpu().numpy()
            for k, v in retrieval_query_embeddings.items()
        }
        new_retrieval_fused_embeddings = {
            k: model(torch.as_tensor(np.asarray(v), device=device, dtype=torch.float32)).detach().cpu().numpy()
            for k, v in retrieval_fused_emebddings.items()
        }

    # Evaluate MAP score
    MAP_fused2query, MAP_query2fused = evaluate(new_query_embeddings, new_fused_embeddings, new_retrieval_query_embeddings, new_retrieval_fused_embeddings)

    logger.log("Finished evaluation of final performance.")
    if retrieval_key == RetrievalModality.FUSED.value:
        logger.log(f"MAP Query Modality to Fused: {MAP_query2fused}")
        logger.log(f"MAP Fused Modality to Query: {MAP_fused2query}")
    else:
        logger.log(f"MAP Query ({query.value}) to Retrieval ({retrieval_key}): {MAP_query2fused}")
        logger.log(f"MAP Retrieval ({retrieval_key}) to Query ({query.value}): {MAP_fused2query}")

    with open(os.path.join(base_dir, "result.txt"), "w") as file:
        if retrieval_key == RetrievalModality.FUSED.value:
            file.write(f"MAP Query Modality to Fused: {MAP_query2fused}")
            file.write(f"MAP Fused to Initial Query: {MAP_fused2query}")
        else:
            file.write(f"MAP Query ({query.value}) to Retrieval ({retrieval_key}): {MAP_query2fused}")
            file.write(f"MAP Retrieval ({retrieval_key}) to Query ({query.value}): {MAP_fused2query}")
        
