from train_c_entropy import train_with_cross_entropy
from train_triplet_loss import train_with_triplet_loss
from performance_eval import test_set_performance_evaluate
from logger import logger
from modality import QueryModality, DominatingModality, RetrievalModality
import warnings
import argparse
import os


# Default Training Parameters
EPOCHS_PRETRAIN = 15
EPOCHS_C_ENTROPY = 50
BATCH_SIZE_C_ENTROPY = 5
EPOCHS_TRIPLET_LOSS = 20001
BATCH_SIZE_TRIPLET_LOSS = 1
MARGIN = 0.5


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return True
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v!r}")


def main(args):
    # Ignore user type of warnings
    warnings.filterwarnings("ignore", category=UserWarning)

    repo_dir = os.path.dirname(os.path.abspath(__file__))

    auto_dom = str(getattr(args, "ce_auto_dominant", "pmqa") or "pmqa").strip().lower() != "none"
    retrieval_modality = getattr(args, "retrieval_modality", RetrievalModality.FUSED)
    pmqa_force = str(getattr(args, "pmqa_force_dominant", "none") or "none").strip().lower()
    pmqa_joint_loss = bool(getattr(args, "pmqa_joint_loss", False))
    pmqa_warmup_steps = int(getattr(args, "pmqa_warmup_steps", 10000) or 10000)
    pmqa_similarity_metric = str(getattr(args, "pmqa_similarity_metric", "cosine") or "cosine").strip().lower()
    pmqa_warmup_only = bool(getattr(args, "pmqa_warmup_only", False))

    # Results directory resolution:
    # - Default: always create under the repo directory (where main.py lives) to avoid outputs ending up elsewhere when running from arbitrary cwd
    # - With --results_dir: absolute paths supported; relative paths are resolved relative to the repo directory
    # - With --results_name: equivalent to specifying a folder name under the repo directory (more convenient than results_dir)
    custom_dir = str(getattr(args, "results_dir", "") or "").strip()
    custom_name = str(getattr(args, "results_name", "") or "").strip()
    if custom_dir:
        resolved = os.path.expandvars(os.path.expanduser(custom_dir))
        if not os.path.isabs(resolved):
            resolved = os.path.join(repo_dir, resolved)
        RESULTS_DIRECTORY = os.path.normpath(resolved)
    elif custom_name:
        resolved = os.path.expandvars(os.path.expanduser(custom_name))
        if os.path.isabs(resolved):
            RESULTS_DIRECTORY = os.path.normpath(resolved)
        else:
            RESULTS_DIRECTORY = os.path.normpath(os.path.join(repo_dir, resolved))
    else:
        ret_suffix = "" if retrieval_modality == RetrievalModality.FUSED else f"-ret-{retrieval_modality.value}"
        if auto_dom:
            default_name = (
                f"Triple-CMR-query-{args.query_modality.value}-dom-auto-{str(args.ce_auto_dominant).strip().lower()}"
            )
        else:
            default_name = f"Triple-CMR-query-{args.query_modality.value}-dom-{args.dominating_modality.value}"
        default_name = f"{default_name}{ret_suffix}"
        RESULTS_DIRECTORY = os.path.normpath(os.path.join(repo_dir, default_name))

    # Create a directory to save your results (or resume)
    if os.path.exists(RESULTS_DIRECTORY):
        if not args.resume:
            raise Exception(f"Directory {RESULTS_DIRECTORY} already exists, please check for existing results.")
        logger.log(f"Directory {RESULTS_DIRECTORY} already exists, resuming...")
    else:
        logger.log(f"Directory {RESULTS_DIRECTORY} does not exist, creating...")
        os.makedirs(RESULTS_DIRECTORY)

        with open(f"{RESULTS_DIRECTORY}/information.txt", "w") as file:
            file.write(f"Training Triple-CMR Model.")
            file.write(f"\nQuery Modality: {args.query_modality.value}")
            file.write(f"\nRetrieval Modality: {retrieval_modality.value}")
            if auto_dom:
                file.write("\nClassifiaction with auto dominant modality (PMRA / legacy code flag pmqa).")
                file.write(f"\nce_auto_dominant={str(args.ce_auto_dominant).strip().lower()}")
            else:
                file.write(f"\nClassifiaction with {args.dominating_modality.value} dominating modality.")

    c_entropy_dir = os.path.join(RESULTS_DIRECTORY, f"c-entropy-results-{args.query_modality.value}-query")
    c_entropy_model = os.path.join(c_entropy_dir, "c-entropy-model.pth")
    c_entropy_query_train = os.path.join(c_entropy_dir, f"{args.query_modality.value}_embeddings_train.npy")
    c_entropy_query_test = os.path.join(c_entropy_dir, f"{args.query_modality.value}_embeddings_test.npy")
    c_entropy_fused_train = os.path.join(c_entropy_dir, "fused_embeddings_train.npy")
    c_entropy_fused_test = os.path.join(c_entropy_dir, "fused_embeddings_test.npy")
    c_entropy_stage2_metrics = os.path.join(c_entropy_dir, "c_entropy_stage2_metrics.json")

    has_c_entropy_core = all(
        os.path.isfile(p)
        for p in [c_entropy_model, c_entropy_query_train, c_entropy_query_test, c_entropy_fused_train, c_entropy_fused_test]
    )

    has_c_entropy_done = os.path.isfile(c_entropy_stage2_metrics)

    pmqa_phase0_marker = os.path.join(c_entropy_dir, "pmqa_phase0_metrics.json")
    if pmqa_warmup_only:
        if args.ce_auto_dominant != "pmqa":
            raise Exception("--pmqa_warmup_only is only available when --ce_auto_dominant pmqa is enabled")
        if args.resume and os.path.isfile(pmqa_phase0_marker):
            logger.log("---------PMQA Phase0 marker found, skipping warmup-only run-----------")
            return
        logger.log("---------PMQA warm-up-only: running Phase0 then stopping-----------")
        train_with_cross_entropy(
            query=args.query_modality,
            dominating_modality=args.dominating_modality,
            retrieval_modality=retrieval_modality,
            epochs_pre=args.epoch_pretrain,
            epochs_c_entropy=args.epoch_c_entropy,
            batch_size=args.batch_size_c_entropy,
            results_dir=RESULTS_DIRECTORY,
            ce_auto_dominant=args.ce_auto_dominant,
            pmqa_force_dominant=pmqa_force,
            pmqa_joint_loss=pmqa_joint_loss,
            pmqa_warmup_steps=pmqa_warmup_steps,
            pmqa_similarity_metric=pmqa_similarity_metric,
            pmqa_warmup_only=True,
        )
        logger.log("---------PMQA warm-up-only completed-----------")
        return

    if args.resume and has_c_entropy_core:
        if not has_c_entropy_done:
            logger.log(
                "[WARN] Found CE-stage embeddings/model but missing completion marker "
                "(c_entropy_stage2_metrics.json). "
                "Treating as a legacy run and skipping CE-stage training."
            )
        else:
            logger.log("---------Cross Entropy outputs found, skipping training-----------")
    else:
        logger.log("---------Starting Cross Entropy Training-----------")
        train_with_cross_entropy(
            query=args.query_modality,
            dominating_modality=args.dominating_modality,
            retrieval_modality=retrieval_modality,
            epochs_pre=args.epoch_pretrain,
            epochs_c_entropy=args.epoch_c_entropy,
            batch_size=args.batch_size_c_entropy,
            results_dir=RESULTS_DIRECTORY,
            ce_auto_dominant=args.ce_auto_dominant,
            pmqa_force_dominant=pmqa_force,
            pmqa_joint_loss=pmqa_joint_loss,
            pmqa_warmup_steps=pmqa_warmup_steps,
            pmqa_similarity_metric=pmqa_similarity_metric,
            pmqa_warmup_only=False,
        )
        logger.log("-----------Cross Entropy Training Completed-----------")

    if args.skip_triplet:
        logger.log("----------Skipping Triplet Loss Training (--skip_triplet)-----------")
        if not args.skip_perf:
            logger.log("----------Also skipping Performance Evaluation (triplet required)-----------")
        return

    triplet_dir = os.path.join(RESULTS_DIRECTORY, f"triplet-results-{args.query_modality.value}-query")
    triplet_best_model = os.path.join(triplet_dir, "triplet_model_best.pth")
    has_triplet_outputs = os.path.isfile(triplet_best_model)

    if args.resume and has_triplet_outputs:
        logger.log("----------Triplet outputs found, skipping training-----------")
    else:
        logger.log("----------Starting Triplet Loss Training-----------")
        train_with_triplet_loss(
            query=args.query_modality,
            dominating=args.dominating_modality,
            retrieval_modality=retrieval_modality,
            epochs=args.epoch_triplet,
            batch_size=args.batch_size_triplet,
            margin=args.margin_triplet,
            ot_mode=args.triplet_ot_mode,
            proto_num_classes=args.proto_num_classes,
            proto_k=args.proto_k,
            proto_classes_per_step=args.proto_classes_per_step,
            proto_samples_per_class=args.proto_samples_per_class,
            proto_ot_weight=args.proto_ot_weight,
            proto_local_weight=args.proto_local_weight,
            proto_ot_reg=args.proto_ot_reg,
            proto_ot_num_iters=args.proto_ot_iters,
            proto_warmup_epochs=args.proto_warmup_epochs,
            proto_learn_pi=args.proto_learn_pi,
            results_dir=RESULTS_DIRECTORY,
            ce_use_last_for_triplet=bool(getattr(args, "ce_use_last_for_triplet", False)),
        )
        logger.log("----------Triplet Loss Training Completed-----------")

    if args.skip_perf:
        logger.log("-----------Skipping Performance Evaluation (--skip_perf)-----------")
        return

    perf_dir = os.path.join(RESULTS_DIRECTORY, "performance-evaluation-results")
    result_txt = os.path.join(RESULTS_DIRECTORY, "result.txt")
    has_perf_outputs = os.path.isdir(perf_dir) or os.path.isfile(result_txt)

    if args.resume and has_perf_outputs:
        logger.log(("-----------Performance Evaluation outputs found, skipping-----------"))
    else:
        logger.log(("-----------Start Final Performance Evaluation-----------"))
        test_set_performance_evaluate(
            query=args.query_modality,
            dominating_modality=args.dominating_modality,
            retrieval_modality=retrieval_modality,
            results_dir=RESULTS_DIRECTORY,
            ce_use_last_for_triplet=bool(getattr(args, "ce_use_last_for_triplet", False)),
        )
        logger.log(("-----------Performance Evaluation Completed-----------"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process different modes and set parameters')

    # Define the command-line options
    parser.add_argument('--query_modality', choices=[e.value for e in QueryModality], required=True, help='Set the query modality')
    parser.add_argument(
        '--dominating_modality',
        choices=[e.value for e in DominatingModality],
        default=None,
        help='Set the dominating modality. If --ce_auto_dominant pmqa is enabled, this argument can be omitted.',
    )
    parser.add_argument(
        '--retrieval_modality',
        choices=[e.value for e in RetrievalModality],
        default=RetrievalModality.FUSED.value,
        help='Set retrieval modality for Triplet+Perf: fused(default)=fusion of the two non-query modalities; audio/tactile/visual=single-modality retrieval baselines.',
    )
    parser.add_argument('--epoch_pretrain', default=EPOCHS_PRETRAIN, help='Set number of epochs for tactile branch pretraining with cross-entropy.')
    parser.add_argument('--epoch_c_entropy', default=EPOCHS_C_ENTROPY, help='Set number of epochs for cross-entropy stage')
    parser.add_argument('--batch_size_c_entropy', default=BATCH_SIZE_C_ENTROPY, help='Set batch size for cross-entropy training stage.')

    # -------- Cross-Entropy stage: Baseline + PMRA --------
    parser.add_argument(
        '--ce_auto_dominant',
        choices=['none', 'pmqa'],
        default='pmqa',
        help='Auto-select Dominant once before training (fixed for stage 2): pmqa=Probe+Similarity(cka/cosine/euclidean) relative-gap rule (default); none=disabled',
    )
    parser.add_argument(
        '--pmqa_force_dominant',
        choices=['none', 'audio', 'tactile', 'visual'],
        default='none',
        help='Only effective when --ce_auto_dominant pmqa: force-override the dominant selected by PMQA (for ablations).',
    )
    parser.add_argument(
        '--pmqa_joint_loss',
        nargs='?',
        const=True,
        default=False,
        type=_str2bool,
        help='Only effective when --ce_auto_dominant pmqa: include CE(joint_logits) in stage-2 loss (default: False).',
    )
    parser.add_argument(
        '--pmqa_warmup_steps',
        default=10000,
        help='Only effective when --ce_auto_dominant pmqa: number of PMRA warm-up steps (default: 10000).',
    )
    parser.add_argument(
        '--pmqa_similarity_metric',
        choices=['cka', 'cosine', 'euclidean'],
        default='cosine',
        help='Only effective when --ce_auto_dominant pmqa: similarity metric for the relative-gap rule (default: cosine).',
    )
    parser.add_argument(
        '--pmqa_warmup_only',
        action='store_true',
        help='Only effective when --ce_auto_dominant pmqa: run only PMQA warm-up+probe+decision, then exit (skip CE/Triplet/Perf).',
    )

    parser.add_argument('--skip_triplet', action='store_true', help='Run stage 1+2 only (skip Triplet and final evaluation).')
    parser.add_argument('--skip_perf', action='store_true', help='Skip final test evaluation (train only).')
    parser.add_argument(
        '--ce_use_last_for_triplet',
        action='store_true',
        help='[Legacy] If *_last.npy exists, prefer it in the triplet stage; the current CE stage saves last without suffix by default, so this flag usually does not change behavior.',
    )

    parser.add_argument('--epoch_triplet', default=EPOCHS_TRIPLET_LOSS, help='Set max number of epochs for triplet loss training')
    parser.add_argument('--batch_size_triplet', default=BATCH_SIZE_TRIPLET_LOSS, help='Set batch size for triplet loss training stage.')
    parser.add_argument('--margin_triplet', default=MARGIN, help='Set margin size for triplet loss optimization.')
    
    parser.add_argument(
        '--triplet_ot_mode',
        choices=['none', 'proto'],
        default='proto',
        help='Triplet-stage OT mode: none=disabled; proto=class-conditional prototype OT (default)',
    )

    # -------- Triplet stage: class-conditional prototype OT (prototype <-> prototype) --------
    parser.add_argument('--proto_num_classes', default=20, help='Number of classes for prototype OT (recommended >= true class count; default: 20).')
    parser.add_argument('--proto_k', default=4, help='Number of sub-prototypes per class K (recommended: 4/8).')
    parser.add_argument('--proto_classes_per_step', default=8, help='Number of classes sampled per OT step (default: 8).')
    parser.add_argument('--proto_samples_per_class', default=8, help='Samples per class from query/fused, M (default: 8).')
    parser.add_argument('--proto_ot_weight', default=0.1, help='Prototype OT weight lambda_ot (default: 0.1).')
    parser.add_argument('--proto_local_weight', default=0.3, help='Prototype local loss weight lambda_local (default: 0.3).')
    parser.add_argument('--proto_ot_reg', default=0.1, help='Prototype OT Sinkhorn regularization reg (default: 0.1).')
    parser.add_argument('--proto_ot_iters', default=50, help='Prototype OT Sinkhorn iterations (default: 50).')
    parser.add_argument('--proto_warmup_epochs', default=1000, help='Prototype OT warmup epochs W (default: 1000; 0 disables warmup).')
    parser.add_argument('--proto_learn_pi', action='store_true', help='Make mixture weights pi learnable (default: False; uniform pi).')
    parser.add_argument('--results_dir', default='', help='Output directory (absolute or relative; relative is resolved against the repo directory).')
    parser.add_argument('--results_name', default='', help='Output folder name created under the repo directory (alternative to --results_dir; results_dir takes priority).')
    # Accept both flag-only and explicit boolean values, e.g.:
    #   --use_linux_echo
    #   --use_linux_echo true|false
    parser.add_argument(
        '--use_linux_echo',
        nargs='?',
        const=True,
        default=False,
        type=_str2bool,
        help='Use system echo for logging (default: False).',
    )
    parser.add_argument('--resume', action='store_true', help='Resume from existing results directory (skip finished stages).')
    
    # Parse the command-line arguments
    args = parser.parse_args()

    args.query_modality = QueryModality(args.query_modality)
    args.retrieval_modality = RetrievalModality(str(getattr(args, "retrieval_modality", RetrievalModality.FUSED.value)))
    if args.retrieval_modality != RetrievalModality.FUSED and args.retrieval_modality.value == args.query_modality.value:
        parser.error("--retrieval_modality cannot be the same as --query_modality (otherwise it is not cross-modal retrieval).")

    args.ce_auto_dominant = str(getattr(args, "ce_auto_dominant", "pmqa") or "pmqa").strip().lower()
    if args.ce_auto_dominant not in {"none", "pmqa"}:
        parser.error("--ce_auto_dominant must be none or pmqa")
    args.pmqa_force_dominant = str(getattr(args, "pmqa_force_dominant", "none") or "none").strip().lower()
    if args.pmqa_force_dominant not in {"none", "audio", "tactile", "visual"}:
        parser.error("--pmqa_force_dominant must be one of: none/audio/tactile/visual")
    if args.pmqa_force_dominant != "none" and args.ce_auto_dominant != "pmqa":
        parser.error("--pmqa_force_dominant is only available when --ce_auto_dominant pmqa is enabled")
    if bool(args.pmqa_joint_loss) and args.ce_auto_dominant != "pmqa":
        parser.error("--pmqa_joint_loss is only available when --ce_auto_dominant pmqa is enabled")
    args.pmqa_similarity_metric = str(getattr(args, "pmqa_similarity_metric", "cosine") or "cosine").strip().lower()
    if args.pmqa_similarity_metric not in {"cka", "cosine", "euclidean"}:
        parser.error("--pmqa_similarity_metric must be one of: cka/cosine/euclidean")
    if bool(getattr(args, "pmqa_warmup_only", False)) and args.ce_auto_dominant != "pmqa":
        parser.error("--pmqa_warmup_only is only available when --ce_auto_dominant pmqa is enabled")
    if args.ce_auto_dominant != "none" and args.dominating_modality is not None:
        parser.error("Do not pass --dominating_modality when --ce_auto_dominant is enabled (to avoid ambiguity).")

    if args.dominating_modality is None:
        if args.ce_auto_dominant != "none":
            # In PMRA mode, dominant is selected by probe; use JOINT as a placeholder to keep downstream interfaces consistent.
            args.dominating_modality = DominatingModality.JOINT
        else:
            parser.error("--dominating_modality is required in baseline mode; or enable --ce_auto_dominant pmqa.")
    else:
        args.dominating_modality = DominatingModality(args.dominating_modality)

    # Convert integer arguments
    args.epoch_pretrain = int(args.epoch_pretrain)
    args.epoch_c_entropy = int(args.epoch_c_entropy)
    args.batch_size_c_entropy = int(args.batch_size_c_entropy)
    args.pmqa_warmup_steps = int(args.pmqa_warmup_steps)
    if args.pmqa_warmup_steps <= 0:
        parser.error("--pmqa_warmup_steps must be > 0")
    args.epoch_triplet = int(args.epoch_triplet)
    args.batch_size_triplet = int(args.batch_size_triplet)
    args.margin_triplet = float(args.margin_triplet)
    args.proto_num_classes = int(args.proto_num_classes)
    args.proto_k = int(args.proto_k)
    args.proto_classes_per_step = int(args.proto_classes_per_step)
    args.proto_samples_per_class = int(args.proto_samples_per_class)
    args.proto_ot_weight = float(args.proto_ot_weight)
    args.proto_local_weight = float(args.proto_local_weight)
    args.proto_ot_reg = float(args.proto_ot_reg)
    args.proto_ot_iters = int(args.proto_ot_iters)
    args.proto_warmup_epochs = int(args.proto_warmup_epochs)

    # Set logger type
    logger.use_echo = args.use_linux_echo

    # Call the main function with parsed arguments
    main(args) 
    
