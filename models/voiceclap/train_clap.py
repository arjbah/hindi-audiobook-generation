"""VoiceCLAP training on Rasa Hindi.

Identical to the LAION-CLAP pipeline except that the audio encoder is
``laion/voiceclap-small-v2`` consuming raw 16 kHz waveform, with an added audio
projection head.

Architecture, preprocessing, optimizer and precision are unchanged from the
original script. What was added: CLI flags (gender, seed, epochs, batch size,
limit, output dir, device), shared retrieval metrics, and a device-derived
autocast so CPU smoke tests work.

KNOWN DIVERGENCE, deliberately preserved: unlike LAION-CLAP, this model never
clamps ``logit_scale`` -- the call was dropped and ``CLAPModel`` here has no
``clamp_logit_scale`` method, so the temperature can grow unbounded. Left as-is
because fixing it would change VoiceCLAP's results for a reason unrelated to
the gender work. See models/README.md.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# Appended, not inserted: this model's own directory must keep priority on
# sys.path, since laion_clap/ and voiceclap/ share module names.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from clap_model import CLAPModel, contrastive_loss
from clap_dataset import IndicVoicesCLAPDataset, get_dataloader

from common.cli import add_common_args, resolve_output_dir
from common.logging_utils import format_retrieval_line, format_run_header, setup_logger
from common.metrics import evaluate_retrieval
from common.runtime import autocast, resolve_device
from common.seeding import set_seed

DEFAULT_EPOCHS = 120
DEFAULT_BATCH_SIZE = 128
EVAL_BATCH_SIZE = 32
NUM_WORKERS = 4


@torch.no_grad()
def evaluate(model, dataloader, device, description):
    """Embed a whole split and score both retrieval directions."""
    model.eval()
    all_audio_embs = []
    all_text_embs = []

    for batch in tqdm(dataloader, desc=description, leave=False):
        mel_spec = batch["mel_spec"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with autocast(device):
            audio_embs = model.encode_audio(mel_spec)
            text_embs = model.encode_text(input_ids, attention_mask)

        all_audio_embs.append(audio_embs.cpu())
        all_text_embs.append(text_embs.cpu())

    return evaluate_retrieval(torch.cat(all_audio_embs), torch.cat(all_text_embs))


def train(args):
    output_dir = resolve_output_dir(args.output_dir, model="voiceclap", gender=args.gender)
    main_logger = setup_logger(output_dir)

    seed = set_seed(args.seed)
    epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS
    batch_size = args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZE

    device = resolve_device(args.device)
    main_logger.info(f"Using device: {device}")
    main_logger.info(
        format_run_header(model="voiceclap", gender=args.gender, seed=seed, epochs=epochs)
    )

    # 1. Config and Model
    model = CLAPModel().to(device)
    main_logger.info(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
    main_logger.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 2. Data
    train_loader = get_dataloader(
        split="train",
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        gender=args.gender,
        limit=args.limit,
    )
    rasa_eval_dataset = IndicVoicesCLAPDataset(
        dataset_name="rasa", split="test", gender=args.gender, limit=args.limit
    )
    rasa_eval_loader = DataLoader(rasa_eval_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    indicvoices_eval_dataset = IndicVoicesCLAPDataset(
        dataset_name="indicvoices", split="test", limit=args.limit
    )
    indicvoices_eval_loader = DataLoader(indicvoices_eval_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # 3. Optimizer and Scheduler
    # Lower LR for backbones, higher for projection heads
    optimizer = optim.AdamW([
        {'params': model.audio_encoder.parameters(), 'lr': 1e-5},
        {'params': model.text_encoder.parameters(), 'lr': 1e-5},
        {'params': model.audio_projection.parameters(), 'lr': 1e-4},
        {'params': model.text_projection.parameters(), 'lr': 1e-4},
        {'params': [model.logit_scale], 'lr': 1e-4}
    ], weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # 4. Training Loop
    best_rasa_r1 = -1.0
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        total_loss = 0.0

        for batch in pbar:
            mel_spec = batch['mel_spec'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            optimizer.zero_grad()

            with autocast(device):
                logits_per_audio, logits_per_text = model(mel_spec, input_ids, attention_mask)
                loss = contrastive_loss(logits_per_audio, logits_per_text)

            loss.backward()
            optimizer.step()
            # NOTE: no clamp_logit_scale() here, unlike LAION-CLAP. See module docstring.
            scheduler.step()

            total_loss += loss.item()
            avg_loss = total_loss / (pbar.n + 1)
            pbar.set_postfix({"batch_loss": f"{loss.item():.4f}", "avg_loss": f"{avg_loss:.4f}"})

        total_loss /= len(train_loader)

        model.eval()
        metrics_t2a, metrics_a2t = evaluate(model, rasa_eval_loader, device, "Rasa eval")
        metrics_t2a_iv, metrics_a2t_iv = evaluate(
            model, indicvoices_eval_loader, device, "IndicVoices eval"
        )
        rasa_r1 = metrics_t2a["R@1"]
        main_logger.info(format_retrieval_line(epoch + 1, "Rasa", metrics_t2a, metrics_a2t))
        main_logger.info(
            format_retrieval_line(epoch + 1, "IndicVoices", metrics_t2a_iv, metrics_a2t_iv)
        )

        if rasa_r1 > best_rasa_r1:
            best_rasa_r1 = rasa_r1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': total_loss,
                'rasa_t2a_metrics': metrics_t2a,
                'rasa_a2t_metrics': metrics_a2t,
                'best_rasa_r1': best_rasa_r1,
                'gender': args.gender,
                'seed': seed,
            }, output_dir / "clap_checkpoint_best_rasa.pt")
            main_logger.info(f"Saved new best Rasa checkpoint at epoch {epoch+1}.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    return add_common_args(parser).parse_args()


if __name__ == "__main__":
    train(parse_args())
